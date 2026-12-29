from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

LONG_VIDEO_THRESHOLD_MS: int = 900_000
MAX_SAMPLED_FRAMES: int = 60
MIN_CPU_DECODE_THREADS: int = 2
MAX_CPU_DECODE_THREADS: int = 3
DEFAULT_CPU_DECODE_THREADS: int = 3
DEFAULT_DECODE_TIMEOUT_S: float = 120.0
DEFAULT_PROBE_TIMEOUT_S: float = 30.0

DecodeErrorCode = Literal[
    "FILE_NOT_FOUND",
    "PERMISSION_DENIED",
    "FFMPEG_NOT_FOUND",
    "FFPROBE_NOT_FOUND",
    "INVALID_MEDIA",
    "DECODE_TIMEOUT",
    "DECODE_FAILED",
]
DecodeBackend = Literal["image", "nvdec", "cpu", "skipped"]
DecodeStatus = Literal["ok", "skipped_long_video"]


@dataclass(frozen=True, slots=True)
class DecodeError(Exception):
    code: DecodeErrorCode
    message: str
    detail: str | None = None

    def __post_init__(self) -> None:
        Exception.__init__(self, str(self))

    def __str__(self) -> str:
        if self.detail:
            return f"{self.code}: {self.message} ({self.detail})"
        return f"{self.code}: {self.message}"


@dataclass(frozen=True, slots=True)
class VideoProbeInfo:
    duration_ms: int
    width: int
    height: int
    has_video: bool
    has_audio: bool
    codec_name: str | None


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    prefer_nvdec: bool = True
    cpu_threads: int = DEFAULT_CPU_DECODE_THREADS
    max_frames: int = MAX_SAMPLED_FRAMES
    decode_timeout_s: float = DEFAULT_DECODE_TIMEOUT_S
    probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S
    ffmpeg_path: Path | None = None
    ffprobe_path: Path | None = None


@dataclass(frozen=True, slots=True)
class DecodedFrame:
    timestamp_ms: int
    rgb: np.ndarray
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class VideoDecodeResult:
    status: DecodeStatus
    backend: DecodeBackend
    duration_ms: int
    frames: tuple[DecodedFrame, ...]
    fallback_reason: str | None = None


def _subprocess_creationflags() -> int:
    if sys.platform == "win32":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    return 0


def _close_process_streams(proc: Any) -> None:
    for stream in (
        getattr(proc, "stdin", None),
        getattr(proc, "stdout", None),
        getattr(proc, "stderr", None),
    ):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _terminate_process(proc: Any) -> None:
    try:
        if proc.poll() is None:
            proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5.0)
    except TypeError:
        try:
            proc.wait()
        except Exception:
            pass
    except Exception:
        pass
    _close_process_streams(proc)


def _run_subprocess_capture(
    cmd: list[str],
    timeout_s: float,
    *,
    popen_factory: Callable[..., Any] | None = None,
) -> tuple[int, bytes, bytes]:
    factory = subprocess.Popen if popen_factory is None else popen_factory
    proc = factory(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_subprocess_creationflags(),
    )
    try:
        stdout_bytes, stderr_bytes = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _terminate_process(proc)
        raise
    except BaseException:
        _terminate_process(proc)
        raise
    finally:
        _close_process_streams(proc)

    returncode = 0 if proc.returncode is None else int(proc.returncode)
    return returncode, stdout_bytes or b"", stderr_bytes or b""


def _validate_readable_file(path: Path | str) -> Path:
    media_path = Path(path)
    try:
        exists = media_path.exists()
    except PermissionError as exc:
        raise DecodeError(
            code="PERMISSION_DENIED",
            message=f"Sem permissão para aceder ao ficheiro: {media_path}",
            detail=str(exc),
        ) from exc
    except OSError as exc:
        raise DecodeError(
            code="INVALID_MEDIA",
            message=f"Caminho de ficheiro inválido: {media_path}",
            detail=str(exc),
        ) from exc

    if not exists:
        raise DecodeError(
            code="FILE_NOT_FOUND",
            message=f"Ficheiro não encontrado: {media_path}",
            detail=str(media_path),
        )
    if not media_path.is_file():
        raise DecodeError(
            code="INVALID_MEDIA",
            message=f"O caminho não aponta para um ficheiro regular: {media_path}",
            detail=str(media_path),
        )

    try:
        with media_path.open("rb"):
            pass
    except PermissionError as exc:
        raise DecodeError(
            code="PERMISSION_DENIED",
            message=f"Sem permissão de leitura no ficheiro: {media_path}",
            detail=str(exc),
        ) from exc
    except FileNotFoundError as exc:
        raise DecodeError(
            code="FILE_NOT_FOUND",
            message=f"Ficheiro não encontrado: {media_path}",
            detail=str(exc),
        ) from exc
    except OSError as exc:
        raise DecodeError(
            code="DECODE_FAILED",
            message=f"Falha de I/O ao abrir ficheiro: {media_path}",
            detail=str(exc),
        ) from exc

    return media_path


def _binary_search_candidates(name: Literal["ffmpeg", "ffprobe"]) -> list[Path]:
    exe_names = (f"{name}.exe",) if sys.platform == "win32" else (f"{name}.exe", name)
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add(candidate: Path) -> None:
        if candidate not in seen:
            seen.add(candidate)
            candidates.append(candidate)

    worker_roots: list[Path] = []
    this_file = Path(__file__).resolve()
    if len(this_file.parents) >= 3 and this_file.parents[1].name == "src":
        worker_roots.append(this_file.parents[2])
    prefix_path = Path(sys.prefix).resolve()
    if prefix_path.name.lower() in (".venv", "venv"):
        worker_roots.append(prefix_path.parent)
    exe_dir = Path(sys.executable).resolve().parent

    # Layout portátil: <worker_root>/../<name>.exe ou junto ao executável portátil.
    for root in worker_roots:
        for exe in exe_names:
            _add(root.parent / exe)
    for exe in exe_names:
        _add(exe_dir / exe)
        _add(exe_dir.parent / exe)

    # Repositório local: <repo_root>/src-tauri/bin/<name>.exe.
    for root in worker_roots:
        for exe in exe_names:
            _add(root.parent / "src-tauri" / "bin" / exe)

    return candidates


def resolve_media_binary(
    name: Literal["ffmpeg", "ffprobe"],
    explicit_path: Path | str | None = None,
) -> Path:
    if name not in ("ffmpeg", "ffprobe"):
        raise ValueError(f"Binário de media desconhecido: {name!r}")

    not_found_code: DecodeErrorCode = (
        "FFMPEG_NOT_FOUND" if name == "ffmpeg" else "FFPROBE_NOT_FOUND"
    )
    env_var = "GALERIA_FFMPEG_PATH" if name == "ffmpeg" else "GALERIA_FFPROBE_PATH"

    if explicit_path is not None:
        explicit = Path(explicit_path)
        if str(explicit_path).strip() and explicit.is_file():
            return explicit.resolve()
        raise DecodeError(
            code=not_found_code,
            message=f"Binário {name} explícito não encontrado.",
            detail=str(explicit_path),
        )

    env_value = os.environ.get(env_var, "").strip()
    if env_value:
        env_path = Path(env_value)
        if env_path.is_file():
            return env_path.resolve()

    for candidate in _binary_search_candidates(name):
        if candidate.is_file():
            return candidate.resolve()

    which_hit = shutil.which(name)
    if which_hit:
        which_path = Path(which_hit)
        if which_path.is_file():
            return which_path.resolve()

    raise DecodeError(
        code=not_found_code,
        message=f"Executável {name} não encontrado no ambiente.",
        detail=f"env={env_var}",
    )


def _safe_nonneg_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return parsed if parsed > 0 else 0


def _parse_duration_ms(raw_value: Any) -> int | None:
    if raw_value is None or isinstance(raw_value, bool):
        return None
    try:
        seconds = float(raw_value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds < 0.0:
        return None
    return int(round(seconds * 1000.0))


def probe_video_info(
    path: Path | str,
    config: DecodeConfig | None = None,
) -> VideoProbeInfo:
    cfg = config or DecodeConfig()
    media_path = _validate_readable_file(path)
    ffprobe_exe = resolve_media_binary("ffprobe", cfg.ffprobe_path)

    cmd = [
        str(ffprobe_exe),
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,codec_name,width,height,duration",
        "-of",
        "json",
        str(media_path),
    ]

    try:
        returncode, stdout_bytes, stderr_bytes = _run_subprocess_capture(
            cmd,
            cfg.probe_timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise DecodeError(
            code="DECODE_TIMEOUT",
            message=f"Timeout ao sondar media com ffprobe: {media_path}",
            detail=f"timeout_s={cfg.probe_timeout_s}",
        ) from exc
    except FileNotFoundError as exc:
        raise DecodeError(
            code="FFPROBE_NOT_FOUND",
            message="Executável ffprobe não encontrado ao lançar subprocesso.",
            detail=str(exc),
        ) from exc
    except PermissionError as exc:
        raise DecodeError(
            code="PERMISSION_DENIED",
            message="Sem permissão para executar ffprobe.",
            detail=str(exc),
        ) from exc
    except OSError as exc:
        raise DecodeError(
            code="DECODE_FAILED",
            message=f"Falha ao executar ffprobe para {media_path}",
            detail=str(exc),
        ) from exc

    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    if returncode != 0:
        raise DecodeError(
            code="INVALID_MEDIA",
            message=f"ffprobe falhou ao analisar {media_path}",
            detail=stderr_text or f"returncode={returncode}",
        )

    try:
        payload = json.loads(stdout_bytes.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise DecodeError(
            code="INVALID_MEDIA",
            message=f"Saída JSON inválida do ffprobe para {media_path}",
            detail=str(exc),
        ) from exc

    if not isinstance(payload, dict):
        raise DecodeError(
            code="INVALID_MEDIA",
            message=f"Estrutura JSON inesperada do ffprobe para {media_path}",
        )

    streams = payload.get("streams")
    if not isinstance(streams, list):
        streams = []

    has_video = False
    has_audio = False
    width = 0
    height = 0
    codec_name: str | None = None
    stream_duration_ms: int | None = None

    for stream in streams:
        if not isinstance(stream, dict):
            continue
        codec_type = stream.get("codec_type")
        if codec_type == "video" and not has_video:
            has_video = True
            width = _safe_nonneg_int(stream.get("width"))
            height = _safe_nonneg_int(stream.get("height"))
            raw_codec = stream.get("codec_name")
            codec_name = raw_codec if isinstance(raw_codec, str) and raw_codec else None
        elif codec_type == "audio":
            has_audio = True

        if stream_duration_ms is None:
            stream_duration_ms = _parse_duration_ms(stream.get("duration"))

    fmt = payload.get("format")
    format_duration_ms = (
        _parse_duration_ms(fmt.get("duration")) if isinstance(fmt, dict) else None
    )
    duration_ms = (
        format_duration_ms
        if format_duration_ms is not None
        else (stream_duration_ms if stream_duration_ms is not None else 0)
    )

    if not has_video and not has_audio:
        raise DecodeError(
            code="INVALID_MEDIA",
            message=f"Ficheiro não contém streams de vídeo nem áudio: {media_path}",
        )

    return VideoProbeInfo(
        duration_ms=duration_ms,
        width=width,
        height=height,
        has_video=has_video,
        has_audio=has_audio,
        codec_name=codec_name,
    )


def compute_sample_timestamps_ms(
    duration_ms: int,
    max_frames: int = MAX_SAMPLED_FRAMES,
) -> list[int]:
    if max_frames <= 0 or duration_ms <= 0 or duration_ms >= LONG_VIDEO_THRESHOLD_MS:
        return []

    if duration_ms <= 60_000:
        base_step_ms = 1_000
    elif duration_ms <= 180_000:
        base_step_ms = 2_000
    else:
        base_step_ms = 4_000

    if duration_ms < base_step_ms:
        return [0]

    timestamps = list(range(0, duration_ms, base_step_ms))
    if len(timestamps) <= max_frames:
        return timestamps

    return [(idx * duration_ms) // max_frames for idx in range(max_frames)]


def decode_image_in_ram(path: Path | str) -> DecodedFrame:
    media_path = _validate_readable_file(path)

    try:
        with Image.open(media_path) as img:
            transposed = ImageOps.exif_transpose(img)
            try:
                rgb_img = transposed.convert("RGB")
                try:
                    rgb = np.array(rgb_img, dtype=np.uint8, copy=True)
                finally:
                    if rgb_img is not transposed and rgb_img is not img:
                        rgb_img.close()
            finally:
                if transposed is not img:
                    transposed.close()
    except DecodeError:
        raise
    except FileNotFoundError as exc:
        raise DecodeError(
            code="FILE_NOT_FOUND",
            message=f"Imagem não encontrada: {media_path}",
            detail=str(exc),
        ) from exc
    except PermissionError as exc:
        raise DecodeError(
            code="PERMISSION_DENIED",
            message=f"Sem permissão de leitura na imagem: {media_path}",
            detail=str(exc),
        ) from exc
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        ValueError,
        SyntaxError,
        OSError,
    ) as exc:
        raise DecodeError(
            code="INVALID_MEDIA",
            message=f"Imagem inválida ou corrompida: {media_path}",
            detail=str(exc),
        ) from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] <= 0 or rgb.shape[1] <= 0:
        raise DecodeError(
            code="INVALID_MEDIA",
            message=f"Dimensões de imagem inválidas: {media_path}",
            detail=f"shape={rgb.shape!r}",
        )

    return DecodedFrame(
        timestamp_ms=0,
        rgb=rgb,
        width=int(rgb.shape[1]),
        height=int(rgb.shape[0]),
    )


def _parse_ppm_frames(raw: bytes, max_frames: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    n = len(raw)
    pos = 0

    def _skip_ws_and_comments(idx: int) -> int:
        while idx < n:
            b = raw[idx]
            if b in (9, 10, 11, 12, 13, 32):
                idx += 1
            elif b == 35:  # '#'
                nl = raw.find(b"\n", idx)
                if nl == -1:
                    return n
                idx = nl + 1
            else:
                break
        return idx

    def _read_token(idx: int) -> tuple[bytes, int]:
        idx = _skip_ws_and_comments(idx)
        start = idx
        while idx < n and raw[idx] not in (9, 10, 11, 12, 13, 32, 35):
            idx += 1
        return raw[start:idx], idx

    while pos < n and len(frames) < max_frames:
        pos = _skip_ws_and_comments(pos)
        if pos >= n:
            break
        magic, pos = _read_token(pos)
        if magic != b"P6":
            raise DecodeError(
                code="DECODE_FAILED",
                message="Fluxo PPM inválido devolvido pelo ffmpeg.",
                detail=f"magic={magic!r}, offset={pos}",
            )

        w_tok, pos = _read_token(pos)
        h_tok, pos = _read_token(pos)
        maxval_tok, pos = _read_token(pos)
        try:
            width = int(w_tok)
            height = int(h_tok)
            maxval = int(maxval_tok)
        except ValueError as exc:
            raise DecodeError(
                code="DECODE_FAILED",
                message="Cabeçalho PPM corrompido.",
                detail=str(exc),
            ) from exc

        if width <= 0 or height <= 0 or maxval != 255:
            raise DecodeError(
                code="DECODE_FAILED",
                message="Dimensões ou profundidade PPM não suportadas.",
                detail=f"width={width}, height={height}, maxval={maxval}",
            )

        # Norma PPM: exatamente um byte de espaço separa maxval dos píxeis binários.
        if pos >= n or raw[pos] not in (9, 10, 11, 12, 13, 32):
            raise DecodeError(
                code="DECODE_FAILED",
                message="Delimitador de cabeçalho PPM em falta.",
                detail=f"offset={pos}",
            )
        pos += 1

        byte_count = width * height * 3
        end = pos + byte_count
        if end > n:
            raise DecodeError(
                code="DECODE_FAILED",
                message="Fotograma PPM truncado no fluxo de descodificação.",
                detail=f"expected={byte_count}, available={n - pos}",
            )

        frame = (
            np.frombuffer(raw, dtype=np.uint8, count=byte_count, offset=pos)
            .reshape((height, width, 3))
            .copy()
        )
        frames.append(frame)
        pos = end

    return frames


def _compute_effective_fps(duration_ms: int, timestamps_ms: list[int]) -> float:
    if len(timestamps_ms) <= 1:
        return 1000.0 / float(min(max(duration_ms, 1), 1_000))

    if duration_ms <= 60_000:
        base_step_ms = 1_000
    elif duration_ms <= 180_000:
        base_step_ms = 2_000
    else:
        base_step_ms = 4_000

    unclamped_count = (duration_ms + base_step_ms - 1) // base_step_ms
    if len(timestamps_ms) < unclamped_count:
        return (len(timestamps_ms) * 1000.0) / float(duration_ms)
    return 1000.0 / float(base_step_ms)


def _format_fps_arg(fps: float) -> str:
    formatted = f"{fps:.6f}".rstrip("0").rstrip(".")
    return f"fps={formatted}"


def _build_video_decode_cmd(
    ffmpeg_exe: Path,
    media_path: Path,
    effective_fps: float,
    frame_limit: int,
    *,
    use_nvdec: bool,
    cpu_threads: int,
) -> list[str]:
    cmd = [
        str(ffmpeg_exe),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
    ]
    if use_nvdec:
        cmd.extend(["-hwaccel", "cuda"])
    else:
        clamped_threads = max(
            MIN_CPU_DECODE_THREADS,
            min(MAX_CPU_DECODE_THREADS, int(cpu_threads)),
        )
        cmd.extend(["-threads", str(clamped_threads)])

    cmd.extend(
        [
            "-i",
            str(media_path),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            _format_fps_arg(effective_fps),
            "-frames:v",
            str(frame_limit),
            "-pix_fmt",
            "rgb24",
            "-f",
            "image2pipe",
            "-vcodec",
            "ppm",
            "pipe:1",
        ]
    )
    return cmd


def _decode_video_attempt(
    cmd: list[str],
    timeout_s: float,
    frame_limit: int,
    media_path: Path,
) -> list[np.ndarray]:
    try:
        returncode, stdout_bytes, stderr_bytes = _run_subprocess_capture(cmd, timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise DecodeError(
            code="DECODE_TIMEOUT",
            message=f"Timeout na descodificação de vídeo: {media_path}",
            detail=f"timeout_s={timeout_s}",
        ) from exc
    except FileNotFoundError as exc:
        raise DecodeError(
            code="FFMPEG_NOT_FOUND",
            message="Executável ffmpeg não encontrado ao lançar subprocesso.",
            detail=str(exc),
        ) from exc
    except PermissionError as exc:
        raise DecodeError(
            code="PERMISSION_DENIED",
            message="Sem permissão para executar ffmpeg.",
            detail=str(exc),
        ) from exc
    except OSError as exc:
        raise DecodeError(
            code="DECODE_FAILED",
            message=f"Falha ao executar ffmpeg para {media_path}",
            detail=str(exc),
        ) from exc

    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    if returncode != 0:
        raise DecodeError(
            code="DECODE_FAILED",
            message=f"ffmpeg falhou ao descodificar {media_path}",
            detail=stderr_text or f"returncode={returncode}",
        )

    frames = _parse_ppm_frames(stdout_bytes, frame_limit)
    if not frames:
        raise DecodeError(
            code="INVALID_MEDIA",
            message=f"ffmpeg não produziu fotogramas para {media_path}",
            detail=stderr_text or "zero_frames",
        )
    return frames


def decode_video_frames_in_ram(
    path: Path | str,
    duration_ms: int | None = None,
    config: DecodeConfig | None = None,
) -> VideoDecodeResult:
    cfg = config or DecodeConfig()
    effective_max_frames = min(max(1, int(cfg.max_frames)), MAX_SAMPLED_FRAMES)

    if duration_ms is not None and duration_ms >= LONG_VIDEO_THRESHOLD_MS:
        return VideoDecodeResult(
            status="skipped_long_video",
            backend="skipped",
            duration_ms=int(duration_ms),
            frames=(),
        )

    media_path = _validate_readable_file(path)

    if duration_ms is None:
        probe = probe_video_info(media_path, cfg)
        if not probe.has_video:
            raise DecodeError(
                code="INVALID_MEDIA",
                message=f"Ficheiro sem stream de vídeo: {media_path}",
            )
        resolved_duration_ms = probe.duration_ms
    else:
        resolved_duration_ms = int(duration_ms)

    if resolved_duration_ms >= LONG_VIDEO_THRESHOLD_MS:
        return VideoDecodeResult(
            status="skipped_long_video",
            backend="skipped",
            duration_ms=resolved_duration_ms,
            frames=(),
        )

    if resolved_duration_ms <= 0:
        raise DecodeError(
            code="INVALID_MEDIA",
            message=f"Duração de vídeo inválida ({resolved_duration_ms} ms): {media_path}",
        )

    timestamps_ms = compute_sample_timestamps_ms(
        resolved_duration_ms,
        max_frames=effective_max_frames,
    )
    frame_limit = min(len(timestamps_ms), MAX_SAMPLED_FRAMES)
    effective_fps = _compute_effective_fps(resolved_duration_ms, timestamps_ms)
    ffmpeg_exe = resolve_media_binary("ffmpeg", cfg.ffmpeg_path)

    fallback_reason: str | None = None
    backend: DecodeBackend = "cpu"
    raw_frames: list[np.ndarray] | None = None

    if cfg.prefer_nvdec:
        nvdec_cmd = _build_video_decode_cmd(
            ffmpeg_exe,
            media_path,
            effective_fps,
            frame_limit,
            use_nvdec=True,
            cpu_threads=cfg.cpu_threads,
        )
        try:
            raw_frames = _decode_video_attempt(
                nvdec_cmd,
                cfg.decode_timeout_s,
                frame_limit,
                media_path,
            )
            backend = "nvdec"
        except DecodeError as exc:
            if exc.code in ("FFMPEG_NOT_FOUND", "PERMISSION_DENIED"):
                raise
            fallback_reason = str(exc)

    if raw_frames is None:
        cpu_cmd = _build_video_decode_cmd(
            ffmpeg_exe,
            media_path,
            effective_fps,
            frame_limit,
            use_nvdec=False,
            cpu_threads=cfg.cpu_threads,
        )
        raw_frames = _decode_video_attempt(
            cpu_cmd,
            cfg.decode_timeout_s,
            frame_limit,
            media_path,
        )
        backend = "cpu"

    decoded_frames = tuple(
        DecodedFrame(
            timestamp_ms=timestamps_ms[idx],
            rgb=arr,
            width=int(arr.shape[1]),
            height=int(arr.shape[0]),
        )
        for idx, arr in enumerate(raw_frames[: len(timestamps_ms)])
    )

    return VideoDecodeResult(
        status="ok",
        backend=backend,
        duration_ms=resolved_duration_ms,
        frames=decoded_frames,
        fallback_reason=fallback_reason,
    )
