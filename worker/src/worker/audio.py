from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .decode import (
    LONG_VIDEO_THRESHOLD_MS,
    DecodeConfig,
    DecodeError,
    _run_subprocess_capture,
    _validate_readable_file,
    probe_video_info,
    resolve_media_binary,
)

AUDIO_SAMPLE_RATE_HZ: int = 16_000
AUDIO_CHANNELS: int = 1
AUDIO_CLIP_DURATION_MS: int = 12_000
AUDIO_PRIMARY_OFFSET_RATIO: float = 0.35
AUDIO_FALLBACK_OFFSET_RATIO: float = 0.65
AUDIO_SILENCE_THRESHOLD_DBFS: float = -45.0
DEFAULT_AUDIO_TIMEOUT_S: float = 45.0

AudioErrorCode = Literal[
    "FILE_NOT_FOUND",
    "PERMISSION_DENIED",
    "FFMPEG_NOT_FOUND",
    "FFPROBE_NOT_FOUND",
    "AUDIO_TIMEOUT",
    "AUDIO_EXTRACT_FAILED",
]
AudioExtractStatus = Literal["ok", "no_audio", "silent", "skipped_long_video"]


@dataclass(frozen=True, slots=True)
class AudioExtractError(Exception):
    code: AudioErrorCode
    message: str
    detail: str | None = None

    def __post_init__(self) -> None:
        Exception.__init__(self, str(self))

    def __str__(self) -> str:
        if self.detail:
            return f"{self.code}: {self.message} ({self.detail})"
        return f"{self.code}: {self.message}"


@dataclass(frozen=True, slots=True)
class AudioExtractConfig:
    clip_duration_ms: int = AUDIO_CLIP_DURATION_MS
    primary_offset_ratio: float = AUDIO_PRIMARY_OFFSET_RATIO
    fallback_offset_ratio: float = AUDIO_FALLBACK_OFFSET_RATIO
    silence_threshold_dbfs: float = AUDIO_SILENCE_THRESHOLD_DBFS
    sample_rate_hz: int = AUDIO_SAMPLE_RATE_HZ
    channels: int = AUDIO_CHANNELS
    timeout_s: float = DEFAULT_AUDIO_TIMEOUT_S
    ffmpeg_path: Path | None = None
    ffprobe_path: Path | None = None


@dataclass(frozen=True, slots=True)
class AudioExcerptResult:
    status: AudioExtractStatus
    pcm_s16le: bytes
    sample_rate_hz: int
    channels: int
    start_ms: int
    extracted_duration_ms: int
    rms_dbfs: float | None
    used_fallback: bool

    def to_float32_mono(self) -> np.ndarray:
        if len(self.pcm_s16le) == 0:
            return np.empty(0, dtype=np.float32)
        if len(self.pcm_s16le) % 2 != 0:
            raise ValueError(
                f"Buffer PCM s16le com comprimento ímpar: {len(self.pcm_s16le)} bytes."
            )
        samples = (
            np.frombuffer(self.pcm_s16le, dtype="<i2").astype(np.float32)
            / np.float32(32768.0)
        )
        if self.channels > 1:
            if samples.size % self.channels != 0:
                raise ValueError(
                    f"Número de amostras ({samples.size}) incompatível com {self.channels} canais."
                )
            samples = samples.reshape((-1, self.channels)).mean(
                axis=1, dtype=np.float32
            )
        return np.clip(samples, np.float32(-1.0), np.float32(1.0))


def _map_decode_error(exc: DecodeError) -> AudioExtractError:
    mapping: dict[str, AudioErrorCode] = {
        "FILE_NOT_FOUND": "FILE_NOT_FOUND",
        "PERMISSION_DENIED": "PERMISSION_DENIED",
        "FFMPEG_NOT_FOUND": "FFMPEG_NOT_FOUND",
        "FFPROBE_NOT_FOUND": "FFPROBE_NOT_FOUND",
        "DECODE_TIMEOUT": "AUDIO_TIMEOUT",
    }
    return AudioExtractError(
        code=mapping.get(exc.code, "AUDIO_EXTRACT_FAILED"),
        message=exc.message,
        detail=exc.detail,
    )


def compute_rms_dbfs(pcm_s16le: bytes | np.ndarray) -> float:
    if isinstance(pcm_s16le, (bytes, bytearray, memoryview)):
        raw = bytes(pcm_s16le) if not isinstance(pcm_s16le, bytes) else pcm_s16le
        if len(raw) % 2 != 0:
            raise ValueError(
                f"Buffer PCM s16le deve ter comprimento par de bytes, obtido {len(raw)}."
            )
        if len(raw) == 0:
            return float("-inf")
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif isinstance(pcm_s16le, np.ndarray):
        if pcm_s16le.size == 0:
            return float("-inf")
        if pcm_s16le.dtype == np.int16:
            samples = pcm_s16le.astype(np.float64) / 32768.0
        elif pcm_s16le.dtype in (np.float32, np.float64):
            samples = pcm_s16le.astype(np.float64, copy=False)
        else:
            raise TypeError(
                f"dtype não suportado para cálculo de RMS dBFS: {pcm_s16le.dtype!r}."
            )
    else:
        raise TypeError(
            f"Esperado bytes ou np.ndarray, obtido {type(pcm_s16le).__name__}."
        )

    mean_sq = float(np.mean(samples * samples))
    if mean_sq <= 0.0 or not math.isfinite(mean_sq):
        return float("-inf")
    return 20.0 * math.log10(math.sqrt(mean_sq))


def compute_audio_offsets_ms(
    duration_ms: int,
    clip_duration_ms: int = AUDIO_CLIP_DURATION_MS,
    primary_ratio: float = AUDIO_PRIMARY_OFFSET_RATIO,
    fallback_ratio: float = AUDIO_FALLBACK_OFFSET_RATIO,
) -> tuple[int, int | None]:
    if duration_ms <= 0 or clip_duration_ms <= 0 or duration_ms <= clip_duration_ms:
        return (0, None)

    max_start_ms = duration_ms - clip_duration_ms
    primary_ms = max(0, min(max_start_ms, int(round(duration_ms * primary_ratio))))
    fallback_ms = max(0, min(max_start_ms, int(round(duration_ms * fallback_ratio))))
    if fallback_ms == primary_ms:
        return (primary_ms, None)
    return (primary_ms, fallback_ms)


def _is_missing_audio_stream_error(stderr_text: str) -> bool:
    lower = stderr_text.lower()
    return (
        "matches no streams" in lower
        or "does not contain any stream" in lower
        or ("0:a:0" in lower and ("no stream" in lower or "invalid" in lower))
    )


def _pcm_duration_ms(pcm_bytes: bytes, sample_rate_hz: int, channels: int) -> int:
    frame_stride = 2 * channels
    if len(pcm_bytes) % frame_stride != 0:
        raise AudioExtractError(
            code="AUDIO_EXTRACT_FAILED",
            message="Fluxo PCM s16le truncado recebido do ffmpeg.",
            detail=f"bytes={len(pcm_bytes)}, frame_stride={frame_stride}",
        )
    num_frames = len(pcm_bytes) // frame_stride
    return int(round((num_frames * 1000.0) / float(sample_rate_hz)))


def _extract_pcm_segment(
    ffmpeg_exe: Path,
    media_path: Path,
    start_ms: int,
    cfg: AudioExtractConfig,
) -> bytes | None:
    cmd = [
        str(ffmpeg_exe),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-ss",
        f"{start_ms / 1000.0:.3f}",
        "-t",
        f"{cfg.clip_duration_ms / 1000.0:.3f}",
        "-i",
        str(media_path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        str(cfg.channels),
        "-ar",
        str(cfg.sample_rate_hz),
        "-f",
        "s16le",
        "pipe:1",
    ]

    try:
        returncode, stdout_bytes, stderr_bytes = _run_subprocess_capture(
            cmd,
            cfg.timeout_s,
            popen_factory=subprocess.Popen,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioExtractError(
            code="AUDIO_TIMEOUT",
            message=f"Timeout ao extrair áudio de {media_path}",
            detail=f"timeout_s={cfg.timeout_s}",
        ) from exc
    except FileNotFoundError as exc:
        raise AudioExtractError(
            code="FFMPEG_NOT_FOUND",
            message="Executável ffmpeg não encontrado ao extrair áudio.",
            detail=str(exc),
        ) from exc
    except PermissionError as exc:
        raise AudioExtractError(
            code="PERMISSION_DENIED",
            message="Sem permissão para executar ffmpeg.",
            detail=str(exc),
        ) from exc
    except OSError as exc:
        raise AudioExtractError(
            code="AUDIO_EXTRACT_FAILED",
            message=f"Falha ao executar ffmpeg para {media_path}",
            detail=str(exc),
        ) from exc

    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    if returncode != 0:
        if _is_missing_audio_stream_error(stderr_text):
            return None
        raise AudioExtractError(
            code="AUDIO_EXTRACT_FAILED",
            message=f"ffmpeg falhou ao extrair áudio de {media_path}",
            detail=stderr_text or f"returncode={returncode}",
        )

    return stdout_bytes


def extract_audio_excerpt_in_ram(
    path: Path | str,
    duration_ms: int | None = None,
    config: AudioExtractConfig | None = None,
) -> AudioExcerptResult:
    cfg = config or AudioExtractConfig()
    if cfg.sample_rate_hz <= 0 or cfg.channels <= 0 or cfg.clip_duration_ms <= 0:
        raise AudioExtractError(
            code="AUDIO_EXTRACT_FAILED",
            message="Configuração de extração de áudio inválida.",
            detail=(
                f"sample_rate_hz={cfg.sample_rate_hz}, channels={cfg.channels}, "
                f"clip_duration_ms={cfg.clip_duration_ms}"
            ),
        )

    if duration_ms is not None and duration_ms >= LONG_VIDEO_THRESHOLD_MS:
        return AudioExcerptResult(
            status="skipped_long_video",
            pcm_s16le=b"",
            sample_rate_hz=cfg.sample_rate_hz,
            channels=cfg.channels,
            start_ms=0,
            extracted_duration_ms=0,
            rms_dbfs=None,
            used_fallback=False,
        )

    try:
        media_path = _validate_readable_file(path)
    except DecodeError as exc:
        raise _map_decode_error(exc) from exc

    if duration_ms is None:
        try:
            probe = probe_video_info(
                media_path,
                DecodeConfig(
                    probe_timeout_s=cfg.timeout_s,
                    ffmpeg_path=cfg.ffmpeg_path,
                    ffprobe_path=cfg.ffprobe_path,
                ),
            )
        except DecodeError as exc:
            raise _map_decode_error(exc) from exc

        if probe.duration_ms >= LONG_VIDEO_THRESHOLD_MS:
            return AudioExcerptResult(
                status="skipped_long_video",
                pcm_s16le=b"",
                sample_rate_hz=cfg.sample_rate_hz,
                channels=cfg.channels,
                start_ms=0,
                extracted_duration_ms=0,
                rms_dbfs=None,
                used_fallback=False,
            )

        if not probe.has_audio:
            return AudioExcerptResult(
                status="no_audio",
                pcm_s16le=b"",
                sample_rate_hz=cfg.sample_rate_hz,
                channels=cfg.channels,
                start_ms=0,
                extracted_duration_ms=0,
                rms_dbfs=None,
                used_fallback=False,
            )

        resolved_duration_ms = probe.duration_ms
    else:
        resolved_duration_ms = int(duration_ms)

    if resolved_duration_ms <= 0:
        raise AudioExtractError(
            code="AUDIO_EXTRACT_FAILED",
            message=f"Duração de vídeo inválida ({resolved_duration_ms} ms): {media_path}",
        )

    try:
        ffmpeg_exe = resolve_media_binary("ffmpeg", cfg.ffmpeg_path)
    except DecodeError as exc:
        raise _map_decode_error(exc) from exc

    primary_ms, fallback_ms = compute_audio_offsets_ms(
        resolved_duration_ms,
        clip_duration_ms=cfg.clip_duration_ms,
        primary_ratio=cfg.primary_offset_ratio,
        fallback_ratio=cfg.fallback_offset_ratio,
    )

    primary_pcm = _extract_pcm_segment(ffmpeg_exe, media_path, primary_ms, cfg)
    if primary_pcm is None:
        return AudioExcerptResult(
            status="no_audio",
            pcm_s16le=b"",
            sample_rate_hz=cfg.sample_rate_hz,
            channels=cfg.channels,
            start_ms=0,
            extracted_duration_ms=0,
            rms_dbfs=None,
            used_fallback=False,
        )

    primary_duration_ms = _pcm_duration_ms(primary_pcm, cfg.sample_rate_hz, cfg.channels)
    primary_rms = compute_rms_dbfs(primary_pcm)
    if primary_rms > cfg.silence_threshold_dbfs:
        return AudioExcerptResult(
            status="ok",
            pcm_s16le=primary_pcm,
            sample_rate_hz=cfg.sample_rate_hz,
            channels=cfg.channels,
            start_ms=primary_ms,
            extracted_duration_ms=primary_duration_ms,
            rms_dbfs=primary_rms,
            used_fallback=False,
        )

    if fallback_ms is None:
        return AudioExcerptResult(
            status="silent",
            pcm_s16le=b"",
            sample_rate_hz=cfg.sample_rate_hz,
            channels=cfg.channels,
            start_ms=primary_ms,
            extracted_duration_ms=0,
            rms_dbfs=primary_rms,
            used_fallback=False,
        )

    fallback_pcm = _extract_pcm_segment(ffmpeg_exe, media_path, fallback_ms, cfg)
    if fallback_pcm is None:
        return AudioExcerptResult(
            status="no_audio",
            pcm_s16le=b"",
            sample_rate_hz=cfg.sample_rate_hz,
            channels=cfg.channels,
            start_ms=0,
            extracted_duration_ms=0,
            rms_dbfs=None,
            used_fallback=False,
        )

    fallback_duration_ms = _pcm_duration_ms(
        fallback_pcm, cfg.sample_rate_hz, cfg.channels
    )
    fallback_rms = compute_rms_dbfs(fallback_pcm)
    if fallback_rms > cfg.silence_threshold_dbfs:
        return AudioExcerptResult(
            status="ok",
            pcm_s16le=fallback_pcm,
            sample_rate_hz=cfg.sample_rate_hz,
            channels=cfg.channels,
            start_ms=fallback_ms,
            extracted_duration_ms=fallback_duration_ms,
            rms_dbfs=fallback_rms,
            used_fallback=True,
        )

    return AudioExcerptResult(
        status="silent",
        pcm_s16le=b"",
        sample_rate_hz=cfg.sample_rate_hz,
        channels=cfg.channels,
        start_ms=fallback_ms,
        extracted_duration_ms=0,
        rms_dbfs=fallback_rms,
        used_fallback=True,
    )
