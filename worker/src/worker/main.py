from __future__ import annotations

import json
import math
import os
import queue
import sys
import threading
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TextIO

if TYPE_CHECKING:
    from .music import MusicQueueConfig, ShazamLookupClient
    from .ocr import OcrV6Config
    from .pipeline import MicroBatchPipeline, PipelineOptions

# Constantes alinhadas a src-tauri/src/worker/mod.rs.
PROTOCOL_VERSION: int = 1
MAX_NDJSON_LINE_BYTES: int = 32 * 1024 * 1024
_VALID_WORKER_MODES: frozenset[str] = frozenset({"indexing", "music_queue", "health_check"})
_READ_CHUNK_CHARS: int = 65_536


class ProtocolError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class ProtocolChannel:
    def __init__(
        self,
        stream: TextIO,
        *,
        max_line_bytes: int | None = None,
    ) -> None:
        self._stream = stream
        self._max_line_bytes = max_line_bytes
        self._lock = threading.Lock()
        self._closed = False

    @property
    def max_line_bytes(self) -> int:
        return MAX_NDJSON_LINE_BYTES if self._max_line_bytes is None else self._max_line_bytes

    def send_envelope(
        self,
        msg_type: str,
        payload: Mapping[str, Any],
        *,
        job_id: str | None = None,
        batch_id: str | None = None,
    ) -> str:
        envelope: dict[str, Any] = {
            "type": msg_type,
            "job_id": job_id,
            "batch_id": batch_id,
            "payload": dict(payload),
        }
        try:
            serialized = json.dumps(
                envelope,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError) as exc:
            raise ProtocolError(
                "PROTOCOL_SERIALIZATION_ERROR",
                f"Falha ao serializar evento IPC '{msg_type}': {exc}",
            ) from exc

        if "\n" in serialized or "\r" in serialized:
            raise ProtocolError(
                "PROTOCOL_VIOLATION",
                f"Linha NDJSON serializada para '{msg_type}' contém quebra de linha interna.",
            )

        line = serialized + "\n"
        encoded_len = len(line.encode("utf-8"))
        limit = self.max_line_bytes
        if encoded_len > limit:
            raise ProtocolError(
                "PAYLOAD_TOO_LARGE",
                f"Evento IPC '{msg_type}' excede MAX_NDJSON_LINE_BYTES ({encoded_len} > {limit}).",
            )

        with self._lock:
            if self._closed:
                raise ProtocolError("CHANNEL_CLOSED", "ProtocolChannel já foi encerrado.")
            self._stream.write(line)
            self._stream.flush()
        return line

    def send_error(
        self,
        code: str,
        message: str,
        *,
        job_id: str | None = None,
        batch_id: str | None = None,
        media_id: int | None = None,
        fatal: bool = False,
    ) -> str:
        return self.send_envelope(
            "error",
            {
                "code": code,
                "message": message,
                "media_id": media_id,
                "fatal": bool(fatal),
            },
            job_id=job_id,
            batch_id=batch_id,
        )

    def flush(self) -> None:
        with self._lock:
            if not self._closed:
                self._stream.flush()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._stream.flush()
            except Exception:
                pass


def _resolve_env_path(env: Mapping[str, str], var_name: str) -> Path | None:
    raw = env.get(var_name, "").strip()
    return Path(raw) if raw else None


def _default_models_root(env: Mapping[str, str]) -> Path:
    explicit = _resolve_env_path(env, "GALERIA_MODELS_DIR")
    if explicit is not None:
        return explicit

    this_file = Path(__file__).resolve()
    candidates: list[Path] = []
    if len(this_file.parents) >= 3 and this_file.parents[1].name == "src":
        if len(this_file.parents) >= 4:
            candidates.append(this_file.parents[3] / "models")
        candidates.append(this_file.parents[2] / "models")
    cwd = Path.cwd()
    candidates.append(cwd / "models")
    if cwd.parent != cwd:
        candidates.append(cwd.parent / "models")

    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


def _first_existing_file(candidates: Sequence[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _first_existing_dir(candidates: Sequence[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


@dataclass(frozen=True, slots=True)
class WorkerRuntimeConfig:
    siglip_model_path: Path | None = None
    ocr_config: OcrV6Config | None = None
    face_model_dir: Path | None = None
    yamnet_model_path: Path | None = None
    ffmpeg_path: Path | None = None
    ffprobe_path: Path | None = None
    use_cuda: bool = True
    allow_cpu_fallback: bool = False

    def __post_init__(self) -> None:
        for attr in (
            "siglip_model_path",
            "face_model_dir",
            "yamnet_model_path",
            "ffmpeg_path",
            "ffprobe_path",
        ):
            val = getattr(self, attr)
            if val is not None and not isinstance(val, Path):
                object.__setattr__(self, attr, Path(val))

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        models_dir: Path | None = None,
    ) -> WorkerRuntimeConfig:
        source = os.environ if env is None else env
        root = _default_models_root(source) if models_dir is None else Path(models_dir)

        siglip_path = _resolve_env_path(source, "GALERIA_SIGLIP_MODEL_PATH")
        if siglip_path is None:
            siglip_path = _first_existing_file(
                (
                    root / "siglip2" / "vision_model_fp16.onnx",
                    root / "siglip2" / "vision_model.onnx",
                    root / "siglip2" / "model.onnx",
                    root / "siglip2.onnx",
                )
            )

        face_dir = _resolve_env_path(source, "GALERIA_FACE_MODEL_DIR")
        if face_dir is None:
            face_dir = _first_existing_dir(
                (
                    root / "antelopev2",
                    root / "insightface",
                )
            )

        yamnet_path = _resolve_env_path(source, "GALERIA_YAMNET_MODEL_PATH")
        if yamnet_path is None:
            yamnet_path = _first_existing_file(
                (
                    root / "yamnet.onnx",
                    root / "yamnet" / "yamnet.onnx",
                )
            )

        ocr_det = _resolve_env_path(source, "GALERIA_OCR_DET_MODEL_PATH")
        ocr_rec = _resolve_env_path(source, "GALERIA_OCR_REC_MODEL_PATH")
        ocr_cls = _resolve_env_path(source, "GALERIA_OCR_CLS_MODEL_PATH")
        ocr_keys = _resolve_env_path(source, "GALERIA_OCR_REC_KEYS_PATH")
        if ocr_det is None:
            ocr_det = _first_existing_file(
                (
                    root / "ocr" / "PP-OCRv6_det_medium.onnx",
                    root / "ocr" / "det.onnx",
                )
            )
        if ocr_rec is None:
            ocr_rec = _first_existing_file(
                (
                    root / "ocr" / "PP-OCRv6_rec_medium.onnx",
                    root / "ocr" / "rec.onnx",
                )
            )
        if ocr_cls is None:
            ocr_cls = _first_existing_file((root / "ocr" / "cls.onnx",))
        if ocr_keys is None:
            ocr_keys = _first_existing_file((root / "ocr" / "rec_keys.txt",))

        use_cuda_raw = source.get("GALERIA_USE_CUDA", "1").strip().lower()
        use_cuda = use_cuda_raw not in ("0", "false", "no")
        cpu_fb_raw = source.get("GALERIA_ALLOW_CPU_FALLBACK", "0").strip().lower()
        allow_cpu_fallback = cpu_fb_raw in ("1", "true", "yes")

        ocr_config: Any = None
        if ocr_det is not None and ocr_rec is not None:
            from .ocr import OcrV6Config

            ocr_config = OcrV6Config(
                det_model_path=ocr_det,
                rec_model_path=ocr_rec,
                cls_model_path=ocr_cls,
                rec_keys_path=ocr_keys,
                use_cuda=use_cuda,
                allow_cpu_fallback=allow_cpu_fallback,
            )

        return cls(
            siglip_model_path=siglip_path,
            ocr_config=ocr_config,
            face_model_dir=face_dir,
            yamnet_model_path=yamnet_path,
            ffmpeg_path=_resolve_env_path(source, "GALERIA_FFMPEG_PATH"),
            ffprobe_path=_resolve_env_path(source, "GALERIA_FFPROBE_PATH"),
            use_cuda=use_cuda,
            allow_cpu_fallback=allow_cpu_fallback,
        )


def isolate_protocol_stdout() -> TextIO:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            try:
                stream.flush()
            except Exception:
                pass

    protocol_fd = os.dup(1)
    try:
        os.dup2(2, 1)
    except Exception:
        try:
            os.close(protocol_fd)
        except OSError:
            pass
        raise

    if sys.stderr is not None:
        sys.stdout = sys.stderr
    else:
        stderr_dup = os.dup(2)
        sys.stderr = os.fdopen(stderr_dup, mode="w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr

    return os.fdopen(
        protocol_fd,
        mode="w",
        encoding="utf-8",
        newline="\n",
        buffering=1,
    )


def _python_version_str() -> str:
    v = sys.version_info
    return f"{v.major}.{v.minor}.{v.micro}"


def _detect_cuda_available() -> bool:
    try:
        import onnxruntime as ort

        if "CUDAExecutionProvider" in list(ort.get_available_providers()):
            return True
    except Exception:
        pass
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _is_static_buffer(stream: TextIO) -> bool:
    seekable_fn = getattr(stream, "seekable", None)
    if not callable(seekable_fn):
        return False
    try:
        return bool(seekable_fn())
    except Exception:
        return False


def _read_bounded_text_line(
    stream: TextIO,
    max_bytes: int,
) -> tuple[Literal["line", "too_long", "eof"], str]:
    chunks: list[str] = []
    total_bytes = 0
    overflowed = False
    chunk_limit = max(1, min(_READ_CHUNK_CHARS, max_bytes + 1))

    while True:
        chunk = stream.readline(chunk_limit)
        if chunk == "":
            if total_bytes == 0:
                return ("eof", "")
            if overflowed:
                return ("too_long", "")
            return ("line", "".join(chunks))

        chunk_bytes = len(chunk.encode("utf-8"))
        total_bytes += chunk_bytes
        if not overflowed:
            if total_bytes > max_bytes:
                overflowed = True
                chunks.clear()
            else:
                chunks.append(chunk)

        if chunk.endswith("\n"):
            if overflowed:
                return ("too_long", "")
            return ("line", "".join(chunks))


@dataclass(frozen=True, slots=True)
class _DecodedCommand:
    msg_type: str
    job_id: str | None
    batch_id: str | None
    payload: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _ReaderError:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class _ReaderEof:
    pass


_InboundEvent = _DecodedCommand | _ReaderError | _ReaderEof


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Constante JSON não permitida: {token!r}.")


def _parse_ndjson_command(raw_line: str) -> _DecodedCommand | _ReaderError:
    trimmed = raw_line.rstrip("\r\n")
    if not trimmed.strip():
        return _ReaderError("PROTOCOL_VIOLATION", "Linha NDJSON vazia recebida em stdin.")

    try:
        obj = json.loads(trimmed, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        return _ReaderError("INVALID_JSON", f"Linha NDJSON malformada: {exc}")

    if not isinstance(obj, dict):
        return _ReaderError(
            "PROTOCOL_VIOLATION",
            "Envelope NDJSON deve ser um objeto JSON.",
        )

    msg_type = obj.get("type")
    if not isinstance(msg_type, str) or not msg_type.strip():
        return _ReaderError(
            "PROTOCOL_VIOLATION",
            "Campo obrigatório 'type' ausente ou inválido no envelope NDJSON.",
        )

    job_id = obj.get("job_id")
    if job_id is not None and not isinstance(job_id, str):
        return _ReaderError(
            "PROTOCOL_VIOLATION",
            "Campo 'job_id' deve ser string ou null.",
        )

    batch_id = obj.get("batch_id")
    if batch_id is not None and not isinstance(batch_id, str):
        return _ReaderError(
            "PROTOCOL_VIOLATION",
            "Campo 'batch_id' deve ser string ou null.",
        )

    payload = obj.get("payload")
    if not isinstance(payload, dict):
        return _ReaderError(
            "PROTOCOL_VIOLATION",
            f"Campo 'payload' inválido para comando '{msg_type}' (esperado objeto JSON).",
        )

    return _DecodedCommand(
        msg_type=msg_type,
        job_id=job_id,
        batch_id=batch_id,
        payload=payload,
    )


def _build_default_pipeline(
    options: PipelineOptions,
    runtime_config: WorkerRuntimeConfig,
    *,
    face_min_size_px: int = 60,
    face_min_score: float = 0.70,
) -> MicroBatchPipeline:
    from .pipeline import MicroBatchPipeline, PipelineError, PipelineErrorCode

    def _vision_factory() -> Any:
        if runtime_config.siglip_model_path is None:
            raise PipelineError(
                code=PipelineErrorCode.MODEL_LOAD_FAILED,
                message="Caminho local do modelo SigLIP 2 não configurado.",
            )
        from .siglip_vision import SiglipVisionConfig, SiglipVisionEncoder

        return SiglipVisionEncoder(
            SiglipVisionConfig(
                model_path=runtime_config.siglip_model_path,
                use_cuda=runtime_config.use_cuda,
                allow_cpu_fallback=runtime_config.allow_cpu_fallback,
                max_vectors_per_video=options.max_vectors_per_video,
            )
        )

    def _face_detector_factory() -> Any:
        if runtime_config.face_model_dir is None:
            raise PipelineError(
                code=PipelineErrorCode.MODEL_LOAD_FAILED,
                message="Diretório local de pesos faciais antelopev2 não configurado.",
            )
        from .faces import AntelopeV2FaceDetector, FaceDetectorConfig

        require_gpu = runtime_config.use_cuda and not runtime_config.allow_cpu_fallback
        return AntelopeV2FaceDetector(
            FaceDetectorConfig(
                model_root=runtime_config.face_model_dir,
                min_box_px=face_min_size_px,
                min_det_score=face_min_score,
                require_gpu=require_gpu,
                cuda_device_id=0 if runtime_config.use_cuda else -1,
            )
        )

    def _ocr_factory() -> Any:
        if runtime_config.ocr_config is None:
            raise PipelineError(
                code=PipelineErrorCode.MODEL_LOAD_FAILED,
                message="Configuração local de pesos RapidOCR PP-OCRv6 não configurada.",
            )
        from .ocr import RapidOcrV6Engine

        ocr_cfg = replace(
            runtime_config.ocr_config,
            min_confidence=options.min_ocr_confidence,
            min_box_height_px=options.min_ocr_box_height_px,
        )
        return RapidOcrV6Engine(ocr_cfg)

    def _music_classifier_factory() -> Any:
        if runtime_config.yamnet_model_path is None:
            raise PipelineError(
                code=PipelineErrorCode.MODEL_LOAD_FAILED,
                message="Caminho local do modelo YAMNet ONNX não configurado.",
            )
        from .music import YamnetConfig, YamnetCpuClassifier

        return YamnetCpuClassifier(
            YamnetConfig(
                model_path=runtime_config.yamnet_model_path,
                min_music_prob=options.min_music_prob,
            )
        )

    def _signature_encoder_factory() -> Any:
        from .music import ShazamCoreSignatureEncoder

        return ShazamCoreSignatureEncoder()

    return MicroBatchPipeline(
        vision_factory=_vision_factory,
        face_detector_factory=_face_detector_factory,
        ocr_factory=_ocr_factory,
        music_classifier_factory=_music_classifier_factory,
        signature_encoder_factory=_signature_encoder_factory,
        options=options,
    )


def _release_indexing_vram_if_loaded() -> None:
    pipeline_mod = sys.modules.get("worker.pipeline")
    if pipeline_mod is not None:
        release_fn = getattr(pipeline_mod, "release_vram", None)
        if callable(release_fn):
            try:
                release_fn()
            except Exception:
                pass


def _parse_int_opt(
    opts: Mapping[str, Any],
    key: str,
    default: int,
    *,
    min_value: int = 0,
) -> int:
    val = opts.get(key, default)
    if isinstance(val, bool) or not isinstance(val, int) or val < min_value:
        raise ValueError(f"Opção '{key}' inválida: {val!r}.")
    return val


def _parse_float_opt(
    opts: Mapping[str, Any],
    key: str,
    default: float,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    val = opts.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Opção '{key}' inválida: {val!r}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Opção '{key}' não finita: {val!r}.")
    if min_value is not None and fval < min_value:
        raise ValueError(f"Opção '{key}' fora do mínimo {min_value}: {val!r}.")
    if max_value is not None and fval > max_value:
        raise ValueError(f"Opção '{key}' fora do máximo {max_value}: {val!r}.")
    return fval


def _handle_process_batch(
    cmd: _DecodedCommand,
    channel: ProtocolChannel,
    *,
    runtime_config: WorkerRuntimeConfig | None,
    pipeline_factory: Callable[..., MicroBatchPipeline] | None,
) -> bool:
    from .audio import AudioExtractConfig
    from .clustering import ClusteringConfig, ExistingPersonCentroid
    from .decode import DecodeConfig
    from .pipeline import (
        PipelineError,
        PipelineItemInput,
        PipelineOptions,
        clamp_micro_batch_size,
    )

    job_id, batch_id, payload = cmd.job_id, cmd.batch_id, cmd.payload
    try:
        raw_items = payload.get("items")
        if not isinstance(raw_items, list) or len(raw_items) == 0:
            raise ValueError("Payload 'process_batch' requer lista 'items' não vazia.")
        parsed_items = [PipelineItemInput.from_ipc_dict(raw) for raw in raw_items]

        raw_centroids = payload.get("known_centroids", [])
        if not isinstance(raw_centroids, list):
            raise ValueError("Campo 'known_centroids' deve ser lista.")
        parsed_centroids = tuple(
            ExistingPersonCentroid.from_ipc_dict(raw) for raw in raw_centroids
        )

        raw_opts = payload.get("options", {})
        if not isinstance(raw_opts, Mapping):
            raise ValueError("Campo 'options' deve ser objeto JSON.")

        max_frames_per_video = _parse_int_opt(raw_opts, "max_frames_per_video", 60, min_value=1)
        max_vectors_per_video = _parse_int_opt(raw_opts, "max_vectors_per_video", 15, min_value=1)
        face_min_size_px = _parse_int_opt(raw_opts, "face_min_size_px", 60, min_value=1)
        face_min_score = _parse_float_opt(raw_opts, "face_min_score", 0.70, min_value=0.0, max_value=1.0)
        face_match_threshold = _parse_float_opt(
            raw_opts, "face_match_threshold", 0.55, min_value=-1.0, max_value=1.0
        )
        ocr_min_confidence = _parse_float_opt(
            raw_opts, "ocr_min_confidence", 0.75, min_value=0.0, max_value=1.0
        )
        ocr_min_height_px = _parse_int_opt(raw_opts, "ocr_min_height_px", 14, min_value=0)
        yamnet_min_prob = _parse_float_opt(
            raw_opts, "yamnet_min_prob", 0.25, min_value=0.0, max_value=1.0
        )

        any_run_ai = any(item.run_ai for item in parsed_items)
        any_run_music = any(item.run_music_signature for item in parsed_items)
        cfg = runtime_config if runtime_config is not None else WorkerRuntimeConfig.from_env()
        pipeline_options = PipelineOptions(
            micro_batch_size=clamp_micro_batch_size(len(parsed_items)),
            run_siglip=any_run_ai,
            run_faces=any_run_ai,
            run_ocr=any_run_ai,
            run_music_signature=any_run_music,
            decode_config=DecodeConfig(
                max_frames=max_frames_per_video,
                ffmpeg_path=cfg.ffmpeg_path,
                ffprobe_path=cfg.ffprobe_path,
            ),
            audio_config=AudioExtractConfig(
                ffmpeg_path=cfg.ffmpeg_path,
                ffprobe_path=cfg.ffprobe_path,
            ),
            max_vectors_per_video=max_vectors_per_video,
            min_ocr_confidence=ocr_min_confidence,
            min_ocr_box_height_px=ocr_min_height_px,
            min_music_prob=yamnet_min_prob,
            existing_centroids=parsed_centroids,
            clustering_config=ClusteringConfig(centroid_min_cosine=face_match_threshold),
        )
    except Exception as exc:
        channel.send_error(
            "INVALID_PAYLOAD",
            f"Payload inválido em 'process_batch': {exc}",
            job_id=job_id,
            batch_id=batch_id,
            fatal=True,
        )
        return False

    def _on_progress(progress_ev: Any) -> None:
        channel.send_envelope(
            "progress",
            progress_ev.to_ipc_payload(),
            job_id=job_id,
            batch_id=batch_id,
        )

    try:
        if pipeline_factory is not None:
            pipeline = pipeline_factory(pipeline_options, cfg)
        else:
            pipeline = _build_default_pipeline(
                pipeline_options,
                cfg,
                face_min_size_px=face_min_size_px,
                face_min_score=face_min_score,
            )
        batch_result = pipeline.process_micro_batch(parsed_items, on_progress=_on_progress)
    except PipelineError as exc:
        channel.send_error(
            exc.code.value,
            str(exc),
            job_id=job_id,
            batch_id=batch_id,
            fatal=True,
        )
        return False
    except Exception as exc:
        channel.send_error(
            "STAGE_FAILED",
            f"Falha inesperada em 'process_batch': {exc}",
            job_id=job_id,
            batch_id=batch_id,
            fatal=True,
        )
        return False

    try:
        channel.send_envelope(
            "batch_result",
            batch_result.to_ipc_payload(),
            job_id=job_id,
            batch_id=batch_id,
        )
    except ProtocolError as exc:
        channel.send_error(
            exc.code,
            exc.message,
            job_id=job_id,
            batch_id=batch_id,
            fatal=True,
        )
        return False
    return True


def _handle_run_music_queue(
    cmd: _DecodedCommand,
    channel: ProtocolChannel,
    *,
    pause_event: threading.Event,
    stop_event: threading.Event,
    music_client_factory: Callable[[], ShazamLookupClient] | None,
    music_queue_config: MusicQueueConfig | None,
) -> bool:
    # Importa exclusivamente o módulo de música (sem CUDA/torch/onnxruntime).
    from .music import (
        MUSIC_HTTP_BASE_INTERVAL_S,
        MUSIC_MAX_CONSECUTIVE_BLOCKS,
        MusicQueueConfig,
        MusicQueueItem,
        ShazamioHttpClient,
        run_music_queue as execute_music_queue,
    )

    job_id, batch_id, payload = cmd.job_id, cmd.batch_id, cmd.payload
    try:
        raw_items = payload.get("items")
        if not isinstance(raw_items, list) or len(raw_items) == 0:
            raise ValueError("Payload 'run_music_queue' requer lista 'items' não vazia.")
        queue_items = [MusicQueueItem.from_ipc_dict(raw) for raw in raw_items]

        raw_blocks = payload.get("max_consecutive_blocks")
        if raw_blocks is not None and (
            isinstance(raw_blocks, bool) or not isinstance(raw_blocks, int) or raw_blocks <= 0
        ):
            raise ValueError(f"max_consecutive_blocks inválido: {raw_blocks!r}.")

        raw_min_interval_ms = payload.get("min_interval_ms")
        if raw_min_interval_ms is not None and (
            isinstance(raw_min_interval_ms, bool)
            or not isinstance(raw_min_interval_ms, int)
            or raw_min_interval_ms < 0
        ):
            raise ValueError(f"min_interval_ms inválido: {raw_min_interval_ms!r}.")

        if music_queue_config is not None:
            effective_q_cfg = replace(
                music_queue_config,
                max_consecutive_blocks=(
                    raw_blocks if raw_blocks is not None else music_queue_config.max_consecutive_blocks
                ),
            )
        else:
            base_interval_s = (
                float(raw_min_interval_ms) / 1000.0
                if raw_min_interval_ms is not None
                else MUSIC_HTTP_BASE_INTERVAL_S
            )
            effective_q_cfg = MusicQueueConfig(
                base_interval_s=base_interval_s,
                max_consecutive_blocks=(
                    raw_blocks if raw_blocks is not None else MUSIC_MAX_CONSECUTIVE_BLOCKS
                ),
            )
    except Exception as exc:
        channel.send_error(
            "INVALID_PAYLOAD",
            f"Payload inválido em 'run_music_queue': {exc}",
            job_id=job_id,
            batch_id=batch_id,
            fatal=True,
        )
        return False

    def _on_progress(completed: int, total: int, item_res: Any) -> None:
        channel.send_envelope(
            "progress",
            {
                "stage": "music_lookup",
                "completed_items": int(completed),
                "total_items": int(total),
                "current_media_id": int(item_res.media_id),
                "vram_allocated_mb": None,
            },
            job_id=job_id,
            batch_id=batch_id,
        )

    client: Any = None
    try:
        client = music_client_factory() if music_client_factory is not None else ShazamioHttpClient()
        queue_result = execute_music_queue(
            queue_items,
            client,
            effective_q_cfg,
            pause_event=pause_event,
            stop_event=stop_event,
            on_progress=_on_progress,
        )
    except Exception as exc:
        channel.send_error(
            "MUSIC_QUEUE_FAILED",
            f"Falha inesperada na fila musical: {exc}",
            job_id=job_id,
            batch_id=batch_id,
            fatal=True,
        )
        return False
    finally:
        close_client = getattr(client, "close", None)
        if callable(close_client):
            try:
                close_client()
            except Exception:
                pass

    try:
        channel.send_envelope(
            "music_result",
            queue_result.to_ipc_payload(),
            job_id=job_id,
            batch_id=batch_id,
        )
    except ProtocolError as exc:
        channel.send_error(
            exc.code,
            exc.message,
            job_id=job_id,
            batch_id=batch_id,
            fatal=True,
        )
        return False
    return True


def run_ipc_loop(
    stdin: TextIO,
    protocol_out: TextIO,
    *,
    runtime_config: WorkerRuntimeConfig | None = None,
    pipeline_factory: Callable[..., MicroBatchPipeline] | None = None,
    music_client_factory: Callable[[], ShazamLookupClient] | None = None,
    music_queue_config: MusicQueueConfig | None = None,
    max_line_bytes: int | None = None,
) -> int:
    effective_max_bytes = MAX_NDJSON_LINE_BYTES if max_line_bytes is None else max_line_bytes
    channel = ProtocolChannel(protocol_out, max_line_bytes=effective_max_bytes)

    cmd_queue: queue.Queue[_InboundEvent] = queue.Queue()
    pause_event = threading.Event()
    stop_event = threading.Event()
    state_lock = threading.Lock()

    static_input = _is_static_buffer(stdin)
    work_in_flight = False
    pending_work_commands = 0

    def _stdin_reader() -> None:
        nonlocal pending_work_commands
        try:
            while True:
                status, raw_line = _read_bounded_text_line(stdin, effective_max_bytes)
                if status == "eof":
                    cmd_queue.put(_ReaderEof())
                    return
                if status == "too_long":
                    cmd_queue.put(
                        _ReaderError(
                            "PAYLOAD_TOO_LARGE",
                            f"Linha NDJSON de entrada excede o limite de {effective_max_bytes} bytes.",
                        )
                    )
                    continue

                parsed = _parse_ndjson_command(raw_line)
                if isinstance(parsed, _DecodedCommand):
                    with state_lock:
                        if parsed.msg_type in ("hello", "process_batch", "run_music_queue"):
                            pending_work_commands += 1
                        elif not static_input:
                            if parsed.msg_type == "pause" and work_in_flight and pending_work_commands == 0:
                                pause_event.set()
                            elif parsed.msg_type == "resume" and not work_in_flight and pending_work_commands == 0:
                                pause_event.clear()
                            elif parsed.msg_type == "shutdown" and work_in_flight and pending_work_commands == 0:
                                stop_event.set()
                cmd_queue.put(parsed)
        except Exception as exc:
            cmd_queue.put(_ReaderError("IPC_READ_FAILED", f"Erro ao ler stdin: {exc}"))
            cmd_queue.put(_ReaderEof())

    reader_thread = threading.Thread(
        target=_stdin_reader,
        name="galeria-worker-stdin",
        daemon=True,
    )
    reader_thread.start()

    mode: str | None = None
    handshake_done = False
    is_paused = False
    last_job_id: str | None = None
    last_completed_batch_id: str | None = None

    try:
        while True:
            event = cmd_queue.get()

            if isinstance(event, _ReaderEof):
                stop_event.set()
                if mode == "indexing":
                    _release_indexing_vram_if_loaded()
                channel.flush()
                return 0

            if isinstance(event, _ReaderError):
                channel.send_error(event.code, event.message, job_id=last_job_id, fatal=False)
                continue

            msg_type = event.msg_type
            job_id = event.job_id
            batch_id = event.batch_id
            payload = event.payload

            if msg_type == "hello":
                with state_lock:
                    pending_work_commands = max(0, pending_work_commands - 1)
                if handshake_done:
                    channel.send_error(
                        "PROTOCOL_VIOLATION",
                        "Handshake 'hello' já foi realizado.",
                        job_id=job_id,
                        fatal=False,
                    )
                    continue

                proto_ver = payload.get("protocol_version")
                if isinstance(proto_ver, bool) or proto_ver != PROTOCOL_VERSION:
                    channel.send_error(
                        "PROTOCOL_VERSION_MISMATCH",
                        f"Versão de protocolo incompatível: {proto_ver!r} (esperado {PROTOCOL_VERSION}).",
                        job_id=job_id,
                        fatal=True,
                    )
                    continue

                requested_mode = payload.get("mode")
                if not isinstance(requested_mode, str) or requested_mode not in _VALID_WORKER_MODES:
                    channel.send_error(
                        "INVALID_MODE",
                        f"Modo de worker inválido em 'hello': {requested_mode!r}.",
                        job_id=job_id,
                        fatal=True,
                    )
                    continue

                mode = requested_mode
                handshake_done = True
                last_job_id = job_id
                # Em modo MusicQueue não tocamos nem importamos bibliotecas CUDA/GPU.
                cuda_available = False if mode == "music_queue" else _detect_cuda_available()
                channel.send_envelope(
                    "ready",
                    {
                        "protocol_version": PROTOCOL_VERSION,
                        "worker_pid": os.getpid(),
                        "python_version": _python_version_str(),
                        "cuda_available": cuda_available,
                    },
                    job_id=job_id,
                    batch_id=None,
                )
                continue

            if msg_type == "shutdown":
                stop_event.set()
                reason = payload.get("reason")
                if mode == "indexing":
                    _release_indexing_vram_if_loaded()
                channel.send_envelope(
                    "goodbye",
                    {
                        "reason": reason if isinstance(reason, str) else None,
                        "vram_released": True,
                    },
                    job_id=job_id if job_id is not None else last_job_id,
                    batch_id=None,
                )
                channel.flush()
                return 0

            if msg_type == "pause":
                is_paused = True
                pause_event.set()
                if mode == "indexing":
                    _release_indexing_vram_if_loaded()
                channel.send_envelope(
                    "paused",
                    {
                        "last_completed_batch_id": last_completed_batch_id,
                        "vram_released": True,
                    },
                    job_id=job_id if job_id is not None else last_job_id,
                    batch_id=None,
                )
                continue

            if msg_type == "resume":
                is_paused = False
                pause_event.clear()
                channel.send_envelope(
                    "resumed",
                    {},
                    job_id=job_id if job_id is not None else last_job_id,
                    batch_id=None,
                )
                continue

            if msg_type in ("process_batch", "run_music_queue"):
                # Transição atómica elimina a janela entre retirar da fila e iniciar execução.
                with state_lock:
                    pending_work_commands = max(0, pending_work_commands - 1)
                    work_in_flight = True
                try:
                    if not handshake_done:
                        channel.send_error(
                            "HANDSHAKE_REQUIRED",
                            f"Comando '{msg_type}' recebido antes de 'hello'.",
                            job_id=job_id,
                            batch_id=batch_id,
                            fatal=True,
                        )
                        continue

                    if msg_type == "process_batch" and mode != "indexing":
                        channel.send_error(
                            "INVALID_MODE",
                            f"'process_batch' só é permitido no modo 'indexing' (modo atual: '{mode}').",
                            job_id=job_id,
                            batch_id=batch_id,
                            fatal=True,
                        )
                        continue

                    if msg_type == "run_music_queue" and mode != "music_queue":
                        channel.send_error(
                            "GPU_FORBIDDEN",
                            f"'run_music_queue' só é permitido no modo 'music_queue' (modo atual: '{mode}').",
                            job_id=job_id,
                            batch_id=batch_id,
                            fatal=True,
                        )
                        continue

                    if is_paused:
                        channel.send_error(
                            "WORKER_PAUSED",
                            f"Worker em pausa; envie 'resume' antes de '{msg_type}'.",
                            job_id=job_id,
                            batch_id=batch_id,
                            fatal=True,
                        )
                        continue

                    if msg_type == "process_batch":
                        ok = _handle_process_batch(
                            event,
                            channel,
                            runtime_config=runtime_config,
                            pipeline_factory=pipeline_factory,
                        )
                    else:
                        ok = _handle_run_music_queue(
                            event,
                            channel,
                            pause_event=pause_event,
                            stop_event=stop_event,
                            music_client_factory=music_client_factory,
                            music_queue_config=music_queue_config,
                        )

                    if ok:
                        last_job_id = job_id
                        last_completed_batch_id = batch_id
                finally:
                    with state_lock:
                        work_in_flight = False
                continue

            channel.send_error(
                "PROTOCOL_VIOLATION",
                f"Tipo de pedido IPC desconhecido: '{msg_type}'.",
                job_id=job_id,
                batch_id=batch_id,
                fatal=False,
            )
    finally:
        stop_event.set()
        channel.flush()
        reader_thread.join(timeout=0.2)


def main(argv: Sequence[str] | None = None) -> int:
    _ = argv
    protocol_out = isolate_protocol_stdout()
    try:
        return run_ipc_loop(sys.stdin, protocol_out)
    finally:
        try:
            protocol_out.flush()
        except Exception:
            pass
        try:
            protocol_out.close()
        except Exception:
            pass


class _CallableMainModule(types.ModuleType):
    def __call__(self, argv: Sequence[str] | None = None) -> int:
        return main(argv)


# Permite usar `worker.main()` (entrypoint pyproject.toml) e `worker.main.<attr>` em qualquer ordem de import.
sys.modules[__name__].__class__ = _CallableMainModule
