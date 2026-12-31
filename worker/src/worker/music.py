from __future__ import annotations

import asyncio
import base64
import gc
import inspect
import io
import math
import random
import struct
import threading
import time
import types
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from .audio import AudioExcerptResult

YAMNET_SAMPLE_RATE_HZ: int = 16_000
# Em yamnet_class_map.csv (521 classes), índice 132 é "Music" (/m/04rlf); 137 é "Bass guitar".
YAMNET_MUSIC_CLASS_INDEX: int = 132
YAMNET_MIN_MUSIC_PROB: float = 0.25
MUSIC_HTTP_BASE_INTERVAL_S: float = 3.0
MUSIC_HTTP_MAX_JITTER_S: float = 0.75
MUSIC_HTTP_INITIAL_BACKOFF_S: float = 5.0
MUSIC_HTTP_MAX_BACKOFF_S: float = 60.0
MUSIC_MAX_CONSECUTIVE_BLOCKS: int = 3
DEFAULT_MUSIC_HTTP_TIMEOUT_S: float = 15.0

_SLEEP_SLICE_S: float = 0.05
_YAMNET_DEFAULT_HOP_SAMPLES: int = 7_680
_SHAZAM_MAGIC_1: int = 0xCAFE2580


class MusicErrorCode(StrEnum):
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    MODEL_LOAD_FAILED = "MODEL_LOAD_FAILED"
    INFERENCE_FAILED = "INFERENCE_FAILED"
    SIGNATURE_FAILED = "SIGNATURE_FAILED"
    INVALID_SIGNATURE = "INVALID_SIGNATURE"
    HTTP_BLOCKED = "HTTP_BLOCKED"
    HTTP_TRANSIENT_ERROR = "HTTP_TRANSIENT_ERROR"
    GPU_FORBIDDEN = "GPU_FORBIDDEN"


@dataclass(frozen=True, slots=True)
class MusicError(RuntimeError):
    code: MusicErrorCode
    message: str
    retryable: bool = False

    def __post_init__(self) -> None:
        RuntimeError.__init__(self, str(self))

    def __str__(self) -> str:
        return f"{self.code.value}: {self.message}"


class MusicStatus(StrEnum):
    PENDING = "pending"
    NO_AUDIO = "no_audio"
    NO_MUSIC = "no_music"
    SIGNATURE_READY = "signature_ready"
    MATCHED = "matched"
    NOT_FOUND = "not_found"
    FAILED_RETRYABLE = "failed_retryable"


@dataclass(frozen=True, slots=True)
class YamnetConfig:
    model_path: Path
    music_class_index: int = YAMNET_MUSIC_CLASS_INDEX
    min_music_prob: float = YAMNET_MIN_MUSIC_PROB
    intra_op_num_threads: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.model_path, Path):
            object.__setattr__(self, "model_path", Path(self.model_path))
        if (
            isinstance(self.music_class_index, bool)
            or not isinstance(self.music_class_index, int)
            or self.music_class_index < 0
        ):
            raise MusicError(
                code=MusicErrorCode.MODEL_LOAD_FAILED,
                message=f"music_class_index inválido: {self.music_class_index!r}.",
                retryable=False,
            )
        if (
            isinstance(self.min_music_prob, bool)
            or not isinstance(self.min_music_prob, (int, float))
            or not math.isfinite(float(self.min_music_prob))
            or float(self.min_music_prob) < 0.0
            or float(self.min_music_prob) > 1.0
        ):
            raise MusicError(
                code=MusicErrorCode.MODEL_LOAD_FAILED,
                message=f"min_music_prob inválido: {self.min_music_prob!r}.",
                retryable=False,
            )
        if (
            isinstance(self.intra_op_num_threads, bool)
            or not isinstance(self.intra_op_num_threads, int)
            or self.intra_op_num_threads <= 0
        ):
            raise MusicError(
                code=MusicErrorCode.MODEL_LOAD_FAILED,
                message=f"intra_op_num_threads inválido: {self.intra_op_num_threads!r}.",
                retryable=False,
            )


@dataclass(frozen=True, slots=True)
class YamnetPrediction:
    music_prob: float
    is_music: bool
    frames_evaluated: int


@dataclass(frozen=True, slots=True)
class LocalMusicAnalysisResult:
    music_status: MusicStatus
    music_prob: float | None
    rms_dbfs: float | None
    excerpt_offset_ms: int | None
    music_signature_hex: str | None
    error_reason: str | None


@dataclass(frozen=True, slots=True)
class MusicQueueItem:
    media_id: int
    music_signature_hex: str

    def __post_init__(self) -> None:
        if isinstance(self.media_id, bool) or not isinstance(self.media_id, int):
            raise MusicError(
                code=MusicErrorCode.INVALID_SIGNATURE,
                message=f"media_id inválido na fila musical: {self.media_id!r}.",
                retryable=False,
            )
        if not isinstance(self.music_signature_hex, str):
            raise MusicError(
                code=MusicErrorCode.INVALID_SIGNATURE,
                message=(
                    f"music_signature_hex deve ser str para media_id={self.media_id}, "
                    f"obtido {type(self.music_signature_hex).__name__}."
                ),
                retryable=False,
            )

    @classmethod
    def from_ipc_dict(cls, data: Mapping[str, Any]) -> MusicQueueItem:
        if not isinstance(data, Mapping):
            raise MusicError(
                code=MusicErrorCode.INVALID_SIGNATURE,
                message="Item da fila musical IPC deve ser um dicionário.",
                retryable=False,
            )
        media_id = data.get("media_id")
        if isinstance(media_id, bool) or not isinstance(media_id, int):
            raise MusicError(
                code=MusicErrorCode.INVALID_SIGNATURE,
                message=f"media_id inválido no payload IPC da fila musical: {media_id!r}.",
                retryable=False,
            )
        raw_hex = data.get("music_signature_hex")
        if not isinstance(raw_hex, str):
            raise MusicError(
                code=MusicErrorCode.INVALID_SIGNATURE,
                message=f"music_signature_hex inválido para media_id={media_id}.",
                retryable=False,
            )
        return cls(media_id=media_id, music_signature_hex=raw_hex)


@dataclass(frozen=True, slots=True)
class MusicQueueConfig:
    base_interval_s: float = MUSIC_HTTP_BASE_INTERVAL_S
    max_jitter_s: float = MUSIC_HTTP_MAX_JITTER_S
    initial_backoff_s: float = MUSIC_HTTP_INITIAL_BACKOFF_S
    max_backoff_s: float = MUSIC_HTTP_MAX_BACKOFF_S
    max_consecutive_blocks: int = MUSIC_MAX_CONSECUTIVE_BLOCKS
    request_timeout_s: float = DEFAULT_MUSIC_HTTP_TIMEOUT_S

    def __post_init__(self) -> None:
        for field_name in (
            "base_interval_s",
            "max_jitter_s",
            "initial_backoff_s",
            "max_backoff_s",
        ):
            val = getattr(self, field_name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                raise MusicError(
                    code=MusicErrorCode.HTTP_TRANSIENT_ERROR,
                    message=f"{field_name} inválido em MusicQueueConfig: {val!r}.",
                    retryable=False,
                )
        if float(self.max_backoff_s) < float(self.initial_backoff_s):
            raise MusicError(
                code=MusicErrorCode.HTTP_TRANSIENT_ERROR,
                message="max_backoff_s não pode ser inferior a initial_backoff_s.",
                retryable=False,
            )
        if (
            isinstance(self.max_consecutive_blocks, bool)
            or not isinstance(self.max_consecutive_blocks, int)
            or self.max_consecutive_blocks <= 0
        ):
            raise MusicError(
                code=MusicErrorCode.HTTP_TRANSIENT_ERROR,
                message=(
                    f"max_consecutive_blocks inválido em MusicQueueConfig: "
                    f"{self.max_consecutive_blocks!r}."
                ),
                retryable=False,
            )
        if (
            isinstance(self.request_timeout_s, bool)
            or not isinstance(self.request_timeout_s, (int, float))
            or not math.isfinite(float(self.request_timeout_s))
            or float(self.request_timeout_s) <= 0.0
        ):
            raise MusicError(
                code=MusicErrorCode.HTTP_TRANSIENT_ERROR,
                message=f"request_timeout_s inválido em MusicQueueConfig: {self.request_timeout_s!r}.",
                retryable=False,
            )


@dataclass(frozen=True, slots=True)
class MusicLookupOutcome:
    status: Literal["matched", "not_found", "blocked", "transient_error"]
    title: str | None = None
    artist: str | None = None
    error_reason: str | None = None


@dataclass(frozen=True, slots=True)
class MusicQueueItemResult:
    media_id: int
    music_status: MusicStatus
    music_title: str | None
    music_artist: str | None
    error_reason: str | None

    def to_ipc_dict(self) -> dict[str, Any]:
        return {
            "media_id": int(self.media_id),
            "music_status": self.music_status.value,
            "music_title": self.music_title,
            "music_artist": self.music_artist,
            "error_reason": self.error_reason,
        }


@dataclass(frozen=True, slots=True)
class MusicQueueRunResult:
    items: tuple[MusicQueueItemResult, ...]
    paused_by_blocks: bool
    paused_by_request: bool
    cancelled: bool
    consecutive_blocks: int

    def to_ipc_payload(self) -> dict[str, Any]:
        return {
            "items": [item.to_ipc_dict() for item in self.items],
            "paused_due_to_rate_limit": bool(self.paused_by_blocks),
            "consecutive_blocks": int(self.consecutive_blocks),
        }


class MusicClassifier(Protocol):
    def classify_music(self, waveform_f32_mono: np.ndarray) -> YamnetPrediction: ...

    def close(self) -> None: ...


class SignatureEncoder(Protocol):
    def encode_signature(
        self,
        pcm_s16le: bytes,
        sample_rate_hz: int = YAMNET_SAMPLE_RATE_HZ,
    ) -> bytes: ...


class ShazamLookupClient(Protocol):
    def recognize_signature(
        self,
        signature_bytes: bytes,
        timeout_s: float,
    ) -> MusicLookupOutcome: ...


def _close_onnx_session(session: Any) -> None:
    if session is None:
        return
    close_fn = getattr(session, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _select_yamnet_output_name(outputs: Sequence[Any], music_class_index: int) -> str:
    for out in outputs:
        name = str(getattr(out, "name", ""))
        lower = name.lower()
        if "score" in lower or "prob" in lower or "class" in lower:
            return name
    for out in outputs:
        shape = getattr(out, "shape", None)
        if isinstance(shape, (list, tuple)) and shape:
            last_dim = shape[-1]
            if isinstance(last_dim, int) and last_dim > music_class_index:
                return str(out.name)
    return str(outputs[0].name)


def _frame_waveform(waveform: np.ndarray, window_len: int) -> np.ndarray:
    total = waveform.shape[0]
    if total <= window_len:
        padded = np.zeros((1, window_len), dtype=np.float32)
        padded[0, :total] = waveform
        return padded

    hop = _YAMNET_DEFAULT_HOP_SAMPLES if window_len == 15_600 else max(1, window_len // 2)
    starts = list(range(0, total - window_len + 1, hop))
    if starts[-1] + window_len < total:
        starts.append(total - window_len)

    framed = np.empty((len(starts), window_len), dtype=np.float32)
    for row, start in enumerate(starts):
        framed[row] = waveform[start : start + window_len]
    return framed


def _coerce_yamnet_scores_2d(raw_scores: np.ndarray, music_class_index: int) -> np.ndarray:
    arr = np.asarray(raw_scores, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape((1, -1))
    elif arr.ndim == 3:
        arr = arr.reshape((-1, arr.shape[-1]))
    elif arr.ndim != 2:
        raise MusicError(
            code=MusicErrorCode.INFERENCE_FAILED,
            message=f"Forma de saída inesperada do YAMNet: {arr.shape!r}.",
            retryable=False,
        )

    if arr.shape[0] <= 0 or arr.shape[1] <= music_class_index:
        raise MusicError(
            code=MusicErrorCode.INFERENCE_FAILED,
            message=(
                f"Saída do YAMNet sem índice de classe musical {music_class_index}: "
                f"shape={arr.shape!r}."
            ),
            retryable=False,
        )
    return arr


class YamnetCpuClassifier:
    def __init__(self, config: YamnetConfig) -> None:
        if not isinstance(config, YamnetConfig):
            raise MusicError(
                code=MusicErrorCode.MODEL_LOAD_FAILED,
                message=f"config deve ser YamnetConfig, obtido {type(config).__name__}.",
                retryable=False,
            )
        model_path = config.model_path
        if not model_path.is_file():
            raise MusicError(
                code=MusicErrorCode.MODEL_NOT_FOUND,
                message=f"Ficheiro ONNX local do YAMNet não encontrado: {model_path}",
                retryable=False,
            )

        self._config = config
        self._closed = False
        self._session: Any = None
        self._input_name: str = "waveform"
        self._input_shape: tuple[Any, ...] = ()
        self._output_name: str = ""
        self._load_session(model_path)

    @property
    def config(self) -> YamnetConfig:
        return self._config

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _load_session(self, model_path: Path) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise MusicError(
                code=MusicErrorCode.MODEL_LOAD_FAILED,
                message=f"onnxruntime indisponível para carregar YAMNet em CPU: {exc}",
                retryable=False,
            ) from exc

        sess_options = None
        session_options_cls = getattr(ort, "SessionOptions", None)
        if callable(session_options_cls):
            sess_options = session_options_cls()
            if hasattr(sess_options, "intra_op_num_threads"):
                sess_options.intra_op_num_threads = int(self._config.intra_op_num_threads)
            if hasattr(sess_options, "inter_op_num_threads"):
                sess_options.inter_op_num_threads = 1

        try:
            if sess_options is not None:
                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"],
                )
            else:
                session = ort.InferenceSession(
                    str(model_path),
                    providers=["CPUExecutionProvider"],
                )
        except Exception as exc:
            raise MusicError(
                code=MusicErrorCode.MODEL_LOAD_FAILED,
                message=f"Falha ao abrir sessão ONNX CPU do YAMNet ({model_path}): {exc}",
                retryable=False,
            ) from exc

        active_providers = list(session.get_providers())
        if "CPUExecutionProvider" not in active_providers or any(
            provider != "CPUExecutionProvider" for provider in active_providers
        ):
            _close_onnx_session(session)
            del session
            gc.collect()
            raise MusicError(
                code=MusicErrorCode.GPU_FORBIDDEN,
                message=(
                    "YAMNet exige execução estritamente em CPUExecutionProvider; "
                    f"providers ativos inválidos: {active_providers}."
                ),
                retryable=False,
            )

        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if not inputs or not outputs:
            _close_onnx_session(session)
            del session
            gc.collect()
            raise MusicError(
                code=MusicErrorCode.MODEL_LOAD_FAILED,
                message=f"Sessão ONNX do YAMNet sem entradas ou saídas declaradas: {model_path}",
                retryable=False,
            )

        self._session = session
        self._input_name = str(inputs[0].name)
        raw_shape = getattr(inputs[0], "shape", ())
        self._input_shape = tuple(raw_shape) if isinstance(raw_shape, (list, tuple)) else ()
        self._output_name = _select_yamnet_output_name(outputs, self._config.music_class_index)

    def __enter__(self) -> YamnetCpuClassifier:
        if self._closed or self._session is None:
            raise MusicError(
                code=MusicErrorCode.INFERENCE_FAILED,
                message="YamnetCpuClassifier já foi encerrado.",
                retryable=False,
            )
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _run_model(self, waveform: np.ndarray) -> np.ndarray:
        shape = self._input_shape
        feeds: list[np.ndarray]
        if len(shape) == 1 and isinstance(shape[0], int) and shape[0] > 0:
            feeds = list(_frame_waveform(waveform, shape[0]))
        elif len(shape) == 2:
            fixed_len = shape[1] if isinstance(shape[1], int) and shape[1] > 0 else None
            if fixed_len is not None:
                framed = _frame_waveform(waveform, fixed_len)
                if isinstance(shape[0], int) and shape[0] == 1:
                    feeds = [row.reshape((1, fixed_len)) for row in framed]
                else:
                    feeds = [framed]
            else:
                feeds = [waveform.reshape((1, -1))]
        else:
            feeds = [waveform]

        score_chunks: list[np.ndarray] = []
        try:
            for feed in feeds:
                outputs = self._session.run([self._output_name], {self._input_name: feed})
                if not outputs:
                    raise MusicError(
                        code=MusicErrorCode.INFERENCE_FAILED,
                        message="Sessão ONNX do YAMNet devolveu saída vazia.",
                        retryable=False,
                    )
                score_chunks.append(
                    _coerce_yamnet_scores_2d(
                        np.asarray(outputs[0]),
                        self._config.music_class_index,
                    )
                )
        except MusicError:
            raise
        except Exception as exc:
            raise MusicError(
                code=MusicErrorCode.INFERENCE_FAILED,
                message=f"Erro durante inferência CPU do YAMNet: {exc}",
                retryable=True,
            ) from exc

        return score_chunks[0] if len(score_chunks) == 1 else np.concatenate(score_chunks, axis=0)

    def classify_music(self, waveform_f32_mono: np.ndarray) -> YamnetPrediction:
        if self._closed or self._session is None:
            raise MusicError(
                code=MusicErrorCode.INFERENCE_FAILED,
                message="Não é possível classificar áudio numa sessão YAMNet já encerrada.",
                retryable=False,
            )
        if not isinstance(waveform_f32_mono, np.ndarray):
            raise MusicError(
                code=MusicErrorCode.INFERENCE_FAILED,
                message=(
                    "Waveform YAMNet deve ser np.ndarray float32 1D, "
                    f"obtido {type(waveform_f32_mono).__name__}."
                ),
                retryable=False,
            )
        if (
            waveform_f32_mono.ndim != 1
            or waveform_f32_mono.size == 0
            or waveform_f32_mono.dtype != np.float32
        ):
            raise MusicError(
                code=MusicErrorCode.INFERENCE_FAILED,
                message=(
                    "Waveform YAMNet inválido: esperado vetor 1D float32 não vazio, "
                    f"obtido shape={waveform_f32_mono.shape!r}, dtype={waveform_f32_mono.dtype!r}."
                ),
                retryable=False,
            )
        if not np.all(np.isfinite(waveform_f32_mono)):
            raise MusicError(
                code=MusicErrorCode.INFERENCE_FAILED,
                message="Waveform YAMNet contém amostras não finitas (NaN ou Infinity).",
                retryable=False,
            )

        scores_2d = self._run_model(np.ascontiguousarray(waveform_f32_mono, dtype=np.float32))
        music_col = scores_2d[:, self._config.music_class_index]
        if not np.all(np.isfinite(music_col)):
            raise MusicError(
                code=MusicErrorCode.INFERENCE_FAILED,
                message="Probabilidades YAMNet contêm valores não finitos.",
                retryable=False,
            )

        mean_prob = float(np.clip(float(np.mean(music_col)), 0.0, 1.0))
        frames_evaluated = int(scores_2d.shape[0])
        return YamnetPrediction(
            music_prob=mean_prob,
            is_music=mean_prob >= float(self._config.min_music_prob),
            frames_evaluated=frames_evaluated,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        session = self._session
        self._session = None
        _close_onnx_session(session)
        del session
        gc.collect()


def _pcm_s16le_to_wav_bytes(pcm_s16le: bytes, sample_rate_hz: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate_hz))
        wav_file.writeframes(pcm_s16le)
    return buf.getvalue()


def _extract_signature_bytes(raw_result: Any) -> bytes:
    if isinstance(raw_result, (bytes, bytearray, memoryview)):
        return bytes(raw_result)

    # shazamio-core 2.x devolve Signature com .signature.uri ("data:audio/vnd.shazam.sig;base64,...").
    sig_song = getattr(raw_result, "signature", None)
    uri = getattr(sig_song, "uri", None)
    if isinstance(uri, str) and "," in uri:
        return base64.b64decode(uri.split(",", 1)[1])

    encode_bytes = getattr(raw_result, "encode_to_bytes", None)
    if callable(encode_bytes):
        data = encode_bytes()
        if isinstance(data, (bytes, bytearray, memoryview)):
            return bytes(data)

    return b""


def _invoke_shazamio_core(shazamio_core_mod: Any, wav_bytes: bytes, duration_s: int) -> Any:
    recognizer_cls = getattr(shazamio_core_mod, "Recognizer", None)
    if not callable(recognizer_cls):
        raise MusicError(
            code=MusicErrorCode.SIGNATURE_FAILED,
            message="Classe Recognizer não encontrada no módulo shazamio_core.",
            retryable=False,
        )

    search_params_cls = getattr(shazamio_core_mod, "SearchParams", None)
    options = search_params_cls(duration_s) if callable(search_params_cls) else None
    try:
        recognizer = recognizer_cls(segment_duration_seconds=duration_s)
    except TypeError:
        recognizer = recognizer_cls()

    # PyO3 pyo3_async_runtimes exige um event loop ativo dentro de recognize_bytes().
    async def _run() -> Any:
        result = recognizer.recognize_bytes(value=wav_bytes, options=options)
        if inspect.isawaitable(result):
            return await result
        return result

    return asyncio.run(_run())


class ShazamCoreSignatureEncoder:
    def __init__(
        self,
        *,
        core_module: Any | None = None,
    ) -> None:
        self._core_module = core_module

    def encode_signature(
        self,
        pcm_s16le: bytes,
        sample_rate_hz: int = YAMNET_SAMPLE_RATE_HZ,
    ) -> bytes:
        if not isinstance(pcm_s16le, (bytes, bytearray, memoryview)):
            raise MusicError(
                code=MusicErrorCode.SIGNATURE_FAILED,
                message=f"pcm_s16le deve ser bytes, obtido {type(pcm_s16le).__name__}.",
                retryable=False,
            )
        raw_pcm = bytes(pcm_s16le) if not isinstance(pcm_s16le, bytes) else pcm_s16le
        if len(raw_pcm) == 0 or len(raw_pcm) % 2 != 0:
            raise MusicError(
                code=MusicErrorCode.SIGNATURE_FAILED,
                message=f"Buffer PCM s16le inválido para assinatura acústica ({len(raw_pcm)} bytes).",
                retryable=False,
            )
        if (
            isinstance(sample_rate_hz, bool)
            or not isinstance(sample_rate_hz, int)
            or sample_rate_hz <= 0
        ):
            raise MusicError(
                code=MusicErrorCode.SIGNATURE_FAILED,
                message=f"sample_rate_hz inválido para assinatura acústica: {sample_rate_hz!r}.",
                retryable=False,
            )

        core_mod = self._core_module
        if core_mod is None:
            try:
                import shazamio_core as imported_core

                core_mod = imported_core
            except ImportError as exc:
                raise MusicError(
                    code=MusicErrorCode.SIGNATURE_FAILED,
                    message=f"shazamio-core indisponível no ambiente: {exc}",
                    retryable=False,
                ) from exc

        wav_bytes = _pcm_s16le_to_wav_bytes(raw_pcm, sample_rate_hz)
        num_samples = len(raw_pcm) // 2
        duration_s = max(1, int(math.ceil(num_samples / float(sample_rate_hz))))

        try:
            raw_result = _invoke_shazamio_core(core_mod, wav_bytes, duration_s)
            sig_bytes = _extract_signature_bytes(raw_result)
        except MusicError:
            raise
        except Exception as exc:
            raise MusicError(
                code=MusicErrorCode.SIGNATURE_FAILED,
                message=f"Falha ao gerar assinatura acústica offline em memória: {exc}",
                retryable=True,
            ) from exc

        if not sig_bytes:
            raise MusicError(
                code=MusicErrorCode.SIGNATURE_FAILED,
                message="shazamio-core devolveu assinatura acústica vazia.",
                retryable=True,
            )
        return sig_bytes


def _estimate_signature_sample_ms(signature_bytes: bytes) -> int:
    # Cabeçalho binário Shazam de 48 bytes (<12I): [0]=magic1, [7]=sr_id<<27, [10]=samples + 0.24*sr.
    if len(signature_bytes) >= 48:
        try:
            words = struct.unpack_from("<12I", signature_bytes, 0)
            if words[0] == _SHAZAM_MAGIC_1:
                sr_id = words[7] >> 27
                sr_map = {1: 8_000, 2: 11_025, 3: 16_000, 4: 32_000, 5: 44_100, 6: 48_000}
                sr = sr_map.get(sr_id)
                if sr:
                    approx_samples = max(1, int(words[10]) - int(sr * 0.24))
                    return max(1_000, int(round((approx_samples * 1000.0) / float(sr))))
        except struct.error:
            pass
    return 12_000


def _build_shazam_signature(signature_bytes: bytes) -> Any:
    encoded = base64.b64encode(signature_bytes).decode("ascii")
    return types.SimpleNamespace(
        timezone="UTC",
        timestamp=int(time.time() * 1000),
        signature=types.SimpleNamespace(
            uri=f"data:audio/vnd.shazam.sig;base64,{encoded}",
            samples=_estimate_signature_sample_ms(signature_bytes),
        ),
    )


def _parse_shazam_response(response: Any) -> MusicLookupOutcome:
    if isinstance(response, MusicLookupOutcome):
        return response
    if not isinstance(response, Mapping):
        return MusicLookupOutcome(
            status="transient_error",
            error_reason=f"Resposta inesperada do serviço Shazam: {type(response).__name__}.",
        )

    track = response.get("track")
    if isinstance(track, Mapping):
        raw_title = track.get("title")
        if isinstance(raw_title, str) and raw_title.strip():
            raw_artist = track.get("subtitle")
            if not isinstance(raw_artist, str) or not raw_artist.strip():
                raw_artist = track.get("artist")
            artist = (
                raw_artist.strip()
                if isinstance(raw_artist, str) and raw_artist.strip()
                else None
            )
            return MusicLookupOutcome(
                status="matched",
                title=raw_title.strip(),
                artist=artist,
                error_reason=None,
            )

    return MusicLookupOutcome(
        status="not_found",
        title=None,
        artist=None,
        error_reason=None,
    )


def _classify_http_exception(exc: Exception) -> MusicLookupOutcome:
    if isinstance(exc, MusicError):
        if exc.code == MusicErrorCode.HTTP_BLOCKED:
            return MusicLookupOutcome(status="blocked", error_reason=str(exc))
        return MusicLookupOutcome(status="transient_error", error_reason=str(exc))

    status_code = getattr(exc, "status", None)
    if status_code is None:
        status_code = getattr(exc, "status_code", None)
    if status_code in (403, 429):
        return MusicLookupOutcome(
            status="blocked",
            error_reason=f"HTTP {status_code}: {exc}",
        )

    text = str(exc).lower()
    if any(
        token in text
        for token in (
            "429",
            "403",
            "too many requests",
            "rate limit",
            "ratelimit",
            "forbidden",
            "blocked",
            "captcha",
        )
    ):
        return MusicLookupOutcome(status="blocked", error_reason=str(exc))

    return MusicLookupOutcome(status="transient_error", error_reason=str(exc))


class ShazamioHttpClient:
    def __init__(
        self,
        *,
        recognize_fn: Callable[[bytes, float], Any] | None = None,
        shazam_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._recognize_fn = recognize_fn
        self._shazam_factory = shazam_factory

    def _call_shazam_async_sync(
        self,
        signature_bytes: bytes,
        timeout_s: float,
    ) -> Any:
        async def _run() -> Any:
            sig_msg = _build_shazam_signature(signature_bytes)
            if self._shazam_factory is not None:
                shazam = self._shazam_factory()
                if hasattr(shazam, "__aenter__"):
                    async with shazam as managed:
                        return await asyncio.wait_for(
                            managed.send_recognize_request_v2(sig_msg),
                            timeout=timeout_s,
                        )
                try:
                    return await asyncio.wait_for(
                        shazam.send_recognize_request_v2(sig_msg),
                        timeout=timeout_s,
                    )
                finally:
                    close_fn = getattr(shazam, "close", None)
                    if callable(close_fn):
                        closed = close_fn()
                        if inspect.isawaitable(closed):
                            await closed

            from aiohttp_retry import ExponentialRetry  # type: ignore[import-untyped]
            from shazamio import Shazam  # type: ignore[import-untyped]
            from shazamio.client import HTTPClient  # type: ignore[import-untyped]

            # Desativa retries internos (padrão 20x em HTTP 429) para que a fila controle backoff e circuit breaker.
            async with HTTPClient(retry_options=ExponentialRetry(attempts=1)) as http_client:
                shazam = Shazam(http_client=http_client)
                return await asyncio.wait_for(
                    shazam.send_recognize_request_v2(sig_msg),
                    timeout=timeout_s,
                )

        return asyncio.run(_run())

    def recognize_signature(
        self,
        signature_bytes: bytes,
        timeout_s: float,
    ) -> MusicLookupOutcome:
        if not isinstance(signature_bytes, (bytes, bytearray, memoryview)) or len(signature_bytes) == 0:
            raise MusicError(
                code=MusicErrorCode.INVALID_SIGNATURE,
                message="Assinatura acústica binária vazia ou inválida.",
                retryable=False,
            )
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) <= 0.0
        ):
            raise MusicError(
                code=MusicErrorCode.HTTP_TRANSIENT_ERROR,
                message=f"timeout_s inválido para pedido HTTP Shazam: {timeout_s!r}.",
                retryable=False,
            )

        raw_sig = bytes(signature_bytes)
        try:
            if self._recognize_fn is not None:
                response = self._recognize_fn(raw_sig, float(timeout_s))
                if asyncio.iscoroutine(response):
                    response = asyncio.run(asyncio.wait_for(response, timeout=float(timeout_s)))
            else:
                response = self._call_shazam_async_sync(raw_sig, float(timeout_s))
        except Exception as exc:
            return _classify_http_exception(exc)

        return _parse_shazam_response(response)


def analyze_local_audio_for_music(
    excerpt: AudioExcerptResult,
    classifier: MusicClassifier,
    signature_encoder: SignatureEncoder,
    min_music_prob: float = YAMNET_MIN_MUSIC_PROB,
) -> LocalMusicAnalysisResult:
    if (
        isinstance(min_music_prob, bool)
        or not isinstance(min_music_prob, (int, float))
        or not math.isfinite(float(min_music_prob))
        or float(min_music_prob) < 0.0
        or float(min_music_prob) > 1.0
    ):
        raise MusicError(
            code=MusicErrorCode.INFERENCE_FAILED,
            message=f"min_music_prob inválido: {min_music_prob!r}.",
            retryable=False,
        )

    if excerpt.status in ("no_audio", "skipped_long_video"):
        return LocalMusicAnalysisResult(
            music_status=MusicStatus.NO_AUDIO,
            music_prob=None,
            rms_dbfs=excerpt.rms_dbfs,
            excerpt_offset_ms=None,
            music_signature_hex=None,
            error_reason=None,
        )

    if excerpt.status == "silent":
        return LocalMusicAnalysisResult(
            music_status=MusicStatus.NO_MUSIC,
            music_prob=None,
            rms_dbfs=excerpt.rms_dbfs,
            excerpt_offset_ms=excerpt.start_ms,
            music_signature_hex=None,
            error_reason=None,
        )

    if excerpt.status != "ok":
        raise MusicError(
            code=MusicErrorCode.INFERENCE_FAILED,
            message=f"Estado de excerto de áudio desconhecido: {excerpt.status!r}.",
            retryable=False,
        )

    waveform = excerpt.to_float32_mono()
    prediction = classifier.classify_music(waveform)
    prob = float(prediction.music_prob)
    if not math.isfinite(prob):
        raise MusicError(
            code=MusicErrorCode.INFERENCE_FAILED,
            message="YAMNet devolveu probabilidade musical não finita.",
            retryable=False,
        )

    if prob < float(min_music_prob):
        return LocalMusicAnalysisResult(
            music_status=MusicStatus.NO_MUSIC,
            music_prob=prob,
            rms_dbfs=excerpt.rms_dbfs,
            excerpt_offset_ms=excerpt.start_ms,
            music_signature_hex=None,
            error_reason=None,
        )

    sig_bytes = signature_encoder.encode_signature(excerpt.pcm_s16le, excerpt.sample_rate_hz)
    if not isinstance(sig_bytes, (bytes, bytearray, memoryview)) or len(sig_bytes) == 0:
        raise MusicError(
            code=MusicErrorCode.SIGNATURE_FAILED,
            message="Codificador de assinatura acústica devolveu bytes vazios.",
            retryable=True,
        )

    return LocalMusicAnalysisResult(
        music_status=MusicStatus.SIGNATURE_READY,
        music_prob=prob,
        rms_dbfs=excerpt.rms_dbfs,
        excerpt_offset_ms=excerpt.start_ms,
        music_signature_hex=bytes(sig_bytes).hex(),
        error_reason=None,
    )


def _decode_signature_hex(raw_hex: str) -> bytes:
    if not isinstance(raw_hex, str) or not raw_hex:
        raise MusicError(
            code=MusicErrorCode.INVALID_SIGNATURE,
            message="Assinatura musical hexadecimal vazia.",
            retryable=False,
        )
    if any(ch.isspace() for ch in raw_hex) or (len(raw_hex) % 2) != 0:
        raise MusicError(
            code=MusicErrorCode.INVALID_SIGNATURE,
            message="Assinatura musical hexadecimal malformada ou com comprimento ímpar.",
            retryable=False,
        )
    try:
        decoded = bytes.fromhex(raw_hex)
    except ValueError as exc:
        raise MusicError(
            code=MusicErrorCode.INVALID_SIGNATURE,
            message=f"Caracteres hexadecimais inválidos na assinatura musical: {exc}",
            retryable=False,
        ) from exc
    if not decoded:
        raise MusicError(
            code=MusicErrorCode.INVALID_SIGNATURE,
            message="Assinatura musical descodificada está vazia.",
            retryable=False,
        )
    return decoded


def _interruptible_sleep(
    duration_s: float,
    *,
    pause_event: threading.Event | None,
    stop_event: threading.Event | None,
    sleep_fn: Callable[[float], None] | None,
) -> Literal["ok", "paused", "stopped"]:
    if stop_event is not None and stop_event.is_set():
        return "stopped"
    if pause_event is not None and pause_event.is_set():
        return "paused"

    if duration_s <= 0.0:
        return "ok"

    if sleep_fn is not None:
        sleep_fn(float(duration_s))
        if stop_event is not None and stop_event.is_set():
            return "stopped"
        if pause_event is not None and pause_event.is_set():
            return "paused"
        return "ok"

    deadline = time.monotonic() + float(duration_s)
    while True:
        if stop_event is not None and stop_event.is_set():
            return "stopped"
        if pause_event is not None and pause_event.is_set():
            return "paused"
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return "ok"
        step = min(_SLEEP_SLICE_S, remaining)
        if stop_event is not None and pause_event is None:
            if stop_event.wait(step):
                return "stopped"
        else:
            time.sleep(step)


def _default_jitter(max_jitter_s: float) -> float:
    if max_jitter_s <= 0.0:
        return 0.0
    return random.uniform(0.0, float(max_jitter_s))


def run_music_queue(
    items: Sequence[MusicQueueItem],
    client: ShazamLookupClient,
    config: MusicQueueConfig | None = None,
    *,
    pause_event: threading.Event | None = None,
    stop_event: threading.Event | None = None,
    on_progress: Callable[[int, int, MusicQueueItemResult], None] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    jitter_fn: Callable[[float], float] | None = None,
) -> MusicQueueRunResult:
    cfg = MusicQueueConfig() if config is None else config
    resolved_jitter_fn = _default_jitter if jitter_fn is None else jitter_fn

    item_list = tuple(items)
    total = len(item_list)
    results: list[MusicQueueItemResult] = []
    consecutive_blocks = 0
    transient_streak = 0
    paused_by_blocks = False
    paused_by_request = False
    cancelled = False
    pending_wait_s = 0.0

    for item in item_list:
        if stop_event is not None and stop_event.is_set():
            cancelled = True
            break
        if pause_event is not None and pause_event.is_set():
            paused_by_request = True
            break

        try:
            sig_bytes = _decode_signature_hex(item.music_signature_hex)
        except MusicError as exc:
            item_res = MusicQueueItemResult(
                media_id=item.media_id,
                music_status=MusicStatus.FAILED_RETRYABLE,
                music_title=None,
                music_artist=None,
                error_reason=str(exc),
            )
            results.append(item_res)
            if on_progress is not None:
                on_progress(len(results), total, item_res)
            continue

        if pending_wait_s > 0.0:
            wait_state = _interruptible_sleep(
                pending_wait_s,
                pause_event=pause_event,
                stop_event=stop_event,
                sleep_fn=sleep_fn,
            )
            pending_wait_s = 0.0
            if wait_state == "stopped":
                cancelled = True
                break
            if wait_state == "paused":
                paused_by_request = True
                break

        try:
            outcome = client.recognize_signature(sig_bytes, float(cfg.request_timeout_s))
        except MusicError as exc:
            if exc.code == MusicErrorCode.GPU_FORBIDDEN:
                raise
            outcome = _classify_http_exception(exc)
        except Exception as exc:
            outcome = _classify_http_exception(exc)

        if outcome.status == "matched":
            consecutive_blocks = 0
            transient_streak = 0
            item_res = MusicQueueItemResult(
                media_id=item.media_id,
                music_status=MusicStatus.MATCHED,
                music_title=outcome.title,
                music_artist=outcome.artist,
                error_reason=None,
            )
            results.append(item_res)
            if on_progress is not None:
                on_progress(len(results), total, item_res)
            jitter = max(0.0, float(resolved_jitter_fn(float(cfg.max_jitter_s))))
            pending_wait_s = float(cfg.base_interval_s) + jitter
        elif outcome.status == "not_found":
            consecutive_blocks = 0
            transient_streak = 0
            item_res = MusicQueueItemResult(
                media_id=item.media_id,
                music_status=MusicStatus.NOT_FOUND,
                music_title=None,
                music_artist=None,
                error_reason=None,
            )
            results.append(item_res)
            if on_progress is not None:
                on_progress(len(results), total, item_res)
            jitter = max(0.0, float(resolved_jitter_fn(float(cfg.max_jitter_s))))
            pending_wait_s = float(cfg.base_interval_s) + jitter
        elif outcome.status == "blocked":
            consecutive_blocks += 1
            transient_streak = 0
            item_res = MusicQueueItemResult(
                media_id=item.media_id,
                music_status=MusicStatus.FAILED_RETRYABLE,
                music_title=None,
                music_artist=None,
                error_reason=outcome.error_reason or MusicErrorCode.HTTP_BLOCKED.value,
            )
            results.append(item_res)
            if on_progress is not None:
                on_progress(len(results), total, item_res)
            if consecutive_blocks >= cfg.max_consecutive_blocks:
                paused_by_blocks = True
                break
            pending_wait_s = min(
                float(cfg.initial_backoff_s) * float(2 ** (consecutive_blocks - 1)),
                float(cfg.max_backoff_s),
            )
        else:
            transient_streak += 1
            item_res = MusicQueueItemResult(
                media_id=item.media_id,
                music_status=MusicStatus.FAILED_RETRYABLE,
                music_title=None,
                music_artist=None,
                error_reason=outcome.error_reason or MusicErrorCode.HTTP_TRANSIENT_ERROR.value,
            )
            results.append(item_res)
            if on_progress is not None:
                on_progress(len(results), total, item_res)
            pending_wait_s = min(
                float(cfg.initial_backoff_s) * float(2 ** (transient_streak - 1)),
                float(cfg.max_backoff_s),
            )

    return MusicQueueRunResult(
        items=tuple(results),
        paused_by_blocks=paused_by_blocks,
        paused_by_request=paused_by_request,
        cancelled=cancelled,
        consecutive_blocks=consecutive_blocks,
    )
