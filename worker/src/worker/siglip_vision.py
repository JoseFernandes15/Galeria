from __future__ import annotations

import contextlib
import ctypes
import gc
import importlib.util
import math
import os
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

SIGLIP_MODEL_ID: str = "google/siglip2-so400m-patch14-384"
SIGLIP_VECTOR_DIM: int = 1152
SIGLIP_IMAGE_SIZE: int = 384
SIGLIP_MAX_COSINE_SIMILARITY: float = 0.92
SIGLIP_MAX_VECTORS_PER_VIDEO: int = 15
DEFAULT_VISION_BATCH_SIZE: int = 16
CUDA_PROVIDER_OPTIONS: dict[str, str] = {"arena_extend_strategy": "kSameAsRequested"}

_UNIT_NORM_TOLERANCE: float = 1e-4
_CUDA_DLL_LOCK = threading.Lock()
_TORCH_LIB_PREPARED: bool = False
_ORT_PRELOAD_DONE: bool = False
_CUDA_DLL_DIR_HANDLES: list[Any] = []
_EXTRA_CUDA_DLLS: tuple[str, ...] = (
    "nvrtc64_120_0.dll",
    "nvrtc-builtins64_128.dll",
    "nvJitLink_120_0.dll",
)


class VisionErrorCode(str, Enum):
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"
    INVALID_INPUT = "INVALID_INPUT"
    INVALID_EMBEDDING = "INVALID_EMBEDDING"
    INFERENCE_FAILED = "INFERENCE_FAILED"
    SESSION_CLOSED = "SESSION_CLOSED"


@dataclass(frozen=True, slots=True)
class VisionError(Exception):
    code: VisionErrorCode
    message: str
    detail: str | None = None

    def __post_init__(self) -> None:
        Exception.__init__(self, str(self))

    def __str__(self) -> str:
        if self.detail:
            return f"{self.code.value}: {self.message} ({self.detail})"
        return f"{self.code.value}: {self.message}"


@dataclass(frozen=True, slots=True)
class SiglipVisionConfig:
    model_path: Path
    use_cuda: bool = True
    fp16: bool = True
    batch_size: int = DEFAULT_VISION_BATCH_SIZE
    max_cosine_similarity: float = SIGLIP_MAX_COSINE_SIMILARITY
    max_vectors_per_video: int = SIGLIP_MAX_VECTORS_PER_VIDEO
    allow_cpu_fallback: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model_path, Path):
            object.__setattr__(self, "model_path", Path(self.model_path))


@dataclass(frozen=True, slots=True)
class EmbeddedFrame:
    timestamp_ms: int
    embedding: np.ndarray

    def to_ipc_dict(self) -> dict[str, object]:
        vec = np.asarray(self.embedding, dtype=np.float32)
        return {
            "timestamp_ms": int(self.timestamp_ms),
            "vector_f32": vec.tolist(),
        }


@dataclass(frozen=True, slots=True)
class SiglipDedupResult:
    retained: tuple[EmbeddedFrame, ...]
    retained_indices: tuple[int, ...]
    input_count: int
    dropped_similar: int
    dropped_cap: int


class VisionEmbedder(Protocol):
    def encode_frames(self, frames_rgb: Sequence[np.ndarray]) -> np.ndarray: ...

    def close(self) -> None: ...


def ensure_cuda_dlls_loaded(ort_module: Any | None = None) -> None:
    """Prepara DLLs CUDA/cuDNN/NVRTC do PyTorch no PATH e chama ort.preload_dlls() uma vez por processo."""
    global _TORCH_LIB_PREPARED, _ORT_PRELOAD_DONE
    if _TORCH_LIB_PREPARED and _ORT_PRELOAD_DONE:
        return
    with _CUDA_DLL_LOCK:
        torch_lib: Path | None = None
        if not _TORCH_LIB_PREPARED:
            if sys.platform == "win32":
                try:
                    spec = importlib.util.find_spec("torch")
                    if spec is not None and spec.origin:
                        candidate = Path(spec.origin).resolve().parent / "lib"
                        if candidate.is_dir():
                            torch_lib = candidate
                except Exception:
                    torch_lib = None

                if torch_lib is not None:
                    lib_str = str(torch_lib)
                    path_entries = os.environ.get("PATH", "").split(os.pathsep)
                    if not any(
                        os.path.normcase(p) == os.path.normcase(lib_str) for p in path_entries if p
                    ):
                        os.environ["PATH"] = (
                            lib_str + os.pathsep + os.environ["PATH"]
                            if os.environ.get("PATH")
                            else lib_str
                        )
                    add_dll_dir = getattr(os, "add_dll_directory", None)
                    if callable(add_dll_dir):
                        try:
                            _CUDA_DLL_DIR_HANDLES.append(add_dll_dir(lib_str))
                        except OSError:
                            pass
            _TORCH_LIB_PREPARED = True

        if not _ORT_PRELOAD_DONE:
            if ort_module is None:
                ort_module = sys.modules.get("onnxruntime")
            preload = getattr(ort_module, "preload_dlls", None)
            if callable(preload):
                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        preload()
                except Exception:
                    pass
                _ORT_PRELOAD_DONE = True

        if torch_lib is not None:
            for dll_name in _EXTRA_CUDA_DLLS:
                dll_path = torch_lib / dll_name
                if dll_path.is_file():
                    try:
                        ctypes.CDLL(str(dll_path))
                    except OSError:
                        pass


def build_cuda_provider_list(
    use_cuda: bool = True,
    allow_cpu_fallback: bool = False,
) -> list[tuple[str, dict[str, str]] | str]:
    if not use_cuda:
        return ["CPUExecutionProvider"]
    providers: list[tuple[str, dict[str, str]] | str] = [
        ("CUDAExecutionProvider", dict(CUDA_PROVIDER_OPTIONS)),
    ]
    if allow_cpu_fallback:
        providers.append("CPUExecutionProvider")
    return providers


def preprocess_siglip_frames(
    frames_rgb: Sequence[np.ndarray],
    image_size: int = SIGLIP_IMAGE_SIZE,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float16,
) -> np.ndarray:
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size <= 0:
        raise VisionError(
            code=VisionErrorCode.INVALID_INPUT,
            message=f"image_size inválido para SigLIP 2: {image_size!r}.",
        )

    try:
        target_dtype = np.dtype(dtype)
    except TypeError as exc:
        raise VisionError(
            code=VisionErrorCode.INVALID_INPUT,
            message=f"dtype inválido para pré-processamento SigLIP 2: {dtype!r}.",
            detail=str(exc),
        ) from exc

    if target_dtype not in (np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.float64)):
        raise VisionError(
            code=VisionErrorCode.INVALID_INPUT,
            message=f"dtype não suportado para SigLIP 2: {target_dtype!r}.",
        )

    if len(frames_rgb) == 0:
        return np.empty((0, 3, image_size, image_size), dtype=target_dtype)

    processed: list[np.ndarray] = []
    for idx, frame in enumerate(frames_rgb):
        if not isinstance(frame, np.ndarray):
            raise VisionError(
                code=VisionErrorCode.INVALID_INPUT,
                message=f"Fotograma {idx} deve ser np.ndarray RGB uint8.",
                detail=f"type={type(frame).__name__}",
            )
        if (
            frame.ndim != 3
            or frame.shape[2] != 3
            or frame.shape[0] <= 0
            or frame.shape[1] <= 0
            or frame.dtype != np.uint8
        ):
            raise VisionError(
                code=VisionErrorCode.INVALID_INPUT,
                message=f"Fotograma {idx} inválido: esperado (H, W, 3) uint8 não vazio.",
                detail=f"shape={frame.shape!r}, dtype={frame.dtype!r}",
            )

        if frame.shape[0] == image_size and frame.shape[1] == image_size:
            resized = frame
        else:
            pil_img = Image.fromarray(np.ascontiguousarray(frame), mode="RGB")
            try:
                pil_resized = pil_img.resize(
                    (image_size, image_size),
                    resample=Image.Resampling.BILINEAR,
                )
                try:
                    resized = np.asarray(pil_resized, dtype=np.uint8)
                finally:
                    pil_resized.close()
            finally:
                pil_img.close()

        # SigLIP 2 usa normalização simétrica [-1, 1]: (pixel / 255.0 - 0.5) / 0.5.
        norm_hwc = (resized.astype(np.float32) / np.float32(255.0) - np.float32(0.5)) / np.float32(
            0.5
        )
        processed.append(np.transpose(norm_hwc, (2, 0, 1)))

    batch = np.stack(processed, axis=0)
    return np.ascontiguousarray(batch, dtype=target_dtype)


def l2_normalize_embeddings(
    embeddings: np.ndarray,
    expected_dim: int = SIGLIP_VECTOR_DIM,
) -> np.ndarray:
    if isinstance(expected_dim, bool) or not isinstance(expected_dim, int) or expected_dim <= 0:
        raise VisionError(
            code=VisionErrorCode.INVALID_INPUT,
            message=f"expected_dim inválido: {expected_dim!r}.",
        )

    arr = np.asarray(embeddings)
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise VisionError(
            code=VisionErrorCode.INVALID_EMBEDDING,
            message=f"Esperada matriz 2D de embeddings (N, {expected_dim}), obtido {arr.shape!r}.",
        )

    if (
        not np.issubdtype(arr.dtype, np.number)
        or np.issubdtype(arr.dtype, np.bool_)
        or np.issubdtype(arr.dtype, np.complexfloating)
    ):
        raise VisionError(
            code=VisionErrorCode.INVALID_EMBEDDING,
            message=f"dtype inválido para embeddings SigLIP 2: {arr.dtype!r}.",
        )

    if arr.shape[0] == 0:
        return np.empty((0, expected_dim), dtype=np.float32)

    arr_f64 = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr_f64)):
        raise VisionError(
            code=VisionErrorCode.INVALID_EMBEDDING,
            message="Embeddings SigLIP 2 contêm valores não finitos (NaN ou Infinity).",
        )

    norms = np.linalg.norm(arr_f64, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
        raise VisionError(
            code=VisionErrorCode.INVALID_EMBEDDING,
            message="Embeddings SigLIP 2 possuem norma L2 nula ou não finita.",
        )

    normalized = np.ascontiguousarray(arr_f64 / norms, dtype=np.float32)
    if not np.all(np.isfinite(normalized)):
        raise VisionError(
            code=VisionErrorCode.INVALID_EMBEDDING,
            message="Falha numérica após normalização L2 em float32.",
        )

    f32_norms = np.linalg.norm(normalized, axis=1)
    if np.any(np.abs(f32_norms - 1.0) > _UNIT_NORM_TOLERANCE):
        raise VisionError(
            code=VisionErrorCode.INVALID_EMBEDDING,
            message="Norma L2 fora da tolerância unitária após normalização.",
        )

    return normalized


def _uniform_subsample_positions(total: int, cap: int) -> list[int]:
    if cap >= total:
        return list(range(total))
    if cap == 1:
        return [0]
    # Aritmética inteira preserva exatamente o 1.º (0) e o último (total - 1) sem duplicados.
    denom = cap - 1
    half = denom // 2
    return [(i * (total - 1) + half) // denom for i in range(cap)]


def deduplicate_siglip_embeddings(
    timestamps_ms: Sequence[int],
    embeddings: np.ndarray,
    *,
    is_single_image: bool,
    max_cosine_similarity: float = SIGLIP_MAX_COSINE_SIMILARITY,
    max_vectors_per_video: int = SIGLIP_MAX_VECTORS_PER_VIDEO,
) -> SiglipDedupResult:
    if (
        isinstance(max_vectors_per_video, bool)
        or not isinstance(max_vectors_per_video, int)
        or max_vectors_per_video <= 0
    ):
        raise VisionError(
            code=VisionErrorCode.INVALID_INPUT,
            message=f"max_vectors_per_video inválido: {max_vectors_per_video!r}.",
        )
    if (
        isinstance(max_cosine_similarity, bool)
        or not math.isfinite(float(max_cosine_similarity))
        or float(max_cosine_similarity) <= -1.0
        or float(max_cosine_similarity) > 1.0
    ):
        raise VisionError(
            code=VisionErrorCode.INVALID_INPUT,
            message=f"max_cosine_similarity inválido: {max_cosine_similarity!r}.",
        )

    normed = l2_normalize_embeddings(embeddings, expected_dim=SIGLIP_VECTOR_DIM)
    count = len(timestamps_ms)
    if count != normed.shape[0]:
        raise VisionError(
            code=VisionErrorCode.INVALID_INPUT,
            message=(
                f"Número de timestamps ({count}) difere do número de embeddings ({normed.shape[0]})."
            ),
        )

    validated_ts: list[int] = []
    for idx, ts in enumerate(timestamps_ms):
        if isinstance(ts, bool) or not isinstance(ts, int) or ts < 0:
            raise VisionError(
                code=VisionErrorCode.INVALID_INPUT,
                message=f"timestamp_ms inválido no índice {idx}: {ts!r}.",
            )
        validated_ts.append(ts)

    if is_single_image:
        if count != 1:
            raise VisionError(
                code=VisionErrorCode.INVALID_INPUT,
                message=f"is_single_image=True requer exatamente 1 fotograma, obtido {count}.",
            )
        return SiglipDedupResult(
            retained=(EmbeddedFrame(timestamp_ms=validated_ts[0], embedding=normed[0].copy()),),
            retained_indices=(0,),
            input_count=1,
            dropped_similar=0,
            dropped_cap=0,
        )

    if count == 0:
        return SiglipDedupResult(
            retained=(),
            retained_indices=(),
            input_count=0,
            dropped_similar=0,
            dropped_cap=0,
        )

    for idx in range(1, count):
        if validated_ts[idx] < validated_ts[idx - 1]:
            raise VisionError(
                code=VisionErrorCode.INVALID_INPUT,
                message=(
                    "timestamps_ms de vídeo deve estar em ordem cronológica não decrescente."
                ),
                detail=f"index={idx}, prev={validated_ts[idx - 1]}, curr={validated_ts[idx]}",
            )

    kept_indices: list[int] = [0]
    kept_vectors_f64: list[np.ndarray] = [normed[0].astype(np.float64)]
    dropped_similar = 0
    threshold = float(max_cosine_similarity)

    for idx in range(1, count):
        candidate_f64 = normed[idx].astype(np.float64)
        max_sim = max(float(np.dot(prev, candidate_f64)) for prev in kept_vectors_f64)
        if max_sim < threshold:
            kept_indices.append(idx)
            kept_vectors_f64.append(candidate_f64)
        else:
            dropped_similar += 1

    dropped_cap = 0
    if len(kept_indices) > max_vectors_per_video:
        positions = _uniform_subsample_positions(len(kept_indices), max_vectors_per_video)
        dropped_cap = len(kept_indices) - len(positions)
        kept_indices = [kept_indices[pos] for pos in positions]

    retained = tuple(
        EmbeddedFrame(timestamp_ms=validated_ts[idx], embedding=normed[idx].copy())
        for idx in kept_indices
    )
    return SiglipDedupResult(
        retained=retained,
        retained_indices=tuple(kept_indices),
        input_count=count,
        dropped_similar=dropped_similar,
        dropped_cap=dropped_cap,
    )


def _select_onnx_output_name(outputs: Sequence[Any]) -> str:
    for out in outputs:
        name = str(getattr(out, "name", ""))
        lower = name.lower()
        if "image_embed" in lower or "pooler" in lower:
            return name
    for out in outputs:
        shape = getattr(out, "shape", None)
        if isinstance(shape, (list, tuple)) and len(shape) == 2 and shape[-1] == SIGLIP_VECTOR_DIM:
            return str(out.name)
    return str(outputs[0].name)


def _resolve_onnx_input_dtype(input_type: str, default_fp16: bool) -> np.dtype[Any]:
    lower = input_type.lower()
    if "float16" in lower:
        return np.dtype(np.float16)
    if "float" in lower:
        return np.dtype(np.float32)
    return np.dtype(np.float16 if default_fp16 else np.float32)


class SiglipVisionEncoder:
    def __init__(self, config: SiglipVisionConfig) -> None:
        if (
            isinstance(config.batch_size, bool)
            or not isinstance(config.batch_size, int)
            or config.batch_size <= 0
        ):
            raise VisionError(
                code=VisionErrorCode.INVALID_INPUT,
                message=f"batch_size inválido para SiglipVisionEncoder: {config.batch_size!r}.",
            )

        model_path = config.model_path
        if not model_path.exists():
            raise VisionError(
                code=VisionErrorCode.MODEL_NOT_FOUND,
                message=f"Pesos locais do SigLIP 2 não encontrados: {model_path}",
                detail=str(model_path),
            )

        self._config = config
        self._closed = False
        self._onnx_session: Any = None
        self._onnx_input_name: str = "pixel_values"
        self._onnx_output_name: str = ""
        self._onnx_input_dtype: np.dtype[Any] = np.dtype(
            np.float16 if config.fp16 else np.float32
        )
        self._providers: list[tuple[str, dict[str, str]] | str] = []

        if not (model_path.is_file() and model_path.suffix.lower() == ".onnx"):
            raise VisionError(
                code=VisionErrorCode.INVALID_INPUT,
                message=f"Caminho de modelo SigLIP 2 deve ser um ficheiro .onnx local: {model_path}",
                detail=str(model_path),
            )

        self._load_onnx(model_path)

    @property
    def config(self) -> SiglipVisionConfig:
        return self._config

    @property
    def providers(self) -> tuple[tuple[str, dict[str, str]] | str, ...]:
        return tuple(self._providers)

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _load_onnx(self, model_path: Path) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise VisionError(
                code=VisionErrorCode.BACKEND_UNAVAILABLE,
                message="onnxruntime-gpu indisponível no ambiente para SigLIP 2.",
                detail=str(exc),
            ) from exc

        if self._config.use_cuda:
            ensure_cuda_dlls_loaded(ort)

        if self._config.use_cuda and not self._config.allow_cpu_fallback:
            available = list(ort.get_available_providers())
            if "CUDAExecutionProvider" not in available:
                raise VisionError(
                    code=VisionErrorCode.BACKEND_UNAVAILABLE,
                    message="CUDAExecutionProvider indisponível no onnxruntime para SigLIP 2.",
                    detail=f"available={available}",
                )

        providers = build_cuda_provider_list(
            use_cuda=self._config.use_cuda,
            allow_cpu_fallback=self._config.allow_cpu_fallback,
        )
        session_kwargs: dict[str, Any] = {"providers": providers}
        # vision_model_fp16.onnx falha em CPUExecutionProvider com SimplifiedLayerNormFusion (ORT_ENABLE_ALL).
        if not self._config.use_cuda:
            so_cls = getattr(ort, "SessionOptions", None)
            opt_level = getattr(getattr(ort, "GraphOptimizationLevel", None), "ORT_ENABLE_BASIC", None)
            if callable(so_cls) and opt_level is not None:
                sess_opts = so_cls()
                sess_opts.graph_optimization_level = opt_level
                session_kwargs["sess_options"] = sess_opts

        try:
            session = ort.InferenceSession(str(model_path), **session_kwargs)
        except Exception as exc:
            raise VisionError(
                code=VisionErrorCode.INFERENCE_FAILED,
                message=f"Falha ao abrir sessão ONNX do SigLIP 2: {model_path}",
                detail=str(exc),
            ) from exc

        if self._config.use_cuda and not self._config.allow_cpu_fallback:
            active_providers = list(session.get_providers())
            if "CUDAExecutionProvider" not in active_providers:
                close_fn = getattr(session, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                del session
                gc.collect()
                raise VisionError(
                    code=VisionErrorCode.BACKEND_UNAVAILABLE,
                    message=(
                        "Sessão ONNX do SigLIP 2 fez fallback silencioso para CPU sem CUDAExecutionProvider."
                    ),
                    detail=f"active_providers={active_providers}",
                )

        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if not inputs or not outputs:
            close_fn = getattr(session, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            del session
            gc.collect()
            raise VisionError(
                code=VisionErrorCode.INFERENCE_FAILED,
                message=f"Sessão ONNX do SigLIP 2 sem entradas ou saídas declaradas: {model_path}",
            )

        self._providers = providers
        self._onnx_session = session
        self._onnx_input_name = str(inputs[0].name)
        self._onnx_input_dtype = _resolve_onnx_input_dtype(
            str(getattr(inputs[0], "type", "")),
            default_fp16=self._config.fp16,
        )
        self._onnx_output_name = _select_onnx_output_name(outputs)

    def __enter__(self) -> SiglipVisionEncoder:
        if self._closed:
            raise VisionError(
                code=VisionErrorCode.SESSION_CLOSED,
                message="SiglipVisionEncoder já foi encerrado.",
            )
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def encode_frames(self, frames_rgb: Sequence[np.ndarray]) -> np.ndarray:
        if self._closed:
            raise VisionError(
                code=VisionErrorCode.SESSION_CLOSED,
                message="Não é possível gerar embeddings numa sessão SigLIP 2 já encerrada.",
            )

        total = len(frames_rgb)
        if total == 0:
            return np.empty((0, SIGLIP_VECTOR_DIM), dtype=np.float32)

        chunks: list[np.ndarray] = []
        batch_size = self._config.batch_size

        for start in range(0, total, batch_size):
            sub_frames = frames_rgb[start : start + batch_size]
            raw_out = self._run_onnx_subbatch(sub_frames)

            if raw_out.ndim == 3 and raw_out.shape[1] == 1:
                raw_out = raw_out[:, 0, :]

            normed = l2_normalize_embeddings(raw_out, expected_dim=SIGLIP_VECTOR_DIM)
            if normed.shape[0] != len(sub_frames):
                raise VisionError(
                    code=VisionErrorCode.INVALID_EMBEDDING,
                    message=(
                        f"Batch de saída SigLIP 2 ({normed.shape[0]}) difere do esperado ({len(sub_frames)})."
                    ),
                )
            chunks.append(normed)

        return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)

    def _run_onnx_subbatch(self, sub_frames: Sequence[np.ndarray]) -> np.ndarray:
        pixel_values = preprocess_siglip_frames(
            sub_frames,
            image_size=SIGLIP_IMAGE_SIZE,
            dtype=self._onnx_input_dtype,
        )
        try:
            outputs = self._onnx_session.run(
                [self._onnx_output_name],
                {self._onnx_input_name: pixel_values},
            )
        except VisionError:
            raise
        except Exception as exc:
            raise VisionError(
                code=VisionErrorCode.INFERENCE_FAILED,
                message="Erro durante inferência ONNX do SigLIP 2.",
                detail=str(exc),
            ) from exc

        if not outputs:
            raise VisionError(
                code=VisionErrorCode.INVALID_EMBEDDING,
                message="Sessão ONNX do SigLIP 2 devolveu lista de saídas vazia.",
            )
        return np.asarray(outputs[0])

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        session = self._onnx_session
        self._onnx_session = None
        close_fn = getattr(session, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
        del session
        gc.collect()
