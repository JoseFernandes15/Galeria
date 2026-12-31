from __future__ import annotations

import gc
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .decode import DecodedFrame
from .prefilter import ScoredFrame, compute_laplacian_variance
from .siglip_vision import (
    CUDA_PROVIDER_OPTIONS,
    VisionError,
    build_cuda_provider_list,
    ensure_cuda_dlls_loaded,
    l2_normalize_embeddings,
)

FACE_MODEL_PACK_NAME: str = "antelopev2"
FACE_EMBEDDING_DIM: int = 512
FACE_MIN_BOX_PX: int = 60
FACE_MIN_DET_SCORE: float = 0.70
FACE_MAX_ABS_YAW_DEG: float = 40.0
FACE_MAX_ABS_PITCH_DEG: float = 30.0
FACE_MIN_LAPLACIAN_VAR: float = 40.0
DEFAULT_FACE_DET_SIZE: tuple[int, int] = (640, 640)

_REQUIRED_ANTELOPEV2_ONNX_FILES: tuple[str, ...] = (
    "scrfd_10g_bnkps.onnx",
    "glintr100.onnx",
    "1k3d68.onnx",
)


class FaceErrorCode(StrEnum):
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    INVALID_CONFIG = "INVALID_CONFIG"
    INVALID_INPUT = "INVALID_INPUT"
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"
    INFERENCE_FAILED = "INFERENCE_FAILED"
    INVALID_EMBEDDING = "INVALID_EMBEDDING"


@dataclass(frozen=True, slots=True)
class FaceError(RuntimeError):
    code: FaceErrorCode
    message: str

    def __post_init__(self) -> None:
        RuntimeError.__init__(self, str(self))

    def __str__(self) -> str:
        return f"{self.code.value}: {self.message}"


@dataclass(frozen=True, slots=True)
class FaceDetectorConfig:
    model_root: Path
    model_name: str = FACE_MODEL_PACK_NAME
    det_size: tuple[int, int] = DEFAULT_FACE_DET_SIZE
    min_box_px: int = FACE_MIN_BOX_PX
    min_det_score: float = FACE_MIN_DET_SCORE
    max_abs_yaw_deg: float = FACE_MAX_ABS_YAW_DEG
    max_abs_pitch_deg: float = FACE_MAX_ABS_PITCH_DEG
    min_laplacian_var: float = FACE_MIN_LAPLACIAN_VAR
    require_gpu: bool = True
    cuda_device_id: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.model_root, Path):
            object.__setattr__(self, "model_root", Path(self.model_root))
        _validate_face_detector_config(self)


@dataclass(frozen=True, slots=True)
class RawFaceDetection:
    bbox: tuple[float, float, float, float]
    det_score: float
    embedding: np.ndarray
    yaw_deg: float | None
    pitch_deg: float | None
    roll_deg: float | None = None


@dataclass(frozen=True, slots=True)
class FilteredFaceDetection:
    media_id: int
    frame_ms: int
    bbox: tuple[float, float, float, float]
    det_score: float
    laplacian_var: float
    yaw_deg: float
    pitch_deg: float
    embedding: np.ndarray

    def to_bbox_json(self) -> str:
        return json.dumps([float(v) for v in self.bbox], separators=(",", ":"))

    def to_ipc_dict(
        self,
        person_id: int | None = None,
        cluster_id: int | None = None,
        *,
        suppressed_ignored: bool = False,
    ) -> dict[str, Any]:
        vec = np.asarray(self.embedding, dtype=np.float32)
        return {
            "frame_ms": int(self.frame_ms),
            "bbox": [float(v) for v in self.bbox],
            "det_score": float(self.det_score),
            "embedding_f32": vec.tolist(),
            "matched_person_id": None if person_id is None else int(person_id),
            "cluster_temp_id": None if cluster_id is None else int(cluster_id),
            "suppressed_ignored": bool(suppressed_ignored),
        }


@dataclass(frozen=True, slots=True)
class FaceFilterStats:
    total_raw: int
    kept: int
    rejected_small_box: int
    rejected_low_score: int
    rejected_blur: int
    rejected_pose: int
    rejected_invalid_embedding: int


@dataclass(frozen=True, slots=True)
class FrameFacesResult:
    media_id: int
    frame_ms: int
    detections: tuple[FilteredFaceDetection, ...]
    stats: FaceFilterStats


class FaceDetector(Protocol):
    def detect_in_frame(
        self,
        frame_rgb: np.ndarray,
        *,
        media_id: int,
        frame_ms: int,
    ) -> FrameFacesResult: ...

    def detect_in_frames(
        self,
        frames: Sequence[DecodedFrame | ScoredFrame],
        *,
        media_id: int,
    ) -> list[FrameFacesResult]: ...

    def close(self) -> None: ...

    def __enter__(self) -> FaceDetector: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...


def _validate_face_detector_config(config: FaceDetectorConfig) -> None:
    if not isinstance(config.model_name, str) or not config.model_name.strip():
        raise FaceError(
            code=FaceErrorCode.INVALID_CONFIG,
            message=f"model_name inválido para FaceDetectorConfig: {config.model_name!r}.",
        )
    if (
        not isinstance(config.det_size, tuple)
        or len(config.det_size) != 2
        or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
            for dim in config.det_size
        )
    ):
        raise FaceError(
            code=FaceErrorCode.INVALID_CONFIG,
            message=f"det_size inválido para FaceDetectorConfig: {config.det_size!r}.",
        )
    if (
        isinstance(config.min_box_px, bool)
        or not isinstance(config.min_box_px, int)
        or config.min_box_px <= 0
    ):
        raise FaceError(
            code=FaceErrorCode.INVALID_CONFIG,
            message=f"min_box_px inválido: {config.min_box_px!r}.",
        )
    if (
        isinstance(config.min_det_score, bool)
        or not isinstance(config.min_det_score, (int, float))
        or not math.isfinite(float(config.min_det_score))
        or float(config.min_det_score) < 0.0
        or float(config.min_det_score) > 1.0
    ):
        raise FaceError(
            code=FaceErrorCode.INVALID_CONFIG,
            message=f"min_det_score inválido: {config.min_det_score!r}.",
        )
    if (
        isinstance(config.max_abs_yaw_deg, bool)
        or not isinstance(config.max_abs_yaw_deg, (int, float))
        or not math.isfinite(float(config.max_abs_yaw_deg))
        or float(config.max_abs_yaw_deg) < 0.0
        or float(config.max_abs_yaw_deg) > 180.0
    ):
        raise FaceError(
            code=FaceErrorCode.INVALID_CONFIG,
            message=f"max_abs_yaw_deg inválido: {config.max_abs_yaw_deg!r}.",
        )
    if (
        isinstance(config.max_abs_pitch_deg, bool)
        or not isinstance(config.max_abs_pitch_deg, (int, float))
        or not math.isfinite(float(config.max_abs_pitch_deg))
        or float(config.max_abs_pitch_deg) < 0.0
        or float(config.max_abs_pitch_deg) > 180.0
    ):
        raise FaceError(
            code=FaceErrorCode.INVALID_CONFIG,
            message=f"max_abs_pitch_deg inválido: {config.max_abs_pitch_deg!r}.",
        )
    if (
        isinstance(config.min_laplacian_var, bool)
        or not isinstance(config.min_laplacian_var, (int, float))
        or not math.isfinite(float(config.min_laplacian_var))
        or float(config.min_laplacian_var) < 0.0
    ):
        raise FaceError(
            code=FaceErrorCode.INVALID_CONFIG,
            message=f"min_laplacian_var inválido: {config.min_laplacian_var!r}.",
        )
    if not isinstance(config.require_gpu, bool):
        raise FaceError(
            code=FaceErrorCode.INVALID_CONFIG,
            message=f"require_gpu deve ser bool, obtido {config.require_gpu!r}.",
        )
    min_device = 0 if config.require_gpu else -1
    if (
        isinstance(config.cuda_device_id, bool)
        or not isinstance(config.cuda_device_id, int)
        or config.cuda_device_id < min_device
    ):
        raise FaceError(
            code=FaceErrorCode.INVALID_CONFIG,
            message=f"cuda_device_id inválido: {config.cuda_device_id!r}.",
        )


def _validate_rgb_uint8_frame(frame_rgb: np.ndarray) -> np.ndarray:
    if not isinstance(frame_rgb, np.ndarray):
        raise FaceError(
            code=FaceErrorCode.INVALID_INPUT,
            message=f"Fotograma facial deve ser np.ndarray RGB uint8, obtido {type(frame_rgb).__name__}.",
        )
    if (
        frame_rgb.ndim != 3
        or frame_rgb.shape[2] != 3
        or frame_rgb.shape[0] <= 0
        or frame_rgb.shape[1] <= 0
        or frame_rgb.dtype != np.uint8
    ):
        raise FaceError(
            code=FaceErrorCode.INVALID_INPUT,
            message=(
                "Fotograma facial inválido: esperado (H, W, 3) uint8 não vazio, "
                f"obtido shape={frame_rgb.shape!r}, dtype={frame_rgb.dtype!r}."
            ),
        )
    return frame_rgb


def _validate_media_and_frame_ms(media_id: int, frame_ms: int) -> None:
    if isinstance(media_id, bool) or not isinstance(media_id, int):
        raise FaceError(
            code=FaceErrorCode.INVALID_INPUT,
            message=f"media_id inválido: {media_id!r}.",
        )
    if isinstance(frame_ms, bool) or not isinstance(frame_ms, int) or frame_ms < 0:
        raise FaceError(
            code=FaceErrorCode.INVALID_INPUT,
            message=f"frame_ms inválido (esperado inteiro >= 0): {frame_ms!r}.",
        )


def validate_antelopev2_model_dir(
    model_root: Path,
    model_name: str = FACE_MODEL_PACK_NAME,
) -> Path:
    if not isinstance(model_name, str) or not model_name.strip():
        raise FaceError(
            code=FaceErrorCode.INVALID_CONFIG,
            message=f"model_name inválido: {model_name!r}.",
        )

    root = Path(model_root)
    nested_dir = root / "models" / model_name

    if nested_dir.is_dir():
        target_dir = nested_dir
    elif root.is_dir():
        target_dir = root
    else:
        raise FaceError(
            code=FaceErrorCode.MODEL_NOT_FOUND,
            message=(
                f"Diretório local de pesos '{model_name}' não encontrado em "
                f"'{nested_dir}' nem em '{root}'."
            ),
        )

    missing = [
        filename
        for filename in _REQUIRED_ANTELOPEV2_ONNX_FILES
        if not (target_dir / filename).is_file()
    ]
    if missing:
        missing_str = ", ".join(missing)
        raise FaceError(
            code=FaceErrorCode.MODEL_NOT_FOUND,
            message=(
                f"Pesos ONNX obrigatórios de '{model_name}' em falta em '{target_dir}': "
                f"{missing_str}."
            ),
        )

    return target_dir


def l2_normalize_face_embedding(embedding: np.ndarray) -> np.ndarray:
    arr = np.asarray(embedding)
    if arr.ndim != 1 or arr.shape != (FACE_EMBEDDING_DIM,):
        raise FaceError(
            code=FaceErrorCode.INVALID_EMBEDDING,
            message=(
                f"Embedding facial deve ter forma ({FACE_EMBEDDING_DIM},), obtido {arr.shape!r}."
            ),
        )
    try:
        normed = l2_normalize_embeddings(
            arr.reshape(1, FACE_EMBEDDING_DIM),
            expected_dim=FACE_EMBEDDING_DIM,
        )
    except VisionError as exc:
        raise FaceError(
            code=FaceErrorCode.INVALID_EMBEDDING,
            message=exc.message,
        ) from exc
    return np.ascontiguousarray(normed[0], dtype=np.float32)


def compute_face_crop_laplacian_var(
    frame_rgb: np.ndarray,
    bbox: tuple[float, float, float, float],
) -> float:
    frame = _validate_rgb_uint8_frame(frame_rgb)
    if len(bbox) != 4 or any(
        isinstance(v, bool)
        or not isinstance(v, (int, float, np.floating, np.integer))
        or not math.isfinite(float(v))
        for v in bbox
    ):
        raise FaceError(
            code=FaceErrorCode.INVALID_INPUT,
            message=f"bbox facial inválida para cálculo de nitidez: {bbox!r}.",
        )

    x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    height, width, _ = frame.shape
    ix1 = max(0, min(width, int(math.floor(x1))))
    iy1 = max(0, min(height, int(math.floor(y1))))
    ix2 = max(0, min(width, int(math.ceil(x2))))
    iy2 = max(0, min(height, int(math.ceil(y2))))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    crop = frame[iy1:iy2, ix1:ix2]
    return float(compute_laplacian_variance(crop))


def filter_face_detections(
    raw_detections: Sequence[RawFaceDetection],
    frame_rgb: np.ndarray,
    *,
    media_id: int,
    frame_ms: int,
    config: FaceDetectorConfig,
) -> FrameFacesResult:
    frame = _validate_rgb_uint8_frame(frame_rgb)
    _validate_media_and_frame_ms(media_id, frame_ms)
    if not isinstance(config, FaceDetectorConfig):
        raise FaceError(
            code=FaceErrorCode.INVALID_CONFIG,
            message=f"config deve ser FaceDetectorConfig, obtido {type(config).__name__}.",
        )

    kept_list: list[FilteredFaceDetection] = []
    rejected_small_box = 0
    rejected_low_score = 0
    rejected_blur = 0
    rejected_pose = 0
    rejected_invalid_embedding = 0

    for raw in raw_detections:
        # 1. Dimensão mínima da caixa (>= min_box_px em largura e altura).
        bbox_raw = getattr(raw, "bbox", None)
        if (
            bbox_raw is None
            or len(bbox_raw) != 4
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float, np.floating, np.integer))
                or not math.isfinite(float(v))
                for v in bbox_raw
            )
        ):
            rejected_small_box += 1
            continue

        x1, y1, x2, y2 = (
            float(bbox_raw[0]),
            float(bbox_raw[1]),
            float(bbox_raw[2]),
            float(bbox_raw[3]),
        )
        if (x2 - x1) < config.min_box_px or (y2 - y1) < config.min_box_px:
            rejected_small_box += 1
            continue

        # 2. Confiança mínima (>= min_det_score).
        raw_score = raw.det_score
        if (
            isinstance(raw_score, bool)
            or not isinstance(raw_score, (int, float, np.floating, np.integer))
            or not math.isfinite(float(raw_score))
        ):
            rejected_low_score += 1
            continue
        det_score = float(raw_score)
        if det_score < config.min_det_score:
            rejected_low_score += 1
            continue

        # 3. Pose dentro do limite (|yaw| <= max_abs_yaw_deg e |pitch| <= max_abs_pitch_deg).
        if (
            raw.yaw_deg is None
            or raw.pitch_deg is None
            or isinstance(raw.yaw_deg, bool)
            or isinstance(raw.pitch_deg, bool)
            or not isinstance(raw.yaw_deg, (int, float, np.floating, np.integer))
            or not isinstance(raw.pitch_deg, (int, float, np.floating, np.integer))
        ):
            rejected_pose += 1
            continue
        yaw_deg = float(raw.yaw_deg)
        pitch_deg = float(raw.pitch_deg)
        if (
            not math.isfinite(yaw_deg)
            or not math.isfinite(pitch_deg)
            or abs(yaw_deg) > config.max_abs_yaw_deg
            or abs(pitch_deg) > config.max_abs_pitch_deg
        ):
            rejected_pose += 1
            continue

        # 4. Nitidez mínima do recorte facial (variância de Laplaciano >= min_laplacian_var).
        bbox_tuple = (x1, y1, x2, y2)
        lap_var = compute_face_crop_laplacian_var(frame, bbox_tuple)
        if not math.isfinite(lap_var) or lap_var < config.min_laplacian_var:
            rejected_blur += 1
            continue

        # 5. Embedding 512-d finito e L2-normalizado.
        try:
            normed_embedding = l2_normalize_face_embedding(raw.embedding)
        except FaceError:
            rejected_invalid_embedding += 1
            continue

        kept_list.append(
            FilteredFaceDetection(
                media_id=media_id,
                frame_ms=frame_ms,
                bbox=bbox_tuple,
                det_score=det_score,
                laplacian_var=lap_var,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                embedding=normed_embedding,
            )
        )

    kept_list.sort(key=lambda det: (det.frame_ms, -det.det_score, det.bbox))

    stats = FaceFilterStats(
        total_raw=len(raw_detections),
        kept=len(kept_list),
        rejected_small_box=rejected_small_box,
        rejected_low_score=rejected_low_score,
        rejected_blur=rejected_blur,
        rejected_pose=rejected_pose,
        rejected_invalid_embedding=rejected_invalid_embedding,
    )
    return FrameFacesResult(
        media_id=media_id,
        frame_ms=frame_ms,
        detections=tuple(kept_list),
        stats=stats,
    )


def _build_face_providers(
    *,
    require_gpu: bool,
    cuda_device_id: int,
) -> list[tuple[str, dict[str, str]] | str]:
    if not require_gpu and cuda_device_id < 0:
        return build_cuda_provider_list(use_cuda=False)
    providers = build_cuda_provider_list(
        use_cuda=True,
        allow_cpu_fallback=not require_gpu,
    )
    resolved: list[tuple[str, dict[str, str]] | str] = []
    for entry in providers:
        if isinstance(entry, tuple) and entry[0] == "CUDAExecutionProvider":
            opts = dict(CUDA_PROVIDER_OPTIONS)
            opts.update(entry[1])
            opts["device_id"] = str(cuda_device_id)
            resolved.append(("CUDAExecutionProvider", opts))
        else:
            resolved.append(entry)
    return resolved


def _iter_app_models(app: Any) -> list[Any]:
    if app is None:
        return []
    models: list[Any] = []
    seen_ids: set[int] = set()
    raw_models = getattr(app, "models", None)
    if isinstance(raw_models, dict):
        candidates = list(raw_models.values())
    elif isinstance(raw_models, (list, tuple, set)):
        candidates = list(raw_models)
    else:
        candidates = []

    det_model = getattr(app, "det_model", None)
    if det_model is not None:
        candidates.append(det_model)

    for model in candidates:
        if model is not None and id(model) not in seen_ids:
            seen_ids.add(id(model))
            models.append(model)
    return models


def _release_face_analysis_app(app: Any) -> None:
    if app is None:
        return
    for model in _iter_app_models(app):
        for attr in ("session", "ort_session"):
            session = getattr(model, attr, None)
            if session is not None:
                close_fn = getattr(session, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                try:
                    setattr(model, attr, None)
                except Exception:
                    pass
        model_close = getattr(model, "close", None)
        if callable(model_close):
            try:
                model_close()
            except Exception:
                pass

    raw_models = getattr(app, "models", None)
    if isinstance(raw_models, (dict, list)):
        try:
            raw_models.clear()
        except Exception:
            pass
    if hasattr(app, "det_model"):
        try:
            setattr(app, "det_model", None)
        except Exception:
            pass
    app_close = getattr(app, "close", None)
    if callable(app_close):
        try:
            app_close()
        except Exception:
            pass


def _verify_cuda_sessions_active(app: Any) -> None:
    sessions: list[Any] = []
    seen_ids: set[int] = set()
    for model in _iter_app_models(app):
        candidate = getattr(model, "session", None)
        if candidate is None:
            candidate = getattr(model, "ort_session", None)
        if candidate is None and callable(getattr(model, "get_providers", None)):
            candidate = model
        if candidate is not None and id(candidate) not in seen_ids:
            seen_ids.add(id(candidate))
            sessions.append(candidate)

    if not sessions:
        raise FaceError(
            code=FaceErrorCode.BACKEND_UNAVAILABLE,
            message=(
                "FaceAnalysis não expôs sessões ONNX em app.models para validar CUDAExecutionProvider."
            ),
        )

    for session in sessions:
        get_providers = getattr(session, "get_providers", None)
        if not callable(get_providers):
            raise FaceError(
                code=FaceErrorCode.BACKEND_UNAVAILABLE,
                message="Sessão ONNX em FaceAnalysis não suporta get_providers().",
            )
        active = list(get_providers())
        if "CUDAExecutionProvider" not in active:
            raise FaceError(
                code=FaceErrorCode.BACKEND_UNAVAILABLE,
                message=(
                    "Sessão ONNX do antelopev2 fez fallback silencioso para CPU "
                    f"sem CUDAExecutionProvider (ativos={active})."
                ),
            )


def _face_attr(face: Any, name: str) -> Any:
    val = getattr(face, name, None)
    if val is None and isinstance(face, dict):
        val = face.get(name)
    return val


def _extract_raw_face_detection(face: Any) -> RawFaceDetection:
    raw_bbox = _face_attr(face, "bbox")
    bbox: tuple[float, float, float, float]
    if raw_bbox is not None and len(raw_bbox) == 4:
        try:
            bbox = (
                float(raw_bbox[0]),
                float(raw_bbox[1]),
                float(raw_bbox[2]),
                float(raw_bbox[3]),
            )
        except (TypeError, ValueError):
            bbox = (0.0, 0.0, 0.0, 0.0)
    else:
        bbox = (0.0, 0.0, 0.0, 0.0)

    raw_score = _face_attr(face, "det_score")
    if raw_score is None or isinstance(raw_score, bool):
        det_score = float("nan")
    else:
        try:
            det_score = float(raw_score)
        except (TypeError, ValueError):
            det_score = float("nan")

    raw_emb = _face_attr(face, "normed_embedding")
    if raw_emb is None:
        raw_emb = _face_attr(face, "embedding")
    embedding = (
        np.asarray(raw_emb)
        if raw_emb is not None
        else np.empty((0,), dtype=np.float32)
    )

    yaw_deg: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None
    raw_pose = _face_attr(face, "pose")
    if raw_pose is not None:
        try:
            pose_arr = np.asarray(raw_pose, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            pose_arr = np.empty((0,), dtype=np.float64)
        if pose_arr.size >= 2:
            # Convenção do InsightFace face.pose: [pitch, yaw, roll] em graus.
            pitch_deg = float(pose_arr[0])
            yaw_deg = float(pose_arr[1])
            if pose_arr.size >= 3:
                roll_deg = float(pose_arr[2])

    return RawFaceDetection(
        bbox=bbox,
        det_score=det_score,
        embedding=embedding,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
    )


class AntelopeV2FaceDetector:
    def __init__(self, config: FaceDetectorConfig) -> None:
        if not isinstance(config, FaceDetectorConfig):
            raise FaceError(
                code=FaceErrorCode.INVALID_CONFIG,
                message=f"config deve ser FaceDetectorConfig, obtido {type(config).__name__}.",
            )

        model_dir = validate_antelopev2_model_dir(config.model_root, config.model_name)
        self._config = config
        self._model_dir = model_dir
        self._closed = False
        self._app: Any = None
        self._providers: list[tuple[str, dict[str, str]] | str] = _build_face_providers(
            require_gpu=config.require_gpu,
            cuda_device_id=config.cuda_device_id,
        )
        self._load_app(model_dir)

    @property
    def config(self) -> FaceDetectorConfig:
        return self._config

    @property
    def model_dir(self) -> Path:
        return self._model_dir

    @property
    def providers(self) -> tuple[tuple[str, dict[str, str]] | str, ...]:
        return tuple(self._providers)

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _resolve_face_analysis_args(self, model_dir: Path) -> tuple[str, Path]:
        nested = self._config.model_root / "models" / self._config.model_name
        if model_dir == nested:
            return self._config.model_name, self._config.model_root
        if (
            model_dir.name == self._config.model_name
            and model_dir.parent.name == "models"
        ):
            return self._config.model_name, model_dir.parent.parent
        # Diretório plano sem models/<name>: passar o caminho direto em name evita ensure_available/download.
        return str(model_dir), model_dir

    def _load_app(self, model_dir: Path) -> None:
        if self._config.require_gpu or self._config.cuda_device_id >= 0:
            try:
                import onnxruntime as ort
            except ImportError:
                ort = None
            if ort is not None:
                ensure_cuda_dlls_loaded(ort)

        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise FaceError(
                code=FaceErrorCode.BACKEND_UNAVAILABLE,
                message=f"insightface indisponível no ambiente: {exc}",
            ) from exc

        app_name, app_root = self._resolve_face_analysis_args(model_dir)
        app: Any = None
        try:
            app = FaceAnalysis(
                name=app_name,
                root=str(app_root),
                providers=self._providers,
            )
            app.prepare(
                ctx_id=self._config.cuda_device_id,
                det_size=self._config.det_size,
                det_thresh=float(self._config.min_det_score),
            )
            if self._config.require_gpu:
                _verify_cuda_sessions_active(app)
        except FaceError:
            _release_face_analysis_app(app)
            del app
            gc.collect()
            raise
        except Exception as exc:
            _release_face_analysis_app(app)
            del app
            gc.collect()
            raise FaceError(
                code=FaceErrorCode.INFERENCE_FAILED,
                message=f"Falha ao inicializar InsightFace '{self._config.model_name}': {exc}",
            ) from exc

        self._app = app

    def __enter__(self) -> AntelopeV2FaceDetector:
        if self._closed or self._app is None:
            raise FaceError(
                code=FaceErrorCode.INFERENCE_FAILED,
                message="AntelopeV2FaceDetector já foi encerrado.",
            )
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def detect_in_frame(
        self,
        frame_rgb: np.ndarray,
        *,
        media_id: int,
        frame_ms: int,
    ) -> FrameFacesResult:
        if self._closed or self._app is None:
            raise FaceError(
                code=FaceErrorCode.INFERENCE_FAILED,
                message="Não é possível detetar caras numa sessão antelopev2 já encerrada.",
            )

        frame = _validate_rgb_uint8_frame(frame_rgb)
        _validate_media_and_frame_ms(media_id, frame_ms)

        frame_bgr = np.ascontiguousarray(frame[:, :, ::-1])
        try:
            detected = self._app.get(frame_bgr)
        except FaceError:
            raise
        except Exception as exc:
            raise FaceError(
                code=FaceErrorCode.INFERENCE_FAILED,
                message=f"Erro durante inferência facial antelopev2 (media_id={media_id}): {exc}",
            ) from exc

        raw_detections = [
            _extract_raw_face_detection(face) for face in (detected or ())
        ]
        return filter_face_detections(
            raw_detections,
            frame,
            media_id=media_id,
            frame_ms=frame_ms,
            config=self._config,
        )

    def detect_in_frames(
        self,
        frames: Sequence[DecodedFrame | ScoredFrame],
        *,
        media_id: int,
    ) -> list[FrameFacesResult]:
        if self._closed or self._app is None:
            raise FaceError(
                code=FaceErrorCode.INFERENCE_FAILED,
                message="Não é possível detetar caras numa sessão antelopev2 já encerrada.",
            )
        if isinstance(media_id, bool) or not isinstance(media_id, int):
            raise FaceError(
                code=FaceErrorCode.INVALID_INPUT,
                message=f"media_id inválido: {media_id!r}.",
            )

        results: list[FrameFacesResult] = []
        for idx, item in enumerate(frames):
            if isinstance(item, ScoredFrame):
                decoded = item.frame
            elif isinstance(item, DecodedFrame):
                decoded = item
            else:
                raise FaceError(
                    code=FaceErrorCode.INVALID_INPUT,
                    message=(
                        f"Fotograma {idx} deve ser DecodedFrame ou ScoredFrame, "
                        f"obtido {type(item).__name__}."
                    ),
                )
            results.append(
                self.detect_in_frame(
                    decoded.rgb,
                    media_id=media_id,
                    frame_ms=decoded.timestamp_ms,
                )
            )
        return results

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        app = self._app
        self._app = None
        _release_face_analysis_app(app)
        del app
        gc.collect()
