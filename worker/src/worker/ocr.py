from __future__ import annotations

import gc
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from .siglip_vision import CUDA_PROVIDER_OPTIONS, ensure_cuda_dlls_loaded

OCR_V6_SHORT_SIDE_PX: int = 736
OCR_WHITE_PADDING_PX: int = 0
OCR_MIN_CONFIDENCE: float = 0.75
OCR_MIN_BOX_HEIGHT_PX: int = 14
OCR_MIN_ALNUM_CHARS: int = 3

OcrQuadBox = tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]


class OcrErrorCode(str, Enum):
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"
    INVALID_INPUT = "INVALID_INPUT"
    INFERENCE_FAILED = "INFERENCE_FAILED"
    SESSION_CLOSED = "SESSION_CLOSED"


@dataclass(frozen=True, slots=True)
class OcrError(Exception):
    code: OcrErrorCode
    message: str
    detail: str | None = None

    def __post_init__(self) -> None:
        Exception.__init__(self, str(self))

    def __str__(self) -> str:
        if self.detail:
            return f"{self.code.value}: {self.message} ({self.detail})"
        return f"{self.code.value}: {self.message}"


@dataclass(frozen=True, slots=True)
class OcrV6Config:
    det_model_path: Path
    rec_model_path: Path
    cls_model_path: Path | None = None
    rec_keys_path: Path | None = None
    use_cuda: bool = True
    allow_cpu_fallback: bool = False
    short_side_px: int = OCR_V6_SHORT_SIDE_PX
    white_padding_px: int = OCR_WHITE_PADDING_PX
    min_confidence: float = OCR_MIN_CONFIDENCE
    min_box_height_px: int = OCR_MIN_BOX_HEIGHT_PX
    min_alnum_chars: int = OCR_MIN_ALNUM_CHARS

    def __post_init__(self) -> None:
        if not isinstance(self.det_model_path, Path):
            object.__setattr__(self, "det_model_path", Path(self.det_model_path))
        if not isinstance(self.rec_model_path, Path):
            object.__setattr__(self, "rec_model_path", Path(self.rec_model_path))
        if self.cls_model_path is not None and not isinstance(self.cls_model_path, Path):
            object.__setattr__(self, "cls_model_path", Path(self.cls_model_path))
        if self.rec_keys_path is not None and not isinstance(self.rec_keys_path, Path):
            object.__setattr__(self, "rec_keys_path", Path(self.rec_keys_path))


@dataclass(frozen=True, slots=True)
class RawOcrDetection:
    text: str
    confidence: float
    box: OcrQuadBox


@dataclass(frozen=True, slots=True)
class FilteredOcrDetection:
    text: str
    confidence: float
    box_height_px: float
    alnum_count: int
    frame_ms: int


@dataclass(frozen=True, slots=True)
class FrameOcrResult:
    frame_ms: int
    detections: tuple[FilteredOcrDetection, ...]
    raw_count: int
    dropped_low_conf: int
    dropped_small_height: int
    dropped_short_alnum: int


class OcrEngine(Protocol):
    def detect_frame(self, frame_rgb: np.ndarray) -> Sequence[RawOcrDetection]: ...

    def close(self) -> None: ...


def resize_for_ocr_v6(
    frame_rgb: np.ndarray,
    short_side_px: int = OCR_V6_SHORT_SIDE_PX,
) -> tuple[np.ndarray, float, float]:
    if (
        isinstance(short_side_px, bool)
        or not isinstance(short_side_px, int)
        or short_side_px <= 0
    ):
        raise OcrError(
            code=OcrErrorCode.INVALID_INPUT,
            message=f"short_side_px inválido para OCR v6: {short_side_px!r}.",
        )

    if not isinstance(frame_rgb, np.ndarray):
        raise OcrError(
            code=OcrErrorCode.INVALID_INPUT,
            message="Fotograma OCR deve ser np.ndarray RGB uint8.",
            detail=f"type={type(frame_rgb).__name__}",
        )
    if (
        frame_rgb.ndim != 3
        or frame_rgb.shape[2] != 3
        or frame_rgb.shape[0] <= 0
        or frame_rgb.shape[1] <= 0
        or frame_rgb.dtype != np.uint8
    ):
        raise OcrError(
            code=OcrErrorCode.INVALID_INPUT,
            message="Fotograma OCR inválido: esperado (H, W, 3) uint8 não vazio.",
            detail=f"shape={frame_rgb.shape!r}, dtype={frame_rgb.dtype!r}",
        )

    orig_h, orig_w = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
    short_side = min(orig_h, orig_w)
    if short_side == short_side_px:
        return np.ascontiguousarray(frame_rgb), 1.0, 1.0

    ratio = float(short_side_px) / float(short_side)
    if orig_h <= orig_w:
        new_h = int(short_side_px)
        new_w = max(1, int(round(orig_w * ratio)))
    else:
        new_w = int(short_side_px)
        new_h = max(1, int(round(orig_h * ratio)))

    pil_img = Image.fromarray(np.ascontiguousarray(frame_rgb), mode="RGB")
    try:
        pil_resized = pil_img.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
        try:
            resized_rgb = np.array(pil_resized, dtype=np.uint8, copy=True)
        finally:
            pil_resized.close()
    finally:
        pil_img.close()

    scale_x = float(orig_w) / float(new_w)
    scale_y = float(orig_h) / float(new_h)
    return resized_rgb, scale_x, scale_y


def compute_box_height_px(
    box: Sequence[Sequence[float]],
    scale_y: float = 1.0,
) -> float:
    if isinstance(scale_y, bool) or not math.isfinite(float(scale_y)) or float(scale_y) <= 0.0:
        raise OcrError(
            code=OcrErrorCode.INVALID_INPUT,
            message=f"scale_y inválido para cálculo de altura de caixa OCR: {scale_y!r}.",
        )
    if len(box) < 2:
        raise OcrError(
            code=OcrErrorCode.INVALID_INPUT,
            message=f"Caixa OCR deve ter pelo menos 2 vértices, obtido {len(box)}.",
        )

    ys: list[float] = []
    for idx, pt in enumerate(box):
        if len(pt) < 2:
            raise OcrError(
                code=OcrErrorCode.INVALID_INPUT,
                message=f"Vértice {idx} da caixa OCR inválido: {pt!r}.",
            )
        y = float(pt[1])
        if not math.isfinite(y):
            raise OcrError(
                code=OcrErrorCode.INVALID_INPUT,
                message=f"Coordenada Y não finita no vértice {idx} da caixa OCR.",
            )
        ys.append(y)

    if len(ys) == 4:
        # Polígono padrão PaddleOCR/RapidOCR [TL, TR, BR, BL]: média das arestas verticais.
        vertical_mean = 0.5 * (abs(ys[3] - ys[0]) + abs(ys[2] - ys[1]))
        raw_height = vertical_mean if vertical_mean > 0.0 else (max(ys) - min(ys))
    else:
        raw_height = max(ys) - min(ys)

    return float(raw_height * float(scale_y))


def count_alnum_chars(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


def filter_ocr_detections(
    raw_detections: Sequence[RawOcrDetection],
    *,
    frame_ms: int,
    scale_y: float = 1.0,
    min_confidence: float = OCR_MIN_CONFIDENCE,
    min_box_height_px: int = OCR_MIN_BOX_HEIGHT_PX,
    min_alnum_chars: int = OCR_MIN_ALNUM_CHARS,
) -> FrameOcrResult:
    if isinstance(frame_ms, bool) or not isinstance(frame_ms, int) or frame_ms < 0:
        raise OcrError(
            code=OcrErrorCode.INVALID_INPUT,
            message=f"frame_ms inválido para filtragem OCR: {frame_ms!r}.",
        )
    if isinstance(scale_y, bool) or not math.isfinite(float(scale_y)) or float(scale_y) <= 0.0:
        raise OcrError(
            code=OcrErrorCode.INVALID_INPUT,
            message=f"scale_y inválido para filtragem OCR: {scale_y!r}.",
        )

    kept: list[FilteredOcrDetection] = []
    dropped_low_conf = 0
    dropped_small_height = 0
    dropped_short_alnum = 0
    min_conf_f = float(min_confidence)
    min_height_f = float(min_box_height_px)

    for det in raw_detections:
        conf = float(det.confidence)
        if not math.isfinite(conf) or conf < min_conf_f:
            dropped_low_conf += 1
            continue

        box_height = compute_box_height_px(det.box, scale_y=scale_y)
        if box_height < min_height_f:
            dropped_small_height += 1
            continue

        cleaned_text = " ".join(det.text.split())
        alnum_count = count_alnum_chars(cleaned_text)
        if alnum_count < min_alnum_chars:
            dropped_short_alnum += 1
            continue

        kept.append(
            FilteredOcrDetection(
                text=cleaned_text,
                confidence=conf,
                box_height_px=box_height,
                alnum_count=alnum_count,
                frame_ms=frame_ms,
            )
        )

    return FrameOcrResult(
        frame_ms=frame_ms,
        detections=tuple(kept),
        raw_count=len(raw_detections),
        dropped_low_conf=dropped_low_conf,
        dropped_small_height=dropped_small_height,
        dropped_short_alnum=dropped_short_alnum,
    )


def aggregate_ocr_text(frame_results: Sequence[FrameOcrResult]) -> str | None:
    segments: list[str] = []
    seen_normalized: set[str] = set()

    for frame_result in frame_results:
        for det in frame_result.detections:
            cleaned = " ".join(det.text.split())
            if not cleaned:
                continue
            key = cleaned.casefold()
            if key in seen_normalized:
                continue
            seen_normalized.add(key)
            segments.append(cleaned)

    if not segments:
        return None
    return "\n".join(segments)


def _validate_local_weight(path: Path, label: str) -> None:
    if not path.is_file():
        raise OcrError(
            code=OcrErrorCode.MODEL_NOT_FOUND,
            message=f"Peso ONNX PP-OCRv6 ({label}) não encontrado localmente: {path}",
            detail=str(path),
        )


def _remap_quad_box(raw_box: Any, scale_x: float, scale_y: float) -> OcrQuadBox:
    pts = list(raw_box)
    if len(pts) != 4:
        raise OcrError(
            code=OcrErrorCode.INFERENCE_FAILED,
            message=f"Polígono OCR inválido: esperados 4 vértices, obtidos {len(pts)}.",
        )
    remapped: list[tuple[float, float]] = []
    for pt in pts:
        x = float(pt[0]) * scale_x
        y = float(pt[1]) * scale_y
        if not (math.isfinite(x) and math.isfinite(y)):
            raise OcrError(
                code=OcrErrorCode.INFERENCE_FAILED,
                message="Coordenada não finita devolvida pelo RapidOCR.",
            )
        remapped.append((x, y))
    return (remapped[0], remapped[1], remapped[2], remapped[3])


def _parse_rapidocr_output(
    raw_output: Any,
    scale_x: float,
    scale_y: float,
) -> tuple[RawOcrDetection, ...]:
    if raw_output is None:
        return ()

    detections: list[RawOcrDetection] = []
    if (
        hasattr(raw_output, "boxes")
        and hasattr(raw_output, "txts")
        and hasattr(raw_output, "scores")
    ):
        boxes = raw_output.boxes
        txts = raw_output.txts
        scores = raw_output.scores
        if boxes is None or txts is None or scores is None:
            return ()
        for box, text, score in zip(boxes, txts, scores):
            detections.append(
                RawOcrDetection(
                    text=str(text),
                    confidence=float(score),
                    box=_remap_quad_box(box, scale_x, scale_y),
                )
            )
        return tuple(detections)

    entries: Any = raw_output
    if (
        isinstance(raw_output, tuple)
        and len(raw_output) == 2
        and (raw_output[0] is None or isinstance(raw_output[0], (list, tuple)))
    ):
        entries = raw_output[0]

    if not entries:
        return ()

    for entry in entries:
        box, text, score = entry
        detections.append(
            RawOcrDetection(
                text=str(text),
                confidence=float(score),
                box=_remap_quad_box(box, scale_x, scale_y),
            )
        )
    return tuple(detections)


_RAPIDOCR_SUBMODEL_ATTRS: tuple[str, ...] = (
    "text_det",
    "text_cls",
    "text_rec",
    "text_detector",
    "text_classifier",
    "text_recognizer",
)


def _eager_load_rapidocr_models(engine: Any, *, use_cls: bool) -> None:
    # RapidOCR 3.x carrega det/cls/rec de forma preguiçosa; força carregamento para validar CUDA no arranque.
    for attr, loader_name, enabled in (
        ("text_det", "_load_det_model", True),
        ("text_cls", "_load_cls_model", use_cls),
        ("text_rec", "_load_rec_model", True),
    ):
        if not enabled or getattr(engine, attr, None) is not None:
            continue
        loader = getattr(engine, loader_name, None)
        if callable(loader):
            loader()


def _iter_rapidocr_onnx_sessions(engine: Any) -> list[tuple[str, Any]]:
    sessions: list[tuple[str, Any]] = []
    seen_ids: set[int] = set()
    for attr in _RAPIDOCR_SUBMODEL_ATTRS:
        sub = getattr(engine, attr, None)
        if sub is None:
            continue
        for inner_attr in ("session", "infer"):
            inner = getattr(sub, inner_attr, None)
            if inner is None:
                continue
            nested = getattr(inner, "session", None)
            for candidate in (nested, inner):
                if candidate is not None and callable(getattr(candidate, "get_providers", None)):
                    cid = id(candidate)
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        sessions.append((attr, candidate))
                    break
    return sessions


def _close_rapidocr_engine(engine: Any) -> None:
    if engine is None:
        return
    for attr in _RAPIDOCR_SUBMODEL_ATTRS:
        sub = getattr(engine, attr, None)
        if sub is None:
            continue
        for inner_attr in ("session", "infer"):
            inner = getattr(sub, inner_attr, None)
            if inner is None:
                continue
            nested = getattr(inner, "session", None)
            nested_close = getattr(nested, "close", None)
            if callable(nested_close):
                try:
                    nested_close()
                except Exception:
                    pass
            close_fn = getattr(inner, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            if hasattr(inner, "session"):
                try:
                    setattr(inner, "session", None)
                except Exception:
                    pass
            try:
                setattr(sub, inner_attr, None)
            except Exception:
                pass
        try:
            setattr(engine, attr, None)
        except Exception:
            pass
    gc.collect()


class RapidOcrV6Engine:
    def __init__(self, config: OcrV6Config) -> None:
        if (
            isinstance(config.short_side_px, bool)
            or not isinstance(config.short_side_px, int)
            or config.short_side_px <= 0
        ):
            raise OcrError(
                code=OcrErrorCode.INVALID_INPUT,
                message=f"short_side_px inválido: {config.short_side_px!r}.",
            )
        if (
            isinstance(config.white_padding_px, bool)
            or not isinstance(config.white_padding_px, int)
            or config.white_padding_px < 0
        ):
            raise OcrError(
                code=OcrErrorCode.INVALID_INPUT,
                message=f"white_padding_px inválido: {config.white_padding_px!r}.",
            )

        _validate_local_weight(config.det_model_path, "det")
        _validate_local_weight(config.rec_model_path, "rec")
        if config.cls_model_path is not None:
            _validate_local_weight(config.cls_model_path, "cls")
        if config.rec_keys_path is not None:
            _validate_local_weight(config.rec_keys_path, "rec_keys")

        self._config = config
        self._closed = False

        if config.use_cuda:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise OcrError(
                    code=OcrErrorCode.BACKEND_UNAVAILABLE,
                    message="onnxruntime-gpu indisponível no ambiente para RapidOCR PP-OCRv6.",
                    detail=str(exc),
                ) from exc

            ensure_cuda_dlls_loaded(ort)

            if not config.allow_cpu_fallback:
                available = list(ort.get_available_providers())
                if "CUDAExecutionProvider" not in available:
                    raise OcrError(
                        code=OcrErrorCode.BACKEND_UNAVAILABLE,
                        message="CUDAExecutionProvider indisponível no onnxruntime para RapidOCR.",
                        detail=f"available={available}",
                    )

        try:
            from rapidocr import RapidOCR
        except ImportError as exc:
            raise OcrError(
                code=OcrErrorCode.BACKEND_UNAVAILABLE,
                message="Pacote rapidocr indisponível no ambiente.",
                detail=str(exc),
            ) from exc

        # Preset PP-OCRv6: lado menor a 736 px (sem segundo redimensionamento interno), sem margem branca de 50 px e arena kSameAsRequested.
        params: dict[str, object] = {
            "Global.use_det": True,
            "Global.use_cls": config.cls_model_path is not None,
            "Global.use_rec": True,
            "Global.text_score": 0.0,
            "Global.use_preprocess_img": False,
            "Global.use_vertical_padding": bool(config.white_padding_px > 0),
            "Global.min_height": 0,
            "Global.width_height_ratio": -1,
            "Det.limit_side_len": int(config.short_side_px),
            "Det.limit_type": "min",
            "Det.model_path": str(config.det_model_path),
            "Rec.model_path": str(config.rec_model_path),
            "EngineConfig.onnxruntime.use_cuda": bool(config.use_cuda),
            "EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy": (
                CUDA_PROVIDER_OPTIONS["arena_extend_strategy"]
            ),
        }
        if config.cls_model_path is not None:
            params["Cls.model_path"] = str(config.cls_model_path)
        if config.rec_keys_path is not None:
            params["Rec.rec_keys_path"] = str(config.rec_keys_path)

        try:
            engine = RapidOCR(params=params)
        except Exception as exc:
            raise OcrError(
                code=OcrErrorCode.INFERENCE_FAILED,
                message="Falha ao inicializar RapidOCR PP-OCRv6.",
                detail=str(exc),
            ) from exc

        if config.use_cuda and not config.allow_cpu_fallback:
            try:
                _eager_load_rapidocr_models(
                    engine,
                    use_cls=config.cls_model_path is not None,
                )
                sessions = _iter_rapidocr_onnx_sessions(engine)
            except Exception as exc:
                _close_rapidocr_engine(engine)
                raise OcrError(
                    code=OcrErrorCode.INFERENCE_FAILED,
                    message="Falha ao carregar sessões ONNX internas do RapidOCR PP-OCRv6.",
                    detail=str(exc),
                ) from exc

            if not sessions:
                _close_rapidocr_engine(engine)
                raise OcrError(
                    code=OcrErrorCode.BACKEND_UNAVAILABLE,
                    message=(
                        "Não foi possível validar CUDAExecutionProvider nas sessões ONNX internas do RapidOCR."
                    ),
                )

            for component_name, sess in sessions:
                active_providers = list(sess.get_providers())
                if "CUDAExecutionProvider" not in active_providers:
                    _close_rapidocr_engine(engine)
                    raise OcrError(
                        code=OcrErrorCode.BACKEND_UNAVAILABLE,
                        message=(
                            "Sessão ONNX do RapidOCR fez fallback silencioso para CPU sem CUDAExecutionProvider."
                        ),
                        detail=f"component={component_name}, active_providers={active_providers}",
                    )

        if hasattr(engine, "padding"):
            try:
                setattr(engine, "padding", int(config.white_padding_px))
            except Exception:
                pass

        self._rapidocr_params = params
        self._engine: Any = engine

    @property
    def config(self) -> OcrV6Config:
        return self._config

    @property
    def rapidocr_params(self) -> dict[str, object]:
        return dict(self._rapidocr_params)

    @property
    def is_closed(self) -> bool:
        return self._closed

    def __enter__(self) -> RapidOcrV6Engine:
        if self._closed:
            raise OcrError(
                code=OcrErrorCode.SESSION_CLOSED,
                message="RapidOcrV6Engine já foi encerrado.",
            )
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def detect_frame(self, frame_rgb: np.ndarray) -> Sequence[RawOcrDetection]:
        if self._closed:
            raise OcrError(
                code=OcrErrorCode.SESSION_CLOSED,
                message="Não é possível executar OCR numa sessão já encerrada.",
            )

        resized_rgb, scale_x, scale_y = resize_for_ocr_v6(
            frame_rgb,
            short_side_px=self._config.short_side_px,
        )
        # RapidOCR espera entradas ndarray em ordem BGR (convenção OpenCV).
        resized_bgr = np.ascontiguousarray(resized_rgb[:, :, ::-1])

        try:
            raw_output = self._engine(resized_bgr)
        except OcrError:
            raise
        except Exception as exc:
            raise OcrError(
                code=OcrErrorCode.INFERENCE_FAILED,
                message="Erro durante inferência RapidOCR PP-OCRv6.",
                detail=str(exc),
            ) from exc

        return _parse_rapidocr_output(raw_output, scale_x=scale_x, scale_y=scale_y)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        engine = self._engine
        self._engine = None
        _close_rapidocr_engine(engine)
