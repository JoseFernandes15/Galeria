from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import worker
from worker import ocr as ocr_mod
from worker import pipeline as pipeline_mod
from worker import siglip_vision as vision_mod
from worker.audio import AudioExcerptResult
from worker.decode import LONG_VIDEO_THRESHOLD_MS, DecodedFrame, DecodeError, VideoDecodeResult
from worker.ocr import (
    OCR_MIN_ALNUM_CHARS,
    OCR_MIN_BOX_HEIGHT_PX,
    OCR_MIN_CONFIDENCE,
    OCR_V6_SHORT_SIDE_PX,
    OCR_WHITE_PADDING_PX,
    FilteredOcrDetection,
    FrameOcrResult,
    OcrError,
    OcrErrorCode,
    OcrV6Config,
    RapidOcrV6Engine,
    RawOcrDetection,
    aggregate_ocr_text,
    compute_box_height_px,
    count_alnum_chars,
    filter_ocr_detections,
    resize_for_ocr_v6,
)
from worker.pipeline import (
    DEFAULT_MICRO_BATCH_SIZE,
    MAX_MICRO_BATCH_SIZE,
    MIN_MICRO_BATCH_SIZE,
    MicroBatchPipeline,
    PipelineError,
    PipelineErrorCode,
    PipelineItemInput,
    PipelineOptions,
    PipelineProgressEvent,
    VramReleaseReport,
    clamp_micro_batch_size,
    iter_micro_batches,
    release_vram,
)
from worker.siglip_vision import (
    CUDA_PROVIDER_OPTIONS,
    SIGLIP_IMAGE_SIZE,
    SIGLIP_MAX_COSINE_SIMILARITY,
    SIGLIP_MAX_VECTORS_PER_VIDEO,
    SIGLIP_MODEL_ID,
    SIGLIP_VECTOR_DIM,
    SiglipVisionConfig,
    SiglipVisionEncoder,
    VisionError,
    VisionErrorCode,
    build_cuda_provider_list,
    deduplicate_siglip_embeddings,
    l2_normalize_embeddings,
    preprocess_siglip_frames,
)

VALID_AI_STATUSES = {
    "pending",
    "skipped_long_video",
    "vision_done",
    "faces_done",
    "ocr_done",
    "completed",
    "error",
}
VALID_MUSIC_STATUSES = {
    "pending",
    "no_audio",
    "no_music",
    "signature_ready",
    "matched",
    "not_found",
    "failed_retryable",
}
VALID_WORKER_ITEM_STATUSES = {"ok", "error"}
VALID_PIPELINE_STAGES = {
    "decode_prefilter",
    "siglip_vision",
    "faces",
    "ocr",
    "audio_signature",
    "music_lookup",
    "idle",
}


def _make_sharp_rgb(height: int = 64, width: int = 72, seed: int = 0) -> np.ndarray:
    """Cria fotograma RGB uint8 nítido (Laplaciano alto) com dHashes distintos por semente."""
    yy, xx = np.indices((height, width))
    row = (yy * 8) // height
    col = (xx * 9) // width
    pattern = seed % 3
    if pattern == 0:
        base = 220 - 20 * col
    elif pattern == 1:
        base = 60 + 20 * col
    else:
        base = np.where((row + col) % 2 == 0, 210, 50)
    # Textura de média nula em cada bloco garante variância de Laplaciano >> 40 sem alterar dHash.
    texture = np.where((yy + xx) % 2 == 0, 25, -25)
    gray = np.clip(base + texture, 0, 255).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def _basis_vector(index: int, dim: int = SIGLIP_VECTOR_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[index % dim] = 1.0
    return vec


def _rect_box(x0: float, y0: float, width: float, height: float) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]:
    return (
        (x0, y0),
        (x0 + width, y0),
        (x0 + width, y0 + height),
        (x0, y0 + height),
    )


# ---------------------------------------------------------------------------
# Camada A: SigLIP 2 fp16 e Funil Nível 2
# ---------------------------------------------------------------------------


def test_preprocess_siglip_frames_shape_dtype_and_normalization() -> None:
    black = np.zeros((100, 200, 3), dtype=np.uint8)
    white = np.full((384, 384, 3), 255, dtype=np.uint8)

    batch_fp16 = preprocess_siglip_frames([black, white])
    assert batch_fp16.shape == (2, 3, SIGLIP_IMAGE_SIZE, SIGLIP_IMAGE_SIZE)
    assert batch_fp16.dtype == np.float16
    assert np.allclose(batch_fp16[0], -1.0, atol=1e-3)
    assert np.allclose(batch_fp16[1], 1.0, atol=1e-3)

    batch_fp32 = preprocess_siglip_frames([white], dtype=np.float32)
    assert batch_fp32.dtype == np.float32
    assert np.allclose(batch_fp32[0], 1.0, atol=1e-6)

    empty = preprocess_siglip_frames([])
    assert empty.shape == (0, 3, SIGLIP_IMAGE_SIZE, SIGLIP_IMAGE_SIZE)
    assert empty.dtype == np.float16

    with pytest.raises(VisionError) as exc_info:
        preprocess_siglip_frames([np.zeros((32, 32), dtype=np.uint8)])
    assert exc_info.value.code == VisionErrorCode.INVALID_INPUT

    with pytest.raises(VisionError) as exc_info_f32:
        preprocess_siglip_frames([np.zeros((32, 32, 3), dtype=np.float32)])
    assert exc_info_f32.value.code == VisionErrorCode.INVALID_INPUT


def test_l2_normalize_embeddings_valid_and_invalid() -> None:
    raw = np.zeros((2, SIGLIP_VECTOR_DIM), dtype=np.float16)
    raw[0, 0] = 3.0
    raw[0, 1] = 4.0
    raw[1, 5] = -10.0

    normed = l2_normalize_embeddings(raw)
    assert normed.shape == (2, SIGLIP_VECTOR_DIM)
    assert normed.dtype == np.float32
    norms = np.linalg.norm(normed, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    assert math.isclose(float(normed[0, 0]), 0.6, abs_tol=1e-4)
    assert math.isclose(float(normed[0, 1]), 0.8, abs_tol=1e-4)

    empty = l2_normalize_embeddings(np.empty((0, SIGLIP_VECTOR_DIM), dtype=np.float32))
    assert empty.shape == (0, SIGLIP_VECTOR_DIM)

    # Dimensão errada.
    with pytest.raises(VisionError) as bad_dim:
        l2_normalize_embeddings(np.ones((1, SIGLIP_VECTOR_DIM - 1), dtype=np.float32))
    assert bad_dim.value.code == VisionErrorCode.INVALID_EMBEDDING

    # NaN / Inf / norma zero.
    nan_vec = np.ones((1, SIGLIP_VECTOR_DIM), dtype=np.float32)
    nan_vec[0, 10] = np.nan
    with pytest.raises(VisionError) as bad_nan:
        l2_normalize_embeddings(nan_vec)
    assert bad_nan.value.code == VisionErrorCode.INVALID_EMBEDDING

    inf_vec = np.ones((1, SIGLIP_VECTOR_DIM), dtype=np.float32)
    inf_vec[0, 0] = np.inf
    with pytest.raises(VisionError) as bad_inf:
        l2_normalize_embeddings(inf_vec)
    assert bad_inf.value.code == VisionErrorCode.INVALID_EMBEDDING

    zero_vec = np.zeros((1, SIGLIP_VECTOR_DIM), dtype=np.float32)
    with pytest.raises(VisionError) as bad_zero:
        l2_normalize_embeddings(zero_vec)
    assert bad_zero.value.code == VisionErrorCode.INVALID_EMBEDDING


def test_deduplicate_siglip_single_image_and_cosine_threshold() -> None:
    v0 = _basis_vector(0)
    single = deduplicate_siglip_embeddings([0], np.stack([v0 * 5.0]), is_single_image=True)
    assert len(single.retained) == 1
    assert single.retained_indices == (0,)
    assert single.dropped_similar == 0
    assert single.dropped_cap == 0
    assert math.isclose(float(np.linalg.norm(single.retained[0].embedding)), 1.0, abs_tol=1e-4)

    # Vídeo com todos os fotogramas quase idênticos (cosseno >= 0.92) retém o 1.º fotograma.
    near_dup = np.zeros(SIGLIP_VECTOR_DIM, dtype=np.float32)
    near_dup[0] = 0.92
    near_dup[1] = math.sqrt(1.0 - 0.92**2)  # cosseno exato == 0.92 -> deve ser descartado.
    distinct = np.zeros(SIGLIP_VECTOR_DIM, dtype=np.float32)
    distinct[0] = 0.915
    distinct[2] = math.sqrt(1.0 - 0.915**2)  # cosseno 0.915 < 0.92 -> deve ser retido.

    res_all_dup = deduplicate_siglip_embeddings(
        [0, 1000, 2000],
        np.stack([v0, near_dup, v0]),
        is_single_image=False,
    )
    assert len(res_all_dup.retained) == 1
    assert res_all_dup.retained_indices == (0,)
    assert res_all_dup.dropped_similar == 2
    assert res_all_dup.dropped_cap == 0

    res_mixed = deduplicate_siglip_embeddings(
        [0, 1000, 2000, 3000],
        np.stack([v0, near_dup, distinct, distinct]),
        is_single_image=False,
    )
    assert res_mixed.retained_indices == (0, 2)
    assert [f.timestamp_ms for f in res_mixed.retained] == [0, 2000]
    assert res_mixed.dropped_similar == 2
    assert res_mixed.dropped_cap == 0

    # Timestamps fora de ordem ou negativos levantam VisionError.
    with pytest.raises(VisionError) as bad_order:
        deduplicate_siglip_embeddings([2000, 1000], np.stack([v0, distinct]), is_single_image=False)
    assert bad_order.value.code == VisionErrorCode.INVALID_INPUT

    with pytest.raises(VisionError) as bad_neg:
        deduplicate_siglip_embeddings([-1], np.stack([v0]), is_single_image=True)
    assert bad_neg.value.code == VisionErrorCode.INVALID_INPUT


def test_deduplicate_siglip_video_uniform_cap_15() -> None:
    total = 40
    timestamps = [idx * 1000 for idx in range(total)]
    vectors = np.stack([_basis_vector(idx) for idx in range(total)], axis=0)

    res = deduplicate_siglip_embeddings(timestamps, vectors, is_single_image=False)
    assert res.input_count == 40
    assert res.dropped_similar == 0
    assert res.dropped_cap == 25
    assert len(res.retained) == SIGLIP_MAX_VECTORS_PER_VIDEO == 15
    assert len(res.retained_indices) == 15
    assert res.retained_indices[0] == 0
    assert res.retained_indices[-1] == 39
    assert list(res.retained_indices) == sorted(res.retained_indices)
    assert len(set(res.retained_indices)) == 15
    assert [f.timestamp_ms for f in res.retained] == [idx * 1000 for idx in res.retained_indices]


def test_build_cuda_provider_list_and_missing_siglip_model(tmp_path: Path) -> None:
    assert CUDA_PROVIDER_OPTIONS == {"arena_extend_strategy": "kSameAsRequested"}
    assert SIGLIP_MODEL_ID == "google/siglip2-so400m-patch14-384"

    cuda_only = build_cuda_provider_list(use_cuda=True, allow_cpu_fallback=False)
    assert cuda_only == [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})]

    cuda_with_fallback = build_cuda_provider_list(use_cuda=True, allow_cpu_fallback=True)
    assert cuda_with_fallback == [
        ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}),
        "CPUExecutionProvider",
    ]
    assert build_cuda_provider_list(use_cuda=False) == ["CPUExecutionProvider"]

    missing_path = tmp_path / "does_not_exist.onnx"
    with pytest.raises(VisionError) as exc_info:
        SiglipVisionEncoder(SiglipVisionConfig(model_path=missing_path))
    assert exc_info.value.code == VisionErrorCode.MODEL_NOT_FOUND


def test_siglip_vision_encoder_onnx_provider_options_and_subbatching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_file = tmp_path / "siglip2_vision_fp16.onnx"
    model_file.write_bytes(b"fake-onnx")

    recorded: dict[str, Any] = {"providers": None, "batch_sizes": [], "input_dtypes": []}

    class _FakeNode:
        def __init__(self, name: str, typ: str, shape: list[Any]) -> None:
            self.name = name
            self.type = typ
            self.shape = shape

    class _FakeSession:
        def __init__(self, path: str, providers: list[Any]) -> None:
            recorded["path"] = path
            recorded["providers"] = providers

        def get_providers(self) -> list[str]:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_inputs(self) -> list[_FakeNode]:
            return [_FakeNode("pixel_values", "tensor(float16)", ["N", 3, 384, 384])]

        def get_outputs(self) -> list[_FakeNode]:
            return [_FakeNode("image_embeds", "tensor(float16)", ["N", SIGLIP_VECTOR_DIM])]

        def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            arr = feed["pixel_values"]
            recorded["batch_sizes"].append(arr.shape[0])
            recorded["input_dtypes"].append(arr.dtype)
            out = np.zeros((arr.shape[0], SIGLIP_VECTOR_DIM), dtype=np.float16)
            for i in range(arr.shape[0]):
                out[i, i % SIGLIP_VECTOR_DIM] = np.float16(2.0)
            return [out]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]  # type: ignore[attr-defined]
    fake_ort.InferenceSession = _FakeSession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    cfg = SiglipVisionConfig(model_path=model_file, use_cuda=True, fp16=True, batch_size=4)
    frames = [_make_sharp_rgb(48, 48, seed=i) for i in range(10)]

    with SiglipVisionEncoder(cfg) as encoder:
        assert recorded["providers"] == [
            ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})
        ]
        embeddings = encoder.encode_frames(frames)
        assert embeddings.shape == (10, SIGLIP_VECTOR_DIM)
        assert embeddings.dtype == np.float32
        assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-4)
        assert recorded["batch_sizes"] == [4, 4, 2]
        assert recorded["input_dtypes"] == [np.dtype(np.float16)] * 3

    assert encoder.is_closed
    with pytest.raises(VisionError) as closed_err:
        encoder.encode_frames(frames[:1])
    assert closed_err.value.code == VisionErrorCode.SESSION_CLOSED

    # Diretório local (antigo caminho PyTorch/HF) é rejeitado: SigLIP 2 é apenas ONNX.
    model_dir = tmp_path / "hf_checkpoint_dir"
    model_dir.mkdir()
    with pytest.raises(VisionError) as dir_err:
        SiglipVisionEncoder(SiglipVisionConfig(model_path=model_dir))
    assert dir_err.value.code == VisionErrorCode.INVALID_INPUT


def test_siglip_vision_encoder_rejects_silent_cpu_fallback_in_gpu_only_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_file = tmp_path / "siglip2_vision_fp16.onnx"
    model_file.write_bytes(b"fake-onnx")
    created_sessions: list[Any] = []

    class _FakeNode:
        def __init__(self, name: str, typ: str, shape: list[Any]) -> None:
            self.name = name
            self.type = typ
            self.shape = shape

    class _CpuFallbackSession:
        def __init__(self, path: str, providers: list[Any]) -> None:
            self.closed = False
            created_sessions.append(self)

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def get_inputs(self) -> list[_FakeNode]:
            return [_FakeNode("pixel_values", "tensor(float16)", ["N", 3, 384, 384])]

        def get_outputs(self) -> list[_FakeNode]:
            return [_FakeNode("image_embeds", "tensor(float16)", ["N", SIGLIP_VECTOR_DIM])]

        def close(self) -> None:
            self.closed = True

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]  # type: ignore[attr-defined]
    fake_ort.InferenceSession = _CpuFallbackSession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    with pytest.raises(VisionError) as exc_info:
        SiglipVisionEncoder(
            SiglipVisionConfig(model_path=model_file, use_cuda=True, allow_cpu_fallback=False)
        )
    assert exc_info.value.code == VisionErrorCode.BACKEND_UNAVAILABLE
    assert len(created_sessions) == 1
    assert created_sessions[0].closed is True

    # Com allow_cpu_fallback=True, a sessão CPU é permitida.
    with SiglipVisionEncoder(
        SiglipVisionConfig(model_path=model_file, use_cuda=True, allow_cpu_fallback=True)
    ) as fallback_encoder:
        assert not fallback_encoder.is_closed


# ---------------------------------------------------------------------------
# Camada B: RapidOCR PP-OCRv6 medium e Filtro de Falso Texto
# ---------------------------------------------------------------------------


def test_resize_for_ocr_v6_short_side_736_no_white_padding() -> None:
    assert OCR_V6_SHORT_SIDE_PX == 736
    assert OCR_WHITE_PADDING_PX == 0

    # Paisagem 1920x1080 (fundo escuro uniforme para garantir ausência de padding branco de 50 px).
    landscape = np.full((1080, 1920, 3), 25, dtype=np.uint8)
    resized, sx, sy = resize_for_ocr_v6(landscape)
    assert resized.shape[0] == 736
    assert resized.shape[1] == round(1920 * 736 / 1080)
    assert math.isclose(resized.shape[1] / resized.shape[0], 1920 / 1080, rel_tol=1e-3)
    assert math.isclose(sx * resized.shape[1], 1920.0, abs_tol=1e-6)
    assert math.isclose(sy * resized.shape[0], 1080.0, abs_tol=1e-6)
    # Sem margem branca nas extremidades.
    assert int(resized[0, 0, 0]) == 25
    assert int(resized[-1, -1, 0]) == 25

    # Retrato 1000x2000 -> largura 736, altura 1472.
    portrait = np.full((2000, 1000, 3), 40, dtype=np.uint8)
    resized_p, sx_p, sy_p = resize_for_ocr_v6(portrait)
    assert resized_p.shape == (1472, 736, 3)
    assert math.isclose(sx_p, 1000 / 736, rel_tol=1e-6)
    assert math.isclose(sy_p, 2000 / 1472, rel_tol=1e-6)

    # Remapeamento de altura da caixa com scale_y.
    box_in_resized = _rect_box(10.0, 20.0, 100.0, 10.0)
    remapped_h = compute_box_height_px(box_in_resized, scale_y=sy)
    assert math.isclose(remapped_h, 10.0 * (1080.0 / 736.0), rel_tol=1e-6)

    # Imagem já com lado menor igual a 736 mantém escalas exatas 1.0.
    exact = np.zeros((736, 900, 3), dtype=np.uint8)
    resized_e, sx_e, sy_e = resize_for_ocr_v6(exact)
    assert resized_e.shape == (736, 900, 3)
    assert sx_e == 1.0 and sy_e == 1.0

    with pytest.raises(OcrError) as bad_in:
        resize_for_ocr_v6(np.zeros((10, 10, 4), dtype=np.uint8))
    assert bad_in.value.code == OcrErrorCode.INVALID_INPUT


def test_filter_ocr_detections_exact_thresholds_and_unicode() -> None:
    assert OCR_MIN_CONFIDENCE == 0.75
    assert OCR_MIN_BOX_HEIGHT_PX == 14
    assert OCR_MIN_ALNUM_CHARS == 3
    assert count_alnum_chars("-- 12!") == 2
    assert count_alnum_chars("Olá") == 3

    raw = [
        # Rejeitada por confiança (0.749 < 0.75).
        RawOcrDetection(text="Lisboa", confidence=0.749, box=_rect_box(0, 0, 80, 20)),
        # Rejeitada por altura (13.9 < 14.0).
        RawOcrDetection(text="Porto", confidence=0.90, box=_rect_box(0, 0, 80, 13.9)),
        # Rejeitada por alfanuméricos ("-- 12!" -> 2 < 3).
        RawOcrDetection(text="-- 12!", confidence=0.95, box=_rect_box(0, 0, 80, 20)),
        # Retida exatamente no limiar (0.75, 14.0 px, 3 alfanuméricos Unicode com acento PT).
        RawOcrDetection(text="  Olá  ", confidence=0.75, box=_rect_box(0, 0, 60, 14.0)),
        # Retida com escala Y remapeada (7.0 * 2.0 == 14.0).
        RawOcrDetection(text="Ação 42", confidence=0.88, box=_rect_box(0, 0, 90, 14.0)),
    ]

    result = filter_ocr_detections(raw, frame_ms=2000)
    assert result.frame_ms == 2000
    assert result.raw_count == 5
    assert result.dropped_low_conf == 1
    assert result.dropped_small_height == 1
    assert result.dropped_short_alnum == 1
    assert [d.text for d in result.detections] == ["Olá", "Ação 42"]
    assert result.detections[0].alnum_count == 3
    assert math.isclose(result.detections[0].box_height_px, 14.0, abs_tol=1e-6)

    # Teste explícito de scale_y: 7.0 * 2.0 = 14.0 (retida), 6.9 * 2.0 = 13.8 (rejeitada).
    scaled = filter_ocr_detections(
        [
            RawOcrDetection(text="Olá", confidence=0.80, box=_rect_box(0, 0, 40, 7.0)),
            RawOcrDetection(text="Não", confidence=0.80, box=_rect_box(0, 0, 40, 6.9)),
        ],
        frame_ms=0,
        scale_y=2.0,
    )
    assert [d.text for d in scaled.detections] == ["Olá"]
    assert scaled.dropped_small_height == 1


def test_aggregate_ocr_text_deduplicates_preserving_first_order() -> None:
    f1 = FrameOcrResult(
        frame_ms=0,
        detections=(
            FilteredOcrDetection("Café   Central", 0.91, 22.0, 11, 0),
            FilteredOcrDetection("Lisboa 2026", 0.85, 18.0, 10, 0),
        ),
        raw_count=2,
        dropped_low_conf=0,
        dropped_small_height=0,
        dropped_short_alnum=0,
    )
    f2 = FrameOcrResult(
        frame_ms=1000,
        detections=(
            FilteredOcrDetection("café central", 0.95, 21.0, 11, 1000),
            FilteredOcrDetection("Praia da Rocha", 0.88, 19.0, 12, 1000),
        ),
        raw_count=2,
        dropped_low_conf=0,
        dropped_small_height=0,
        dropped_short_alnum=0,
    )
    assert aggregate_ocr_text([f1, f2]) == "Café Central\nLisboa 2026\nPraia da Rocha"

    empty_frame = FrameOcrResult(0, (), 0, 0, 0, 0)
    assert aggregate_ocr_text([empty_frame]) is None
    assert aggregate_ocr_text([]) is None


def test_rapidocr_v6_missing_weights_and_engine_preset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    det_path = tmp_path / "ppocrv6_det.onnx"
    rec_path = tmp_path / "ppocrv6_rec.onnx"
    missing_cls = tmp_path / "missing_cls.onnx"

    # Pesos em falta falham imediatamente com MODEL_NOT_FOUND (sem download).
    with pytest.raises(OcrError) as err_det:
        RapidOcrV6Engine(OcrV6Config(det_model_path=det_path, rec_model_path=rec_path))
    assert err_det.value.code == OcrErrorCode.MODEL_NOT_FOUND

    det_path.write_bytes(b"det-v6")
    with pytest.raises(OcrError) as err_rec:
        RapidOcrV6Engine(OcrV6Config(det_model_path=det_path, rec_model_path=rec_path))
    assert err_rec.value.code == OcrErrorCode.MODEL_NOT_FOUND

    rec_path.write_bytes(b"rec-v6")
    with pytest.raises(OcrError) as err_cls:
        RapidOcrV6Engine(
            OcrV6Config(
                det_model_path=det_path,
                rec_model_path=rec_path,
                cls_model_path=missing_cls,
            )
        )
    assert err_cls.value.code == OcrErrorCode.MODEL_NOT_FOUND

    # Mock RapidOCR + onnxruntime para validar preset v6, BGR e remapeamento de caixas.
    captured: dict[str, Any] = {}

    class _FakeOcrOutput:
        def __init__(self, boxes: Any, txts: Any, scores: Any) -> None:
            self.boxes = boxes
            self.txts = txts
            self.scores = scores

    class _FakeInnerOrtSession:
        def __init__(self, providers: list[str]) -> None:
            self._providers = providers
            self.closed = False

        def get_providers(self) -> list[str]:
            return list(self._providers)

        def close(self) -> None:
            self.closed = True

    class _FakeSubSession:
        def __init__(self, providers: list[str] | None = None) -> None:
            self.closed = False
            self.session = _FakeInnerOrtSession(
                providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
            )

        def close(self) -> None:
            self.closed = True

    class _FakeRapidOCR:
        def __init__(self, params: dict[str, Any]) -> None:
            captured["params"] = dict(params)
            self.padding = 50
            self.text_det = types.SimpleNamespace(session=_FakeSubSession())
            self.text_rec = types.SimpleNamespace(session=_FakeSubSession())
            captured["det_sub"] = self.text_det.session
            captured["rec_sub"] = self.text_rec.session

        def __call__(self, img_bgr: np.ndarray) -> _FakeOcrOutput:
            captured["input_shape"] = img_bgr.shape
            captured["pixel_0_0"] = tuple(int(v) for v in img_bgr[0, 0])
            return _FakeOcrOutput(
                boxes=[_rect_box(10.0, 20.0, 50.0, 10.0)],
                txts=["Olá"],
                scores=[0.91],
            )

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]  # type: ignore[attr-defined]
    fake_rapidocr = types.ModuleType("rapidocr")
    fake_rapidocr.RapidOCR = _FakeRapidOCR  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "rapidocr", fake_rapidocr)

    # Imagem 1472x2944 (escala exata 2.0 ao reduzir lado menor para 736 px).
    rgb_img = np.zeros((1472, 2944, 3), dtype=np.uint8)
    rgb_img[:, :, 0] = 10  # R
    rgb_img[:, :, 1] = 20  # G
    rgb_img[:, :, 2] = 30  # B

    with RapidOcrV6Engine(OcrV6Config(det_model_path=det_path, rec_model_path=rec_path)) as engine:
        params = captured["params"]
        assert params["Det.model_path"] == str(det_path)
        assert params["Rec.model_path"] == str(rec_path)
        assert params["Det.limit_side_len"] == 736
        assert params["Det.limit_type"] == "min"
        assert params["Global.use_preprocess_img"] is False
        assert params["Global.use_vertical_padding"] is False
        assert params["Global.min_height"] == 0
        assert params["Global.width_height_ratio"] == -1
        assert params["EngineConfig.onnxruntime.use_cuda"] is True
        assert (
            params["EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy"]
            == "kSameAsRequested"
        )
        assert not hasattr(engine, "_providers")

        dets = engine.detect_frame(rgb_img)
        assert captured["input_shape"] == (736, 1472, 3)
        # RGB (10, 20, 30) -> BGR (30, 20, 10).
        assert captured["pixel_0_0"] == (30, 20, 10)
        assert len(dets) == 1
        assert dets[0].text == "Olá"
        # Caixa de altura 10 px na imagem reduzida 2x -> 20 px nas coordenadas originais.
        assert math.isclose(compute_box_height_px(dets[0].box, scale_y=1.0), 20.0, abs_tol=1e-4)

    assert engine.is_closed
    assert captured["det_sub"].closed is True
    assert captured["rec_sub"].closed is True
    with pytest.raises(OcrError) as closed_err:
        engine.detect_frame(rgb_img)
    assert closed_err.value.code == OcrErrorCode.SESSION_CLOSED


def test_rapidocr_v6_rejects_silent_cpu_fallback_and_closes_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    det_path = tmp_path / "ppocrv6_det.onnx"
    rec_path = tmp_path / "ppocrv6_rec.onnx"
    det_path.write_bytes(b"det-v6")
    rec_path.write_bytes(b"rec-v6")

    created: dict[str, Any] = {}

    class _FakeOrtSession:
        def __init__(self, providers: list[str]) -> None:
            self._providers = providers
            self.closed = False

        def get_providers(self) -> list[str]:
            return list(self._providers)

        def close(self) -> None:
            self.closed = True

    class _FakeWrapper:
        def __init__(self, providers: list[str]) -> None:
            self.closed = False
            self.session = _FakeOrtSession(providers)

        def close(self) -> None:
            self.closed = True

    class _LazyFallbackRapidOCR:
        def __init__(self, params: dict[str, Any]) -> None:
            self.text_det: Any = None
            self.text_rec: Any = None

        def _load_det_model(self) -> Any:
            det = types.SimpleNamespace(session=_FakeWrapper(["CUDAExecutionProvider"]))
            self.text_det = det
            created["det"] = det.session
            return det

        def _load_rec_model(self) -> Any:
            # Simula fallback silencioso apenas na sessão rec.
            rec = types.SimpleNamespace(session=_FakeWrapper(["CPUExecutionProvider"]))
            self.text_rec = rec
            created["rec"] = rec.session
            return rec

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]  # type: ignore[attr-defined]
    fake_rapidocr = types.ModuleType("rapidocr")
    fake_rapidocr.RapidOCR = _LazyFallbackRapidOCR  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "rapidocr", fake_rapidocr)

    with pytest.raises(OcrError) as exc_info:
        RapidOcrV6Engine(
            OcrV6Config(
                det_model_path=det_path,
                rec_model_path=rec_path,
                use_cuda=True,
                allow_cpu_fallback=False,
            )
        )
    assert exc_info.value.code == OcrErrorCode.BACKEND_UNAVAILABLE
    assert created["det"].closed is True
    assert created["rec"].closed is True

    # Em modo allow_cpu_fallback=True, não levanta erro.
    with RapidOcrV6Engine(
        OcrV6Config(
            det_model_path=det_path,
            rec_model_path=rec_path,
            use_cuda=True,
            allow_cpu_fallback=True,
        )
    ) as fallback_engine:
        assert not fallback_engine.is_closed


# ---------------------------------------------------------------------------
# Camada C: Orquestrador de Micro-lotes, Gestão Estrita de VRAM e IPC
# ---------------------------------------------------------------------------


def test_clamp_and_iter_micro_batches() -> None:
    assert MIN_MICRO_BATCH_SIZE == 32
    assert MAX_MICRO_BATCH_SIZE == 64
    assert DEFAULT_MICRO_BATCH_SIZE == 48

    assert clamp_micro_batch_size(1) == 32
    assert clamp_micro_batch_size(32) == 32
    assert clamp_micro_batch_size(48) == 48
    assert clamp_micro_batch_size(64) == 64
    assert clamp_micro_batch_size(256) == 64

    with pytest.raises(PipelineError) as bad_type:
        clamp_micro_batch_size(True)  # type: ignore[arg-type]
    assert bad_type.value.code == PipelineErrorCode.INVALID_BATCH_CONFIG

    items = [
        PipelineItemInput(media_id=i, abs_path=Path(f"img_{i}.jpg"), media_type="image")
        for i in range(70)
    ]
    batches_32 = list(iter_micro_batches(items, batch_size=10))
    assert [len(b) for _, b in batches_32] == [32, 32, 6]

    batches_64 = list(iter_micro_batches(items, batch_size=99))
    assert [len(b) for _, b in batches_64] == [64, 6]

    assert list(iter_micro_batches([])) == []

    # Job vazio não carrega nenhum modelo GPU.
    called = False

    def _never() -> Any:
        nonlocal called
        called = True
        raise AssertionError("Não deve instanciar modelos para lista vazia.")

    empty_job = MicroBatchPipeline(vision_factory=_never, ocr_factory=_never).run_job([])
    assert empty_job.batches == ()
    assert empty_job.paused is False
    assert empty_job.remaining_items == ()
    assert called is False


def test_pipeline_strict_phase_order_max_one_gpu_model_in_vram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline: list[str] = []
    active_models = 0
    max_concurrent = 0
    ocr_frame_counts: list[int] = []

    frame_a = DecodedFrame(timestamp_ms=0, rgb=_make_sharp_rgb(seed=1), width=72, height=64)
    frame_b = DecodedFrame(timestamp_ms=1000, rgb=_make_sharp_rgb(seed=2), width=72, height=64)
    frame_c = DecodedFrame(timestamp_ms=2000, rgb=_make_sharp_rgb(seed=3), width=72, height=64)

    monkeypatch.setattr(pipeline_mod, "decode_image_in_ram", lambda _p: frame_a)
    monkeypatch.setattr(
        pipeline_mod,
        "decode_video_frames_in_ram",
        lambda _p, duration_ms=None, config=None: VideoDecodeResult(
            status="ok",
            backend="cpu",
            duration_ms=10_000,
            frames=(frame_a, frame_b, frame_c),
        ),
    )

    real_release = pipeline_mod.release_vram

    def _tracked_release(resources: Any = ()) -> VramReleaseReport:
        report = real_release(resources)
        timeline.append("release_vram")
        return report

    monkeypatch.setattr(pipeline_mod, "release_vram", _tracked_release)

    class _FakeVision:
        def __init__(self) -> None:
            nonlocal active_models, max_concurrent
            active_models += 1
            max_concurrent = max(max_concurrent, active_models)
            timeline.append("vision.open")
            self._closed = False

        def encode_frames(self, frames_rgb: Any) -> np.ndarray:
            timeline.append("vision.encode")
            # 1 frame da imagem + 3 frames do vídeo (2.º frame do vídeo é duplicado do 1.º).
            assert len(frames_rgb) == 4
            return np.stack(
                [
                    _basis_vector(0),  # imagem
                    _basis_vector(1),  # vídeo t=0
                    _basis_vector(1),  # vídeo t=1000 (cosseno 1.0 >= 0.92 -> descartado)
                    _basis_vector(2),  # vídeo t=2000 (distinto -> retido)
                ],
                axis=0,
            )

        def close(self) -> None:
            nonlocal active_models
            if not self._closed:
                self._closed = True
                active_models -= 1
                timeline.append("vision.close")

    class _FakeOcr:
        def __init__(self) -> None:
            nonlocal active_models, max_concurrent
            assert active_models == 0, "SigLIP 2 ainda ativo em VRAM ao abrir RapidOCR!"
            active_models += 1
            max_concurrent = max(max_concurrent, active_models)
            timeline.append("ocr.open")
            self._closed = False

        def detect_frame(self, frame_rgb: np.ndarray) -> list[RawOcrDetection]:
            timeline.append("ocr.detect")
            ocr_frame_counts.append(1)
            return [RawOcrDetection("Lisboa", 0.92, _rect_box(0, 0, 80, 20))]

        def close(self) -> None:
            nonlocal active_models
            if not self._closed:
                self._closed = True
                active_models -= 1
                timeline.append("ocr.close")

    progress_events: list[PipelineProgressEvent] = []
    pipe = MicroBatchPipeline(vision_factory=_FakeVision, ocr_factory=_FakeOcr)
    items = [
        PipelineItemInput(media_id=101, abs_path=Path("a.jpg"), media_type="image"),
        PipelineItemInput(media_id=102, abs_path=Path("b.mp4"), media_type="video", duration_ms=10_000),
    ]

    result = pipe.process_micro_batch(items, on_progress=progress_events.append)

    assert max_concurrent == 1
    assert active_models == 0
    assert timeline == [
        "vision.open",
        "vision.encode",
        "vision.close",
        "release_vram",
        "ocr.open",
        "ocr.detect",  # imagem (1 fotograma)
        "ocr.detect",  # vídeo t=0
        "ocr.detect",  # vídeo t=2000 (t=1000 foi descartado antes do OCR)
        "ocr.close",
        "release_vram",
    ]
    assert len(ocr_frame_counts) == 3
    assert result.processed_count == 2
    assert result.error_count == 0
    assert result.skipped_long_video_count == 0
    assert len(result.vram_releases) == 2

    img_res, vid_res = result.items
    assert img_res.ai_status == "ocr_done"
    assert img_res.music_status == "no_audio"
    assert len(img_res.frames) == 1
    assert img_res.ocr_text == "Lisboa"

    assert vid_res.ai_status == "ocr_done"
    assert vid_res.music_status == "pending"
    assert [f.timestamp_ms for f in vid_res.frames] == [0, 2000]
    assert vid_res.ocr_text == "Lisboa"

    stages_seen = {ev.stage for ev in progress_events}
    assert stages_seen == {"decode_prefilter", "siglip_vision", "ocr"}
    assert stages_seen.issubset(VALID_PIPELINE_STAGES)


def test_pipeline_releases_vram_on_vision_and_ocr_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = DecodedFrame(timestamp_ms=0, rgb=_make_sharp_rgb(seed=5), width=72, height=64)
    monkeypatch.setattr(pipeline_mod, "decode_image_in_ram", lambda _p: frame)

    events: list[str] = []
    real_release = pipeline_mod.release_vram

    def _tracked_release(resources: Any = ()) -> VramReleaseReport:
        report = real_release(resources)
        events.append("release_vram")
        return report

    monkeypatch.setattr(pipeline_mod, "release_vram", _tracked_release)

    # 1. Exceção durante SigLIP 2 fecha sessão e liberta VRAM; OCR nunca abre.
    class _FailingVision:
        def encode_frames(self, frames_rgb: Any) -> np.ndarray:
            events.append("vision.encode")
            raise RuntimeError("CUDA OOM simulado")

        def close(self) -> None:
            events.append("vision.close")

    ocr_opened = False

    def _ocr_should_not_open() -> Any:
        nonlocal ocr_opened
        ocr_opened = True
        raise AssertionError("OCR não deve abrir após falha na fase SigLIP 2.")

    item = PipelineItemInput(media_id=1, abs_path=Path("x.jpg"), media_type="image")
    pipe_fail_vision = MicroBatchPipeline(
        vision_factory=_FailingVision,
        ocr_factory=_ocr_should_not_open,
    )
    with pytest.raises(PipelineError) as vision_exc:
        pipe_fail_vision.process_micro_batch([item])
    assert vision_exc.value.code == PipelineErrorCode.STAGE_FAILED
    assert ocr_opened is False
    assert events == ["vision.encode", "vision.close", "release_vram"]

    # 2. Falha no item durante RapidOCR isola o erro no item e ainda fecha sessão OCR e liberta VRAM.
    events.clear()

    class _OkVision:
        def encode_frames(self, frames_rgb: Any) -> np.ndarray:
            return np.stack([_basis_vector(0) for _ in frames_rgb], axis=0)

        def close(self) -> None:
            events.append("vision.close")

    class _FailingOcr:
        def detect_frame(self, frame_rgb: np.ndarray) -> list[RawOcrDetection]:
            events.append("ocr.detect")
            raise RuntimeError("Falha OCR simulada")

        def close(self) -> None:
            events.append("ocr.close")

    pipe_fail_ocr = MicroBatchPipeline(vision_factory=_OkVision, ocr_factory=_FailingOcr)
    ocr_res = pipe_fail_ocr.process_micro_batch([item])
    assert ocr_res.error_count == 1
    assert ocr_res.items[0].status == "error"
    assert ocr_res.items[0].ai_status == "error"
    assert ocr_res.items[0].error_reason == "Falha OCR simulada"
    assert events == ["vision.close", "release_vram", "ocr.detect", "ocr.close", "release_vram"]

    # 3. Exceção ao nível da fase OCR (ex.: callback on_progress) fecha sessão OCR e liberta VRAM.
    events.clear()

    def _boom_on_ocr_progress(ev: PipelineProgressEvent) -> None:
        if ev.stage == "ocr":
            raise RuntimeError("Callback OCR falhou")

    with pytest.raises(PipelineError) as ocr_stage_exc:
        pipe_fail_ocr.process_micro_batch([item], on_progress=_boom_on_ocr_progress)
    assert ocr_stage_exc.value.code == PipelineErrorCode.STAGE_FAILED
    assert events == ["vision.close", "release_vram", "ocr.close", "release_vram"]


def test_pipeline_isolates_item_errors_in_phase2_siglip_and_phase3_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_a = DecodedFrame(timestamp_ms=0, rgb=_make_sharp_rgb(seed=1), width=72, height=64)
    good_b = DecodedFrame(timestamp_ms=0, rgb=_make_sharp_rgb(seed=2), width=72, height=64)
    # Marca o item que vai falhar na Fase 3 através do valor de píxel [0, 0, 0] == 77.
    ocr_fail_rgb = _make_sharp_rgb(seed=3)
    ocr_fail_rgb[0, 0, 0] = 77
    ocr_fail_frame = DecodedFrame(timestamp_ms=0, rgb=ocr_fail_rgb, width=72, height=64)
    # Fotograma inválido (shape 2D) para falhar na preparação da Fase 2.
    bad_prep_frame = DecodedFrame(
        timestamp_ms=0,
        rgb=np.zeros((32, 32), dtype=np.uint8),
        width=32,
        height=32,
    )
    # Timestamp negativo força erro na deduplicação da Fase 2.
    bad_dedup_frame = DecodedFrame(
        timestamp_ms=-5,
        rgb=_make_sharp_rgb(seed=4),
        width=72,
        height=64,
    )

    def _fake_decode_image(path: Path) -> DecodedFrame:
        mapping = {
            "ok_1.jpg": good_a,
            "bad_prep.jpg": bad_prep_frame,
            "bad_dedup.jpg": bad_dedup_frame,
            "bad_ocr.jpg": ocr_fail_frame,
            "ok_2.jpg": good_b,
        }
        return mapping[path.name]

    def _passthrough_prefilter(
        frames: Any,
        *,
        config: Any = None,
        is_single_image: bool = False,
    ) -> Any:
        scored = tuple(
            types.SimpleNamespace(frame=f, laplacian_var=100.0, dhash64=123) for f in frames
        )
        return types.SimpleNamespace(kept_frames=scored, primary_dhash64=123)

    monkeypatch.setattr(pipeline_mod, "decode_image_in_ram", _fake_decode_image)
    monkeypatch.setattr(pipeline_mod, "prefilter_frames", _passthrough_prefilter)

    class _StubVision:
        def encode_frames(self, frames_rgb: Any) -> np.ndarray:
            return np.stack([_basis_vector(i) for i in range(len(frames_rgb))], axis=0)

        def close(self) -> None:
            pass

    class _SelectiveFailOcr:
        def detect_frame(self, frame_rgb: np.ndarray) -> list[RawOcrDetection]:
            if int(frame_rgb[0, 0, 0]) == 77:
                raise RuntimeError("OCR falhou apenas neste ficheiro")
            return [RawOcrDetection("Aveiro", 0.94, _rect_box(0, 0, 60, 20))]

        def close(self) -> None:
            pass

    items = [
        PipelineItemInput(media_id=1, abs_path=Path("ok_1.jpg"), media_type="image"),
        PipelineItemInput(media_id=2, abs_path=Path("bad_prep.jpg"), media_type="image"),
        PipelineItemInput(media_id=3, abs_path=Path("bad_dedup.jpg"), media_type="image"),
        PipelineItemInput(media_id=4, abs_path=Path("bad_ocr.jpg"), media_type="image"),
        PipelineItemInput(media_id=5, abs_path=Path("ok_2.jpg"), media_type="image"),
    ]

    res = MicroBatchPipeline(
        vision_factory=_StubVision,
        ocr_factory=_SelectiveFailOcr,
    ).process_micro_batch(items)

    assert res.processed_count == 2
    assert res.error_count == 3
    by_id = {it.media_id: it for it in res.items}

    for ok_id in (1, 5):
        assert by_id[ok_id].status == "ok"
        assert by_id[ok_id].ai_status == "ocr_done"
        assert by_id[ok_id].error_reason is None
        assert len(by_id[ok_id].frames) == 1
        assert by_id[ok_id].ocr_text == "Aveiro"

    for bad_phase2_id in (2, 3):
        assert by_id[bad_phase2_id].status == "error"
        assert by_id[bad_phase2_id].ai_status == "error"
        assert by_id[bad_phase2_id].error_reason
        assert by_id[bad_phase2_id].frames == ()
        assert by_id[bad_phase2_id].ocr_text is None

    assert by_id[4].status == "error"
    assert by_id[4].ai_status == "error"
    assert by_id[4].error_reason == "OCR falhou apenas neste ficheiro"
    assert by_id[4].ocr_text is None


def test_pipeline_long_videos_skipped_without_instantiating_gpu_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gpu_instantiated = False

    def _forbid_gpu() -> Any:
        nonlocal gpu_instantiated
        gpu_instantiated = True
        raise AssertionError("Modelos GPU não podem ser carregados para lote só de vídeos >= 15 min.")

    # Vídeo sem duration_ms prévia: decode_video_frames_in_ram devolve status literal "skipped_long_video".
    monkeypatch.setattr(
        pipeline_mod,
        "decode_video_frames_in_ram",
        lambda _p, duration_ms=None, config=None: VideoDecodeResult(
            status="skipped_long_video",
            backend="skipped",
            duration_ms=LONG_VIDEO_THRESHOLD_MS + 5_000,
            frames=(),
        ),
    )

    items = [
        PipelineItemInput(
            media_id=10,
            abs_path=Path("long_known.mp4"),
            media_type="video",
            duration_ms=LONG_VIDEO_THRESHOLD_MS,
        ),
        PipelineItemInput(
            media_id=11,
            abs_path=Path("long_probed.mp4"),
            media_type="video",
            duration_ms=None,
        ),
    ]

    pipe = MicroBatchPipeline(vision_factory=_forbid_gpu, ocr_factory=_forbid_gpu)
    res = pipe.process_micro_batch(items)

    assert gpu_instantiated is False
    assert res.skipped_long_video_count == 2
    assert res.processed_count == 0
    assert res.error_count == 0
    assert res.vram_releases == ()
    for item_res in res.items:
        assert item_res.status == "ok"
        assert item_res.skipped_long_video is True
        assert item_res.ai_status == "skipped_long_video"
        assert item_res.music_status == "no_audio"
        assert item_res.frames == ()
        assert item_res.ocr_text is None


def test_pipeline_isolates_corrupt_unreadable_and_run_ai_false_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_frame = DecodedFrame(timestamp_ms=0, rgb=_make_sharp_rgb(seed=7), width=72, height=64)

    def _fake_decode_image(path: Path) -> DecodedFrame:
        name = path.name
        if name == "corrupt.jpg":
            raise DecodeError(code="INVALID_MEDIA", message="JPEG corrompido")
        if name == "denied.jpg":
            raise DecodeError(code="PERMISSION_DENIED", message="Sem permissão de leitura")
        return good_frame

    monkeypatch.setattr(pipeline_mod, "decode_image_in_ram", _fake_decode_image)

    class _SimpleVision:
        def encode_frames(self, frames_rgb: Any) -> np.ndarray:
            return np.stack([_basis_vector(i) for i in range(len(frames_rgb))], axis=0)

        def close(self) -> None:
            pass

    class _SimpleOcr:
        def detect_frame(self, frame_rgb: np.ndarray) -> list[RawOcrDetection]:
            return [RawOcrDetection("Faro", 0.90, _rect_box(0, 0, 50, 18))]

        def close(self) -> None:
            pass

    items = [
        PipelineItemInput(media_id=1, abs_path=Path("good.jpg"), media_type="image"),
        PipelineItemInput(media_id=2, abs_path=Path("corrupt.jpg"), media_type="image"),
        PipelineItemInput(media_id=3, abs_path=Path("denied.jpg"), media_type="image"),
        PipelineItemInput(
            media_id=4,
            abs_path=Path("skip_ai.jpg"),
            media_type="image",
            run_ai=False,
        ),
    ]

    res = MicroBatchPipeline(vision_factory=_SimpleVision, ocr_factory=_SimpleOcr).process_micro_batch(
        items
    )
    assert res.processed_count == 2  # good.jpg + skip_ai.jpg
    assert res.error_count == 2
    assert res.skipped_long_video_count == 0

    by_id = {it.media_id: it for it in res.items}
    assert by_id[1].status == "ok"
    assert by_id[1].ai_status == "ocr_done"
    assert by_id[1].dhash64 is not None
    assert -(1 << 63) <= by_id[1].dhash64 <= (1 << 63) - 1
    assert len(by_id[1].frames) == 1
    assert by_id[1].ocr_text == "Faro"

    for bad_id in (2, 3):
        assert by_id[bad_id].status == "error"
        assert by_id[bad_id].ai_status == "error"
        assert by_id[bad_id].error_reason is not None and len(by_id[bad_id].error_reason) > 0
        assert by_id[bad_id].frames == ()
        assert by_id[bad_id].ocr_text is None

    assert by_id[4].status == "ok"
    assert by_id[4].ai_status == "pending"
    assert by_id[4].music_status == "no_audio"
    assert by_id[4].frames == ()
    assert by_id[4].ocr_text is None


def test_pipeline_audio_status_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = DecodedFrame(timestamp_ms=0, rgb=_make_sharp_rgb(seed=9), width=72, height=64)
    monkeypatch.setattr(
        pipeline_mod,
        "decode_video_frames_in_ram",
        lambda _p, duration_ms=None, config=None: VideoDecodeResult(
            status="ok",
            backend="cpu",
            duration_ms=15_000,
            frames=(frame,),
        ),
    )

    def _fake_audio(path: Path, duration_ms: int | None = None, config: Any = None) -> AudioExcerptResult:
        if path.name == "mute.mp4":
            return AudioExcerptResult("no_audio", b"", 16000, 1, 0, 0, None, False)
        if path.name == "silent.mp4":
            return AudioExcerptResult("silent", b"", 16000, 1, 0, 0, -60.0, True)
        return AudioExcerptResult("ok", b"\x00\x01" * 100, 16000, 1, 5000, 12000, -14.0, False)

    monkeypatch.setattr(pipeline_mod, "extract_audio_excerpt_in_ram", _fake_audio)

    class _StubVision:
        def encode_frames(self, frames_rgb: Any) -> np.ndarray:
            return np.stack([_basis_vector(0) for _ in frames_rgb], axis=0)

        def close(self) -> None:
            pass

    opts = PipelineOptions(run_siglip=True, run_ocr=False, extract_audio=True)
    pipe = MicroBatchPipeline(vision_factory=_StubVision, options=opts)
    res = pipe.process_micro_batch(
        [
            PipelineItemInput(1, Path("mute.mp4"), "video", duration_ms=15_000),
            PipelineItemInput(2, Path("silent.mp4"), "video", duration_ms=15_000),
            PipelineItemInput(3, Path("music.mp4"), "video", duration_ms=15_000),
        ]
    )
    by_id = {it.media_id: it for it in res.items}
    assert by_id[1].music_status == "no_audio"
    assert by_id[2].music_status == "no_music"
    assert by_id[3].music_status == "pending"
    assert by_id[1].ai_status == "vision_done"
    assert by_id[3].audio_excerpt is not None and by_id[3].audio_excerpt.status == "ok"


def test_pipeline_pause_at_micro_batch_boundary_70_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = DecodedFrame(timestamp_ms=0, rgb=_make_sharp_rgb(seed=3), width=72, height=64)
    monkeypatch.setattr(pipeline_mod, "decode_image_in_ram", lambda _p: frame)

    class _FastVision:
        def encode_frames(self, frames_rgb: Any) -> np.ndarray:
            return np.stack([_basis_vector(0) for _ in frames_rgb], axis=0)

        def close(self) -> None:
            pass

    class _FastOcr:
        def detect_frame(self, frame_rgb: np.ndarray) -> list[RawOcrDetection]:
            return []

        def close(self) -> None:
            pass

    items = [
        PipelineItemInput(media_id=i + 1, abs_path=Path(f"f_{i + 1}.jpg"), media_type="image")
        for i in range(70)
    ]

    completed_batches: list[int] = []
    pipe = MicroBatchPipeline(
        vision_factory=_FastVision,
        ocr_factory=_FastOcr,
        options=PipelineOptions(micro_batch_size=32),
    )

    job = pipe.run_job(
        items,
        on_batch_complete=lambda batch: completed_batches.append(batch.batch_index),
        should_pause=lambda: len(completed_batches) >= 1,
    )

    assert job.paused is True
    assert completed_batches == [0]
    assert len(job.batches) == 1
    assert len(job.batches[0].items) == 32
    assert len(job.batches[0].vram_releases) == 2
    assert len(job.remaining_items) == 38
    assert [it.media_id for it in job.remaining_items] == list(range(33, 71))


def test_ipc_serialization_matches_rust_protocol_and_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # PipelineItemInput.from_ipc_dict compatível com BatchMediaInput em protocol.rs.
    raw_input: dict[str, object] = {
        "media_id": 42,
        "abs_path": "C:/Galeria/foto.jpg",
        "media_type": "image",
        "duration_ms": None,
        "width": 1920,
        "height": 1080,
        "run_ai": True,
        "run_music_signature": False,
    }
    parsed_input = PipelineItemInput.from_ipc_dict(raw_input)
    assert parsed_input.media_id == 42
    assert parsed_input.media_type == "image"

    frame = DecodedFrame(timestamp_ms=0, rgb=_make_sharp_rgb(seed=3), width=72, height=64)
    monkeypatch.setattr(pipeline_mod, "decode_image_in_ram", lambda _p: frame)

    class _StubVision:
        def encode_frames(self, frames_rgb: Any) -> np.ndarray:
            return np.stack([_basis_vector(4) for _ in frames_rgb], axis=0)

        def close(self) -> None:
            pass

    class _StubOcr:
        def detect_frame(self, frame_rgb: np.ndarray) -> list[RawOcrDetection]:
            return [RawOcrDetection("Coimbra", 0.96, _rect_box(5, 5, 100, 24))]

        def close(self) -> None:
            pass

    progress_list: list[PipelineProgressEvent] = []
    batch_res = MicroBatchPipeline(
        vision_factory=_StubVision,
        ocr_factory=_StubOcr,
    ).process_micro_batch([parsed_input], on_progress=progress_list.append)

    # ProgressPayload (chaves exatas de protocol.rs).
    assert len(progress_list) > 0
    prog_payload = progress_list[0].to_ipc_payload()
    assert set(prog_payload.keys()) == {
        "stage",
        "completed_items",
        "total_items",
        "current_media_id",
        "vram_allocated_mb",
    }
    assert prog_payload["stage"] in VALID_PIPELINE_STAGES

    prog_env = progress_list[0].to_ipc_envelope(job_id="job-1", batch_id="batch-1")
    assert set(prog_env.keys()) == {"type", "job_id", "batch_id", "payload"}
    assert prog_env["type"] == "progress"

    # BatchMediaResult (chaves exatas de protocol.rs).
    item_dict = batch_res.items[0].to_ipc_dict()
    assert set(item_dict.keys()) == {
        "media_id",
        "status",
        "error_reason",
        "dhash64",
        "ai_status",
        "frames",
        "faces",
        "ocr_text",
        "music_status",
        "music_signature_hex",
    }
    assert item_dict["status"] in VALID_WORKER_ITEM_STATUSES
    assert item_dict["ai_status"] in VALID_AI_STATUSES
    assert item_dict["music_status"] in VALID_MUSIC_STATUSES
    assert item_dict["faces"] == []
    assert item_dict["music_signature_hex"] is None
    assert item_dict["ocr_text"] == "Coimbra"

    frames_out = item_dict["frames"]
    assert isinstance(frames_out, list) and len(frames_out) == 1
    assert set(frames_out[0].keys()) == {"timestamp_ms", "vector_f32"}
    assert frames_out[0]["timestamp_ms"] >= 0
    vec = frames_out[0]["vector_f32"]
    assert len(vec) == SIGLIP_VECTOR_DIM
    assert all(math.isfinite(v) for v in vec)
    assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, abs_tol=1e-4)

    # BatchResultPayload (sem batch_id, que pertence ao IpcEnvelope).
    payload = batch_res.to_ipc_payload()
    assert set(payload.keys()) == {"items", "new_clusters", "batch_duration_ms"}
    assert "batch_id" not in payload
    assert payload["new_clusters"] == []
    assert isinstance(payload["batch_duration_ms"], int) and payload["batch_duration_ms"] >= 0

    envelope = batch_res.to_ipc_envelope(job_id="job-1", batch_id="batch-1")
    assert set(envelope.keys()) == {"type", "job_id", "batch_id", "payload"}
    assert envelope["type"] == "batch_result"
    assert envelope["job_id"] == "job-1"
    assert envelope["batch_id"] == "batch-1"

    # NDJSON: serialização JSON numa única linha UTF-8 sem quebras internas.
    ndjson_line = json.dumps(envelope, ensure_ascii=False)
    assert "\n" not in ndjson_line and "\r" not in ndjson_line


def test_release_vram_closes_resources_and_calls_torch_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class _Closable:
        def close(self) -> None:
            calls.append("resource.close")

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: calls.append("cuda.synchronize"),
        empty_cache=lambda: calls.append("cuda.empty_cache"),
        ipc_collect=lambda: calls.append("cuda.ipc_collect"),
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    report = release_vram([_Closable(), _Closable()])
    assert report.closed_resources == 2
    assert report.cuda_emptied is True
    assert calls == [
        "resource.close",
        "resource.close",
        "cuda.synchronize",
        "cuda.empty_cache",
        "cuda.ipc_collect",
    ]


def test_worker_package_exports_part6_and_part7() -> None:
    expected = {
        # Parte 6 preservada.
        "audio",
        "decode",
        "prefilter",
        "decode_image_in_ram",
        "decode_video_frames_in_ram",
        "prefilter_frames",
        "extract_audio_excerpt_in_ram",
        "main",
        # Parte 7 adicionada.
        "siglip_vision",
        "ocr",
        "pipeline",
        "SiglipVisionEncoder",
        "SiglipVisionConfig",
        "preprocess_siglip_frames",
        "l2_normalize_embeddings",
        "deduplicate_siglip_embeddings",
        "build_cuda_provider_list",
        "RapidOcrV6Engine",
        "OcrV6Config",
        "resize_for_ocr_v6",
        "compute_box_height_px",
        "count_alnum_chars",
        "filter_ocr_detections",
        "aggregate_ocr_text",
        "MicroBatchPipeline",
        "PipelineOptions",
        "PipelineItemInput",
        "PipelineItemResult",
        "PipelineProgressEvent",
        "MicroBatchResult",
        "JobRunResult",
        "VramReleaseReport",
        "clamp_micro_batch_size",
        "iter_micro_batches",
        "get_vram_allocated_mb",
        "release_vram",
    }
    assert expected.issubset(set(worker.__all__))
    assert worker.siglip_vision is vision_mod
    assert worker.ocr is ocr_mod
    assert worker.pipeline is pipeline_mod


def test_ensure_cuda_dlls_loaded_redirects_stdout_and_runs_once(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[str] = []

    class _FakeOrt:
        @staticmethod
        def preload_dlls() -> None:
            print("ort preload noise")
            calls.append("preload")

    monkeypatch.setattr(vision_mod, "_TORCH_LIB_PREPARED", True)
    monkeypatch.setattr(vision_mod, "_ORT_PRELOAD_DONE", False)

    # Sem preload_dlls não bloqueia uma chamada posterior com ort real.
    vision_mod.ensure_cuda_dlls_loaded(types.SimpleNamespace())
    assert calls == []
    assert vision_mod._ORT_PRELOAD_DONE is False

    # Com preload_dlls, executa exatamente uma vez e redireciona stdout para stderr.
    vision_mod.ensure_cuda_dlls_loaded(_FakeOrt)
    vision_mod.ensure_cuda_dlls_loaded(_FakeOrt)
    assert calls == ["preload"]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "ort preload noise" in captured.err
