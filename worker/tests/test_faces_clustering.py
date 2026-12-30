from __future__ import annotations

import json
import math
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import worker
from worker.clustering import (
    FACE_CENTROID_MIN_COSINE,
    ClusteringConfig,
    ClusteringError,
    ClusteringErrorCode,
    ExistingPersonCentroid,
    PersonState,
    assign_and_cluster_faces,
    assign_faces_to_centroids,
    cluster_unassigned_faces,
    compute_normalized_centroid,
    validate_centroids,
)
from worker.decode import LONG_VIDEO_THRESHOLD_MS, DecodedFrame
from worker.faces import (
    DEFAULT_FACE_DET_SIZE,
    FACE_EMBEDDING_DIM,
    FACE_MAX_ABS_PITCH_DEG,
    FACE_MAX_ABS_YAW_DEG,
    FACE_MIN_BOX_PX,
    FACE_MIN_DET_SCORE,
    FACE_MIN_LAPLACIAN_VAR,
    FACE_MODEL_PACK_NAME,
    AntelopeV2FaceDetector,
    FaceDetectorConfig,
    FaceError,
    FaceErrorCode,
    FilteredFaceDetection,
    FrameFacesResult,
    RawFaceDetection,
    compute_face_crop_laplacian_var,
    filter_face_detections,
    l2_normalize_face_embedding,
    validate_antelopev2_model_dir,
)
from worker.ocr import RawOcrDetection
from worker.pipeline import (
    MicroBatchPipeline,
    PipelineError,
    PipelineErrorCode,
    PipelineItemInput,
    PipelineOptions,
    PipelineProgressEvent,
)
from worker.prefilter import ScoredFrame
from worker.siglip_vision import SIGLIP_VECTOR_DIM


def _unit_vec(*components: tuple[int, float]) -> np.ndarray:
    vec = np.zeros(FACE_EMBEDDING_DIM, dtype=np.float32)
    for idx, val in components:
        vec[idx] = np.float32(val)
    norm = float(np.linalg.norm(vec.astype(np.float64)))
    assert norm > 0.0
    return (vec.astype(np.float64) / norm).astype(np.float32)


def _make_sharp_rgb(height: int = 200, width: int = 200) -> np.ndarray:
    yy, xx = np.indices((height, width))
    checker = (((yy + xx) % 2) * 255).astype(np.uint8)
    return np.stack([checker, checker, checker], axis=-1)


def _make_blurry_rgb(height: int = 200, width: int = 200, value: int = 128) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def _make_filtered_face(
    embedding: np.ndarray,
    *,
    media_id: int = 1,
    frame_ms: int = 0,
    bbox: tuple[float, float, float, float] = (10.0, 10.0, 90.0, 90.0),
    det_score: float = 0.92,
) -> FilteredFaceDetection:
    return FilteredFaceDetection(
        media_id=media_id,
        frame_ms=frame_ms,
        bbox=bbox,
        det_score=det_score,
        laplacian_var=120.0,
        yaw_deg=5.0,
        pitch_deg=-4.0,
        embedding=l2_normalize_face_embedding(embedding),
    )


def _create_fake_antelopev2_weights(base_dir: Path, *, nested: bool = True) -> Path:
    target = base_dir / "models" / FACE_MODEL_PACK_NAME if nested else base_dir
    target.mkdir(parents=True, exist_ok=True)
    for filename in ("scrfd_10g_bnkps.onnx", "glintr100.onnx", "1k3d68.onnx"):
        (target / filename).write_bytes(b"fake-onnx")
    return target


def _install_fake_insightface(
    monkeypatch: pytest.MonkeyPatch,
    face_analysis_cls: type[Any],
) -> None:
    pkg = types.ModuleType("insightface")
    app_mod = types.ModuleType("insightface.app")
    app_mod.FaceAnalysis = face_analysis_cls  # type: ignore[attr-defined]
    pkg.app = app_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "insightface", pkg)
    monkeypatch.setitem(sys.modules, "insightface.app", app_mod)


def _save_sharp_png(path: Path, *, seed_offset: int = 0) -> Path:
    frame = _make_sharp_rgb(160, 160)
    if seed_offset:
        frame = frame.copy()
        frame[:20, :20, 0] = np.uint8((seed_offset * 37) % 255)
    img = Image.fromarray(frame, mode="RGB")
    try:
        img.save(path, format="PNG")
    finally:
        img.close()
    return path


class _FakeOnnxSession:
    def __init__(self, providers: list[str]) -> None:
        self._providers = list(providers)
        self.closed = False

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def close(self) -> None:
        self.closed = True


class _FakeSubModel:
    def __init__(self, session: _FakeOnnxSession) -> None:
        self.session: _FakeOnnxSession | None = session


class _FakeInsightFaceObj:
    def __init__(
        self,
        *,
        bbox: Sequence[float],
        det_score: float,
        normed_embedding: np.ndarray | None = None,
        embedding: np.ndarray | None = None,
        pose: Sequence[float] | None = None,
    ) -> None:
        self.bbox = np.asarray(bbox, dtype=np.float32)
        self.det_score = det_score
        self.normed_embedding = normed_embedding
        self.embedding = embedding
        self.pose = None if pose is None else np.asarray(pose, dtype=np.float32)


def test_public_exports_in_worker_init() -> None:
    expected = {
        "faces",
        "clustering",
        "FACE_MODEL_PACK_NAME",
        "FACE_EMBEDDING_DIM",
        "FACE_MIN_BOX_PX",
        "FACE_MIN_DET_SCORE",
        "FACE_MAX_ABS_YAW_DEG",
        "FACE_MAX_ABS_PITCH_DEG",
        "FACE_MIN_LAPLACIAN_VAR",
        "DEFAULT_FACE_DET_SIZE",
        "FACE_CENTROID_MIN_COSINE",
        "DEFAULT_HDBSCAN_MIN_CLUSTER_SIZE",
        "DEFAULT_HDBSCAN_MIN_SAMPLES",
        "DEFAULT_HDBSCAN_CLUSTER_SELECTION_EPSILON",
        "FaceErrorCode",
        "FaceError",
        "FaceDetectorConfig",
        "RawFaceDetection",
        "FilteredFaceDetection",
        "FaceFilterStats",
        "FrameFacesResult",
        "FaceDetector",
        "validate_antelopev2_model_dir",
        "l2_normalize_face_embedding",
        "compute_face_crop_laplacian_var",
        "filter_face_detections",
        "AntelopeV2FaceDetector",
        "ClusteringErrorCode",
        "ClusteringError",
        "PersonState",
        "ExistingPersonCentroid",
        "ClusteringConfig",
        "FaceAssignment",
        "NewPersonCluster",
        "ClusteringResult",
        "validate_centroids",
        "assign_faces_to_centroids",
        "compute_normalized_centroid",
        "cluster_unassigned_faces",
        "assign_and_cluster_faces",
        "main",
    }
    exported = set(worker.__all__)
    assert expected.issubset(exported)
    for name in expected:
        assert hasattr(worker, name)


def test_l2_normalize_face_embedding_validation_and_unit_norm() -> None:
    raw = np.full(FACE_EMBEDDING_DIM, 3.0, dtype=np.float64)
    normed = l2_normalize_face_embedding(raw)
    assert normed.shape == (FACE_EMBEDDING_DIM,)
    assert normed.dtype == np.float32
    assert math.isclose(float(np.linalg.norm(normed)), 1.0, abs_tol=1e-4)

    with pytest.raises(FaceError) as exc_dim:
        l2_normalize_face_embedding(np.ones(256, dtype=np.float32))
    assert exc_dim.value.code is FaceErrorCode.INVALID_EMBEDDING

    with pytest.raises(FaceError) as exc_zero:
        l2_normalize_face_embedding(np.zeros(FACE_EMBEDDING_DIM, dtype=np.float32))
    assert exc_zero.value.code is FaceErrorCode.INVALID_EMBEDDING

    bad_nan = np.ones(FACE_EMBEDDING_DIM, dtype=np.float32)
    bad_nan[7] = np.nan
    with pytest.raises(FaceError) as exc_nan:
        l2_normalize_face_embedding(bad_nan)
    assert exc_nan.value.code is FaceErrorCode.INVALID_EMBEDDING


def test_filter_face_detections_rejections_and_exact_thresholds(tmp_path: Path) -> None:
    # Metade esquerda nítida [0:200, 0:200], metade direita desfocada [0:200, 200:400].
    frame = np.concatenate([_make_sharp_rgb(200, 200), _make_blurry_rgb(200, 200)], axis=1)
    config = FaceDetectorConfig(model_root=tmp_path)
    valid_emb = _unit_vec((0, 2.0), (1, 1.0)) * 5.0
    nan_emb = valid_emb.copy()
    nan_emb[0] = np.nan
    zero_emb = np.zeros(FACE_EMBEDDING_DIM, dtype=np.float32)
    wrong_dim_emb = np.ones(128, dtype=np.float32)

    raw_detections = [
        # Retida no limite exato: 60x60, score 0.70, |yaw| 40.0, |pitch| 30.0.
        RawFaceDetection(
            bbox=(10.0, 10.0, 10.0 + FACE_MIN_BOX_PX, 10.0 + FACE_MIN_BOX_PX),
            det_score=FACE_MIN_DET_SCORE,
            embedding=valid_emb,
            yaw_deg=-FACE_MAX_ABS_YAW_DEG,
            pitch_deg=FACE_MAX_ABS_PITCH_DEG,
        ),
        # Retida com score mais alto para confirmar ordenação (-det_score).
        RawFaceDetection(
            bbox=(20.0, 20.0, 100.0, 100.0),
            det_score=0.95,
            embedding=_unit_vec((2, 1.0)),
            yaw_deg=0.0,
            pitch_deg=0.0,
        ),
        # Rejeitada: caixa 59x60 (< 60 px).
        RawFaceDetection(
            bbox=(10.0, 10.0, 69.0, 70.0),
            det_score=0.95,
            embedding=valid_emb,
            yaw_deg=0.0,
            pitch_deg=0.0,
        ),
        # Rejeitada: det_score < 0.70.
        RawFaceDetection(
            bbox=(10.0, 10.0, 90.0, 90.0),
            det_score=0.699,
            embedding=valid_emb,
            yaw_deg=0.0,
            pitch_deg=0.0,
        ),
        # Rejeitada: |yaw| > 40°.
        RawFaceDetection(
            bbox=(10.0, 10.0, 90.0, 90.0),
            det_score=0.90,
            embedding=valid_emb,
            yaw_deg=40.1,
            pitch_deg=0.0,
        ),
        # Rejeitada: |pitch| > 30°.
        RawFaceDetection(
            bbox=(10.0, 10.0, 90.0, 90.0),
            det_score=0.90,
            embedding=valid_emb,
            yaw_deg=0.0,
            pitch_deg=-30.1,
        ),
        # Rejeitada: pose ausente.
        RawFaceDetection(
            bbox=(10.0, 10.0, 90.0, 90.0),
            det_score=0.90,
            embedding=valid_emb,
            yaw_deg=None,
            pitch_deg=0.0,
        ),
        # Rejeitada: recorte desfocado na metade direita (Laplaciano 0 < 40).
        RawFaceDetection(
            bbox=(220.0, 20.0, 300.0, 100.0),
            det_score=0.90,
            embedding=valid_emb,
            yaw_deg=0.0,
            pitch_deg=0.0,
        ),
        # Rejeitada: embedding com NaN.
        RawFaceDetection(
            bbox=(10.0, 10.0, 90.0, 90.0),
            det_score=0.90,
            embedding=nan_emb,
            yaw_deg=0.0,
            pitch_deg=0.0,
        ),
        # Rejeitada: embedding norma zero.
        RawFaceDetection(
            bbox=(10.0, 10.0, 90.0, 90.0),
            det_score=0.90,
            embedding=zero_emb,
            yaw_deg=0.0,
            pitch_deg=0.0,
        ),
        # Rejeitada: embedding dimensão errada.
        RawFaceDetection(
            bbox=(10.0, 10.0, 90.0, 90.0),
            det_score=0.90,
            embedding=wrong_dim_emb,
            yaw_deg=0.0,
            pitch_deg=0.0,
        ),
    ]

    result = filter_face_detections(
        raw_detections,
        frame,
        media_id=42,
        frame_ms=1000,
        config=config,
    )

    assert result.media_id == 42
    assert result.frame_ms == 1000
    assert result.stats.total_raw == len(raw_detections)
    assert result.stats.kept == 2
    assert result.stats.rejected_small_box == 1
    assert result.stats.rejected_low_score == 1
    assert result.stats.rejected_pose == 3
    assert result.stats.rejected_blur == 1
    assert result.stats.rejected_invalid_embedding == 3

    # Ordenação determinística por (frame_ms, -det_score, bbox).
    assert [d.det_score for d in result.detections] == [0.95, FACE_MIN_DET_SCORE]
    for det in result.detections:
        assert det.laplacian_var >= FACE_MIN_LAPLACIAN_VAR
        assert det.embedding.dtype == np.float32
        assert det.embedding.shape == (FACE_EMBEDDING_DIM,)
        assert math.isclose(float(np.linalg.norm(det.embedding)), 1.0, abs_tol=1e-4)

    # Validar to_bbox_json e to_ipc_dict alinhado a protocol.rs.
    first = result.detections[0]
    assert json.loads(first.to_bbox_json()) == [20.0, 20.0, 100.0, 100.0]
    ipc = first.to_ipc_dict(person_id=7, cluster_id=None)
    assert set(ipc.keys()) == {
        "frame_ms",
        "bbox",
        "det_score",
        "embedding_f32",
        "matched_person_id",
        "cluster_temp_id",
        "suppressed_ignored",
    }
    assert ipc["frame_ms"] == 1000
    assert ipc["bbox"] == [20.0, 20.0, 100.0, 100.0]
    assert ipc["matched_person_id"] == 7
    assert ipc["cluster_temp_id"] is None
    assert ipc["suppressed_ignored"] is False
    assert len(ipc["embedding_f32"]) == FACE_EMBEDDING_DIM

    # Clamping de recorte fora das margens da imagem não rebenta.
    lap = compute_face_crop_laplacian_var(_make_sharp_rgb(100, 100), (-15.0, -10.0, 65.0, 70.0))
    assert lap >= FACE_MIN_LAPLACIAN_VAR


def test_validate_antelopev2_model_dir_and_no_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    class _SpyFaceAnalysis:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal called
            called = True

    _install_fake_insightface(monkeypatch, _SpyFaceAnalysis)

    # Diretório vazio -> MODEL_NOT_FOUND antes de instanciar FaceAnalysis.
    with pytest.raises(FaceError) as exc_empty:
        AntelopeV2FaceDetector(FaceDetectorConfig(model_root=tmp_path))
    assert exc_empty.value.code is FaceErrorCode.MODEL_NOT_FOUND
    assert called is False

    # Pesos incompletos -> MODEL_NOT_FOUND.
    partial_dir = tmp_path / "models" / FACE_MODEL_PACK_NAME
    partial_dir.mkdir(parents=True)
    (partial_dir / "scrfd_10g_bnkps.onnx").write_bytes(b"a")
    (partial_dir / "glintr100.onnx").write_bytes(b"b")
    with pytest.raises(FaceError) as exc_partial:
        validate_antelopev2_model_dir(tmp_path)
    assert exc_partial.value.code is FaceErrorCode.MODEL_NOT_FOUND
    assert "1k3d68.onnx" in exc_partial.value.message

    # Diretório nested válido.
    (partial_dir / "1k3d68.onnx").write_bytes(b"c")
    assert validate_antelopev2_model_dir(tmp_path) == partial_dir

    # Diretório direto válido.
    direct_dir = _create_fake_antelopev2_weights(tmp_path / "direct_pack", nested=False)
    assert validate_antelopev2_model_dir(direct_dir) == direct_dir


def test_antelopev2_detector_rgb_to_bgr_providers_pose_and_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _create_fake_antelopev2_weights(tmp_path, nested=True)
    captured: dict[str, Any] = {}
    sessions = [
        _FakeOnnxSession(["CUDAExecutionProvider", "CPUExecutionProvider"]),
        _FakeOnnxSession(["CUDAExecutionProvider"]),
    ]

    class _FakeFaceAnalysis:
        def __init__(self, *, name: str, root: str, providers: list[Any]) -> None:
            captured["name"] = name
            captured["root"] = root
            captured["providers"] = providers
            self.models = {
                "detection": _FakeSubModel(sessions[0]),
                "recognition": _FakeSubModel(sessions[1]),
            }

        def prepare(
            self,
            *,
            ctx_id: int,
            det_size: tuple[int, int],
            det_thresh: float = 0.5,
        ) -> None:
            captured["ctx_id"] = ctx_id
            captured["det_size"] = det_size
            captured["det_thresh"] = det_thresh

        def get(self, img_bgr: np.ndarray) -> list[_FakeInsightFaceObj]:
            captured["img_bgr"] = img_bgr.copy()
            captured["is_c_contiguous"] = bool(img_bgr.flags["C_CONTIGUOUS"])
            return [
                _FakeInsightFaceObj(
                    bbox=[10.0, 10.0, 90.0, 90.0],
                    det_score=0.91,
                    normed_embedding=_unit_vec((5, 1.0)),
                    # Convenção InsightFace: [pitch, yaw, roll]
                    pose=[15.0, -25.0, 2.0],
                )
            ]

    _install_fake_insightface(monkeypatch, _FakeFaceAnalysis)

    frame_rgb = _make_sharp_rgb(160, 160)
    frame_rgb[0, 0] = np.array([10, 20, 30], dtype=np.uint8)

    config = FaceDetectorConfig(model_root=tmp_path, cuda_device_id=0, require_gpu=True)
    with AntelopeV2FaceDetector(config) as detector:
        assert captured["name"] == FACE_MODEL_PACK_NAME
        assert captured["root"] == str(tmp_path)
        assert captured["ctx_id"] == 0
        assert captured["det_size"] == DEFAULT_FACE_DET_SIZE
        assert captured["det_thresh"] == FACE_MIN_DET_SCORE
        assert len(captured["providers"]) == 1
        provider_name, provider_opts = captured["providers"][0]
        assert provider_name == "CUDAExecutionProvider"
        assert provider_opts["arena_extend_strategy"] == "kSameAsRequested"
        assert provider_opts["device_id"] == "0"

        scored = ScoredFrame(
            frame=DecodedFrame(timestamp_ms=500, rgb=frame_rgb, width=160, height=160),
            laplacian_var=1000.0,
            dhash64=123,
        )
        results = detector.detect_in_frames([scored], media_id=99)

    assert captured["is_c_contiguous"] is True
    assert tuple(int(v) for v in captured["img_bgr"][0, 0]) == (30, 20, 10)
    assert len(results) == 1
    assert len(results[0].detections) == 1
    det = results[0].detections[0]
    assert det.media_id == 99
    assert det.frame_ms == 500
    assert det.pitch_deg == 15.0
    assert det.yaw_deg == -25.0

    # Libertação explícita de sessões e idempotência de close().
    assert all(sess.closed for sess in sessions)
    assert detector.is_closed is True
    detector.close()

    # Diretório plano (sem models/antelopev2), CPU explícito (cuda_device_id=-1) e det_thresh < 0.5.
    direct_dir = _create_fake_antelopev2_weights(tmp_path / "flat_antelopev2", nested=False)
    captured.clear()
    cpu_cfg = FaceDetectorConfig(
        model_root=direct_dir,
        require_gpu=False,
        cuda_device_id=-1,
        min_det_score=0.35,
    )
    with AntelopeV2FaceDetector(cpu_cfg):
        assert captured["name"] == str(direct_dir)
        assert captured["root"] == str(direct_dir)
        assert captured["providers"] == ["CPUExecutionProvider"]
        assert captured["ctx_id"] == -1
        assert captured["det_thresh"] == 0.35


def test_antelopev2_blocks_silent_cpu_fallback_when_require_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _create_fake_antelopev2_weights(tmp_path, nested=True)
    created_sessions: list[_FakeOnnxSession] = []

    class _CpuFallbackFaceAnalysis:
        def __init__(self, *, name: str, root: str, providers: list[Any]) -> None:
            s_det = _FakeOnnxSession(["CUDAExecutionProvider"])
            s_rec = _FakeOnnxSession(["CPUExecutionProvider"])
            created_sessions.extend([s_det, s_rec])
            self.models = {
                "detection": _FakeSubModel(s_det),
                "recognition": _FakeSubModel(s_rec),
            }

        def prepare(
            self,
            *,
            ctx_id: int,
            det_size: tuple[int, int],
            det_thresh: float = 0.5,
        ) -> None:
            pass

        def get(self, img_bgr: np.ndarray) -> list[Any]:
            return []

    _install_fake_insightface(monkeypatch, _CpuFallbackFaceAnalysis)

    with pytest.raises(FaceError) as exc_gpu:
        AntelopeV2FaceDetector(FaceDetectorConfig(model_root=tmp_path, require_gpu=True))
    assert exc_gpu.value.code is FaceErrorCode.BACKEND_UNAVAILABLE
    assert all(sess.closed for sess in created_sessions)

    # Com require_gpu=False permite CPU fallback sem erro.
    with AntelopeV2FaceDetector(
        FaceDetectorConfig(model_root=tmp_path, require_gpu=False)
    ) as cpu_detector:
        res = cpu_detector.detect_in_frame(_make_sharp_rgb(100, 100), media_id=1, frame_ms=0)
        assert res.detections == ()


def test_assign_faces_to_centroids_named_unreviewed_ignored_and_tiebreak() -> None:
    c_named = ExistingPersonCentroid.from_ipc_dict(
        {
            "person_id": 20,
            "state": "named",
            "centroid_f32": _unit_vec((0, 1.0)).tolist(),
        }
    )
    c_unreviewed = ExistingPersonCentroid(
        person_id=5,
        state=PersonState.UNREVIEWED,
        centroid=_unit_vec((1, 1.0)),
    )
    c_ignored = ExistingPersonCentroid(
        person_id=30,
        state=PersonState.IGNORED,
        centroid=_unit_vec((2, 1.0)),
    )

    f_named = _make_filtered_face(
        _unit_vec((0, 0.80), (10, math.sqrt(1.0 - 0.80**2))),
        media_id=1,
    )
    f_unreviewed = _make_filtered_face(
        _unit_vec((1, 0.70), (11, math.sqrt(1.0 - 0.70**2))),
        media_id=2,
    )
    # Empate exato (cos ~= 0.7071) entre person_id=20 e person_id=5 -> ganha person_id=5.
    f_tie = _make_filtered_face(_unit_vec((0, 1.0), (1, 1.0)), media_id=3)
    # Match em pessoa ignored (>= 0.55) -> suprimida, fora do HDBSCAN.
    f_ignored = _make_filtered_face(
        _unit_vec((2, 0.90), (12, math.sqrt(1.0 - 0.90**2))),
        media_id=4,
    )
    # Similaridade 0.54 (< 0.55) -> candidata a HDBSCAN.
    f_below = _make_filtered_face(
        _unit_vec((0, 0.54), (13, math.sqrt(1.0 - 0.54**2))),
        media_id=5,
    )

    assignments, candidates = assign_faces_to_centroids(
        [f_named, f_unreviewed, f_tie, f_ignored, f_below],
        [c_named, c_unreviewed, c_ignored],
        min_cosine=FACE_CENTROID_MIN_COSINE,
    )

    assert assignments[0].person_id == 20
    assert assignments[0].suppressed_ignored is False
    assert assignments[0].similarity is not None and assignments[0].similarity >= 0.79

    assert assignments[1].person_id == 5
    assert assignments[1].suppressed_ignored is False

    assert assignments[2].person_id == 5
    assert assignments[2].suppressed_ignored is False

    assert assignments[3].person_id is None
    assert assignments[3].cluster_id is None
    assert assignments[3].suppressed_ignored is True
    assert assignments[3].similarity is not None and assignments[3].similarity >= 0.89

    assert assignments[4].person_id is None
    assert assignments[4].suppressed_ignored is False
    assert candidates == [4]

    # Rejeita person_id duplicado.
    with pytest.raises(ClusteringError) as exc_dup:
        validate_centroids([c_named, ExistingPersonCentroid(20, PersonState.NAMED, _unit_vec((3, 1.0)))])
    assert exc_dup.value.code is ClusteringErrorCode.INVALID_CENTROID


@pytest.mark.parametrize(
    "bad_payload",
    [
        "not-a-dict",
        {"person_id": 0, "state": "named", "centroid_f32": [1.0] + [0.0] * 511},
        {"person_id": True, "state": "named", "centroid_f32": [1.0] + [0.0] * 511},
        {"person_id": 1, "state": "unknown", "centroid_f32": [1.0] + [0.0] * 511},
        {"person_id": 1, "state": "named"},
        {"person_id": 1, "state": "named", "centroid_f32": [1.0, 0.0]},
        {"person_id": 1, "state": "named", "centroid_f32": [float("nan")] + [0.0] * 511},
    ],
)
def test_existing_person_centroid_from_ipc_dict_rejects_malformed_payloads(
    bad_payload: Any,
) -> None:
    with pytest.raises(ClusteringError) as exc_info:
        ExistingPersonCentroid.from_ipc_dict(bad_payload)
    assert exc_info.value.code is ClusteringErrorCode.INVALID_CENTROID


def test_assign_and_cluster_faces_hdbscan_two_clusters_noise_and_ignored_suppression() -> None:
    existing = [
        ExistingPersonCentroid(person_id=1, state=PersonState.NAMED, centroid=_unit_vec((0, 1.0))),
        ExistingPersonCentroid(person_id=2, state=PersonState.IGNORED, centroid=_unit_vec((1, 1.0))),
    ]

    # 1 cara de pessoa named, 2 caras de pessoa ignored (não podem criar cluster novo!),
    # 3 caras do novo cluster A (eixo 2), 4 caras do novo cluster B (eixo 3), 1 outlier (ruído).
    detections = [
        _make_filtered_face(_unit_vec((0, 0.95), (40, 0.31)), media_id=10),
        _make_filtered_face(_unit_vec((1, 0.98), (41, 0.19)), media_id=11),
        _make_filtered_face(_unit_vec((1, 0.97), (42, 0.24)), media_id=12),
        # Cluster A (3 caras)
        _make_filtered_face(_unit_vec((2, 1.0)), media_id=13),
        _make_filtered_face(_unit_vec((2, 1.0), (50, 0.02)), media_id=14),
        _make_filtered_face(_unit_vec((2, 1.0), (51, 0.02)), media_id=15),
        # Cluster B (4 caras -> ordenação determinística coloca-o em cluster_id=0)
        _make_filtered_face(_unit_vec((3, 1.0)), media_id=16),
        _make_filtered_face(_unit_vec((3, 1.0), (60, 0.02)), media_id=17),
        _make_filtered_face(_unit_vec((3, 1.0), (61, 0.02)), media_id=18),
        _make_filtered_face(_unit_vec((3, 1.0), (62, 0.02)), media_id=19),
        # Ruído distante (d ~= 1.50 de A e B)
        _make_filtered_face(_unit_vec((2, -0.5), (3, -0.5), (4, 0.7)), media_id=20),
    ]

    res = assign_and_cluster_faces(detections, existing, config=ClusteringConfig())

    assert res.assigned_existing_count == 1
    assert res.suppressed_count == 2
    assert res.clustered_new_count == 7
    assert res.noise_count == 1
    assert (
        res.assigned_existing_count
        + res.suppressed_count
        + res.clustered_new_count
        + res.noise_count
        == len(detections)
    )

    # Apenas 2 clusters novos; as 2 caras ignored nunca geram cluster novo.
    assert len(res.new_clusters) == 2
    c0, c1 = res.new_clusters
    assert c0.cluster_id == 0
    assert c0.member_count == 4
    assert c0.member_indices == (6, 7, 8, 9)
    assert c1.cluster_id == 1
    assert c1.member_count == 3
    assert c1.member_indices == (3, 4, 5)

    for cluster in res.new_clusters:
        assert cluster.centroid.dtype == np.float32
        assert cluster.centroid.shape == (FACE_EMBEDDING_DIM,)
        assert math.isclose(float(np.linalg.norm(cluster.centroid)), 1.0, abs_tol=1e-4)
        ipc_cluster = cluster.to_ipc_dict()
        assert set(ipc_cluster.keys()) == {"cluster_temp_id", "centroid_f32"}
        assert ipc_cluster["cluster_temp_id"] == cluster.cluster_id
        assert len(ipc_cluster["centroid_f32"]) == FACE_EMBEDDING_DIM

    # Confirmar atribuições individuais.
    assert res.assignments[0].person_id == 1
    assert res.assignments[1].suppressed_ignored is True and res.assignments[1].cluster_id is None
    assert res.assignments[2].suppressed_ignored is True and res.assignments[2].cluster_id is None
    assert all(res.assignments[i].cluster_id == 1 for i in (3, 4, 5))
    assert all(res.assignments[i].cluster_id == 0 for i in (6, 7, 8, 9))
    assert res.assignments[10].person_id is None
    assert res.assignments[10].cluster_id is None
    assert res.assignments[10].suppressed_ignored is False


def test_cluster_unassigned_faces_zero_and_one_face_and_centroid_math() -> None:
    empty = assign_and_cluster_faces([], [])
    assert empty.assignments == ()
    assert empty.new_clusters == ()
    assert empty.noise_count == 0

    single = _make_filtered_face(_unit_vec((7, 1.0)), media_id=1)
    single_res = assign_and_cluster_faces([single], [])
    assert single_res.noise_count == 1
    assert single_res.clustered_new_count == 0
    assert single_res.new_clusters == ()

    mapping, clusters = cluster_unassigned_faces([single], [0], config=ClusteringConfig())
    assert mapping == {}
    assert clusters == []

    centroid = compute_normalized_centroid([_unit_vec((0, 1.0)), _unit_vec((1, 1.0))])
    assert centroid.dtype == np.float32
    assert centroid.shape == (FACE_EMBEDDING_DIM,)
    assert math.isclose(float(np.linalg.norm(centroid)), 1.0, abs_tol=1e-4)
    assert math.isclose(float(centroid[0]), math.sqrt(0.5), abs_tol=1e-5)
    assert math.isclose(float(centroid[1]), math.sqrt(0.5), abs_tol=1e-5)


def test_hdbscan_two_face_clusters_single_person_and_strangers_rejected() -> None:
    rng = np.random.default_rng(0)

    def _noisy_person(base: np.ndarray, count: int) -> list[FilteredFaceDetection]:
        out: list[FilteredFaceDetection] = []
        for idx in range(count):
            vec = base + 0.15 * rng.standard_normal(FACE_EMBEDDING_DIM) / math.sqrt(FACE_EMBEDDING_DIM)
            out.append(_make_filtered_face(vec.astype(np.float32), media_id=idx + 1))
        return out

    base_a = rng.standard_normal(FACE_EMBEDDING_DIM).astype(np.float32)
    base_a /= float(np.linalg.norm(base_a))
    base_b = rng.standard_normal(FACE_EMBEDDING_DIM).astype(np.float32)
    base_b /= float(np.linalg.norm(base_b))

    # 2 caras de A + 2 caras de B formam 2 clusters com as definições padrão.
    two_two = assign_and_cluster_faces(_noisy_person(base_a, 2) + _noisy_person(base_b, 2), [])
    assert len(two_two.new_clusters) == 2
    assert two_two.clustered_new_count == 4
    assert two_two.noise_count == 0

    # Pessoa única num lote (5 caras + 2 desconhecidos) forma 1 cluster sem englobar os desconhecidos.
    strangers = [
        _make_filtered_face(rng.standard_normal(FACE_EMBEDDING_DIM).astype(np.float32), media_id=100 + i)
        for i in range(25)
    ]
    single_person = assign_and_cluster_faces(_noisy_person(base_a, 5) + strangers[:2], [])
    assert len(single_person.new_clusters) == 1
    assert single_person.new_clusters[0].member_count == 5
    assert single_person.noise_count == 2

    # 25 desconhecidos sem relação não podem gerar clusters falsos.
    all_strangers = assign_and_cluster_faces(strangers, [])
    assert all_strangers.new_clusters == ()
    assert all_strangers.clustered_new_count == 0
    assert all_strangers.noise_count == 25


def test_pipeline_strict_gpu_sequence_vram_release_and_ipc_output(tmp_path: Path) -> None:
    img_paths = [
        _save_sharp_png(tmp_path / f"img_{idx}.png", seed_offset=idx + 1) for idx in range(4)
    ]
    timeline: list[str] = []
    active_gpu_models = 0
    max_active_gpu_models = 0

    def _enter_gpu(label: str) -> None:
        nonlocal active_gpu_models, max_active_gpu_models
        active_gpu_models += 1
        max_active_gpu_models = max(max_active_gpu_models, active_gpu_models)
        timeline.append(f"{label}:open")

    def _exit_gpu(label: str) -> None:
        nonlocal active_gpu_models
        active_gpu_models -= 1
        timeline.append(f"{label}:close")

    class _FakeVision:
        def __init__(self) -> None:
            _enter_gpu("vision")
            self._closed = False

        def encode_frames(self, frames_rgb: Sequence[np.ndarray]) -> np.ndarray:
            timeline.append("vision:encode")
            out = np.zeros((len(frames_rgb), SIGLIP_VECTOR_DIM), dtype=np.float32)
            out[:, 0] = 1.0
            return out

        def close(self) -> None:
            if not self._closed:
                self._closed = True
                _exit_gpu("vision")

    face_map = {
        1: [_make_filtered_face(_unit_vec((0, 0.99), (10, 0.14)), media_id=1)],  # named person 10
        2: [_make_filtered_face(_unit_vec((1, 0.99), (11, 0.14)), media_id=2)],  # ignored person 99
        3: [
            _make_filtered_face(_unit_vec((2, 1.0)), media_id=3),
            _make_filtered_face(
                _unit_vec((2, 1.0), (20, 0.02)),
                media_id=3,
                bbox=(20.0, 20.0, 100.0, 100.0),
            ),
            _make_filtered_face(
                _unit_vec((2, 1.0), (21, 0.02)),
                media_id=3,
                bbox=(30.0, 30.0, 110.0, 110.0),
            ),
        ],
        4: [
            _make_filtered_face(_unit_vec((3, 1.0)), media_id=4),
            _make_filtered_face(
                _unit_vec((3, 1.0), (30, 0.02)),
                media_id=4,
                bbox=(20.0, 20.0, 100.0, 100.0),
            ),
            _make_filtered_face(
                _unit_vec((3, 1.0), (31, 0.02)),
                media_id=4,
                bbox=(30.0, 30.0, 110.0, 110.0),
            ),
        ],
    }

    class _FakeFaceDetector:
        def __init__(self) -> None:
            _enter_gpu("faces")
            self._closed = False

        def detect_in_frame(
            self, frame_rgb: np.ndarray, *, media_id: int, frame_ms: int
        ) -> FrameFacesResult:
            raise AssertionError("Pipeline deve chamar detect_in_frames.")

        def detect_in_frames(
            self,
            frames: Sequence[DecodedFrame | ScoredFrame],
            *,
            media_id: int,
        ) -> list[FrameFacesResult]:
            timeline.append(f"faces:detect:{media_id}")
            dets = tuple(face_map.get(media_id, ()))
            return [
                FrameFacesResult(
                    media_id=media_id,
                    frame_ms=0,
                    detections=dets,
                    stats=filter_face_detections(
                        [],
                        _make_sharp_rgb(10, 10),
                        media_id=media_id,
                        frame_ms=0,
                        config=FaceDetectorConfig(model_root=tmp_path),
                    ).stats,
                )
            ]

        def close(self) -> None:
            if not self._closed:
                self._closed = True
                _exit_gpu("faces")

        def __enter__(self) -> _FakeFaceDetector:
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            self.close()

    class _FakeOcr:
        def __init__(self) -> None:
            _enter_gpu("ocr")
            self._closed = False

        def detect_frame(self, frame_rgb: np.ndarray) -> list[RawOcrDetection]:
            timeline.append("ocr:detect")
            return []

        def close(self) -> None:
            if not self._closed:
                self._closed = True
                _exit_gpu("ocr")

    existing_centroids = (
        ExistingPersonCentroid(person_id=10, state=PersonState.NAMED, centroid=_unit_vec((0, 1.0))),
        ExistingPersonCentroid(person_id=99, state=PersonState.IGNORED, centroid=_unit_vec((1, 1.0))),
    )
    events: list[PipelineProgressEvent] = []

    pipeline = MicroBatchPipeline(
        vision_factory=_FakeVision,
        face_detector_factory=_FakeFaceDetector,
        ocr_factory=_FakeOcr,
        options=PipelineOptions(
            run_siglip=True,
            run_faces=True,
            run_ocr=True,
            existing_centroids=existing_centroids,
            clustering_config=ClusteringConfig(min_cluster_size=2),
        ),
    )

    items = [
        PipelineItemInput(media_id=idx + 1, abs_path=path, media_type="image")
        for idx, path in enumerate(img_paths)
    ]
    result = pipeline.process_micro_batch(items, on_progress=events.append)

    assert max_active_gpu_models == 1
    assert active_gpu_models == 0
    assert len(result.vram_releases) == 3

    # Ordem estrita: SigLIP fecha antes de AntelopeV2 abrir; AntelopeV2 fecha antes de OCR abrir.
    assert timeline.index("vision:close") < timeline.index("faces:open")
    assert timeline.index("faces:close") < timeline.index("ocr:open")

    stages_seen = [ev.stage for ev in events]
    assert "decode_prefilter" in stages_seen
    assert "siglip_vision" in stages_seen
    assert "faces" in stages_seen
    assert "ocr" in stages_seen
    assert stages_seen.index("siglip_vision") < stages_seen.index("faces") < stages_seen.index("ocr")

    # Verificar supressão de pessoa ignored (media_id=2) e criação de 2 clusters novos (media 3 e 4).
    by_id = {item.media_id: item for item in result.items}
    assert len(by_id[1].faces) == 1
    assert by_id[1].faces[0].person_id == 10
    assert by_id[2].faces == ()
    assert len(by_id[3].faces) == 3
    assert len(by_id[4].faces) == 3
    assert len(result.new_clusters) == 2
    assert all(f.cluster_id == 0 for f in by_id[3].faces)
    assert all(f.cluster_id == 1 for f in by_id[4].faces)

    envelope = result.to_ipc_envelope(job_id="job-8", batch_id="batch-1")
    assert envelope["type"] == "batch_result"
    payload = envelope["payload"]
    assert isinstance(payload, dict)
    assert len(payload["new_clusters"]) == 2
    for cluster_ipc in payload["new_clusters"]:
        assert set(cluster_ipc.keys()) == {"cluster_temp_id", "centroid_f32"}
        assert len(cluster_ipc["centroid_f32"]) == FACE_EMBEDDING_DIM

    ipc_items = {it["media_id"]: it for it in payload["items"]}
    assert ipc_items[2]["faces"] == []
    assert ipc_items[1]["faces"][0]["matched_person_id"] == 10
    assert ipc_items[1]["faces"][0]["suppressed_ignored"] is False


def test_pipeline_face_error_isolation_vram_release_and_long_video_skip(tmp_path: Path) -> None:
    img1 = _save_sharp_png(tmp_path / "ok1.png", seed_offset=1)
    img2 = _save_sharp_png(tmp_path / "ok2.png", seed_offset=2)

    closed_count = 0

    class _PerItemFailingFaceDetector:
        def detect_in_frame(
            self, frame_rgb: np.ndarray, *, media_id: int, frame_ms: int
        ) -> FrameFacesResult:
            raise NotImplementedError

        def detect_in_frames(
            self,
            frames: Sequence[DecodedFrame | ScoredFrame],
            *,
            media_id: int,
        ) -> list[FrameFacesResult]:
            if media_id == 1:
                raise FaceError(FaceErrorCode.INFERENCE_FAILED, "falha simulada no item 1")
            return [
                FrameFacesResult(
                    media_id=media_id,
                    frame_ms=0,
                    detections=(_make_filtered_face(_unit_vec((0, 1.0)), media_id=media_id),),
                    stats=filter_face_detections(
                        [],
                        _make_sharp_rgb(10, 10),
                        media_id=media_id,
                        frame_ms=0,
                        config=FaceDetectorConfig(model_root=tmp_path),
                    ).stats,
                )
            ]

        def close(self) -> None:
            nonlocal closed_count
            closed_count += 1

        def __enter__(self) -> _PerItemFailingFaceDetector:
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            self.close()

    pipeline = MicroBatchPipeline(
        face_detector_factory=_PerItemFailingFaceDetector,
        options=PipelineOptions(
            run_siglip=False,
            run_faces=True,
            run_ocr=False,
            existing_centroids=(
                ExistingPersonCentroid(person_id=7, state=PersonState.NAMED, centroid=_unit_vec((0, 1.0))),
            ),
        ),
    )

    items = [
        PipelineItemInput(media_id=1, abs_path=img1, media_type="image"),
        PipelineItemInput(media_id=2, abs_path=img2, media_type="image"),
        PipelineItemInput(
            media_id=3,
            abs_path=tmp_path / "long_video.mp4",
            media_type="video",
            duration_ms=LONG_VIDEO_THRESHOLD_MS,
        ),
    ]
    res = pipeline.process_micro_batch(items)

    assert closed_count == 1
    assert len(res.vram_releases) == 1
    by_id = {it.media_id: it for it in res.items}
    assert by_id[1].status == "error"
    assert by_id[1].ai_status == "error"
    assert by_id[1].error_reason is not None and "falha simulada" in by_id[1].error_reason
    assert by_id[1].faces == ()

    assert by_id[2].status == "ok"
    assert by_id[2].ai_status == "faces_done"
    assert len(by_id[2].faces) == 1
    assert by_id[2].faces[0].person_id == 7

    assert by_id[3].status == "ok"
    assert by_id[3].skipped_long_video is True
    assert by_id[3].ai_status == "skipped_long_video"
    assert by_id[3].faces == ()

    # Lote composto apenas por vídeo >= 15 min nunca carrega antelopev2.
    factory_called = False

    def _never_called_factory() -> _PerItemFailingFaceDetector:
        nonlocal factory_called
        factory_called = True
        return _PerItemFailingFaceDetector()

    long_only_pipeline = MicroBatchPipeline(
        face_detector_factory=_never_called_factory,
        options=PipelineOptions(run_siglip=False, run_faces=True, run_ocr=False),
    )
    long_only_res = long_only_pipeline.process_micro_batch(
        [
            PipelineItemInput(
                media_id=50,
                abs_path=tmp_path / "movie.mp4",
                media_type="video",
                duration_ms=LONG_VIDEO_THRESHOLD_MS + 1000,
            )
        ]
    )
    assert factory_called is False
    assert long_only_res.vram_releases == ()
    assert long_only_res.items[0].ai_status == "skipped_long_video"

    # Exceção que aborta a fase garante ainda assim close() + release_vram em finally.
    abort_closed = 0

    class _AbortDetector(_PerItemFailingFaceDetector):
        def close(self) -> None:
            nonlocal abort_closed
            abort_closed += 1

    def _failing_progress(ev: PipelineProgressEvent) -> None:
        if ev.stage == "faces":
            raise RuntimeError("falha de progresso na fase facial")

    abort_pipeline = MicroBatchPipeline(
        face_detector_factory=_AbortDetector,
        options=PipelineOptions(run_siglip=False, run_faces=True, run_ocr=False),
    )
    with pytest.raises(PipelineError) as exc_abort:
        abort_pipeline.process_micro_batch(
            [PipelineItemInput(media_id=2, abs_path=img2, media_type="image")],
            on_progress=_failing_progress,
        )
    assert exc_abort.value.code is PipelineErrorCode.STAGE_FAILED
    assert abort_closed == 1

    # Retrocompatibilidade com Parte 7: PipelineOptions() tem run_faces=False e salta fase facial sem erro.
    compat_pipeline = MicroBatchPipeline(
        options=PipelineOptions(run_siglip=False, run_ocr=False),
    )
    compat_res = compat_pipeline.process_micro_batch(
        [PipelineItemInput(media_id=2, abs_path=img2, media_type="image")]
    )
    assert compat_res.items[0].status == "ok"
    assert compat_res.items[0].faces == ()
    assert compat_res.new_clusters == ()
    assert compat_res.vram_releases == ()

    # run_faces=True sem face_detector_factory falha explicitamente com MODEL_LOAD_FAILED.
    missing_factory_pipeline = MicroBatchPipeline(
        options=PipelineOptions(run_siglip=False, run_faces=True, run_ocr=False),
    )
    with pytest.raises(PipelineError) as exc_missing_factory:
        missing_factory_pipeline.process_micro_batch(
            [PipelineItemInput(media_id=2, abs_path=img2, media_type="image")]
        )
    assert exc_missing_factory.value.code is PipelineErrorCode.MODEL_LOAD_FAILED

    # Falha parcial num gerador de fotogramas não pode provocar KeyError no clustering nem poluir o lote.
    class _PartialStreamFaceDetector(_PerItemFailingFaceDetector):
        def detect_in_frames(
            self,
            frames: Sequence[DecodedFrame | ScoredFrame],
            *,
            media_id: int,
        ) -> Any:
            if media_id == 1:
                def _gen() -> Any:
                    yield FrameFacesResult(
                        media_id=1,
                        frame_ms=0,
                        detections=(_make_filtered_face(_unit_vec((9, 1.0)), media_id=1),),
                        stats=filter_face_detections(
                            [],
                            _make_sharp_rgb(10, 10),
                            media_id=1,
                            frame_ms=0,
                            config=FaceDetectorConfig(model_root=tmp_path),
                        ).stats,
                    )
                    raise FaceError(FaceErrorCode.INFERENCE_FAILED, "erro no 2.º fotograma")

                return _gen()
            return super().detect_in_frames(frames, media_id=media_id)

    partial_pipeline = MicroBatchPipeline(
        face_detector_factory=_PartialStreamFaceDetector,
        options=PipelineOptions(
            run_siglip=False,
            run_faces=True,
            run_ocr=False,
            existing_centroids=(
                ExistingPersonCentroid(person_id=7, state=PersonState.NAMED, centroid=_unit_vec((0, 1.0))),
            ),
        ),
    )
    partial_res = partial_pipeline.process_micro_batch(
        [
            PipelineItemInput(media_id=1, abs_path=img1, media_type="image"),
            PipelineItemInput(media_id=2, abs_path=img2, media_type="image"),
        ]
    )
    partial_by_id = {it.media_id: it for it in partial_res.items}
    assert partial_by_id[1].status == "error"
    assert partial_by_id[1].faces == ()
    assert partial_by_id[2].status == "ok"
    assert len(partial_by_id[2].faces) == 1
    assert partial_by_id[2].faces[0].person_id == 7
