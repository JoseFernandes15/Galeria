from __future__ import annotations

import gc
import math
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Literal

import numpy as np

from .audio import AudioExcerptResult, AudioExtractConfig, extract_audio_excerpt_in_ram
from .clustering import (
    ClusteringConfig,
    ClusteringError,
    ExistingPersonCentroid,
    FaceAssignment,
    NewPersonCluster,
    assign_and_cluster_faces,
    validate_centroids,
)
from .decode import (
    LONG_VIDEO_THRESHOLD_MS,
    DecodeConfig,
    DecodedFrame,
    DecodeError,
    decode_image_in_ram,
    decode_video_frames_in_ram,
)
from .faces import FaceDetector, FilteredFaceDetection
from .music import (
    YAMNET_MIN_MUSIC_PROB,
    MusicClassifier,
    MusicStatus,
    SignatureEncoder,
    analyze_local_audio_for_music,
)
from .ocr import (
    OCR_MIN_ALNUM_CHARS,
    OCR_MIN_BOX_HEIGHT_PX,
    OCR_MIN_CONFIDENCE,
    FrameOcrResult,
    OcrEngine,
    aggregate_ocr_text,
    filter_ocr_detections,
)
from .prefilter import PrefilterConfig, dhash64_to_signed_i64, prefilter_frames
from .siglip_vision import (
    SIGLIP_MAX_COSINE_SIMILARITY,
    SIGLIP_MAX_VECTORS_PER_VIDEO,
    EmbeddedFrame,
    VisionEmbedder,
    VisionError,
    VisionErrorCode,
    deduplicate_siglip_embeddings,
    l2_normalize_embeddings,
)

MIN_MICRO_BATCH_SIZE: int = 32
MAX_MICRO_BATCH_SIZE: int = 64
DEFAULT_MICRO_BATCH_SIZE: int = 48


class PipelineErrorCode(str, Enum):
    INVALID_BATCH_CONFIG = "INVALID_BATCH_CONFIG"
    STAGE_FAILED = "STAGE_FAILED"
    MODEL_LOAD_FAILED = "MODEL_LOAD_FAILED"


@dataclass(frozen=True, slots=True)
class PipelineError(Exception):
    code: PipelineErrorCode
    message: str
    detail: str | None = None

    def __post_init__(self) -> None:
        Exception.__init__(self, str(self))

    def __str__(self) -> str:
        if self.detail:
            return f"{self.code.value}: {self.message} ({self.detail})"
        return f"{self.code.value}: {self.message}"


@dataclass(frozen=True, slots=True)
class VramReleaseReport:
    closed_resources: int
    gc_collected: int
    cuda_emptied: bool


@dataclass(frozen=True, slots=True)
class PipelineItemInput:
    media_id: int
    abs_path: Path
    media_type: Literal["image", "video"]
    duration_ms: int | None = None
    run_ai: bool = True
    run_music_signature: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.abs_path, Path):
            object.__setattr__(self, "abs_path", Path(self.abs_path))
        if self.media_type not in ("image", "video"):
            raise PipelineError(
                code=PipelineErrorCode.INVALID_BATCH_CONFIG,
                message=f"media_type inválido: {self.media_type!r}.",
            )

    @classmethod
    def from_ipc_dict(cls, raw: Mapping[str, object]) -> PipelineItemInput:
        if not isinstance(raw, Mapping):
            raise PipelineError(
                code=PipelineErrorCode.INVALID_BATCH_CONFIG,
                message="Item IPC de lote deve ser um dicionário.",
            )

        media_id = raw.get("media_id")
        if isinstance(media_id, bool) or not isinstance(media_id, int):
            raise PipelineError(
                code=PipelineErrorCode.INVALID_BATCH_CONFIG,
                message=f"media_id inválido no payload IPC: {media_id!r}.",
            )

        abs_path = raw.get("abs_path")
        if not isinstance(abs_path, (str, Path)) or not str(abs_path).strip():
            raise PipelineError(
                code=PipelineErrorCode.INVALID_BATCH_CONFIG,
                message=f"abs_path inválido no payload IPC para media_id={media_id}.",
            )

        media_type = raw.get("media_type")
        if media_type not in ("image", "video"):
            raise PipelineError(
                code=PipelineErrorCode.INVALID_BATCH_CONFIG,
                message=f"media_type inválido no payload IPC: {media_type!r}.",
            )

        duration_ms = raw.get("duration_ms")
        if duration_ms is not None and (
            isinstance(duration_ms, bool) or not isinstance(duration_ms, int)
        ):
            raise PipelineError(
                code=PipelineErrorCode.INVALID_BATCH_CONFIG,
                message=f"duration_ms inválido no payload IPC: {duration_ms!r}.",
            )

        run_ai = raw.get("run_ai", True)
        if not isinstance(run_ai, bool):
            raise PipelineError(
                code=PipelineErrorCode.INVALID_BATCH_CONFIG,
                message=f"run_ai inválido no payload IPC: {run_ai!r}.",
            )

        run_music_signature = raw.get("run_music_signature", False)
        if not isinstance(run_music_signature, bool):
            raise PipelineError(
                code=PipelineErrorCode.INVALID_BATCH_CONFIG,
                message=f"run_music_signature inválido no payload IPC: {run_music_signature!r}.",
            )

        return cls(
            media_id=media_id,
            abs_path=Path(abs_path),
            media_type=media_type,
            duration_ms=duration_ms,
            run_ai=run_ai,
            run_music_signature=run_music_signature,
        )


@dataclass(frozen=True, slots=True)
class PipelineOptions:
    micro_batch_size: int = DEFAULT_MICRO_BATCH_SIZE
    run_siglip: bool = True
    run_ocr: bool = True
    extract_audio: bool = False
    decode_config: DecodeConfig = field(default_factory=DecodeConfig)
    prefilter_config: PrefilterConfig = field(default_factory=PrefilterConfig)
    audio_config: AudioExtractConfig | None = field(default_factory=AudioExtractConfig)
    max_cosine_similarity: float = SIGLIP_MAX_COSINE_SIMILARITY
    max_vectors_per_video: int = SIGLIP_MAX_VECTORS_PER_VIDEO
    min_ocr_confidence: float = OCR_MIN_CONFIDENCE
    min_ocr_box_height_px: int = OCR_MIN_BOX_HEIGHT_PX
    min_ocr_alnum_chars: int = OCR_MIN_ALNUM_CHARS
    run_faces: bool = False
    existing_centroids: tuple[ExistingPersonCentroid, ...] = ()
    clustering_config: ClusteringConfig = field(default_factory=ClusteringConfig)
    run_music_signature: bool = False
    min_music_prob: float = YAMNET_MIN_MUSIC_PROB


@dataclass(frozen=True, slots=True)
class PipelineProgressEvent:
    stage: str
    completed_items: int
    total_items: int
    vram_allocated_mb: float | None = None
    batch_index: int = 0
    total_batches: int = 1
    current_media_id: int | None = None

    def to_ipc_payload(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "completed_items": int(self.completed_items),
            "total_items": int(self.total_items),
            "current_media_id": self.current_media_id,
            "vram_allocated_mb": self.vram_allocated_mb,
        }

    def to_ipc_envelope(
        self,
        job_id: str,
        batch_id: str | None = None,
    ) -> dict[str, object]:
        return {
            "type": "progress",
            "job_id": job_id,
            "batch_id": batch_id,
            "payload": self.to_ipc_payload(),
        }


@dataclass(frozen=True, slots=True)
class PipelineItemResult:
    media_id: int
    status: Literal["ok", "error"]
    skipped_long_video: bool
    ai_status: str
    music_status: str
    error_reason: str | None
    dhash64: int | None
    frames: tuple[EmbeddedFrame, ...]
    ocr_text: str | None
    audio_excerpt: AudioExcerptResult | None = None
    faces: tuple[FaceAssignment, ...] = ()
    music_signature_hex: str | None = None

    def to_ipc_dict(self) -> dict[str, object]:
        return {
            "media_id": int(self.media_id),
            "status": self.status,
            "error_reason": self.error_reason,
            "dhash64": self.dhash64,
            "ai_status": self.ai_status,
            "frames": [frame.to_ipc_dict() for frame in self.frames],
            "faces": [face.to_ipc_dict() for face in self.faces],
            "ocr_text": self.ocr_text,
            "music_status": self.music_status,
            "music_signature_hex": self.music_signature_hex,
        }


@dataclass(frozen=True, slots=True)
class MicroBatchResult:
    batch_index: int
    items: tuple[PipelineItemResult, ...]
    vram_releases: tuple[VramReleaseReport, ...]
    batch_duration_ms: int
    processed_count: int
    error_count: int
    skipped_long_video_count: int
    new_clusters: tuple[NewPersonCluster, ...] = ()

    def to_ipc_payload(self) -> dict[str, object]:
        return {
            "items": [item.to_ipc_dict() for item in self.items],
            "new_clusters": [cluster.to_ipc_dict() for cluster in self.new_clusters],
            "batch_duration_ms": int(self.batch_duration_ms),
        }

    def to_ipc_envelope(self, job_id: str, batch_id: str) -> dict[str, object]:
        return {
            "type": "batch_result",
            "job_id": job_id,
            "batch_id": batch_id,
            "payload": self.to_ipc_payload(),
        }


@dataclass(frozen=True, slots=True)
class JobRunResult:
    batches: tuple[MicroBatchResult, ...]
    paused: bool
    remaining_items: tuple[PipelineItemInput, ...]


@dataclass(slots=True)
class _WorkingItem:
    item: PipelineItemInput
    status: Literal["ok", "error"] = "ok"
    skipped_long_video: bool = False
    ai_status: str = "pending"
    music_status: str = "pending"
    error_reason: str | None = None
    dhash64: int | None = None
    frames_in_ram: list[DecodedFrame] = field(default_factory=list)
    embeddings: tuple[EmbeddedFrame, ...] = ()
    faces: tuple[FaceAssignment, ...] = ()
    ocr_text: str | None = None
    audio_excerpt: AudioExcerptResult | None = None
    music_signature_hex: str | None = None
    resolved_duration_ms: int | None = None


def clamp_micro_batch_size(batch_size: int) -> int:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise PipelineError(
            code=PipelineErrorCode.INVALID_BATCH_CONFIG,
            message=f"Tamanho de micro-lote deve ser inteiro, obtido {batch_size!r}.",
        )
    return max(MIN_MICRO_BATCH_SIZE, min(MAX_MICRO_BATCH_SIZE, batch_size))


def iter_micro_batches(
    items: Sequence[PipelineItemInput],
    batch_size: int = DEFAULT_MICRO_BATCH_SIZE,
) -> Iterator[tuple[int, tuple[PipelineItemInput, ...]]]:
    clamped = clamp_micro_batch_size(batch_size)
    if not items:
        return
    for batch_idx, start in enumerate(range(0, len(items), clamped)):
        yield batch_idx, tuple(items[start : start + clamped])


def get_vram_allocated_mb() -> float | None:
    try:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            import torch as _torch

            torch_mod = _torch
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is None or not cuda.is_available():
            return None
        allocated_bytes = cuda.memory_allocated()
        return round(float(allocated_bytes) / (1024.0 * 1024.0), 3)
    except Exception:
        return None


def release_vram(resources: Iterable[object] = ()) -> VramReleaseReport:
    resource_list = list(resources)
    closed_resources = 0
    for resource in resource_list:
        if resource is None:
            continue
        close_fn = getattr(resource, "close", None)
        if callable(close_fn):
            try:
                close_fn()
                closed_resources += 1
            except Exception:
                pass
    resource_list.clear()
    del resource_list

    gc_collected = gc.collect()

    cuda_emptied = False
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None:
            try:
                cuda_active = bool(cuda.is_available())
            except Exception:
                cuda_active = False
            if cuda_active:
                sync_fn = getattr(cuda, "synchronize", None)
                if callable(sync_fn):
                    try:
                        sync_fn()
                    except Exception:
                        pass
                empty_fn = getattr(cuda, "empty_cache", None)
                if callable(empty_fn):
                    try:
                        empty_fn()
                        cuda_emptied = True
                    except Exception:
                        pass
                ipc_fn = getattr(cuda, "ipc_collect", None)
                if callable(ipc_fn):
                    try:
                        ipc_fn()
                    except Exception:
                        pass

    return VramReleaseReport(
        closed_resources=closed_resources,
        gc_collected=gc_collected,
        cuda_emptied=cuda_emptied,
    )


def _validate_pipeline_options(options: PipelineOptions) -> None:
    clamp_micro_batch_size(options.micro_batch_size)
    if (
        isinstance(options.max_vectors_per_video, bool)
        or not isinstance(options.max_vectors_per_video, int)
        or options.max_vectors_per_video <= 0
    ):
        raise PipelineError(
            code=PipelineErrorCode.INVALID_BATCH_CONFIG,
            message=f"max_vectors_per_video inválido: {options.max_vectors_per_video!r}.",
        )
    if (
        isinstance(options.max_cosine_similarity, bool)
        or not math.isfinite(float(options.max_cosine_similarity))
        or float(options.max_cosine_similarity) <= -1.0
        or float(options.max_cosine_similarity) > 1.0
    ):
        raise PipelineError(
            code=PipelineErrorCode.INVALID_BATCH_CONFIG,
            message=f"max_cosine_similarity inválido: {options.max_cosine_similarity!r}.",
        )
    if (
        isinstance(options.min_ocr_confidence, bool)
        or not math.isfinite(float(options.min_ocr_confidence))
        or float(options.min_ocr_confidence) < 0.0
        or float(options.min_ocr_confidence) > 1.0
    ):
        raise PipelineError(
            code=PipelineErrorCode.INVALID_BATCH_CONFIG,
            message=f"min_ocr_confidence inválido: {options.min_ocr_confidence!r}.",
        )
    if (
        isinstance(options.min_ocr_box_height_px, bool)
        or not isinstance(options.min_ocr_box_height_px, int)
        or options.min_ocr_box_height_px < 0
    ):
        raise PipelineError(
            code=PipelineErrorCode.INVALID_BATCH_CONFIG,
            message=f"min_ocr_box_height_px inválido: {options.min_ocr_box_height_px!r}.",
        )
    if (
        isinstance(options.min_ocr_alnum_chars, bool)
        or not isinstance(options.min_ocr_alnum_chars, int)
        or options.min_ocr_alnum_chars < 0
    ):
        raise PipelineError(
            code=PipelineErrorCode.INVALID_BATCH_CONFIG,
            message=f"min_ocr_alnum_chars inválido: {options.min_ocr_alnum_chars!r}.",
        )
    if not isinstance(options.run_faces, bool):
        raise PipelineError(
            code=PipelineErrorCode.INVALID_BATCH_CONFIG,
            message=f"run_faces deve ser bool, obtido {options.run_faces!r}.",
        )
    if not isinstance(options.clustering_config, ClusteringConfig):
        raise PipelineError(
            code=PipelineErrorCode.INVALID_BATCH_CONFIG,
            message=f"clustering_config inválido: {options.clustering_config!r}.",
        )
    if options.audio_config is not None and not isinstance(
        options.audio_config, AudioExtractConfig
    ):
        raise PipelineError(
            code=PipelineErrorCode.INVALID_BATCH_CONFIG,
            message=f"audio_config inválido: {options.audio_config!r}.",
        )
    if not isinstance(options.run_music_signature, bool):
        raise PipelineError(
            code=PipelineErrorCode.INVALID_BATCH_CONFIG,
            message=f"run_music_signature deve ser bool, obtido {options.run_music_signature!r}.",
        )
    if (
        isinstance(options.min_music_prob, bool)
        or not isinstance(options.min_music_prob, (int, float))
        or not math.isfinite(float(options.min_music_prob))
        or float(options.min_music_prob) < 0.0
        or float(options.min_music_prob) > 1.0
    ):
        raise PipelineError(
            code=PipelineErrorCode.INVALID_BATCH_CONFIG,
            message=f"min_music_prob inválido: {options.min_music_prob!r}.",
        )
    try:
        validate_centroids(options.existing_centroids)
    except ClusteringError as exc:
        raise PipelineError(
            code=PipelineErrorCode.INVALID_BATCH_CONFIG,
            message="existing_centroids inválido em PipelineOptions.",
            detail=str(exc),
        ) from exc


class MicroBatchPipeline:
    def __init__(
        self,
        *,
        vision_factory: Callable[[], VisionEmbedder] | None = None,
        face_detector_factory: Callable[[], FaceDetector] | None = None,
        ocr_factory: Callable[[], OcrEngine] | None = None,
        music_classifier_factory: Callable[[], MusicClassifier] | None = None,
        signature_encoder_factory: Callable[[], SignatureEncoder] | None = None,
        options: PipelineOptions = PipelineOptions(),
    ) -> None:
        _validate_pipeline_options(options)
        self._vision_factory = vision_factory
        self._face_detector_factory = face_detector_factory
        self._ocr_factory = ocr_factory
        self._music_classifier_factory = music_classifier_factory
        self._signature_encoder_factory = signature_encoder_factory
        self._options = options

    @property
    def options(self) -> PipelineOptions:
        return self._options

    def process_micro_batch(
        self,
        items: Sequence[PipelineItemInput],
        *,
        batch_index: int = 0,
        total_batches: int = 1,
        on_progress: Callable[[PipelineProgressEvent], None] | None = None,
    ) -> MicroBatchResult:
        started_at = time.monotonic()
        item_list = tuple(items)
        total_items = len(item_list)
        if total_items == 0:
            return MicroBatchResult(
                batch_index=batch_index,
                items=(),
                vram_releases=(),
                batch_duration_ms=0,
                processed_count=0,
                error_count=0,
                skipped_long_video_count=0,
            )

        vram_releases: list[VramReleaseReport] = []
        working_items: list[_WorkingItem] = []

        def _emit(
            stage: str,
            completed: int,
            current_media_id: int | None = None,
        ) -> None:
            if on_progress is not None:
                vram_mb = None if stage == "audio_signature" else get_vram_allocated_mb()
                on_progress(
                    PipelineProgressEvent(
                        stage=stage,
                        completed_items=completed,
                        total_items=total_items,
                        vram_allocated_mb=vram_mb,
                        batch_index=batch_index,
                        total_batches=total_batches,
                        current_media_id=current_media_id,
                    )
                )

        audio_cfg = self._options.audio_config or AudioExtractConfig()

        try:
            # Fase 1: descodificação + pré-filtro (+ extração de áudio opcional) em RAM.
            for idx, item in enumerate(item_list):
                work = _WorkingItem(
                    item=item,
                    music_status="no_audio" if item.media_type == "image" else "pending",
                )

                if (
                    item.media_type == "video"
                    and item.duration_ms is not None
                    and item.duration_ms >= LONG_VIDEO_THRESHOLD_MS
                ):
                    work.status = "ok"
                    work.skipped_long_video = True
                    work.ai_status = "skipped_long_video"
                    work.music_status = "no_audio"
                    working_items.append(work)
                    _emit("decode_prefilter", idx + 1, item.media_id)
                    continue

                resolved_duration_ms = item.duration_ms

                if item.run_ai:
                    try:
                        if item.media_type == "image":
                            decoded = decode_image_in_ram(item.abs_path)
                            prefiltered = prefilter_frames(
                                (decoded,),
                                config=self._options.prefilter_config,
                                is_single_image=True,
                            )
                            work.frames_in_ram = [s.frame for s in prefiltered.kept_frames]
                            if prefiltered.primary_dhash64 is not None:
                                work.dhash64 = dhash64_to_signed_i64(prefiltered.primary_dhash64)
                        elif item.media_type == "video":
                            decode_result = decode_video_frames_in_ram(
                                item.abs_path,
                                duration_ms=item.duration_ms,
                                config=self._options.decode_config,
                            )
                            resolved_duration_ms = decode_result.duration_ms
                            if decode_result.status == "skipped_long_video":
                                work.status = "ok"
                                work.skipped_long_video = True
                                work.ai_status = "skipped_long_video"
                                work.music_status = "no_audio"
                            else:
                                prefiltered = prefilter_frames(
                                    decode_result.frames,
                                    config=self._options.prefilter_config,
                                    is_single_image=False,
                                )
                                work.frames_in_ram = [s.frame for s in prefiltered.kept_frames]
                                if prefiltered.primary_dhash64 is not None:
                                    work.dhash64 = dhash64_to_signed_i64(
                                        prefiltered.primary_dhash64
                                    )
                        else:
                            raise DecodeError(
                                code="INVALID_MEDIA",
                                message=f"Tipo de media desconhecido: {item.media_type!r}",
                            )
                    except Exception as exc:
                        work.status = "error"
                        work.ai_status = "error"
                        work.error_reason = str(exc)
                        work.frames_in_ram.clear()

                work.resolved_duration_ms = resolved_duration_ms

                if (
                    work.status == "ok"
                    and not work.skipped_long_video
                    and item.media_type == "video"
                    and self._options.extract_audio
                    and (item.run_music_signature or item.run_ai)
                ):
                    try:
                        audio_result = extract_audio_excerpt_in_ram(
                            item.abs_path,
                            duration_ms=resolved_duration_ms,
                            config=audio_cfg,
                        )
                        work.audio_excerpt = audio_result
                        if audio_result.status == "skipped_long_video":
                            work.skipped_long_video = True
                            work.ai_status = "skipped_long_video"
                            work.music_status = "no_audio"
                            work.frames_in_ram.clear()
                        elif audio_result.status == "no_audio":
                            work.music_status = "no_audio"
                        elif audio_result.status == "silent":
                            work.music_status = "no_music"
                        else:
                            work.music_status = "pending"
                    except Exception as exc:
                        work.music_status = "failed_retryable"
                        if not item.run_ai:
                            work.status = "error"
                            work.error_reason = str(exc)

                working_items.append(work)
                _emit("decode_prefilter", idx + 1, item.media_id)

            # Fase 2: SigLIP 2 fp16 GPU (máximo 1 modelo em VRAM; libertação garantida em finally).
            vision_eligible = [
                work
                for work in working_items
                if work.status == "ok"
                and work.item.run_ai
                and not work.skipped_long_video
                and len(work.frames_in_ram) > 0
            ]
            if self._options.run_siglip and vision_eligible:
                if self._vision_factory is None:
                    raise PipelineError(
                        code=PipelineErrorCode.MODEL_LOAD_FAILED,
                        message="vision_factory não configurada com run_siglip=True.",
                    )
                try:
                    vision_encoder = self._vision_factory()
                except PipelineError:
                    raise
                except Exception as exc:
                    raise PipelineError(
                        code=PipelineErrorCode.MODEL_LOAD_FAILED,
                        message="Falha ao instanciar codificador visual SigLIP 2.",
                        detail=str(exc),
                    ) from exc

                all_rgb: list[np.ndarray] = []
                try:
                    _emit("siglip_vision", 0, vision_eligible[0].item.media_id)
                    slices: list[tuple[_WorkingItem, int, int]] = []
                    completed_vision = 0
                    for work in vision_eligible:
                        start = len(all_rgb)
                        try:
                            for decoded in work.frames_in_ram:
                                rgb = decoded.rgb
                                if (
                                    not isinstance(rgb, np.ndarray)
                                    or rgb.ndim != 3
                                    or rgb.shape[2] != 3
                                    or rgb.shape[0] <= 0
                                    or rgb.shape[1] <= 0
                                    or rgb.dtype != np.uint8
                                ):
                                    raise VisionError(
                                        code=VisionErrorCode.INVALID_INPUT,
                                        message="Fotograma RGB inválido na preparação da fase SigLIP 2.",
                                    )
                                all_rgb.append(rgb)
                            slices.append((work, start, len(all_rgb)))
                        except Exception as exc:
                            del all_rgb[start:]
                            work.status = "error"
                            work.ai_status = "error"
                            work.error_reason = str(exc)
                            work.frames_in_ram.clear()
                            work.embeddings = ()
                            completed_vision += 1
                            _emit("siglip_vision", completed_vision, work.item.media_id)

                    if slices:
                        raw_embeddings = vision_encoder.encode_frames(all_rgb)
                        normed_embeddings = l2_normalize_embeddings(raw_embeddings)
                        if normed_embeddings.shape[0] != len(all_rgb):
                            raise VisionError(
                                code=VisionErrorCode.INVALID_EMBEDDING,
                                message=(
                                    f"Embeddings SigLIP 2 ({normed_embeddings.shape[0]}) não correspondem "
                                    f"aos fotogramas ({len(all_rgb)})."
                                ),
                            )

                        for work, start, end in slices:
                            try:
                                item_frames = work.frames_in_ram
                                timestamps = [f.timestamp_ms for f in item_frames]
                                dedup = deduplicate_siglip_embeddings(
                                    timestamps,
                                    normed_embeddings[start:end],
                                    is_single_image=(work.item.media_type == "image"),
                                    max_cosine_similarity=self._options.max_cosine_similarity,
                                    max_vectors_per_video=self._options.max_vectors_per_video,
                                )
                                work.embeddings = dedup.retained
                                # Mantém em RAM apenas os fotogramas retidos para a fase de OCR.
                                work.frames_in_ram = [item_frames[i] for i in dedup.retained_indices]
                                work.ai_status = "vision_done"
                            except Exception as exc:
                                work.status = "error"
                                work.ai_status = "error"
                                work.error_reason = str(exc)
                                work.frames_in_ram.clear()
                                work.embeddings = ()
                            completed_vision += 1
                            _emit("siglip_vision", completed_vision, work.item.media_id)
                except PipelineError:
                    raise
                except Exception as exc:
                    raise PipelineError(
                        code=PipelineErrorCode.STAGE_FAILED,
                        message="Erro durante a fase SigLIP 2 fp16.",
                        detail=str(exc),
                    ) from exc
                finally:
                    all_rgb.clear()
                    vram_releases.append(release_vram([vision_encoder]))
                    del vision_encoder

            # Fase 3: InsightFace antelopev2 GPU (arranca só após libertação de VRAM da Fase 2)
            # seguido de atribuição incremental por centróide e clustering HDBSCAN em CPU.
            new_clusters: tuple[NewPersonCluster, ...] = ()
            faces_eligible = [
                work
                for work in working_items
                if work.status == "ok"
                and work.item.run_ai
                and not work.skipped_long_video
                and len(work.frames_in_ram) > 0
            ]
            if self._options.run_faces and faces_eligible:
                if self._face_detector_factory is None:
                    raise PipelineError(
                        code=PipelineErrorCode.MODEL_LOAD_FAILED,
                        message="face_detector_factory não configurada com run_faces=True.",
                    )
                try:
                    face_detector = self._face_detector_factory()
                except PipelineError:
                    raise
                except Exception as exc:
                    raise PipelineError(
                        code=PipelineErrorCode.MODEL_LOAD_FAILED,
                        message="Falha ao instanciar detetor facial InsightFace antelopev2.",
                        detail=str(exc),
                    ) from exc

                batch_face_detections: list[FilteredFaceDetection] = []
                detection_owners: list[_WorkingItem] = []
                succeeded_face_items: list[_WorkingItem] = []
                try:
                    _emit("faces", 0, faces_eligible[0].item.media_id)
                    for completed_faces, work in enumerate(faces_eligible, start=1):
                        try:
                            frame_face_results = face_detector.detect_in_frames(
                                work.frames_in_ram,
                                media_id=work.item.media_id,
                            )
                            item_detections: list[FilteredFaceDetection] = []
                            for frame_res in frame_face_results:
                                item_detections.extend(frame_res.detections)
                            batch_face_detections.extend(item_detections)
                            detection_owners.extend([work] * len(item_detections))
                            work.ai_status = "faces_done"
                            succeeded_face_items.append(work)
                        except Exception as exc:
                            work.status = "error"
                            work.ai_status = "error"
                            work.error_reason = str(exc)
                            work.faces = ()
                        _emit("faces", completed_faces, work.item.media_id)
                except PipelineError:
                    raise
                except Exception as exc:
                    raise PipelineError(
                        code=PipelineErrorCode.STAGE_FAILED,
                        message="Erro durante a fase de deteção facial antelopev2.",
                        detail=str(exc),
                    ) from exc
                finally:
                    vram_releases.append(release_vram([face_detector]))
                    del face_detector

                if batch_face_detections:
                    try:
                        clustering_result = assign_and_cluster_faces(
                            batch_face_detections,
                            self._options.existing_centroids,
                            config=self._options.clustering_config,
                        )
                    except Exception as exc:
                        raise PipelineError(
                            code=PipelineErrorCode.STAGE_FAILED,
                            message="Erro durante atribuição/clustering facial em CPU.",
                            detail=str(exc),
                        ) from exc

                    per_item_faces: dict[int, list[FaceAssignment]] = {
                        id(work): [] for work in succeeded_face_items
                    }
                    for owner, assignment in zip(
                        detection_owners,
                        clustering_result.assignments,
                        strict=True,
                    ):
                        if assignment.suppressed_ignored:
                            continue
                        per_item_faces[id(owner)].append(assignment)

                    for work in succeeded_face_items:
                        work.faces = tuple(per_item_faces[id(work)])
                    new_clusters = clustering_result.new_clusters

            # Fase 4: RapidOCR PP-OCRv6 medium GPU (arranca só após libertação de VRAM anterior).
            ocr_eligible = [
                work
                for work in working_items
                if work.status == "ok"
                and work.item.run_ai
                and not work.skipped_long_video
                and len(work.frames_in_ram) > 0
            ]
            if self._options.run_ocr and ocr_eligible:
                if self._ocr_factory is None:
                    raise PipelineError(
                        code=PipelineErrorCode.MODEL_LOAD_FAILED,
                        message="ocr_factory não configurada com run_ocr=True.",
                    )
                try:
                    ocr_engine = self._ocr_factory()
                except PipelineError:
                    raise
                except Exception as exc:
                    raise PipelineError(
                        code=PipelineErrorCode.MODEL_LOAD_FAILED,
                        message="Falha ao instanciar motor RapidOCR PP-OCRv6.",
                        detail=str(exc),
                    ) from exc

                try:
                    _emit("ocr", 0, ocr_eligible[0].item.media_id)
                    for completed_ocr, work in enumerate(ocr_eligible, start=1):
                        try:
                            frame_results: list[FrameOcrResult] = []
                            for decoded in work.frames_in_ram:
                                raw_dets = ocr_engine.detect_frame(decoded.rgb)
                                filtered = filter_ocr_detections(
                                    raw_dets,
                                    frame_ms=decoded.timestamp_ms,
                                    scale_y=1.0,
                                    min_confidence=self._options.min_ocr_confidence,
                                    min_box_height_px=self._options.min_ocr_box_height_px,
                                    min_alnum_chars=self._options.min_ocr_alnum_chars,
                                )
                                frame_results.append(filtered)
                            work.ocr_text = aggregate_ocr_text(frame_results)
                            work.ai_status = "ocr_done"
                        except Exception as exc:
                            work.status = "error"
                            work.ai_status = "error"
                            work.error_reason = str(exc)
                            work.ocr_text = None
                        _emit("ocr", completed_ocr, work.item.media_id)
                except PipelineError:
                    raise
                except Exception as exc:
                    raise PipelineError(
                        code=PipelineErrorCode.STAGE_FAILED,
                        message="Erro durante a fase RapidOCR PP-OCRv6.",
                        detail=str(exc),
                    ) from exc
                finally:
                    vram_releases.append(release_vram([ocr_engine]))
                    del ocr_engine

            # Liberta fotogramas RGB da RAM antes da fase CPU local de áudio/música.
            for work in working_items:
                work.frames_in_ram.clear()

            # Fase 5: pré-filtro musical YAMNet em CPU + assinatura offline shazamio-core em RAM
            # (sempre após libertação de VRAM das fases GPU anteriores).
            music_eligible = [
                work
                for work in working_items
                if work.item.media_type == "video"
                and not work.skipped_long_video
                and work.item.run_music_signature
                and work.music_status != MusicStatus.FAILED_RETRYABLE.value
            ]
            if self._options.run_music_signature and music_eligible:
                if self._music_classifier_factory is None:
                    raise PipelineError(
                        code=PipelineErrorCode.MODEL_LOAD_FAILED,
                        message=(
                            "music_classifier_factory não configurada com run_music_signature=True."
                        ),
                    )
                if self._signature_encoder_factory is None:
                    raise PipelineError(
                        code=PipelineErrorCode.MODEL_LOAD_FAILED,
                        message=(
                            "signature_encoder_factory não configurada com run_music_signature=True."
                        ),
                    )

                music_classifier: MusicClassifier | None = None
                signature_encoder: SignatureEncoder | None = None
                try:
                    music_classifier = self._music_classifier_factory()
                    signature_encoder = self._signature_encoder_factory()
                except Exception as exc:
                    if music_classifier is not None:
                        try:
                            music_classifier.close()
                        except Exception:
                            pass
                    if isinstance(exc, PipelineError):
                        raise
                    raise PipelineError(
                        code=PipelineErrorCode.MODEL_LOAD_FAILED,
                        message="Falha ao instanciar classificador YAMNet CPU ou codificador de assinatura.",
                        detail=str(exc),
                    ) from exc

                try:
                    _emit("audio_signature", 0, music_eligible[0].item.media_id)
                    for completed_music, work in enumerate(music_eligible, start=1):
                        try:
                            excerpt = work.audio_excerpt
                            if excerpt is None:
                                excerpt = extract_audio_excerpt_in_ram(
                                    work.item.abs_path,
                                    duration_ms=work.resolved_duration_ms,
                                    config=audio_cfg,
                                )
                                work.audio_excerpt = excerpt

                            if excerpt.status == "skipped_long_video":
                                work.skipped_long_video = True
                                work.ai_status = "skipped_long_video"
                                work.music_status = MusicStatus.NO_AUDIO.value
                                work.music_signature_hex = None
                            else:
                                analysis = analyze_local_audio_for_music(
                                    excerpt,
                                    music_classifier,
                                    signature_encoder,
                                    min_music_prob=self._options.min_music_prob,
                                )
                                work.music_status = analysis.music_status.value
                                work.music_signature_hex = analysis.music_signature_hex
                        except Exception as exc:
                            work.music_status = MusicStatus.FAILED_RETRYABLE.value
                            work.music_signature_hex = None
                            if work.error_reason is None:
                                work.error_reason = str(exc)
                            else:
                                work.error_reason = f"{work.error_reason}; music: {exc}"
                            if not work.item.run_ai:
                                work.status = "error"
                        _emit("audio_signature", completed_music, work.item.media_id)
                finally:
                    try:
                        music_classifier.close()
                    except Exception:
                        pass
                    sig_close = getattr(signature_encoder, "close", None)
                    if callable(sig_close):
                        try:
                            sig_close()
                        except Exception:
                            pass
                    del music_classifier
                    del signature_encoder
                    gc.collect()

            if (
                self._options.run_siglip
                and self._options.run_faces
                and self._options.run_ocr
            ):
                for work in working_items:
                    if (
                        work.status == "ok"
                        and work.item.run_ai
                        and not work.skipped_long_video
                        and work.ai_status == "ocr_done"
                    ):
                        work.ai_status = "completed"

            item_results = tuple(
                PipelineItemResult(
                    media_id=work.item.media_id,
                    status=work.status,
                    skipped_long_video=work.skipped_long_video,
                    ai_status=work.ai_status,
                    music_status=work.music_status,
                    error_reason=work.error_reason,
                    dhash64=work.dhash64,
                    frames=work.embeddings,
                    ocr_text=work.ocr_text,
                    audio_excerpt=work.audio_excerpt,
                    faces=work.faces,
                    music_signature_hex=work.music_signature_hex,
                )
                for work in working_items
            )
            batch_duration_ms = max(0, int(round((time.monotonic() - started_at) * 1000.0)))
            error_count = sum(1 for item_res in item_results if item_res.status == "error")
            skipped_long_video_count = sum(
                1 for item_res in item_results if item_res.skipped_long_video
            )
            processed_count = sum(
                1
                for item_res in item_results
                if item_res.status == "ok" and not item_res.skipped_long_video
            )
            return MicroBatchResult(
                batch_index=batch_index,
                items=item_results,
                vram_releases=tuple(vram_releases),
                batch_duration_ms=batch_duration_ms,
                processed_count=processed_count,
                error_count=error_count,
                skipped_long_video_count=skipped_long_video_count,
                new_clusters=new_clusters,
            )
        finally:
            for work in working_items:
                work.frames_in_ram.clear()
            working_items.clear()
            gc.collect()

    def run_job(
        self,
        items: Sequence[PipelineItemInput],
        *,
        on_progress: Callable[[PipelineProgressEvent], None] | None = None,
        on_batch_complete: Callable[[MicroBatchResult], None] | None = None,
        should_pause: Callable[[], bool] | None = None,
    ) -> JobRunResult:
        all_items = tuple(items)
        if not all_items:
            return JobRunResult(batches=(), paused=False, remaining_items=())

        planned = list(
            iter_micro_batches(all_items, batch_size=self._options.micro_batch_size)
        )
        total_batches = len(planned)
        completed_batches: list[MicroBatchResult] = []
        processed_offset = 0

        for batch_index, batch_items in planned:
            result = self.process_micro_batch(
                batch_items,
                batch_index=batch_index,
                total_batches=total_batches,
                on_progress=on_progress,
            )
            completed_batches.append(result)
            processed_offset += len(batch_items)

            if on_batch_complete is not None:
                on_batch_complete(result)

            if processed_offset < len(all_items) and should_pause is not None and should_pause():
                return JobRunResult(
                    batches=tuple(completed_batches),
                    paused=True,
                    remaining_items=all_items[processed_offset:],
                )

        return JobRunResult(
            batches=tuple(completed_batches),
            paused=False,
            remaining_items=(),
        )
