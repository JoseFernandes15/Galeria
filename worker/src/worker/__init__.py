from __future__ import annotations

import importlib
from typing import Any

# Carregamento diferido (PEP 562): importar `worker` nunca carrega bibliotecas de IA/C++ antes de isolar fd 1.
_SUBMODULES: tuple[str, ...] = (
    "audio",
    "clustering",
    "decode",
    "faces",
    "main",
    "music",
    "ocr",
    "pipeline",
    "prefilter",
    "siglip_vision",
)

_MODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "audio": (
        "AUDIO_CHANNELS",
        "AUDIO_CLIP_DURATION_MS",
        "AUDIO_FALLBACK_OFFSET_RATIO",
        "AUDIO_PRIMARY_OFFSET_RATIO",
        "AUDIO_SAMPLE_RATE_HZ",
        "AUDIO_SILENCE_THRESHOLD_DBFS",
        "DEFAULT_AUDIO_TIMEOUT_S",
        "AudioErrorCode",
        "AudioExcerptResult",
        "AudioExtractConfig",
        "AudioExtractError",
        "AudioExtractStatus",
        "compute_audio_offsets_ms",
        "compute_rms_dbfs",
        "extract_audio_excerpt_in_ram",
    ),
    "clustering": (
        "DEFAULT_HDBSCAN_CLUSTER_SELECTION_EPSILON",
        "DEFAULT_HDBSCAN_MIN_CLUSTER_SIZE",
        "DEFAULT_HDBSCAN_MIN_SAMPLES",
        "FACE_CENTROID_MIN_COSINE",
        "ClusteringConfig",
        "ClusteringError",
        "ClusteringErrorCode",
        "ClusteringResult",
        "ExistingPersonCentroid",
        "FaceAssignment",
        "NewPersonCluster",
        "PersonState",
        "assign_and_cluster_faces",
        "assign_faces_to_centroids",
        "cluster_unassigned_faces",
        "compute_normalized_centroid",
        "validate_centroids",
    ),
    "decode": (
        "DEFAULT_CPU_DECODE_THREADS",
        "DEFAULT_DECODE_TIMEOUT_S",
        "DEFAULT_PROBE_TIMEOUT_S",
        "LONG_VIDEO_THRESHOLD_MS",
        "MAX_CPU_DECODE_THREADS",
        "MAX_SAMPLED_FRAMES",
        "MIN_CPU_DECODE_THREADS",
        "DecodeBackend",
        "DecodeConfig",
        "DecodedFrame",
        "DecodeError",
        "DecodeErrorCode",
        "DecodeStatus",
        "VideoDecodeResult",
        "VideoProbeInfo",
        "compute_sample_timestamps_ms",
        "decode_image_in_ram",
        "decode_video_frames_in_ram",
        "probe_video_info",
        "resolve_media_binary",
    ),
    "faces": (
        "DEFAULT_FACE_DET_SIZE",
        "FACE_EMBEDDING_DIM",
        "FACE_MAX_ABS_PITCH_DEG",
        "FACE_MAX_ABS_YAW_DEG",
        "FACE_MIN_BOX_PX",
        "FACE_MIN_DET_SCORE",
        "FACE_MIN_LAPLACIAN_VAR",
        "FACE_MODEL_PACK_NAME",
        "AntelopeV2FaceDetector",
        "FaceDetector",
        "FaceDetectorConfig",
        "FaceError",
        "FaceErrorCode",
        "FaceFilterStats",
        "FilteredFaceDetection",
        "FrameFacesResult",
        "RawFaceDetection",
        "compute_face_crop_laplacian_var",
        "filter_face_detections",
        "l2_normalize_face_embedding",
        "validate_antelopev2_model_dir",
    ),
    "main": (
        "MAX_NDJSON_LINE_BYTES",
        "PROTOCOL_VERSION",
        "ProtocolChannel",
        "ProtocolError",
        "WorkerRuntimeConfig",
        "isolate_protocol_stdout",
        "run_ipc_loop",
    ),
    "music": (
        "DEFAULT_MUSIC_HTTP_TIMEOUT_S",
        "MUSIC_HTTP_BASE_INTERVAL_S",
        "MUSIC_HTTP_INITIAL_BACKOFF_S",
        "MUSIC_HTTP_MAX_BACKOFF_S",
        "MUSIC_HTTP_MAX_JITTER_S",
        "MUSIC_MAX_CONSECUTIVE_BLOCKS",
        "YAMNET_MIN_MUSIC_PROB",
        "YAMNET_MUSIC_CLASS_INDEX",
        "YAMNET_SAMPLE_RATE_HZ",
        "LocalMusicAnalysisResult",
        "MusicClassifier",
        "MusicError",
        "MusicErrorCode",
        "MusicLookupOutcome",
        "MusicQueueConfig",
        "MusicQueueItem",
        "MusicQueueItemResult",
        "MusicQueueRunResult",
        "MusicStatus",
        "ShazamCoreSignatureEncoder",
        "ShazamLookupClient",
        "ShazamioHttpClient",
        "SignatureEncoder",
        "YamnetConfig",
        "YamnetCpuClassifier",
        "YamnetPrediction",
        "analyze_local_audio_for_music",
        "run_music_queue",
    ),
    "ocr": (
        "OCR_MIN_ALNUM_CHARS",
        "OCR_MIN_BOX_HEIGHT_PX",
        "OCR_MIN_CONFIDENCE",
        "OCR_V6_SHORT_SIDE_PX",
        "OCR_WHITE_PADDING_PX",
        "FilteredOcrDetection",
        "FrameOcrResult",
        "OcrEngine",
        "OcrError",
        "OcrErrorCode",
        "OcrV6Config",
        "RapidOcrV6Engine",
        "RawOcrDetection",
        "aggregate_ocr_text",
        "compute_box_height_px",
        "count_alnum_chars",
        "filter_ocr_detections",
        "resize_for_ocr_v6",
    ),
    "pipeline": (
        "DEFAULT_MICRO_BATCH_SIZE",
        "MAX_MICRO_BATCH_SIZE",
        "MIN_MICRO_BATCH_SIZE",
        "JobRunResult",
        "MicroBatchPipeline",
        "MicroBatchResult",
        "PipelineError",
        "PipelineErrorCode",
        "PipelineItemInput",
        "PipelineItemResult",
        "PipelineOptions",
        "PipelineProgressEvent",
        "VramReleaseReport",
        "clamp_micro_batch_size",
        "get_vram_allocated_mb",
        "iter_micro_batches",
        "release_vram",
    ),
    "prefilter": (
        "DEFAULT_MAX_DHASH_HAMMING",
        "DEFAULT_MIN_LAPLACIAN_VAR",
        "PrefilterConfig",
        "PrefilterResult",
        "ScoredFrame",
        "compute_dhash64",
        "compute_laplacian_variance",
        "dhash64_to_signed_i64",
        "hamming_distance64",
        "prefilter_frames",
    ),
    "siglip_vision": (
        "CUDA_PROVIDER_OPTIONS",
        "DEFAULT_VISION_BATCH_SIZE",
        "SIGLIP_IMAGE_SIZE",
        "SIGLIP_MAX_COSINE_SIMILARITY",
        "SIGLIP_MAX_VECTORS_PER_VIDEO",
        "SIGLIP_MODEL_ID",
        "SIGLIP_VECTOR_DIM",
        "EmbeddedFrame",
        "SiglipDedupResult",
        "SiglipVisionConfig",
        "SiglipVisionEncoder",
        "VisionEmbedder",
        "VisionError",
        "VisionErrorCode",
        "build_cuda_provider_list",
        "deduplicate_siglip_embeddings",
        "l2_normalize_embeddings",
        "preprocess_siglip_frames",
    ),
}

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    sub: (sub, None) for sub in _SUBMODULES
}
for _mod_name, _symbols in _MODULE_EXPORTS.items():
    for _sym in _symbols:
        _LAZY_EXPORTS[_sym] = (_mod_name, _sym)

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    module = importlib.import_module(f".{mod_name}", __name__)
    if attr_name is None:
        return module
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return list(__all__)
