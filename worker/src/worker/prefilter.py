from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .decode import DecodedFrame

DEFAULT_MIN_LAPLACIAN_VAR: float = 40.0
DEFAULT_MAX_DHASH_HAMMING: int = 6

_U64_MASK: int = 0xFFFFFFFFFFFFFFFF
_I64_SIGN_BIT: int = 1 << 63
_U64_MODULUS: int = 1 << 64


@dataclass(frozen=True, slots=True)
class PrefilterConfig:
    min_laplacian_var: float = DEFAULT_MIN_LAPLACIAN_VAR
    max_dhash_hamming: int = DEFAULT_MAX_DHASH_HAMMING
    keep_sharpest_on_all_blurry: bool = True


@dataclass(frozen=True, slots=True)
class ScoredFrame:
    frame: DecodedFrame
    laplacian_var: float
    dhash64: int


@dataclass(frozen=True, slots=True)
class PrefilterResult:
    kept_frames: tuple[ScoredFrame, ...]
    primary_dhash64: int | None
    total_input_frames: int
    dropped_blur_count: int
    dropped_duplicate_count: int
    used_blur_fallback: bool


def _validate_rgb_frame(frame_rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"Esperado fotograma RGB com forma (H, W, 3), obtido {arr.shape!r}."
        )
    return arr


def compute_laplacian_variance(frame_rgb: np.ndarray) -> float:
    arr = _validate_rgb_frame(frame_rgb)
    height, width, _ = arr.shape
    if height < 3 or width < 3:
        return 0.0

    rgb = arr.astype(np.float64, copy=False)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def compute_dhash64(frame_rgb: np.ndarray) -> int:
    arr = _validate_rgb_frame(frame_rgb)
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(
            f"Fotograma RGB vazio não suportado para dHash: {arr.shape!r}."
        )

    rgb_u8 = np.ascontiguousarray(arr, dtype=np.uint8)
    pil_rgb = Image.fromarray(rgb_u8, mode="RGB")
    try:
        pil_gray = pil_rgb.convert("L")
        try:
            resized = pil_gray.resize((9, 8), resample=Image.Resampling.LANCZOS)
            try:
                gray = np.asarray(resized, dtype=np.uint8)
            finally:
                resized.close()
        finally:
            pil_gray.close()
    finally:
        pil_rgb.close()

    diff = gray[:, :-1] > gray[:, 1:]
    packed = np.packbits(diff, bitorder="big").tobytes()
    return int.from_bytes(packed, byteorder="big", signed=False)


def dhash64_to_signed_i64(value: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > _U64_MASK
    ):
        raise ValueError(
            f"dhash64 fora do intervalo unsigned 64-bit [0, 2**64 - 1]: {value!r}"
        )
    return value - _U64_MODULUS if value >= _I64_SIGN_BIT else value


def hamming_distance64(a: int, b: int) -> int:
    return ((a ^ b) & _U64_MASK).bit_count()


def prefilter_frames(
    frames: Sequence[DecodedFrame],
    config: PrefilterConfig | None = None,
    *,
    is_single_image: bool = False,
) -> PrefilterResult:
    cfg = config or PrefilterConfig()
    if not frames:
        return PrefilterResult(
            kept_frames=(),
            primary_dhash64=None,
            total_input_frames=0,
            dropped_blur_count=0,
            dropped_duplicate_count=0,
            used_blur_fallback=False,
        )

    ordered_frames = sorted(frames, key=lambda frame: frame.timestamp_ms)

    if is_single_image:
        if len(ordered_frames) != 1:
            raise ValueError(
                f"is_single_image=True requer exatamente 1 fotograma, obtido {len(ordered_frames)}."
            )
        single = ordered_frames[0]
        scored = ScoredFrame(
            frame=single,
            laplacian_var=compute_laplacian_variance(single.rgb),
            dhash64=compute_dhash64(single.rgb),
        )
        return PrefilterResult(
            kept_frames=(scored,),
            primary_dhash64=scored.dhash64,
            total_input_frames=1,
            dropped_blur_count=0,
            dropped_duplicate_count=0,
            used_blur_fallback=False,
        )

    evaluated = [
        (frame, compute_laplacian_variance(frame.rgb)) for frame in ordered_frames
    ]
    sharp = [item for item in evaluated if item[1] >= cfg.min_laplacian_var]
    used_blur_fallback = False

    if not sharp:
        if not cfg.keep_sharpest_on_all_blurry:
            return PrefilterResult(
                kept_frames=(),
                primary_dhash64=None,
                total_input_frames=len(ordered_frames),
                dropped_blur_count=len(ordered_frames),
                dropped_duplicate_count=0,
                used_blur_fallback=False,
            )
        # Desempate pelo menor timestamp_ms em igualdade de variância de Laplaciano.
        best = max(evaluated, key=lambda item: (item[1], -item[0].timestamp_ms))
        sharp = [best]
        used_blur_fallback = True

    dropped_blur_count = len(ordered_frames) - len(sharp)

    kept: list[ScoredFrame] = []
    dropped_duplicate_count = 0
    for frame, lap_var in sharp:
        dhash = compute_dhash64(frame.rgb)
        if any(
            hamming_distance64(dhash, existing.dhash64) <= cfg.max_dhash_hamming
            for existing in kept
        ):
            dropped_duplicate_count += 1
            continue
        kept.append(ScoredFrame(frame=frame, laplacian_var=lap_var, dhash64=dhash))

    kept_tuple = tuple(kept)
    primary_dhash = kept_tuple[0].dhash64 if kept_tuple else None

    return PrefilterResult(
        kept_frames=kept_tuple,
        primary_dhash64=primary_dhash,
        total_input_frames=len(ordered_frames),
        dropped_blur_count=dropped_blur_count,
        dropped_duplicate_count=dropped_duplicate_count,
        used_blur_fallback=used_blur_fallback,
    )
