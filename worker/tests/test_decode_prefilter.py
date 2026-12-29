from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageFilter

from worker import (
    AUDIO_SAMPLE_RATE_HZ,
    DEFAULT_MIN_LAPLACIAN_VAR,
    LONG_VIDEO_THRESHOLD_MS,
    MAX_SAMPLED_FRAMES,
    AudioExtractConfig,
    AudioExtractError,
    DecodeConfig,
    DecodedFrame,
    DecodeError,
    PrefilterConfig,
    compute_audio_offsets_ms,
    compute_dhash64,
    compute_laplacian_variance,
    compute_rms_dbfs,
    compute_sample_timestamps_ms,
    decode_image_in_ram,
    decode_video_frames_in_ram,
    dhash64_to_signed_i64,
    extract_audio_excerpt_in_ram,
    hamming_distance64,
    prefilter_frames,
    probe_video_info,
    resolve_media_binary,
)


class _FakePipe:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeProcess:
    def __init__(
        self,
        *,
        returncode: int = 0,
        stdout: bytes = b"",
        stderr: bytes = b"",
        raise_timeout: bool = False,
    ) -> None:
        self.returncode: int | None = None if raise_timeout else returncode
        self._stdout = stdout
        self._stderr = stderr
        self._raise_timeout = raise_timeout
        self.stdin = _FakePipe()
        self.stdout = _FakePipe()
        self.stderr = _FakePipe()
        self.killed = False
        self.waited = False

    def communicate(self, timeout: float | None = None) -> tuple[bytes, bytes]:
        if self._raise_timeout:
            raise subprocess.TimeoutExpired(cmd=["fake"], timeout=timeout or 1.0)
        return self._stdout, self._stderr

    def poll(self) -> int | None:
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        self.waited = True
        return -9 if self.returncode is None else self.returncode


def _encode_ppm(frame_rgb: np.ndarray) -> bytes:
    h, w, _ = frame_rgb.shape
    return f"P6\n{w} {h}\n255\n".encode("ascii") + frame_rgb.tobytes()


def _make_checkerboard(height: int = 64, width: int = 64, block: int = 4) -> np.ndarray:
    yy, xx = np.indices((height, width))
    pattern = (((yy // block) + (xx // block)) % 2) * 255
    return np.stack([pattern, pattern, pattern], axis=-1).astype(np.uint8)


def _make_sine_pcm_s16le(
    duration_s: float,
    amplitude: float,
    freq_hz: float = 440.0,
    sample_rate_hz: int = AUDIO_SAMPLE_RATE_HZ,
) -> bytes:
    count = int(round(duration_s * sample_rate_hz))
    t = np.arange(count, dtype=np.float64) / float(sample_rate_hz)
    wave = np.sin(2.0 * math.pi * freq_hz * t) * amplitude
    samples = np.clip(np.round(wave * 32767.0), -32768, 32767).astype("<i2")
    return samples.tobytes()


# --- Camada A: resolução de binários, sonda, amostragem e descodificação ---


def test_resolve_media_binary_order_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit_bin = tmp_path / "explicit_ffmpeg.exe"
    explicit_bin.write_bytes(b"exe")
    env_bin = tmp_path / "env_ffmpeg.exe"
    env_bin.write_bytes(b"exe")

    monkeypatch.setenv("GALERIA_FFMPEG_PATH", str(env_bin))
    assert resolve_media_binary("ffmpeg", explicit_bin) == explicit_bin.resolve()
    assert resolve_media_binary("ffmpeg") == env_bin.resolve()

    missing = tmp_path / "missing_ffprobe.exe"
    with pytest.raises(DecodeError) as exc_info:
        resolve_media_binary("ffprobe", missing)
    assert exc_info.value.code == "FFPROBE_NOT_FOUND"


def test_compute_sample_timestamps_ms_adaptive_tiers_and_cap() -> None:
    assert compute_sample_timestamps_ms(0) == []
    assert compute_sample_timestamps_ms(-100) == []
    assert compute_sample_timestamps_ms(LONG_VIDEO_THRESHOLD_MS) == []
    assert compute_sample_timestamps_ms(LONG_VIDEO_THRESHOLD_MS + 5_000) == []

    # Vídeo < 1 s -> 1 fotograma em 0 ms.
    assert compute_sample_timestamps_ms(500) == [0]

    # <= 1 min -> 1 fps.
    ts_30s = compute_sample_timestamps_ms(30_000)
    assert len(ts_30s) == 30
    assert ts_30s[0] == 0 and ts_30s[1] == 1_000 and ts_30s[-1] == 29_000

    ts_60s = compute_sample_timestamps_ms(60_000)
    assert len(ts_60s) == 60
    assert ts_60s[-1] == 59_000

    # 1..3 min -> 1 frame / 2 s até ao teto de 60.
    ts_100s = compute_sample_timestamps_ms(100_000)
    assert len(ts_100s) == 50
    assert ts_100s[1] - ts_100s[0] == 2_000

    ts_180s = compute_sample_timestamps_ms(180_000)
    assert len(ts_180s) == MAX_SAMPLED_FRAMES
    assert all(a < b for a, b in zip(ts_180s, ts_180s[1:]))
    assert ts_180s[0] == 0 and ts_180s[-1] < 180_000

    # 3..15 min -> 1 frame / 4 s até ao teto de 60.
    ts_200s = compute_sample_timestamps_ms(200_000)
    assert len(ts_200s) == 50
    assert ts_200s[1] - ts_200s[0] == 4_000

    ts_600s = compute_sample_timestamps_ms(600_000)
    assert len(ts_600s) == MAX_SAMPLED_FRAMES
    assert all(a < b for a, b in zip(ts_600s, ts_600s[1:]))
    assert ts_600s[0] == 0 and ts_600s[-1] < 600_000


def test_decode_image_in_ram_exif_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Imagem 16x8 (metade esquerda vermelha, direita azul) com EXIF Orientation=6 (90° CW).
    raw = np.zeros((8, 16, 3), dtype=np.uint8)
    raw[:, :8] = (250, 10, 10)
    raw[:, 8:] = (10, 10, 250)
    img = Image.fromarray(raw, mode="RGB")
    exif = img.getexif()
    exif[0x0112] = 6
    jpg_path = tmp_path / "rotated.jpg"
    img.save(jpg_path, format="JPEG", exif=exif, quality=100, subsampling=0)

    decoded = decode_image_in_ram(jpg_path)
    assert decoded.timestamp_ms == 0
    assert decoded.width == 8
    assert decoded.height == 16
    assert decoded.rgb.shape == (16, 8, 3)
    assert decoded.rgb.dtype == np.uint8
    # Após rotação 90° CW, a metade esquerda vermelha fica no topo e a azul em baixo.
    assert decoded.rgb[4, 4, 0] > 180 and decoded.rgb[4, 4, 2] < 60
    assert decoded.rgb[12, 4, 2] > 180 and decoded.rgb[12, 4, 0] < 60

    with pytest.raises(DecodeError) as missing_exc:
        decode_image_in_ram(tmp_path / "does_not_exist.jpg")
    assert missing_exc.value.code == "FILE_NOT_FOUND"

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-a-valid-image")
    with pytest.raises(DecodeError) as corrupt_exc:
        decode_image_in_ram(corrupt)
    assert corrupt_exc.value.code == "INVALID_MEDIA"

    locked = tmp_path / "locked.jpg"
    locked.write_bytes(b"abc")

    def _deny_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == locked:
            raise PermissionError("acesso negado")
        return original_open(self, *args, **kwargs)

    original_open = Path.open
    monkeypatch.setattr(Path, "open", _deny_open)
    with pytest.raises(DecodeError) as perm_exc:
        decode_image_in_ram(locked)
    assert perm_exc.value.code == "PERMISSION_DENIED"


def test_probe_video_info_parses_json_and_uses_no_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"stub")
    ffprobe_exe = tmp_path / "ffprobe.exe"
    ffprobe_exe.write_bytes(b"exe")

    captured: dict[str, Any] = {}
    probe_json = json.dumps(
        {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 1920,
                    "height": 1080,
                },
                {"codec_type": "audio", "codec_name": "aac"},
            ],
            "format": {"duration": "42.500"},
        }
    ).encode("utf-8")

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProcess:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return _FakeProcess(returncode=0, stdout=probe_json)

    monkeypatch.setattr("worker.decode.subprocess.Popen", _fake_popen)
    info = probe_video_info(media, DecodeConfig(ffprobe_path=ffprobe_exe))

    assert info.duration_ms == 42_500
    assert info.width == 1920
    assert info.height == 1080
    assert info.has_video is True
    assert info.has_audio is True
    assert info.codec_name == "h264"
    assert "format=duration:stream=codec_type,codec_name,width,height,duration" in captured["cmd"]
    if sys.platform == "win32":
        assert captured["kwargs"]["creationflags"] == subprocess.CREATE_NO_WINDOW


def test_probe_video_info_falls_back_to_stream_duration_when_format_duration_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "clip.mkv"
    media.write_bytes(b"stub")
    ffprobe_exe = tmp_path / "ffprobe.exe"
    ffprobe_exe.write_bytes(b"exe")

    captured: dict[str, Any] = {}
    probe_json = json.dumps(
        {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "vp9",
                    "width": 1280,
                    "height": 720,
                    "duration": "95.250",
                },
                {"codec_type": "audio", "codec_name": "opus"},
            ],
            "format": {},
        }
    ).encode("utf-8")

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProcess:
        captured["cmd"] = cmd
        return _FakeProcess(returncode=0, stdout=probe_json)

    monkeypatch.setattr("worker.decode.subprocess.Popen", _fake_popen)
    info = probe_video_info(media, DecodeConfig(ffprobe_path=ffprobe_exe))

    assert "format=duration:stream=codec_type,codec_name,width,height,duration" in captured["cmd"]
    assert info.duration_ms == 95_250
    assert info.width == 1280
    assert info.height == 720
    assert info.codec_name == "vp9"
    assert info.has_video is True
    assert info.has_audio is True


def test_decode_video_skips_long_video_without_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail_popen(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ffmpeg/ffprobe não deve ser invocado para vídeos >= 15 min")

    monkeypatch.setattr("worker.decode.subprocess.Popen", _fail_popen)
    result = decode_video_frames_in_ram(
        tmp_path / "long_movie.mp4",
        duration_ms=LONG_VIDEO_THRESHOLD_MS,
    )
    assert result.status == "skipped_long_video"
    assert result.backend == "skipped"
    assert result.duration_ms == LONG_VIDEO_THRESHOLD_MS
    assert result.frames == ()


def test_decode_video_nvdec_fallback_to_cpu_clamped_threads_and_ppm_binary_edge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "sample.mp4"
    media.write_bytes(b"stub")
    ffmpeg_exe = tmp_path / "ffmpeg.exe"
    ffmpeg_exe.write_bytes(b"exe")

    # Primeiro píxel tem byte 0x0A ('\n') para validar delimitador único PPM P6.
    frame0 = np.full((4, 6, 3), 10, dtype=np.uint8)
    frame0[0, 0] = (10, 20, 30)
    frame1 = np.full((4, 6, 3), 200, dtype=np.uint8)
    ppm_stream = _encode_ppm(frame0) + _encode_ppm(frame1)

    calls: list[list[str]] = []

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProcess:
        calls.append(cmd)
        if "-hwaccel" in cmd:
            return _FakeProcess(returncode=1, stderr=b"NVDEC codec not supported")
        return _FakeProcess(returncode=0, stdout=ppm_stream)

    monkeypatch.setattr("worker.decode.subprocess.Popen", _fake_popen)
    result = decode_video_frames_in_ram(
        media,
        duration_ms=2_000,
        config=DecodeConfig(
            prefer_nvdec=True,
            cpu_threads=12,  # Deve ser limitado a 3.
            ffmpeg_path=ffmpeg_exe,
        ),
    )

    assert len(calls) == 2
    assert "-hwaccel" in calls[0] and "cuda" in calls[0]
    threads_idx = calls[1].index("-threads")
    assert calls[1][threads_idx + 1] == "3"
    assert result.status == "ok"
    assert result.backend == "cpu"
    assert result.fallback_reason is not None and "NVDEC" in result.fallback_reason
    assert len(result.frames) == 2
    assert [f.timestamp_ms for f in result.frames] == [0, 1_000]
    assert np.array_equal(result.frames[0].rgb, frame0)
    assert np.array_equal(result.frames[1].rgb, frame1)

    # Também valida clamping inferior cpu_threads=1 -> "2" quando NVDEC produz 0 fotogramas.
    calls.clear()

    def _fake_popen_zero_nvdec(cmd: list[str], **kwargs: Any) -> _FakeProcess:
        calls.append(cmd)
        if "-hwaccel" in cmd:
            return _FakeProcess(returncode=0, stdout=b"")
        return _FakeProcess(returncode=0, stdout=_encode_ppm(frame0))

    monkeypatch.setattr("worker.decode.subprocess.Popen", _fake_popen_zero_nvdec)
    short_result = decode_video_frames_in_ram(
        media,
        duration_ms=500,
        config=DecodeConfig(
            prefer_nvdec=True,
            cpu_threads=1,  # Deve ser limitado a 2.
            ffmpeg_path=ffmpeg_exe,
        ),
    )
    assert short_result.backend == "cpu"
    assert [f.timestamp_ms for f in short_result.frames] == [0]
    threads_idx = calls[1].index("-threads")
    assert calls[1][threads_idx + 1] == "2"


def test_decode_video_timeout_kills_and_waits_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "hang.mp4"
    media.write_bytes(b"stub")
    ffmpeg_exe = tmp_path / "ffmpeg.exe"
    ffmpeg_exe.write_bytes(b"exe")

    spawned: list[_FakeProcess] = []

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProcess:
        proc = _FakeProcess(raise_timeout=True)
        spawned.append(proc)
        return proc

    monkeypatch.setattr("worker.decode.subprocess.Popen", _fake_popen)
    with pytest.raises(DecodeError) as exc_info:
        decode_video_frames_in_ram(
            media,
            duration_ms=5_000,
            config=DecodeConfig(
                prefer_nvdec=True,
                decode_timeout_s=0.1,
                ffmpeg_path=ffmpeg_exe,
            ),
        )

    assert exc_info.value.code == "DECODE_TIMEOUT"
    assert len(spawned) == 2  # NVDEC timeout -> fallback CPU -> timeout
    assert all(p.killed and p.waited for p in spawned)
    assert all(p.stdout.closed and p.stderr.closed for p in spawned)


# --- Camada B: Laplaciano, dHash 64-bit e pré-filtro pré-IA ---


def test_laplacian_variance_sharp_vs_blurry_and_tiny_frame() -> None:
    sharp = _make_checkerboard(64, 64, block=4)
    blurry_img = Image.fromarray(sharp, mode="RGB").filter(ImageFilter.GaussianBlur(radius=8))
    blurry = np.asarray(blurry_img, dtype=np.uint8)
    flat = np.full((32, 32, 3), 128, dtype=np.uint8)

    assert compute_laplacian_variance(sharp) >= DEFAULT_MIN_LAPLACIAN_VAR
    assert compute_laplacian_variance(blurry) < DEFAULT_MIN_LAPLACIAN_VAR
    assert compute_laplacian_variance(flat) == 0.0
    assert compute_laplacian_variance(np.zeros((2, 10, 3), dtype=np.uint8)) == 0.0
    assert compute_laplacian_variance(np.zeros((10, 2, 3), dtype=np.uint8)) == 0.0


def test_dhash64_hamming_and_signed_i64_conversion() -> None:
    # Gradiente horizontal decrescente vs crescente -> bits opostos (Hamming 64).
    cols_desc = np.linspace(255, 0, 64, dtype=np.uint8)
    img_desc = np.tile(cols_desc, (48, 1))
    rgb_desc = np.stack([img_desc, img_desc, img_desc], axis=-1)

    cols_asc = np.linspace(0, 255, 64, dtype=np.uint8)
    img_asc = np.tile(cols_asc, (48, 1))
    rgb_asc = np.stack([img_asc, img_asc, img_asc], axis=-1)

    # Pequena perturbação de brilho mantém quase toda a estrutura perceptual (Hamming <= 6).
    rgb_slightly_perturbed = np.clip(rgb_desc.astype(np.int16) - 3, 0, 255).astype(np.uint8)

    h_desc = compute_dhash64(rgb_desc)
    h_desc_dup = compute_dhash64(rgb_desc.copy())
    h_perturbed = compute_dhash64(rgb_slightly_perturbed)
    h_asc = compute_dhash64(rgb_asc)

    assert 0 <= h_desc < (1 << 64)
    assert hamming_distance64(h_desc, h_desc_dup) == 0
    assert hamming_distance64(h_desc, h_perturbed) <= 6
    assert hamming_distance64(h_desc, h_asc) > 6

    assert dhash64_to_signed_i64(0) == 0
    assert dhash64_to_signed_i64((1 << 63) - 1) == (1 << 63) - 1
    assert dhash64_to_signed_i64(1 << 63) == -(1 << 63)
    assert dhash64_to_signed_i64((1 << 64) - 1) == -1
    with pytest.raises(ValueError):
        dhash64_to_signed_i64(-1)
    with pytest.raises(ValueError):
        dhash64_to_signed_i64(1 << 64)


def test_prefilter_frames_empty_single_image_blur_fallback_and_dedup() -> None:
    empty_res = prefilter_frames([])
    assert empty_res.kept_frames == ()
    assert empty_res.primary_dhash64 is None
    assert empty_res.total_input_frames == 0

    # Imagem única desfocada nunca é descartada.
    flat = np.full((32, 32, 3), 100, dtype=np.uint8)
    single_frame = DecodedFrame(timestamp_ms=0, rgb=flat, width=32, height=32)
    single_res = prefilter_frames([single_frame], is_single_image=True)
    assert len(single_res.kept_frames) == 1
    assert single_res.dropped_blur_count == 0
    assert single_res.dropped_duplicate_count == 0
    assert single_res.used_blur_fallback is False
    assert single_res.primary_dhash64 == single_res.kept_frames[0].dhash64

    # Vídeo inteiramente desfocado retém o mais nítido (com desempate pelo menor timestamp_ms).
    blur_low = np.full((32, 32, 3), 50, dtype=np.uint8)
    blur_mid = np.full((32, 32, 3), 50, dtype=np.uint8)
    blur_mid[10:20, 10:20] = 54  # Variância > 0 mas << 40.0.
    all_blur_frames = [
        DecodedFrame(timestamp_ms=3_000, rgb=blur_mid, width=32, height=32),
        DecodedFrame(timestamp_ms=1_000, rgb=blur_mid.copy(), width=32, height=32),
        DecodedFrame(timestamp_ms=0, rgb=blur_low, width=32, height=32),
    ]
    blur_res = prefilter_frames(all_blur_frames)
    assert blur_res.used_blur_fallback is True
    assert len(blur_res.kept_frames) == 1
    assert blur_res.kept_frames[0].frame.timestamp_ms == 1_000
    assert blur_res.dropped_blur_count == 2
    assert blur_res.dropped_duplicate_count == 0

    # Mistura de nítidos, desfocado, duplicado próximo (Hamming <= 6) e cena distinta.
    yy, xx = np.indices((64, 64))
    scene_a = np.zeros((64, 64, 3), dtype=np.uint8)
    scene_a[:, :, 0] = np.clip(255 - xx * 4 + ((yy % 2) * 80), 0, 255).astype(np.uint8)
    scene_a[:, :, 1] = scene_a[:, :, 0]
    scene_a[:, :, 2] = scene_a[:, :, 0]

    scene_a_near_dup = np.clip(scene_a.astype(np.int16) - 2, 0, 255).astype(np.uint8)

    scene_b = np.zeros((64, 64, 3), dtype=np.uint8)
    scene_b[:, :, 0] = np.clip(xx * 4 + ((yy % 2) * 80), 0, 255).astype(np.uint8)
    scene_b[:, :, 1] = scene_b[:, :, 0]
    scene_b[:, :, 2] = scene_b[:, :, 0]

    assert compute_laplacian_variance(scene_a) >= 40.0
    assert compute_laplacian_variance(scene_b) >= 40.0
    assert hamming_distance64(compute_dhash64(scene_a), compute_dhash64(scene_a_near_dup)) <= 6
    assert hamming_distance64(compute_dhash64(scene_a), compute_dhash64(scene_b)) > 6

    mixed = [
        DecodedFrame(timestamp_ms=0, rgb=scene_a, width=64, height=64),
        DecodedFrame(timestamp_ms=1_000, rgb=blur_low, width=32, height=32),
        DecodedFrame(timestamp_ms=2_000, rgb=scene_a_near_dup, width=64, height=64),
        DecodedFrame(timestamp_ms=3_000, rgb=scene_b, width=64, height=64),
    ]
    mixed_res = prefilter_frames(mixed, PrefilterConfig())
    assert mixed_res.total_input_frames == 4
    assert mixed_res.dropped_blur_count == 1
    assert mixed_res.dropped_duplicate_count == 1
    assert mixed_res.used_blur_fallback is False
    assert [sf.frame.timestamp_ms for sf in mixed_res.kept_frames] == [0, 3_000]
    assert mixed_res.primary_dhash64 == mixed_res.kept_frames[0].dhash64


# --- Camada C: extração de áudio 12 s em RAM ---


def test_compute_rms_dbfs_and_offsets() -> None:
    assert compute_rms_dbfs(b"") == float("-inf")
    assert compute_rms_dbfs(np.empty(0, dtype=np.float32)) == float("-inf")
    assert compute_rms_dbfs(b"\x00\x00" * 1_000) == float("-inf")

    low_noise = np.full(1_000, 10, dtype="<i2").tobytes()
    assert compute_rms_dbfs(low_noise) < -45.0

    audible = _make_sine_pcm_s16le(duration_s=1.0, amplitude=0.5)
    rms_audible = compute_rms_dbfs(audible)
    assert -10.0 < rms_audible < -8.0

    f32 = np.frombuffer(audible, dtype="<i2").astype(np.float32) / np.float32(32768.0)
    assert math.isclose(compute_rms_dbfs(f32), rms_audible, abs_tol=1e-4)

    with pytest.raises(ValueError):
        compute_rms_dbfs(b"\x00\x01\x02")

    assert compute_audio_offsets_ms(5_000) == (0, None)
    assert compute_audio_offsets_ms(12_000) == (0, None)
    assert compute_audio_offsets_ms(15_000) == (3_000, None)
    assert compute_audio_offsets_ms(100_000) == (35_000, 65_000)
    assert compute_audio_offsets_ms(20_000) == (7_000, 8_000)


def test_extract_audio_long_short_no_audio_and_silence_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "video.mp4"
    media.write_bytes(b"stub")
    ffmpeg_exe = tmp_path / "ffmpeg.exe"
    ffmpeg_exe.write_bytes(b"exe")
    cfg = AudioExtractConfig(ffmpeg_path=ffmpeg_exe)

    # 1. Vídeo >= 15 min -> skipped_long_video sem invocar ffmpeg.
    def _fail_popen(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ffmpeg não deve ser invocado para vídeos >= 15 min")

    monkeypatch.setattr("worker.audio.subprocess.Popen", _fail_popen)
    skipped = extract_audio_excerpt_in_ram(media, duration_ms=LONG_VIDEO_THRESHOLD_MS, config=cfg)
    assert skipped.status == "skipped_long_video"
    assert skipped.pcm_s16le == b""
    assert skipped.rms_dbfs is None

    # 2. Vídeo < 12 s -> extrai desde 0 ms numa única invocação.
    short_pcm = _make_sine_pcm_s16le(duration_s=5.0, amplitude=0.4)
    seen_starts: list[str] = []

    def _short_popen(cmd: list[str], **kwargs: Any) -> _FakeProcess:
        seen_starts.append(cmd[cmd.index("-ss") + 1])
        return _FakeProcess(returncode=0, stdout=short_pcm)

    monkeypatch.setattr("worker.audio.subprocess.Popen", _short_popen)
    short_res = extract_audio_excerpt_in_ram(media, duration_ms=5_000, config=cfg)
    assert seen_starts == ["0.000"]
    assert short_res.status == "ok"
    assert short_res.start_ms == 0
    assert short_res.extracted_duration_ms == 5_000
    assert short_res.used_fallback is False
    assert short_res.rms_dbfs is not None and short_res.rms_dbfs > -45.0
    mono_f32 = short_res.to_float32_mono()
    assert mono_f32.dtype == np.float32
    assert mono_f32.ndim == 1
    assert mono_f32.size == 5 * AUDIO_SAMPLE_RATE_HZ
    assert float(np.max(np.abs(mono_f32))) <= 1.0

    # 3. Vídeo sem faixa de áudio -> status="no_audio" sem exceção.
    def _no_audio_popen(cmd: list[str], **kwargs: Any) -> _FakeProcess:
        return _FakeProcess(
            returncode=1,
            stderr=b"Stream map '0:a:0' matches no streams.",
        )

    monkeypatch.setattr("worker.audio.subprocess.Popen", _no_audio_popen)
    no_audio_res = extract_audio_excerpt_in_ram(media, duration_ms=60_000, config=cfg)
    assert no_audio_res.status == "no_audio"
    assert no_audio_res.pcm_s16le == b""
    assert no_audio_res.rms_dbfs is None
    assert no_audio_res.used_fallback is False

    # 4. Silêncio aos 35 % -> fallback automático bem-sucedido aos 65 %.
    silent_pcm = b"\x00\x00" * (12 * AUDIO_SAMPLE_RATE_HZ)
    loud_pcm = _make_sine_pcm_s16le(duration_s=12.0, amplitude=0.5)
    seen_starts.clear()

    def _fallback_ok_popen(cmd: list[str], **kwargs: Any) -> _FakeProcess:
        start_s = cmd[cmd.index("-ss") + 1]
        seen_starts.append(start_s)
        if start_s == "35.000":
            return _FakeProcess(returncode=0, stdout=silent_pcm)
        return _FakeProcess(returncode=0, stdout=loud_pcm)

    monkeypatch.setattr("worker.audio.subprocess.Popen", _fallback_ok_popen)
    fb_res = extract_audio_excerpt_in_ram(media, duration_ms=100_000, config=cfg)
    assert seen_starts == ["35.000", "65.000"]
    assert fb_res.status == "ok"
    assert fb_res.used_fallback is True
    assert fb_res.start_ms == 65_000
    assert fb_res.extracted_duration_ms == 12_000
    assert fb_res.pcm_s16le == loud_pcm
    assert fb_res.rms_dbfs is not None and fb_res.rms_dbfs > -45.0

    # 5. Silêncio aos 35 % e aos 65 % -> status="silent" com pcm vazio.
    seen_starts.clear()

    def _both_silent_popen(cmd: list[str], **kwargs: Any) -> _FakeProcess:
        seen_starts.append(cmd[cmd.index("-ss") + 1])
        return _FakeProcess(returncode=0, stdout=silent_pcm)

    monkeypatch.setattr("worker.audio.subprocess.Popen", _both_silent_popen)
    silent_res = extract_audio_excerpt_in_ram(media, duration_ms=100_000, config=cfg)
    assert seen_starts == ["35.000", "65.000"]
    assert silent_res.status == "silent"
    assert silent_res.pcm_s16le == b""
    assert silent_res.extracted_duration_ms == 0
    assert silent_res.used_fallback is True
    assert silent_res.rms_dbfs is not None and silent_res.rms_dbfs <= -45.0

    # 6. Timeout na extração de áudio -> kill + wait + AudioExtractError(AUDIO_TIMEOUT).
    timed_out_proc = _FakeProcess(raise_timeout=True)
    monkeypatch.setattr(
        "worker.audio.subprocess.Popen",
        lambda cmd, **kwargs: timed_out_proc,
    )
    with pytest.raises(AudioExtractError) as timeout_audio_exc:
        extract_audio_excerpt_in_ram(media, duration_ms=10_000, config=cfg)
    assert timeout_audio_exc.value.code == "AUDIO_TIMEOUT"
    assert timed_out_proc.killed and timed_out_proc.waited
    assert timed_out_proc.stdout.closed and timed_out_proc.stderr.closed

    # 7. Ficheiro inexistente -> AudioExtractError(FILE_NOT_FOUND).
    with pytest.raises(AudioExtractError) as missing_audio_exc:
        extract_audio_excerpt_in_ram(tmp_path / "missing.mp4", duration_ms=10_000, config=cfg)
    assert missing_audio_exc.value.code == "FILE_NOT_FOUND"


# --- Integração real opcional com src-tauri/bin/ffmpeg.exe ---


def test_integration_real_ffmpeg_decode_and_audio_in_ram(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ffmpeg_exe = repo_root / "src-tauri" / "bin" / "ffmpeg.exe"
    ffprobe_exe = repo_root / "src-tauri" / "bin" / "ffprobe.exe"
    if not ffmpeg_exe.is_file() or not ffprobe_exe.is_file():
        pytest.skip("src-tauri/bin/ffmpeg.exe ou ffprobe.exe não disponível")

    video_path = tmp_path / "synthetic.mp4"
    gen_cmd = [
        str(ffmpeg_exe),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=160x120:rate=10:duration=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=16000:duration=4",
        "-c:v",
        "mpeg4",
        "-q:v",
        "3",
        "-c:a",
        "aac",
        "-shortest",
        str(video_path),
    ]
    creationflags = (
        getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    )
    subprocess.run(
        gen_cmd,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
        timeout=30.0,
    )

    files_before = set(tmp_path.iterdir())

    decode_cfg = DecodeConfig(
        prefer_nvdec=True,
        ffmpeg_path=ffmpeg_exe,
        ffprobe_path=ffprobe_exe,
    )
    probe = probe_video_info(video_path, decode_cfg)
    assert probe.has_video is True
    assert probe.has_audio is True
    assert 3_500 <= probe.duration_ms <= 4_500

    decoded = decode_video_frames_in_ram(video_path, config=decode_cfg)
    expected_max = len(compute_sample_timestamps_ms(probe.duration_ms))
    assert decoded.status == "ok"
    assert decoded.backend in ("nvdec", "cpu")
    assert 1 <= len(decoded.frames) <= expected_max
    assert decoded.frames[0].rgb.shape == (120, 160, 3)
    assert decoded.frames[0].rgb.dtype == np.uint8

    prefiltered = prefilter_frames(decoded.frames)
    assert len(prefiltered.kept_frames) >= 1
    assert prefiltered.primary_dhash64 is not None

    audio_cfg = AudioExtractConfig(ffmpeg_path=ffmpeg_exe, ffprobe_path=ffprobe_exe)
    audio_res = extract_audio_excerpt_in_ram(video_path, config=audio_cfg)
    assert audio_res.status == "ok"
    assert audio_res.sample_rate_hz == AUDIO_SAMPLE_RATE_HZ
    assert audio_res.channels == 1
    assert audio_res.rms_dbfs is not None and audio_res.rms_dbfs > -45.0
    assert len(audio_res.pcm_s16le) > 0
    assert audio_res.extracted_duration_ms >= 3_500
    f32 = audio_res.to_float32_mono()
    assert f32.dtype == np.float32
    assert f32.size > 0

    # Zero ficheiros temporários criados na pasta de teste.
    assert set(tmp_path.iterdir()) == files_before
