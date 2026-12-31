from __future__ import annotations

import ast
import io
import json
import os
import sys
import threading
import types
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import worker
from worker.audio import AUDIO_SAMPLE_RATE_HZ, AudioExcerptResult
from worker.decode import LONG_VIDEO_THRESHOLD_MS, DecodedFrame, VideoDecodeResult
from worker.faces import FACE_EMBEDDING_DIM, FaceFilterStats, FrameFacesResult
from worker.main import (
    PROTOCOL_VERSION,
    ProtocolChannel,
    ProtocolError,
    WorkerRuntimeConfig,
    _build_default_pipeline,
    isolate_protocol_stdout,
    run_ipc_loop,
)
from worker.music import (
    YAMNET_MIN_MUSIC_PROB,
    YAMNET_MUSIC_CLASS_INDEX,
    MusicError,
    MusicErrorCode,
    MusicLookupOutcome,
    MusicQueueConfig,
    MusicQueueItem,
    MusicStatus,
    ShazamCoreSignatureEncoder,
    ShazamioHttpClient,
    YamnetConfig,
    YamnetCpuClassifier,
    YamnetPrediction,
    _estimate_signature_sample_ms,
    analyze_local_audio_for_music,
    run_music_queue,
)
from worker.pipeline import (
    MicroBatchPipeline,
    PipelineError,
    PipelineErrorCode,
    PipelineItemInput,
    PipelineOptions,
)
from worker.siglip_vision import SIGLIP_VECTOR_DIM


def _make_tone_pcm(duration_ms: int = 1_000, sample_rate_hz: int = AUDIO_SAMPLE_RATE_HZ) -> bytes:
    n = int(sample_rate_hz * duration_ms / 1000)
    t = np.arange(n, dtype=np.float32) / np.float32(sample_rate_hz)
    samples = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype("<i2")
    return samples.tobytes()


def _make_rgb_frame(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)


class _QueueTextInput:
    """Stream bloqueante não-seekable para simular pipe stdin em tempo real."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._lines: deque[str | None] = deque()
        self._buf = ""
        self._eof = False
        self._waiting = False

    def push_line(self, payload: dict[str, Any] | str) -> None:
        if isinstance(payload, str):
            line = payload if payload.endswith("\n") else payload + "\n"
        else:
            line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._cond:
            self._lines.append(line)
            self._waiting = False
            self._cond.notify_all()

    def wait_until_consumed(self, timeout_s: float = 2.0) -> None:
        with self._cond:
            ok = self._cond.wait_for(
                lambda: self._waiting and not self._lines and not self._buf,
                timeout=timeout_s,
            )
            assert ok, "stdin reader não consumiu a linha a tempo."

    def close_eof(self) -> None:
        with self._cond:
            self._lines.append(None)
            self._cond.notify_all()

    def seekable(self) -> bool:
        return False

    def readline(self, size: int = -1) -> str:
        with self._cond:
            while "\n" not in self._buf and not self._eof:
                while not self._lines:
                    self._waiting = True
                    self._cond.notify_all()
                    self._cond.wait()
                self._waiting = False
                item = self._lines.popleft()
                if item is None:
                    self._eof = True
                    break
                self._buf += item

            if not self._buf:
                return ""

            nl_idx = self._buf.find("\n")
            end = len(self._buf) if nl_idx == -1 else nl_idx + 1
            if size is not None and size >= 0:
                end = min(end, size)
            out = self._buf[:end]
            self._buf = self._buf[end:]
            return out


# ---------------------------------------------------------------------------
# 1. YAMNet CPU, Pré-filtro RMS/YAMNet e Assinatura Offline shazamio-core
# ---------------------------------------------------------------------------


def test_yamnet_cpu_classifier_enforces_cpu_provider_and_aggregates_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert YAMNET_MUSIC_CLASS_INDEX == 132

    missing = tmp_path / "missing_yamnet.onnx"
    with pytest.raises(MusicError) as exc_missing:
        YamnetCpuClassifier(YamnetConfig(model_path=missing))
    assert exc_missing.value.code == MusicErrorCode.MODEL_NOT_FOUND

    model_file = tmp_path / "yamnet.onnx"
    model_file.write_bytes(b"fake-onnx")

    recorded: dict[str, Any] = {}

    class _FakeNode:
        def __init__(self, name: str, shape: list[Any]) -> None:
            self.name = name
            self.shape = shape

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0

    class _FakeSession:
        def __init__(
            self,
            path: str,
            *,
            sess_options: Any = None,
            providers: list[str] | None = None,
        ) -> None:
            recorded["path"] = path
            recorded["providers"] = list(providers or [])
            recorded["intra_threads"] = getattr(sess_options, "intra_op_num_threads", None)
            self.closed = False

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def get_inputs(self) -> list[_FakeNode]:
            return [_FakeNode("waveform", [None])]

        def get_outputs(self) -> list[_FakeNode]:
            return [_FakeNode("scores", [None, 521])]

        def run(self, output_names: list[str], feeds: dict[str, Any]) -> list[np.ndarray]:
            assert output_names == ["scores"]
            assert "waveform" in feeds
            scores = np.zeros((3, 521), dtype=np.float32)
            scores[0, YAMNET_MUSIC_CLASS_INDEX] = 0.20
            scores[1, YAMNET_MUSIC_CLASS_INDEX] = 0.50
            scores[2, YAMNET_MUSIC_CLASS_INDEX] = 0.80
            return [scores]

        def close(self) -> None:
            self.closed = True

    fake_ort = types.SimpleNamespace(
        SessionOptions=_FakeSessionOptions,
        InferenceSession=_FakeSession,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    with YamnetCpuClassifier(YamnetConfig(model_path=model_file, intra_op_num_threads=2)) as clf:
        assert recorded["providers"] == ["CPUExecutionProvider"]
        assert recorded["intra_threads"] == 2
        waveform = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
        pred = clf.classify_music(waveform)
        assert pred.frames_evaluated == 3
        assert pred.music_prob == pytest.approx(0.50, abs=1e-5)
        assert pred.is_music is True

        # Waveform não finito ou vazio deve ser rejeitado.
        with pytest.raises(MusicError) as exc_nan:
            clf.classify_music(np.array([0.1, float("nan")], dtype=np.float32))
        assert exc_nan.value.code == MusicErrorCode.INFERENCE_FAILED

        with pytest.raises(MusicError) as exc_empty:
            clf.classify_music(np.empty(0, dtype=np.float32))
        assert exc_empty.value.code == MusicErrorCode.INFERENCE_FAILED

    assert clf.is_closed is True
    with pytest.raises(MusicError) as exc_closed:
        clf.classify_music(np.ones(16, dtype=np.float32))
    assert exc_closed.value.code == MusicErrorCode.INFERENCE_FAILED


def test_yamnet_cpu_classifier_rejects_gpu_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_file = tmp_path / "yamnet.onnx"
    model_file.write_bytes(b"fake-onnx")
    closed_flag = {"closed": False}

    class _BadGpuSession:
        def __init__(self, path: str, **kwargs: Any) -> None:
            _ = (path, kwargs)

        def get_providers(self) -> list[str]:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def close(self) -> None:
            closed_flag["closed"] = True

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        types.SimpleNamespace(InferenceSession=_BadGpuSession),
    )

    with pytest.raises(MusicError) as exc_info:
        YamnetCpuClassifier(YamnetConfig(model_path=model_file))
    assert exc_info.value.code == MusicErrorCode.GPU_FORBIDDEN
    assert closed_flag["closed"] is True


def test_analyze_local_audio_for_music_handles_no_audio_silence_threshold_and_signature() -> None:
    calls = {"classify": 0, "encode": 0}

    class _FakeClassifier:
        def __init__(self, prob: float) -> None:
            self.prob = prob

        def classify_music(self, waveform_f32_mono: np.ndarray) -> YamnetPrediction:
            calls["classify"] += 1
            assert waveform_f32_mono.dtype == np.float32
            return YamnetPrediction(
                music_prob=self.prob,
                is_music=self.prob >= YAMNET_MIN_MUSIC_PROB,
                frames_evaluated=4,
            )

        def close(self) -> None:
            pass

    class _FakeEncoder:
        def __init__(self, sig: bytes) -> None:
            self.sig = sig

        def encode_signature(self, pcm_s16le: bytes, sample_rate_hz: int = 16_000) -> bytes:
            calls["encode"] += 1
            assert len(pcm_s16le) > 0
            assert sample_rate_hz == AUDIO_SAMPLE_RATE_HZ
            return self.sig

    # 1. no_audio e skipped_long_video não chamam YAMNet nem shazamio-core.
    for st in ("no_audio", "skipped_long_video"):
        res = analyze_local_audio_for_music(
            AudioExcerptResult(
                status=st,  # type: ignore[arg-type]
                pcm_s16le=b"",
                sample_rate_hz=AUDIO_SAMPLE_RATE_HZ,
                channels=1,
                start_ms=0,
                extracted_duration_ms=0,
                rms_dbfs=None,
                used_fallback=False,
            ),
            _FakeClassifier(0.95),
            _FakeEncoder(b"\xaa\xbb"),
        )
        assert res.music_status == MusicStatus.NO_AUDIO
        assert res.music_signature_hex is None

    # 2. Silêncio aos 35 % e 65 % (RMS <= -45 dBFS) -> no_music sem YAMNet nem shazamio-core.
    silent_res = analyze_local_audio_for_music(
        AudioExcerptResult(
            status="silent",
            pcm_s16le=b"",
            sample_rate_hz=AUDIO_SAMPLE_RATE_HZ,
            channels=1,
            start_ms=65_000,
            extracted_duration_ms=0,
            rms_dbfs=-52.3,
            used_fallback=True,
        ),
        _FakeClassifier(0.95),
        _FakeEncoder(b"\xaa\xbb"),
    )
    assert silent_res.music_status == MusicStatus.NO_MUSIC
    assert silent_res.music_signature_hex is None
    assert calls == {"classify": 0, "encode": 0}

    pcm = _make_tone_pcm(500)
    ok_excerpt = AudioExcerptResult(
        status="ok",
        pcm_s16le=pcm,
        sample_rate_hz=AUDIO_SAMPLE_RATE_HZ,
        channels=1,
        start_ms=35_000,
        extracted_duration_ms=500,
        rms_dbfs=-12.0,
        used_fallback=False,
    )

    # 3. YAMNet < 0.25 -> no_music, sem chamar shazamio-core.
    low_res = analyze_local_audio_for_music(
        ok_excerpt,
        _FakeClassifier(0.24),
        _FakeEncoder(b"\xaa\xbb"),
    )
    assert low_res.music_status == MusicStatus.NO_MUSIC
    assert low_res.music_prob == pytest.approx(0.24)
    assert low_res.music_signature_hex is None
    assert calls == {"classify": 1, "encode": 0}

    # 4. YAMNet >= 0.25 -> signature_ready com hex minúsculas.
    high_res = analyze_local_audio_for_music(
        ok_excerpt,
        _FakeClassifier(0.25),
        _FakeEncoder(b"\xca\xfe\xba\xbe"),
    )
    assert high_res.music_status == MusicStatus.SIGNATURE_READY
    assert high_res.music_prob == pytest.approx(0.25)
    assert high_res.music_signature_hex == "cafebabe"
    assert high_res.excerpt_offset_ms == 35_000
    assert calls == {"classify": 2, "encode": 1}


def test_shazam_core_signature_encoder_operates_in_ram_with_real_shazamio_core() -> None:
    encoder = ShazamCoreSignatureEncoder()
    sig = encoder.encode_signature(_make_tone_pcm(4_000), sample_rate_hz=AUDIO_SAMPLE_RATE_HZ)

    assert isinstance(sig, bytes)
    assert len(sig) >= 48
    # Cabeçalho Shazam em little-endian (magic1 == 0xcafe2580) e duração estimada == 4000 ms.
    assert sig[:4] == b"\x80\x25\xfe\xca"
    assert _estimate_signature_sample_ms(sig) == 4_000

    with pytest.raises(MusicError) as exc_odd:
        encoder.encode_signature(b"\x01\x02\x03")
    assert exc_odd.value.code == MusicErrorCode.SIGNATURE_FAILED


def test_shazamio_http_client_integrates_real_shazam_and_closes_session() -> None:
    from shazamio import Shazam
    from shazamio.exceptions import RateLimited

    sig = ShazamCoreSignatureEncoder().encode_signature(
        _make_tone_pcm(4_000),
        sample_rate_hz=AUDIO_SAMPLE_RATE_HZ,
    )
    requests_made: list[dict[str, Any]] = []
    closed_count = {"n": 0}

    class _StubHttpClient:
        def __init__(self, *, rate_limited: bool = False) -> None:
            self._rate_limited = rate_limited

        async def request(self, method: str, url: str, **kwargs: Any) -> dict[str, Any]:
            requests_made.append({"method": method, "url": url, "json": kwargs.get("json")})
            if self._rate_limited:
                raise RateLimited(f"{url} rate limited the request")
            return {"track": {"title": "Grândola", "subtitle": "Zeca Afonso"}}

        async def close(self) -> None:
            closed_count["n"] += 1

    class _ManagedShazam(Shazam):
        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            await self.http_client.close()
            await super().__aexit__(exc_type, exc, tb)

    client_ok = ShazamioHttpClient(
        shazam_factory=lambda: _ManagedShazam(http_client=_StubHttpClient())  # type: ignore[arg-type]
    )
    matched = client_ok.recognize_signature(sig, 5.0)
    assert matched == MusicLookupOutcome(
        status="matched",
        title="Grândola",
        artist="Zeca Afonso",
        error_reason=None,
    )
    assert closed_count["n"] == 1
    assert len(requests_made) == 1
    sent_json = requests_made[0]["json"]
    assert sent_json["signature"]["uri"].startswith("data:audio/vnd.shazam.sig;base64,")
    assert sent_json["signature"]["samplems"] == 4_000

    client_429 = ShazamioHttpClient(
        shazam_factory=lambda: _ManagedShazam(http_client=_StubHttpClient(rate_limited=True))  # type: ignore[arg-type]
    )
    blocked = client_429.recognize_signature(sig, 5.0)
    assert blocked.status == "blocked"
    assert closed_count["n"] == 2


# ---------------------------------------------------------------------------
# 2. Fila HTTP shazamio (rate limit, jitter, backoff, 3 bloqueios, pausa)
# ---------------------------------------------------------------------------


def test_run_music_queue_rate_limit_backoff_and_3_consecutive_blocks() -> None:
    requested_ids: list[bytes] = []
    outcomes = [
        MusicLookupOutcome(status="blocked", error_reason="HTTP 429 #1"),
        MusicLookupOutcome(status="blocked", error_reason="HTTP 429 #2"),
        MusicLookupOutcome(status="blocked", error_reason="HTTP 429 #3"),
        MusicLookupOutcome(status="matched", title="NeverReached", artist="Nobody"),
    ]

    class _FakeClient:
        def recognize_signature(self, signature_bytes: bytes, timeout_s: float) -> MusicLookupOutcome:
            assert timeout_s > 0
            requested_ids.append(signature_bytes)
            return outcomes[len(requested_ids) - 1]

    sleeps: list[float] = []
    items = [
        MusicQueueItem(media_id=i, music_signature_hex=f"0{i}aabbcc")
        for i in range(1, 5)
    ]
    res = run_music_queue(
        items,
        _FakeClient(),
        MusicQueueConfig(
            base_interval_s=3.0,
            max_jitter_s=0.75,
            initial_backoff_s=5.0,
            max_backoff_s=60.0,
            max_consecutive_blocks=3,
        ),
        sleep_fn=sleeps.append,
        jitter_fn=lambda max_j: max_j,
    )

    # 3 bloqueios seguidos param de imediato sem consultar o 4.º item.
    assert len(requested_ids) == 3
    assert res.paused_by_blocks is True
    assert res.paused_by_request is False
    assert res.cancelled is False
    assert res.consecutive_blocks == 3
    assert [it.music_status for it in res.items] == [
        MusicStatus.FAILED_RETRYABLE,
        MusicStatus.FAILED_RETRYABLE,
        MusicStatus.FAILED_RETRYABLE,
    ]
    # Backoff exponencial entre bloqueio 1->2 (5s) e 2->3 (10s), sem espera após o 3.º.
    assert sleeps == [5.0, 10.0]

    payload = res.to_ipc_payload()
    assert payload["paused_due_to_rate_limit"] is True
    assert payload["consecutive_blocks"] == 3
    assert len(payload["items"]) == 3


def test_run_music_queue_resets_blocks_isolates_invalid_hex_and_honors_pause() -> None:
    outcomes = iter(
        [
            MusicLookupOutcome(status="blocked", error_reason="429"),
            MusicLookupOutcome(status="matched", title="Fado", artist="Amália"),
            MusicLookupOutcome(status="not_found"),
            MusicLookupOutcome(status="matched", title="SkippedAfterPause", artist="X"),
        ]
    )

    class _FakeClient:
        def recognize_signature(self, signature_bytes: bytes, timeout_s: float) -> MusicLookupOutcome:
            _ = (signature_bytes, timeout_s)
            return next(outcomes)

    sleeps: list[float] = []
    pause_ev = threading.Event()
    progress_seen: list[tuple[int, int, int]] = []

    def _on_progress(completed: int, total: int, item_res: Any) -> None:
        progress_seen.append((completed, total, item_res.media_id))
        if item_res.media_id == 4:
            pause_ev.set()

    items = [
        MusicQueueItem(media_id=1, music_signature_hex="deadbeef"),
        MusicQueueItem(media_id=2, music_signature_hex="not-valid-hex!"),  # isolado sem HTTP
        MusicQueueItem(media_id=3, music_signature_hex="cafebabe"),
        MusicQueueItem(media_id=4, music_signature_hex="01020304"),
        MusicQueueItem(media_id=5, music_signature_hex="05060708"),
    ]
    res = run_music_queue(
        items,
        _FakeClient(),
        MusicQueueConfig(base_interval_s=3.0, max_jitter_s=0.5, initial_backoff_s=5.0),
        pause_event=pause_ev,
        on_progress=_on_progress,
        sleep_fn=sleeps.append,
        jitter_fn=lambda max_j: 0.4,
    )

    assert res.paused_by_request is True
    assert res.paused_by_blocks is False
    assert res.consecutive_blocks == 0
    assert len(res.items) == 4
    assert res.items[0].music_status == MusicStatus.FAILED_RETRYABLE
    assert res.items[1].music_status == MusicStatus.FAILED_RETRYABLE
    assert "INVALID_SIGNATURE" in (res.items[1].error_reason or "")
    assert res.items[2].music_status == MusicStatus.MATCHED
    assert res.items[2].music_title == "Fado"
    assert res.items[2].music_artist == "Amália"
    assert res.items[3].music_status == MusicStatus.NOT_FOUND
    # Espera de backoff 5.0 após item 1 (preservada sobre item 2 inválido), e 3.0 + 0.4 entre item 3 e 4.
    assert sleeps == [5.0, pytest.approx(3.4)]
    assert [p[2] for p in progress_seen] == [1, 2, 3, 4]


def test_shazamio_http_client_parses_matched_not_found_blocked_and_transient() -> None:
    def _matched(_sig: bytes, _timeout: float) -> dict[str, Any]:
        return {"track": {"title": "Lisboa Menina", "subtitle": "Carlos do Carmo"}}

    def _not_found(_sig: bytes, _timeout: float) -> dict[str, Any]:
        return {"matches": []}

    def _blocked(_sig: bytes, _timeout: float) -> dict[str, Any]:
        raise RuntimeError("HTTP 429 Too Many Requests")

    def _timeout(_sig: bytes, _timeout: float) -> dict[str, Any]:
        raise TimeoutError("socket read timed out")

    out1 = ShazamioHttpClient(recognize_fn=_matched).recognize_signature(b"\x01\x02", 5.0)
    assert out1 == MusicLookupOutcome(
        status="matched",
        title="Lisboa Menina",
        artist="Carlos do Carmo",
        error_reason=None,
    )

    out2 = ShazamioHttpClient(recognize_fn=_not_found).recognize_signature(b"\x01\x02", 5.0)
    assert out2.status == "not_found"

    out3 = ShazamioHttpClient(recognize_fn=_blocked).recognize_signature(b"\x01\x02", 5.0)
    assert out3.status == "blocked"

    out4 = ShazamioHttpClient(recognize_fn=_timeout).recognize_signature(b"\x01\x02", 5.0)
    assert out4.status == "transient_error"


# ---------------------------------------------------------------------------
# 3. Integração Musical no MicroBatchPipeline (VRAM -> CPU local)
# ---------------------------------------------------------------------------


def test_pipeline_runs_cpu_music_after_gpu_release_and_isolates_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img_path = tmp_path / "photo.jpg"
    vid_music = tmp_path / "music.mp4"
    vid_silent = tmp_path / "silent.mp4"
    vid_fail = tmp_path / "broken_audio.mp4"
    vid_long = tmp_path / "movie.mp4"
    for p in (img_path, vid_music, vid_silent, vid_fail, vid_long):
        p.write_bytes(b"placeholder")

    lifecycle: list[str] = []

    monkeypatch.setattr(
        "worker.pipeline.decode_image_in_ram",
        lambda path: DecodedFrame(timestamp_ms=0, rgb=_make_rgb_frame(1), width=64, height=64),
    )

    def _fake_decode_video(path: Path | str, duration_ms: int | None = None, config: Any = None) -> VideoDecodeResult:
        _ = config
        return VideoDecodeResult(
            status="ok",
            backend="cpu",
            duration_ms=duration_ms or 30_000,
            frames=(DecodedFrame(timestamp_ms=0, rgb=_make_rgb_frame(2), width=64, height=64),),
        )

    monkeypatch.setattr("worker.pipeline.decode_video_frames_in_ram", _fake_decode_video)

    def _fake_extract_audio(path: Path | str, duration_ms: int | None = None, config: Any = None) -> AudioExcerptResult:
        _ = (duration_ms, config)
        name = Path(path).name
        if name == "broken_audio.mp4":
            raise RuntimeError("corrupt audio stream")
        if name == "silent.mp4":
            return AudioExcerptResult(
                status="silent",
                pcm_s16le=b"",
                sample_rate_hz=AUDIO_SAMPLE_RATE_HZ,
                channels=1,
                start_ms=19_500,
                extracted_duration_ms=0,
                rms_dbfs=-60.0,
                used_fallback=True,
            )
        return AudioExcerptResult(
            status="ok",
            pcm_s16le=_make_tone_pcm(500),
            sample_rate_hz=AUDIO_SAMPLE_RATE_HZ,
            channels=1,
            start_ms=10_500,
            extracted_duration_ms=500,
            rms_dbfs=-10.0,
            used_fallback=False,
        )

    monkeypatch.setattr("worker.pipeline.extract_audio_excerpt_in_ram", _fake_extract_audio)

    class _FakeVision:
        def __init__(self) -> None:
            lifecycle.append("vision_open")

        def encode_frames(self, frames: Any) -> np.ndarray:
            arr = np.zeros((len(frames), SIGLIP_VECTOR_DIM), dtype=np.float32)
            arr[:, 0] = 1.0
            return arr

        def close(self) -> None:
            lifecycle.append("vision_close")

    class _FakeFaces:
        def __init__(self) -> None:
            lifecycle.append("faces_open")

        def detect_in_frames(self, frames: Any, *, media_id: int) -> list[FrameFacesResult]:
            return [
                FrameFacesResult(
                    media_id=media_id,
                    frame_ms=f.timestamp_ms,
                    detections=(),
                    stats=FaceFilterStats(0, 0, 0, 0, 0, 0, 0),
                )
                for f in frames
            ]

        def close(self) -> None:
            lifecycle.append("faces_close")

    class _FakeOcr:
        def __init__(self) -> None:
            lifecycle.append("ocr_open")

        def detect_frame(self, frame_rgb: np.ndarray) -> tuple[()]:
            _ = frame_rgb
            return ()

        def close(self) -> None:
            lifecycle.append("ocr_close")

    class _FakeMusicClf:
        def __init__(self) -> None:
            lifecycle.append("music_open")

        def classify_music(self, waveform: np.ndarray) -> YamnetPrediction:
            _ = waveform
            return YamnetPrediction(music_prob=0.88, is_music=True, frames_evaluated=2)

        def close(self) -> None:
            lifecycle.append("music_close")

    class _FakeSigEncoder:
        def encode_signature(self, pcm_s16le: bytes, sample_rate_hz: int = 16_000) -> bytes:
            _ = (pcm_s16le, sample_rate_hz)
            return b"\xde\xad\xbe\xef"

    stages_seen: list[str] = []
    pipeline = MicroBatchPipeline(
        vision_factory=_FakeVision,
        face_detector_factory=_FakeFaces,
        ocr_factory=_FakeOcr,
        music_classifier_factory=_FakeMusicClf,
        signature_encoder_factory=_FakeSigEncoder,
        options=PipelineOptions(
            run_siglip=True,
            run_faces=True,
            run_ocr=True,
            run_music_signature=True,
            min_music_prob=0.25,
        ),
    )

    items = [
        PipelineItemInput(1, img_path, "image", run_ai=True, run_music_signature=True),
        PipelineItemInput(2, vid_long, "video", duration_ms=LONG_VIDEO_THRESHOLD_MS, run_ai=True, run_music_signature=True),
        PipelineItemInput(3, vid_music, "video", duration_ms=30_000, run_ai=True, run_music_signature=True),
        PipelineItemInput(4, vid_silent, "video", duration_ms=30_000, run_ai=True, run_music_signature=True),
        PipelineItemInput(5, vid_fail, "video", duration_ms=30_000, run_ai=True, run_music_signature=True),
    ]
    result = pipeline.process_micro_batch(
        items,
        on_progress=lambda ev: stages_seen.append(ev.stage),
    )

    # Ordem estrita: todos os modelos GPU fechados antes da fase CPU musical abrir.
    assert lifecycle == [
        "vision_open",
        "vision_close",
        "faces_open",
        "faces_close",
        "ocr_open",
        "ocr_close",
        "music_open",
        "music_close",
    ]
    assert "audio_signature" in stages_seen

    by_id = {it.media_id: it for it in result.items}
    assert by_id[1].ai_status == "completed"
    assert by_id[1].music_status == "no_audio"
    assert by_id[1].music_signature_hex is None

    assert by_id[2].skipped_long_video is True
    assert by_id[2].ai_status == "skipped_long_video"
    assert by_id[2].music_status == "no_audio"
    assert by_id[2].music_signature_hex is None

    assert by_id[3].ai_status == "completed"
    assert by_id[3].music_status == "signature_ready"
    assert by_id[3].music_signature_hex == "deadbeef"
    assert by_id[3].to_ipc_dict()["music_signature_hex"] == "deadbeef"

    assert by_id[4].ai_status == "completed"
    assert by_id[4].music_status == "no_music"
    assert by_id[4].music_signature_hex is None

    assert by_id[5].music_status == "failed_retryable"
    assert by_id[5].music_signature_hex is None
    assert "corrupt audio stream" in (by_id[5].error_reason or "")


def test_pipeline_music_missing_factory_raises_model_load_failed(tmp_path: Path) -> None:
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"video")

    pipeline = MicroBatchPipeline(
        options=PipelineOptions(
            run_siglip=False,
            run_faces=False,
            run_ocr=False,
            run_music_signature=True,
        )
    )
    with pytest.raises(PipelineError) as exc_info:
        pipeline.process_micro_batch(
            [PipelineItemInput(1, vid, "video", duration_ms=15_000, run_ai=False, run_music_signature=True)]
        )
    assert exc_info.value.code == PipelineErrorCode.MODEL_LOAD_FAILED


# ---------------------------------------------------------------------------
# 4. Isolamento de fd 1, Lazy Imports e Ciclo Principal NDJSON
# ---------------------------------------------------------------------------


def test_isolate_protocol_stdout_redirects_print_and_fd1_to_stderr() -> None:
    saved_fd1 = os.dup(1)
    saved_fd2 = os.dup(2)
    saved_stdout = sys.stdout
    saved_stderr = sys.stderr

    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    protocol_stream = None
    fake_stderr_stream = None
    old_temp_stdout = None
    try:
        os.dup2(out_w, 1)
        os.dup2(err_w, 2)
        os.close(out_w)
        os.close(err_w)
        out_w = -1
        err_w = -1

        fake_stderr_stream = os.fdopen(os.dup(2), mode="w", encoding="utf-8", buffering=1)
        sys.stderr = fake_stderr_stream
        old_temp_stdout = os.fdopen(os.dup(1), mode="w", encoding="utf-8", buffering=1)
        sys.stdout = old_temp_stdout

        protocol_stream = isolate_protocol_stdout()
        old_temp_stdout.close()
        old_temp_stdout = None

        # Qualquer print() ou escrita direta a fd 1 deve ir apenas para stderr.
        print("noisy python print on stdout")
        os.write(1, b"noisy native c++ write on fd1\n")
        sys.stdout.flush()

        channel = ProtocolChannel(protocol_stream)
        channel.send_envelope(
            "ready",
            {
                "protocol_version": PROTOCOL_VERSION,
                "worker_pid": os.getpid(),
                "python_version": "3.12.0",
                "cuda_available": False,
            },
            job_id="j-iso",
        )
        protocol_stream.close()
        protocol_stream = None

        fake_stderr_stream.flush()
        fake_stderr_stream.close()
        fake_stderr_stream = None
    finally:
        if protocol_stream is not None:
            try:
                protocol_stream.close()
            except Exception:
                pass
        if old_temp_stdout is not None:
            try:
                old_temp_stdout.close()
            except Exception:
                pass
        if fake_stderr_stream is not None:
            try:
                fake_stderr_stream.close()
            except Exception:
                pass
        if out_w != -1:
            os.close(out_w)
        if err_w != -1:
            os.close(err_w)
        os.dup2(saved_fd1, 1)
        os.dup2(saved_fd2, 2)
        os.close(saved_fd1)
        os.close(saved_fd2)
        sys.stdout = saved_stdout
        sys.stderr = saved_stderr

    with os.fdopen(out_r, "rb") as f_out:
        proto_bytes = f_out.read()
    with os.fdopen(err_r, "rb") as f_err:
        stderr_bytes = f_err.read()

    proto_lines = proto_bytes.decode("utf-8").splitlines()
    assert len(proto_lines) == 1
    parsed = json.loads(proto_lines[0])
    assert parsed["type"] == "ready"
    assert parsed["job_id"] == "j-iso"

    stderr_text = stderr_bytes.decode("utf-8")
    assert "noisy python print on stdout" in stderr_text
    assert "noisy native c++ write on fd1" in stderr_text


def test_package_lazy_exports_and_no_top_level_ai_imports() -> None:
    assert callable(worker.main)
    assert hasattr(worker.main, "run_ipc_loop")
    assert "music" in worker.__all__
    assert "main" in worker.__all__
    assert "YamnetCpuClassifier" in worker.__all__

    forbidden = {"torch", "onnxruntime", "insightface", "rapidocr", "shazamio", "shazamio_core"}
    src_root = Path(worker.__file__).resolve().parent
    for filename in ("__init__.py", "main.py", "__main__.py"):
        tree = ast.parse((src_root / filename).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden


def test_ipc_loop_indexing_mode_wires_faces_and_music_and_rejects_music_queue(
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}
    img_path = tmp_path / "a.jpg"
    img_path.write_bytes(b"img")

    def _fake_pipeline_factory(
        options: PipelineOptions,
        runtime_config: WorkerRuntimeConfig,
    ) -> Any:
        captured["options"] = options
        captured["runtime_config"] = runtime_config

        # Valida também que o builder padrão liga face_detector_factory junto com run_faces=True.
        default_pipe = _build_default_pipeline(options, runtime_config)
        assert default_pipe._face_detector_factory is not None

        class _FakePipeline:
            def process_micro_batch(
                self,
                items: Any,
                *,
                on_progress: Any = None,
            ) -> Any:
                from worker.pipeline import (
                    MicroBatchResult,
                    PipelineItemResult,
                    PipelineProgressEvent,
                )

                if on_progress is not None:
                    on_progress(
                        PipelineProgressEvent(
                            stage="faces",
                            completed_items=1,
                            total_items=len(items),
                            vram_allocated_mb=128.0,
                            current_media_id=items[0].media_id,
                        )
                    )
                return MicroBatchResult(
                    batch_index=0,
                    items=(
                        PipelineItemResult(
                            media_id=items[0].media_id,
                            status="ok",
                            skipped_long_video=False,
                            ai_status="ocr_done",
                            music_status="signature_ready",
                            error_reason=None,
                            dhash64=42,
                            frames=(),
                            ocr_text="Lisboa",
                            music_signature_hex="cafebabe",
                        ),
                    ),
                    vram_releases=(),
                    batch_duration_ms=15,
                    processed_count=1,
                    error_count=0,
                    skipped_long_video_count=0,
                )

        return _FakePipeline()

    centroid_vec = [0.0] * FACE_EMBEDDING_DIM
    centroid_vec[0] = 1.0

    commands = [
        # Antes de hello -> HANDSHAKE_REQUIRED
        {
            "type": "process_batch",
            "job_id": "j0",
            "batch_id": "b0",
            "payload": {"items": []},
        },
        # Versão inválida -> PROTOCOL_VERSION_MISMATCH
        {
            "type": "hello",
            "job_id": "j0",
            "batch_id": None,
            "payload": {"protocol_version": 99, "mode": "indexing"},
        },
        # Handshake válido
        {
            "type": "hello",
            "job_id": "j1",
            "batch_id": None,
            "payload": {"protocol_version": 1, "mode": "indexing"},
        },
        # Fila musical recusada em modo indexing
        {
            "type": "run_music_queue",
            "job_id": "j1",
            "batch_id": "m1",
            "payload": {
                "items": [{"media_id": 1, "music_signature_hex": "deadbeef"}],
                "min_interval_ms": 3000,
                "max_consecutive_blocks": 3,
            },
        },
        # Lote válido com run_ai + run_music_signature + known_centroids
        {
            "type": "process_batch",
            "job_id": "j1",
            "batch_id": "b1",
            "payload": {
                "items": [
                    {
                        "media_id": 10,
                        "abs_path": str(img_path),
                        "media_type": "video",
                        "duration_ms": 20_000,
                        "width": 1280,
                        "height": 720,
                        "run_ai": True,
                        "run_music_signature": True,
                    }
                ],
                "known_centroids": [
                    {
                        "person_id": 7,
                        "state": "named",
                        "centroid_f32": centroid_vec,
                    }
                ],
                "options": {
                    "max_frames_per_video": 30,
                    "max_vectors_per_video": 10,
                    "face_min_size_px": 64,
                    "face_min_score": 0.72,
                    "face_match_threshold": 0.58,
                    "ocr_min_confidence": 0.80,
                    "ocr_min_height_px": 16,
                    "yamnet_min_prob": 0.30,
                },
            },
        },
        {"type": "pause", "job_id": "j1", "batch_id": None, "payload": {"reason": "user"}},
        {"type": "resume", "job_id": "j1", "batch_id": None, "payload": {}},
        {"type": "shutdown", "job_id": "j1", "batch_id": None, "payload": {"reason": "done"}},
    ]

    stdin = io.StringIO("\n".join(json.dumps(c) for c in commands) + "\n")
    out = io.StringIO()

    exit_code = run_ipc_loop(
        stdin,
        out,
        runtime_config=WorkerRuntimeConfig(),
        pipeline_factory=_fake_pipeline_factory,
    )
    assert exit_code == 0

    events = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [ev["type"] for ev in events] == [
        "error",       # HANDSHAKE_REQUIRED
        "error",       # PROTOCOL_VERSION_MISMATCH
        "ready",       # hello ok
        "error",       # GPU_FORBIDDEN on run_music_queue
        "progress",    # faces progress
        "batch_result",
        "paused",
        "resumed",
        "goodbye",
    ]
    assert events[0]["payload"]["code"] == "HANDSHAKE_REQUIRED"
    assert events[0]["payload"]["fatal"] is True
    assert events[1]["payload"]["code"] == "PROTOCOL_VERSION_MISMATCH"
    assert events[3]["payload"]["code"] == "GPU_FORBIDDEN"
    assert events[3]["payload"]["fatal"] is True
    assert events[5]["batch_id"] == "b1"
    assert events[5]["payload"]["items"][0]["music_signature_hex"] == "cafebabe"
    assert events[6]["payload"]["last_completed_batch_id"] == "b1"
    assert events[6]["payload"]["vram_released"] is True
    assert events[8]["payload"]["reason"] == "done"

    opts: PipelineOptions = captured["options"]
    assert opts.run_faces is True
    assert opts.run_music_signature is True
    assert opts.min_music_prob == pytest.approx(0.30)
    assert opts.clustering_config.centroid_min_cosine == pytest.approx(0.58)
    assert len(opts.existing_centroids) == 1
    assert opts.existing_centroids[0].person_id == 7


def test_ipc_loop_music_queue_mode_pauses_after_3_blocks_and_never_uses_gpu() -> None:
    calls = {"count": 0}

    class _BlockedClient:
        def recognize_signature(self, signature_bytes: bytes, timeout_s: float) -> MusicLookupOutcome:
            _ = (signature_bytes, timeout_s)
            calls["count"] += 1
            return MusicLookupOutcome(status="blocked", error_reason=f"429 #{calls['count']}")

    commands = [
        {
            "type": "hello",
            "job_id": "jm",
            "batch_id": None,
            "payload": {"protocol_version": 1, "mode": "music_queue"},
        },
        # process_batch recusado no modo music_queue
        {
            "type": "process_batch",
            "job_id": "jm",
            "batch_id": "b1",
            "payload": {"items": []},
        },
        {
            "type": "run_music_queue",
            "job_id": "jm",
            "batch_id": "mq1",
            "payload": {
                "items": [
                    {"media_id": 1, "music_signature_hex": "aa01"},
                    {"media_id": 2, "music_signature_hex": "aa02"},
                    {"media_id": 3, "music_signature_hex": "aa03"},
                    {"media_id": 4, "music_signature_hex": "aa04"},
                ],
                "min_interval_ms": 0,
                "max_consecutive_blocks": 3,
            },
        },
        {"type": "shutdown", "job_id": "jm", "batch_id": None, "payload": {"reason": "rate_limit"}},
    ]

    stdin = io.StringIO("\n".join(json.dumps(c) for c in commands) + "\n")
    out = io.StringIO()

    exit_code = run_ipc_loop(
        stdin,
        out,
        music_client_factory=_BlockedClient,
        music_queue_config=MusicQueueConfig(
            base_interval_s=0.0,
            max_jitter_s=0.0,
            initial_backoff_s=0.0,
            max_backoff_s=0.0,
            max_consecutive_blocks=3,
        ),
    )
    assert exit_code == 0
    assert calls["count"] == 3

    events = [json.loads(line) for line in out.getvalue().splitlines()]
    # Sem evento 'paused' não solicitado: music_result já reporta paused_due_to_rate_limit=True
    # para manter sincronia com Rust WorkerManager.
    assert [ev["type"] for ev in events] == [
        "ready",
        "error",        # process_batch recusado
        "progress",
        "progress",
        "progress",
        "music_result",
        "goodbye",
    ]
    assert events[0]["payload"]["cuda_available"] is False
    assert events[1]["payload"]["code"] == "INVALID_MODE"
    assert events[1]["payload"]["fatal"] is True
    assert all(ev["payload"]["stage"] == "music_lookup" for ev in events[2:5])
    assert all(ev["payload"]["vram_allocated_mb"] is None for ev in events[2:5])
    assert events[5]["payload"]["paused_due_to_rate_limit"] is True
    assert events[5]["payload"]["consecutive_blocks"] == 3
    assert len(events[5]["payload"]["items"]) == 3


def test_ipc_loop_handles_malformed_oversized_and_live_pause_during_music_queue() -> None:
    live_in = _QueueTextInput()
    out = io.StringIO()
    seen_calls: list[int] = []

    class _PausingClient:
        def recognize_signature(self, signature_bytes: bytes, timeout_s: float) -> MusicLookupOutcome:
            _ = timeout_s
            idx = signature_bytes[0]
            seen_calls.append(idx)
            if idx == 1:
                # Simula chegada assíncrona de 'pause' enquanto o item 1 executa.
                live_in.push_line(
                    {"type": "pause", "job_id": "j-live", "batch_id": None, "payload": {"reason": "user"}}
                )
                live_in.wait_until_consumed()
                live_in.push_line({"type": "resume", "job_id": "j-live", "batch_id": None, "payload": {}})
                live_in.close_eof()
            return MusicLookupOutcome(status="matched", title=f"Track {idx}", artist="Artist")

    # 1. JSON malformado e linha acima de max_line_bytes não derrubam o worker.
    live_in.push_line("{not-valid-json")
    live_in.push_line("x" * 600)
    live_in.push_line(
        {
            "type": "hello",
            "job_id": "j-live",
            "batch_id": None,
            "payload": {"protocol_version": 1, "mode": "music_queue"},
        }
    )
    live_in.push_line(
        {
            "type": "run_music_queue",
            "job_id": "j-live",
            "batch_id": "mq-live",
            "payload": {
                "items": [
                    {"media_id": 1, "music_signature_hex": "01aa"},
                    {"media_id": 2, "music_signature_hex": "02bb"},
                    {"media_id": 3, "music_signature_hex": "03cc"},
                ],
                "min_interval_ms": 50,
                "max_consecutive_blocks": 3,
            },
        }
    )

    exit_code = run_ipc_loop(
        live_in,
        out,
        music_client_factory=_PausingClient,
        music_queue_config=MusicQueueConfig(
            base_interval_s=0.0,
            max_jitter_s=0.0,
            initial_backoff_s=0.0,
            max_backoff_s=0.0,
        ),
        max_line_bytes=512,
    )
    assert exit_code == 0
    assert seen_calls == [1]

    events = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [ev["type"] for ev in events] == [
        "error",        # INVALID_JSON
        "error",        # PAYLOAD_TOO_LARGE
        "ready",
        "progress",
        "music_result",
        "paused",
        "resumed",
    ]
    assert events[0]["payload"]["code"] == "INVALID_JSON"
    assert events[1]["payload"]["code"] == "PAYLOAD_TOO_LARGE"
    assert len(events[4]["payload"]["items"]) == 1
    assert events[5]["payload"]["last_completed_batch_id"] == "mq-live"


def test_ipc_loop_live_pause_during_process_batch_finishes_batch_then_pauses(
    tmp_path: Path,
) -> None:
    live_in = _QueueTextInput()
    out = io.StringIO()
    img = tmp_path / "img.jpg"
    img.write_bytes(b"img")

    def _pausing_pipeline_factory(
        options: PipelineOptions,
        runtime_config: WorkerRuntimeConfig,
    ) -> Any:
        _ = (options, runtime_config)

        class _Pipe:
            def process_micro_batch(self, items: Any, *, on_progress: Any = None) -> Any:
                from worker.pipeline import MicroBatchResult, PipelineItemResult

                _ = on_progress
                # Envia 'pause' em stdin durante a execução do micro-lote.
                live_in.push_line(
                    {"type": "pause", "job_id": "jb", "batch_id": None, "payload": {"reason": "user"}}
                )
                live_in.wait_until_consumed()
                live_in.push_line(
                    {"type": "shutdown", "job_id": "jb", "batch_id": None, "payload": {"reason": "end"}}
                )
                return MicroBatchResult(
                    batch_index=0,
                    items=(
                        PipelineItemResult(
                            media_id=items[0].media_id,
                            status="ok",
                            skipped_long_video=False,
                            ai_status="ocr_done",
                            music_status="no_audio",
                            error_reason=None,
                            dhash64=1,
                            frames=(),
                            ocr_text=None,
                            music_signature_hex=None,
                        ),
                    ),
                    vram_releases=(),
                    batch_duration_ms=5,
                    processed_count=1,
                    error_count=0,
                    skipped_long_video_count=0,
                )

        return _Pipe()

    live_in.push_line(
        {
            "type": "hello",
            "job_id": "jb",
            "batch_id": None,
            "payload": {"protocol_version": 1, "mode": "indexing"},
        }
    )
    live_in.push_line(
        {
            "type": "process_batch",
            "job_id": "jb",
            "batch_id": "b-live",
            "payload": {
                "items": [
                    {
                        "media_id": 99,
                        "abs_path": str(img),
                        "media_type": "image",
                        "duration_ms": None,
                        "width": 64,
                        "height": 64,
                        "run_ai": True,
                        "run_music_signature": False,
                    }
                ],
                "known_centroids": [],
                "options": {},
            },
        }
    )

    exit_code = run_ipc_loop(
        live_in,
        out,
        runtime_config=WorkerRuntimeConfig(),
        pipeline_factory=_pausing_pipeline_factory,
    )
    assert exit_code == 0

    events = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [ev["type"] for ev in events] == [
        "ready",
        "batch_result",
        "paused",
        "goodbye",
    ]
    assert events[1]["batch_id"] == "b-live"
    assert events[2]["payload"]["last_completed_batch_id"] == "b-live"
    assert events[2]["payload"]["vram_released"] is True


def test_protocol_channel_enforces_max_line_bytes_and_rejects_nan() -> None:
    buf = io.StringIO()
    channel = ProtocolChannel(buf, max_line_bytes=128)

    with pytest.raises(ProtocolError) as exc_large:
        channel.send_envelope("progress", {"blob": "a" * 200})
    assert exc_large.value.code == "PAYLOAD_TOO_LARGE"

    with pytest.raises(ProtocolError) as exc_nan:
        channel.send_envelope("progress", {"vram_allocated_mb": float("nan")})
    assert exc_nan.value.code == "PROTOCOL_SERIALIZATION_ERROR"


def test_ipc_loop_reports_fatal_error_when_batch_result_exceeds_max_line_bytes(
    tmp_path: Path,
) -> None:
    img = tmp_path / "big.jpg"
    img.write_bytes(b"img")

    def _huge_result_factory(
        options: PipelineOptions,
        runtime_config: WorkerRuntimeConfig,
    ) -> Any:
        _ = (options, runtime_config)

        class _Pipe:
            def process_micro_batch(self, items: Any, *, on_progress: Any = None) -> Any:
                from worker.pipeline import MicroBatchResult, PipelineItemResult

                _ = on_progress
                return MicroBatchResult(
                    batch_index=0,
                    items=(
                        PipelineItemResult(
                            media_id=items[0].media_id,
                            status="ok",
                            skipped_long_video=False,
                            ai_status="ocr_done",
                            music_status="no_audio",
                            error_reason=None,
                            dhash64=1,
                            frames=(),
                            ocr_text="A" * 1000,
                            music_signature_hex=None,
                        ),
                    ),
                    vram_releases=(),
                    batch_duration_ms=5,
                    processed_count=1,
                    error_count=0,
                    skipped_long_video_count=0,
                )

        return _Pipe()

    commands = [
        {"type": "hello", "job_id": "j1", "batch_id": None, "payload": {"protocol_version": 1, "mode": "indexing"}},
        {
            "type": "process_batch",
            "job_id": "j1",
            "batch_id": "b-big",
            "payload": {
                "items": [
                    {
                        "media_id": 1,
                        "abs_path": str(img),
                        "media_type": "image",
                        "duration_ms": None,
                        "width": 64,
                        "height": 64,
                        "run_ai": True,
                        "run_music_signature": False,
                    }
                ],
                "known_centroids": [],
                "options": {},
            },
        },
        {"type": "shutdown", "job_id": "j1", "batch_id": None, "payload": {"reason": "done"}},
    ]
    stdin = io.StringIO("\n".join(json.dumps(c) for c in commands) + "\n")
    out = io.StringIO()

    exit_code = run_ipc_loop(
        stdin,
        out,
        runtime_config=WorkerRuntimeConfig(),
        pipeline_factory=_huge_result_factory,
        max_line_bytes=512,
    )
    assert exit_code == 0
    events = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [ev["type"] for ev in events] == ["ready", "error", "goodbye"]
    assert events[1]["payload"]["code"] == "PAYLOAD_TOO_LARGE"
    assert events[1]["payload"]["fatal"] is True


def test_worker_runtime_config_from_env_discovers_defaults_and_overrides(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    (models_dir / "siglip2").mkdir(parents=True)
    (models_dir / "siglip2" / "vision_model.onnx").write_bytes(b"s")
    (models_dir / "insightface").mkdir(parents=True)
    (models_dir / "yamnet").mkdir(parents=True)
    (models_dir / "yamnet" / "yamnet.onnx").write_bytes(b"y")
    (models_dir / "ocr").mkdir(parents=True)
    (models_dir / "ocr" / "det.onnx").write_bytes(b"d")
    (models_dir / "ocr" / "rec.onnx").write_bytes(b"r")

    default_cfg = WorkerRuntimeConfig.from_env(env={}, models_dir=models_dir)
    assert default_cfg.siglip_model_path == models_dir / "siglip2" / "vision_model.onnx"
    assert default_cfg.face_model_dir == models_dir / "insightface"
    assert default_cfg.yamnet_model_path == models_dir / "yamnet" / "yamnet.onnx"
    assert default_cfg.ocr_config is not None
    assert default_cfg.ocr_config.det_model_path == models_dir / "ocr" / "det.onnx"
    assert default_cfg.ocr_config.rec_model_path == models_dir / "ocr" / "rec.onnx"
    assert default_cfg.use_cuda is True
    assert default_cfg.allow_cpu_fallback is False

    custom_siglip = tmp_path / "custom_siglip.onnx"
    override_cfg = WorkerRuntimeConfig.from_env(
        env={
            "GALERIA_SIGLIP_MODEL_PATH": str(custom_siglip),
            "GALERIA_USE_CUDA": "0",
            "GALERIA_ALLOW_CPU_FALLBACK": "true",
            "GALERIA_FFMPEG_PATH": str(tmp_path / "ffmpeg.exe"),
        },
        models_dir=models_dir,
    )
    assert override_cfg.siglip_model_path == custom_siglip
    assert override_cfg.use_cuda is False
    assert override_cfg.allow_cpu_fallback is True
    assert override_cfg.ffmpeg_path == tmp_path / "ffmpeg.exe"
    assert override_cfg.ocr_config is not None
    assert override_cfg.ocr_config.use_cuda is False
    assert override_cfg.ocr_config.allow_cpu_fallback is True

    # Layout canónico da pasta models/ do repositório (vision_model_fp16, antelopev2, PP-OCRv6_*_medium, yamnet.onnx).
    canonical_dir = tmp_path / "canonical_models"
    (canonical_dir / "siglip2").mkdir(parents=True)
    (canonical_dir / "siglip2" / "vision_model_fp16.onnx").write_bytes(b"s16")
    (canonical_dir / "antelopev2").mkdir(parents=True)
    (canonical_dir / "yamnet.onnx").write_bytes(b"y")
    (canonical_dir / "ocr").mkdir(parents=True)
    (canonical_dir / "ocr" / "PP-OCRv6_det_medium.onnx").write_bytes(b"d6")
    (canonical_dir / "ocr" / "PP-OCRv6_rec_medium.onnx").write_bytes(b"r6")

    canonical_cfg = WorkerRuntimeConfig.from_env(env={}, models_dir=canonical_dir)
    assert canonical_cfg.siglip_model_path == canonical_dir / "siglip2" / "vision_model_fp16.onnx"
    assert canonical_cfg.face_model_dir == canonical_dir / "antelopev2"
    assert canonical_cfg.yamnet_model_path == canonical_dir / "yamnet.onnx"
    assert canonical_cfg.ocr_config is not None
    assert canonical_cfg.ocr_config.det_model_path == canonical_dir / "ocr" / "PP-OCRv6_det_medium.onnx"
    assert canonical_cfg.ocr_config.rec_model_path == canonical_dir / "ocr" / "PP-OCRv6_rec_medium.onnx"


def test_worker_runtime_config_discovers_repo_models_dir_when_present() -> None:
    repo_models = Path(__file__).resolve().parents[2] / "models"
    if not repo_models.is_dir():
        pytest.skip("Pasta models/ não existe na raiz do repositório.")

    cfg = WorkerRuntimeConfig.from_env(env={})
    assert cfg.siglip_model_path == repo_models / "siglip2" / "vision_model_fp16.onnx"
    assert cfg.face_model_dir == repo_models / "antelopev2"
    assert cfg.yamnet_model_path == repo_models / "yamnet.onnx"
    assert cfg.ocr_config is not None
    assert cfg.ocr_config.det_model_path == repo_models / "ocr" / "PP-OCRv6_det_medium.onnx"
    assert cfg.ocr_config.rec_model_path == repo_models / "ocr" / "PP-OCRv6_rec_medium.onnx"
