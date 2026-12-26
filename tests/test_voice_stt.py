"""Unit tests for Faster-Whisper STT wrapper, VAD voice barge-in, and WebRTC audio track."""

import asyncio
import numpy as np

from owndive.capture.stt import (
    FasterWhisperSTT,
    UtteranceSegmenter,
    pcm16_bytes_to_float32,
    resample_linear,
)
from owndive.config import AudioConfig
from owndive.transport.signaling import DataChannelMessage, MessageType
from owndive.transport.tracks import MicrophoneAudioTrack


def test_utterance_segmenter_triggers_barge_in_and_emits_utterance() -> None:
    barge_in_calls = {"count": 0}
    cfg = AudioConfig(
        sample_rate=16000,
        vad_energy_threshold=0.05,
        min_speech_sec=0.2,
        silence_timeout_sec=0.2,
    )
    seg = UtteranceSegmenter(
        cfg,
        on_speech_start=lambda: barge_in_calls.__setitem__("count", barge_in_calls["count"] + 1),
    )

    chunk_len = 1600  # 100 ms at 16 kHz
    silence = np.zeros(chunk_len, dtype=np.float32)
    voiced = np.full(chunk_len, 0.25, dtype=np.float32)

    # Idle silence does not trigger barge-in
    assert seg.feed(silence) is None
    assert barge_in_calls["count"] == 0

    # 300 ms speech triggers barge-in exactly once
    assert seg.feed(voiced) is None
    assert barge_in_calls["count"] == 1
    assert seg.feed(voiced) is None
    assert seg.feed(voiced) is None
    assert barge_in_calls["count"] == 1

    # 200 ms trailing silence completes utterance
    assert seg.feed(silence) is None
    utterance = seg.feed(silence)
    assert utterance is not None
    assert utterance.size == 5 * chunk_len


def test_resample_linear_and_pcm16_conversion() -> None:
    raw_i16 = np.array([0, 16384, -16384, 32767], dtype=np.int16).tobytes()
    f32 = pcm16_bytes_to_float32(raw_i16)
    assert abs(f32[1] - 0.5) < 1e-3
    assert abs(f32[2] + 0.5) < 1e-3

    # 48 kHz -> 16 kHz reduces sample count by 3x
    src = np.ones(4800, dtype=np.float32)
    dst = resample_linear(src, 48000, 16000)
    assert dst.size == 1600


def test_faster_whisper_stt_async_override() -> None:
    stt = FasterWhisperSTT(
        AudioConfig(),
        transcribe_override=lambda arr: f"stop and open terminal ({arr.size} samples)",
    )
    result = asyncio.run(stt.transcribe(np.ones(3200, dtype=np.float32)))
    assert "open terminal" in result


def test_microphone_audio_track_synthetic_20ms_packets() -> None:
    track = MicrophoneAudioTrack(AudioConfig(sample_rate=16000), synthetic=True)
    pcm = track.next_pcm16_samples()
    assert pcm.dtype == np.int16
    assert pcm.size == 320  # 20ms at 16kHz


def test_barge_in_datachannel_message_roundtrip() -> None:
    msg = DataChannelMessage(MessageType.BARGE_IN, {"reason": "user_speech_started"})
    decoded = DataChannelMessage.from_json(msg.to_json())
    assert decoded.type == MessageType.BARGE_IN
    assert decoded.payload["reason"] == "user_speech_started"
