"""Unit tests for Skydive feedback system, STT runtime fallback, and HID key aliases."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from owndive.capture.stt import FasterWhisperSTT
from owndive.config import AudioConfig, ControlConfig, FeedbackConfig, load_config
from owndive.control.hid import HIDExecutor
from owndive.feedback import VoiceFeedback


def test_feedback_config_loads_from_yaml() -> None:
    cfg = load_config("config.yaml")
    assert cfg.feedback.enabled is True
    assert cfg.feedback.tts_enabled is False
    assert cfg.feedback.chimes_enabled is True
    assert cfg.audio.stt_device == "auto"
    assert cfg.audio.stt_language == "zh"


def test_voice_feedback_echo_suppression_window() -> None:
    fb = VoiceFeedback(FeedbackConfig(enabled=True, tts_enabled=False, chimes_enabled=False))
    assert fb.is_mic_suppressed() is False
    fb.extend_echo_suppression(1.0)
    assert fb.is_mic_suppressed() is True

    # Disabled feedback never suppresses mic
    fb_off = VoiceFeedback(FeedbackConfig(enabled=False))
    fb_off.extend_echo_suppression(5.0)
    assert fb_off.is_mic_suppressed() is False


def test_stt_runtime_cuda_error_falls_back_to_cpu() -> None:
    cfg = AudioConfig(stt_device="auto", stt_compute_type="int8", stt_model_size="small")
    stt = FasterWhisperSTT(cfg)

    failing_model = MagicMock()
    failing_model.transcribe.side_effect = RuntimeError(
        "Library cublas64_12.dll is not found or cannot be loaded"
    )
    ok_model = MagicMock()
    ok_model.transcribe.return_value = ([SimpleNamespace(text="打开飞书")], None)

    stt._model = failing_model
    stt._active_device = "auto"

    with patch("faster_whisper.WhisperModel", return_value=ok_model) as mock_cls:
        result = stt.transcribe_sync(np.ones(1600, dtype=np.float32) * 0.1)

    assert result == "打开飞书"
    assert stt._active_device == "cpu"
    mock_cls.assert_called_once_with("small", device="cpu", compute_type="int8")


def test_hid_resolves_arrow_and_function_keys() -> None:
    executor = HIDExecutor(ControlConfig(dry_run=True))
    fake_keys = SimpleNamespace(
        ctrl="CTRL",
        cmd="CMD",
        alt="ALT",
        shift="SHIFT",
        enter="ENTER",
        tab="TAB",
        esc="ESC",
        space="SPACE",
        backspace="BACKSPACE",
        delete="DELETE",
        up="UP",
        down="DOWN",
        left="LEFT",
        right="RIGHT",
        home="HOME",
        end="END",
        page_up="PAGE_UP",
        page_down="PAGE_DOWN",
        f5="F5",
        f12="F12",
    )
    executor._key_cls = fake_keys
    assert executor._resolve_key("up") == "UP"
    assert executor._resolve_key("page_down") == "PAGE_DOWN"
    assert executor._resolve_key("f5") == "F5"
    assert executor._resolve_key("f12") == "F12"
