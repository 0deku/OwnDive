"""Unit tests for Skydive V2: voice self-wipe fix, window actions, audio mute, and Qt6 HUD."""

import asyncio

import numpy as np

from owndive.capture import AudioStreamer, UtteranceSegmenter, list_input_devices
from owndive.config import AudioConfig, ControlConfig, FeedbackConfig, OverlayConfig
from owndive.control import HIDExecutor, HumanInterruptGuard, list_visible_windows
from owndive.feedback import VoiceFeedback
from owndive.protocol import ActionType, parse_model_output


def test_notify_listening_does_not_suppress_mic() -> None:
    """Regression test: starting to speak must NEVER mute/wipe the active utterance."""
    fb = VoiceFeedback(FeedbackConfig(enabled=True, tts_enabled=False, chimes_enabled=True))
    fb.notify_listening()
    assert fb.is_mic_suppressed() is False


def test_voice_barge_in_keeps_utterance_intact_to_completion() -> None:
    fb = VoiceFeedback(FeedbackConfig(enabled=True, tts_enabled=False, chimes_enabled=True))
    cfg = AudioConfig(sample_rate=16000, vad_energy_threshold=0.015, min_speech_sec=0.2, silence_timeout_sec=0.2)
    barge_in_count = {"n": 0}

    def on_start() -> None:
        barge_in_count["n"] += 1
        fb.notify_listening()

    seg = UtteranceSegmenter(cfg, on_speech_start=on_start)
    chunk = 800  # 50 ms
    voiced = np.full(chunk, 0.2, dtype=np.float32)
    silent = np.zeros(chunk, dtype=np.float32)

    emitted = None
    for frame in [voiced] * 8 + [silent] * 5:
        if fb.is_mic_suppressed():
            seg.reset()
            continue
        res = seg.feed(frame)
        if res is not None:
            emitted = res

    assert barge_in_count["n"] == 1
    assert emitted is not None
    assert emitted.size >= 8 * chunk


def test_parse_and_dry_run_focus_window_and_open_app() -> None:
    raw = """{
      "thought": "Switch to Feishu first",
      "message": "正在切换到飞书",
      "actions": [
        {"type": "focus_window", "text": "飞书"},
        {"type": "open_app", "text": "飞书"}
      ]
    }"""
    out = parse_model_output(raw)
    assert [a.type for a in out.actions] == [ActionType.FOCUS_WINDOW, ActionType.OPEN_APP]

    hid = HIDExecutor(ControlConfig(dry_run=True))
    res = asyncio.run(hid.execute(out.actions[0], (1920, 1080)))
    assert "focus_window" in res


def test_list_visible_windows_and_audio_mute() -> None:
    wins = list_visible_windows(max_count=10)
    assert isinstance(wins, list)
    assert all(isinstance(w, str) and w for w in wins)

    devs = list_input_devices()
    assert isinstance(devs, list)

    q = asyncio.Queue(maxsize=4)
    levels = []
    streamer = AudioStreamer(AudioConfig(enabled=True), q, on_level=levels.append)
    assert streamer.is_muted is False
    streamer.set_muted(True)
    assert streamer.is_muted is True
    assert levels[-1] == 0.0


def test_ctrl_shift_space_summons_hud() -> None:
    summoned = []
    guard = HumanInterruptGuard(ControlConfig(), on_summon=lambda: summoned.append(True))
    guard.handle_key_press("ctrl_l", injected=False)
    guard.handle_key_press("shift_l", injected=False)
    assert guard.handle_key_press("space", injected=False) == "summon"
    assert summoned == [True]
    guard.handle_key_release("shift_l")
    guard.handle_key_release("ctrl_l")


def test_qt_skydive_hud_lifecycle() -> None:
    import time

    from owndive.overlay import ScreenOverlayHUD

    hud = ScreenOverlayHUD(OverlayConfig(enabled=True))
    assert hud._qt_hud is not None
    hud.start()
    hud.set_audio_level(0.05)
    hud.set_state("working")
    hud.add_transcript("user", "测试语音指令")
    hud.show_toast("测试", "详情", level="done", ttl_sec=1.0)
    hud.add_annotation("circle", 300, 300, label="点击")
    time.sleep(0.4)
    hud.stop()
    assert hud._qt_hud._thread is None  # type: ignore[attr-defined]


def test_stt_simplified_chinese_prompt_and_vad_config() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from owndive.capture.stt import FasterWhisperSTT
    from owndive.config import load_config

    cfg = load_config("config.yaml")
    assert cfg.audio.vad_energy_threshold == 0.032
    assert cfg.audio.barge_in_onset_sec == 0.18
    assert cfg.audio.min_speech_sec == 0.22
    assert "large-v3-turbo" in cfg.audio.stt_model_size
    assert cfg.audio.stt_beam_size == 5
    assert cfg.audio.pre_roll_sec == 0.30
    assert cfg.audio.stt_hotwords and "张三" in cfg.audio.stt_hotwords
    assert cfg.audio.stt_initial_prompt and "简体中文" in cfg.audio.stt_initial_prompt

    stt = FasterWhisperSTT(cfg.audio)
    fake_model = MagicMock()
    fake_model.transcribe.return_value = ([SimpleNamespace(text="帮我打开飞书")], None)
    stt._model = fake_model
    stt._active_device = "cpu"
    res = stt.transcribe_sync(np.ones(1600, dtype=np.float32) * 0.1, hotwords="飞书 评估组")
    assert res == "帮我打开飞书"
    kwargs = fake_model.transcribe.call_args.kwargs
    assert kwargs["initial_prompt"] == cfg.audio.stt_initial_prompt
    assert kwargs["condition_on_previous_text"] is False
    assert kwargs["beam_size"] == 5
    assert kwargs["hallucination_silence_threshold"] == 0.8
    assert "飞书" in kwargs["hotwords"] and "张三" in kwargs["hotwords"] and "评估组" in kwargs["hotwords"]


def test_intent_epoch_increments_only_on_non_empty_intent() -> None:
    from owndive.config import OwnDiveConfig
    from owndive.engine import OwnDiveEngine

    cfg = OwnDiveConfig()
    cfg.overlay.enabled = False
    cfg.feedback.enabled = False
    cfg.audio.enabled = False
    engine = OwnDiveEngine(cfg)
    assert engine._intent_epoch == 0
    asyncio.run(engine.submit_intent("   ", source="voice"))
    assert engine._intent_epoch == 0
    asyncio.run(engine.submit_intent("打开飞书", source="voice"))
    assert engine._intent_epoch == 1


def test_ask_action_and_multi_turn_context_carry_over() -> None:
    from owndive.config import OwnDiveConfig
    from owndive.engine import OwnDiveEngine

    raw = '{"thought": "缺少消息内容", "message": "你想给张三发什么？", "actions": [{"type": "ask", "text": "你想给张三发什么？"}]}'
    out = parse_model_output(raw)
    assert len(out.actions) == 1
    assert out.actions[0].type == ActionType.ASK
    assert out.actions[0].text == "你想给张三发什么？"

    cfg = OwnDiveConfig()
    cfg.overlay.enabled = False
    cfg.feedback.enabled = False
    cfg.audio.enabled = False
    engine = OwnDiveEngine(cfg)

    # Simulate model having paused via ASK
    engine._awaiting_user_reply = True
    engine._suspended_goal = "给张三发消息"
    engine._pending_question = "发什么内容？"
    asyncio.run(engine.submit_intent("你好", source="voice"))
    assert engine._awaiting_user_reply is False
    assert "给张三发消息" in engine.current_goal
    assert "你好" in engine.current_goal

    # Cancel phrase clears suspended ask cleanly
    engine._awaiting_user_reply = True
    engine._suspended_goal = "给张三发消息"
    engine._pending_question = "发什么内容？"
    engine.current_goal = ""
    asyncio.run(engine.submit_intent("取消", source="voice"))
    assert engine._awaiting_user_reply is False
    assert engine.current_goal == ""


def test_pre_roll_normalization_and_single_model_load_lock() -> None:
    import threading
    import time
    from unittest.mock import patch

    from owndive.capture.stt import FasterWhisperSTT, normalize_utterance_audio

    # 1. Pre-roll buffer retains unvoiced chunk before speech onset
    cfg = AudioConfig(
        sample_rate=16000,
        vad_energy_threshold=0.02,
        min_speech_sec=0.1,
        silence_timeout_sec=0.1,
        pre_roll_sec=0.2,
    )
    seg = UtteranceSegmenter(cfg)
    chunk_len = 800  # 50ms
    quiet_prefix = np.zeros(chunk_len, dtype=np.float32)
    voiced = np.full(chunk_len, 0.2, dtype=np.float32)
    seg.feed(quiet_prefix)
    seg.feed(quiet_prefix)
    seg.feed(voiced)
    seg.feed(voiced)
    seg.feed(quiet_prefix)
    utt = seg.feed(quiet_prefix)
    assert utt is not None
    assert utt.size == 6 * chunk_len  # 2 pre-roll + 2 voiced + 2 trailing silence

    # 2. Gentle gain normalization boosts quiet speech without amplifying silence
    quiet_speech = np.full(1600, 0.05, dtype=np.float32)
    boosted = normalize_utterance_audio(quiet_speech)
    assert float(np.max(np.abs(boosted))) > 0.5
    dead_silence = np.full(1600, 0.001, dtype=np.float32)
    assert float(np.max(np.abs(normalize_utterance_audio(dead_silence)))) == float(np.max(np.abs(dead_silence)))

    # 3. Concurrent _ensure_model() calls construct WhisperModel only ONCE
    load_count = {"n": 0}

    def fake_whisper(*_args, **_kwargs):
        time.sleep(0.05)
        load_count["n"] += 1
        return object()

    stt = FasterWhisperSTT(AudioConfig(stt_device="cpu"))
    with patch("faster_whisper.WhisperModel", side_effect=fake_whisper):
        threads = [threading.Thread(target=stt._ensure_model) for _ in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    assert load_count["n"] == 1


def test_noise_spike_does_not_trigger_or_deadlock_barge_in() -> None:
    events = []
    cfg = AudioConfig(
        sample_rate=16000,
        vad_energy_threshold=0.032,
        barge_in_onset_sec=0.18,
        min_speech_sec=0.25,
        silence_timeout_sec=0.10,
    )
    seg = UtteranceSegmenter(
        cfg,
        on_speech_start=lambda: events.append("start"),
        on_speech_cancel=lambda: events.append("cancel"),
    )
    chunk_len = 800  # 50ms
    loud = np.full(chunk_len, 0.2, dtype=np.float32)
    quiet = np.zeros(chunk_len, dtype=np.float32)

    # 1. Single 50ms loud click/tap -> zero barge-in triggers
    seg.feed(loud)
    seg.feed(quiet)
    seg.feed(quiet)
    assert events == []

    # 2. 200ms burst (>= 0.18s onset, < 0.25s min_speech) -> fires start then cancel (no deadlock!)
    for _ in range(4):
        seg.feed(loud)
    seg.feed(quiet)
    seg.feed(quiet)
    assert events == ["start", "cancel"]


def test_skydive_line_dsl_parser_and_safety_refinement() -> None:
    from owndive.config import BrainConfig, SafetyConfig
    from owndive.protocol import RiskLevel, parse_dsl_output
    from owndive.safety import TwoTierSafetyStack

    sample = """
msg 切换到飞书
focus 飞书
inspect
click 879,896
type 中午好
key ctrl+enter
drag 100,200 500,600
scroll 0,-3
wait 0.4
annotate box 500,500 搜索框
confirm 删除重要文件
click 200,300
ask 你想发什么？
done 已发送中午好
"""
    out = parse_dsl_output(sample)
    assert out.message == "切换到飞书"
    types = [a.type for a in out.actions]
    assert types == [
        ActionType.FOCUS_WINDOW,
        ActionType.INSPECT,
        ActionType.CLICK,
        ActionType.TYPE,
        ActionType.HOTKEY,
        ActionType.DRAG,
        ActionType.SCROLL,
        ActionType.WAIT,
        ActionType.ANNOTATE,
        ActionType.CLICK,
        ActionType.ASK,
        ActionType.DONE,
    ]
    assert abs((out.actions[2].x or 0) - 0.879) < 1e-4
    assert out.actions[4].keys == ["ctrl", "enter"]
    # confirm attaches high_consequence=True to the next action only
    assert out.actions[2].high_consequence is False
    assert out.actions[9].high_consequence is True
    assert out.actions[9].reason == "删除重要文件"
    assert out.actions[-1].text == "已发送中午好"

    # Routine send click passes Tier-1 SAFE unless high_consequence=True
    stack = TwoTierSafetyStack(SafetyConfig(), BrainConfig())
    v_send = stack.tier1_probe(parse_dsl_output("click 100,200").actions[0])
    assert v_send.level == RiskLevel.SAFE
    v_confirm = stack.tier1_probe(out.actions[9])
    assert v_confirm.level == RiskLevel.REVIEW_PAUSE
    # Explicit reason "delete" still triggers REVIEW_PAUSE
    del_cmd = parse_dsl_output("click 100,200").actions[0]
    del_cmd.reason = "Delete project folder"
    assert stack.tier1_probe(del_cmd).level == RiskLevel.REVIEW_PAUSE
