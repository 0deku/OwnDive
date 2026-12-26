"""Unit tests for Qwen3.5 local serving configuration and enable_thinking toggle."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any, Dict, List
from unittest.mock import patch

from owndive.brain.vlm_stream import VLMStreamBrain
from owndive.config import BrainConfig, SafetyConfig, load_config
from owndive.protocol import ActionCommand, ActionType, FrameEvent, RiskLevel
from owndive.safety.two_tier import TwoTierSafetyStack


def _dummy_frame() -> FrameEvent:
    return FrameEvent(
        timestamp=0.0,
        frame_id=1,
        width=64,
        height=64,
        screen_width=1920,
        screen_height=1080,
        jpeg_b64="AAAA",
        diff_score=10.0,
    )


def test_load_config_qwen35_defaults(monkeypatch) -> None:
    for var in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OWNDIVE_MODEL",
        "OWNDIVE_SAFETY_MODEL",
        "OWNDIVE_ENABLE_THINKING",
    ):
        monkeypatch.delenv(var, raising=False)
    with patch("owndive.config.load_dotenv"):
        cfg = load_config("config.yaml")
    assert cfg.brain.model == "Qwen/Qwen3-VL-32B-Instruct-FP8"
    assert cfg.brain.safety_model == "Qwen/Qwen3-VL-32B-Instruct-FP8"
    assert cfg.brain.base_url == "http://127.0.0.1:8000/v1"
    assert cfg.brain.enable_thinking is None
    assert cfg.brain.temperature == 0.2
    assert cfg.brain.max_tokens == 1024
    assert cfg.brain.auto_manage_server is True


def test_load_config_enable_thinking_env_override(monkeypatch) -> None:
    monkeypatch.setenv("OWNDIVE_ENABLE_THINKING", "true")
    with patch("owndive.config.load_dotenv"):
        cfg = load_config("config.yaml")
    assert cfg.brain.enable_thinking is True

    monkeypatch.setenv("OWNDIVE_ENABLE_THINKING", "false")
    with patch("owndive.config.load_dotenv"):
        cfg2 = load_config("config.yaml")
    assert cfg2.brain.enable_thinking is False

    monkeypatch.setenv("OWNDIVE_ENABLE_THINKING", "null")
    with patch("owndive.config.load_dotenv"):
        cfg3 = load_config("config.yaml")
    assert cfg3.brain.enable_thinking is None

    monkeypatch.setenv("OWNDIVE_ENABLE_THINKING", "")
    with patch("owndive.config.load_dotenv"):
        cfg4 = load_config("config.yaml")
    assert cfg4.brain.enable_thinking is None


def test_vlm_stream_payload_enable_thinking() -> None:
    captured: List[Dict[str, Any]] = []

    class _FakeStreamResp:
        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"msg 测试\\n"}}]}'
            yield "data: [DONE]"

    class _FakeClient:
        @asynccontextmanager
        async def stream(self, _method: str, _url: str, json: Dict[str, Any]):
            captured.append(json)
            yield _FakeStreamResp()

        async def post(self, _url: str, json: Dict[str, Any]):
            captured.append(json)

            class _Resp:
                def raise_for_status(self) -> None:
                    return None

                def json(self_inner):
                    return {"choices": [{"message": {"content": '{"thought":"ok","actions":[]}'}}]}

            return _Resp()

    async def _run() -> None:
        brain_on = VLMStreamBrain(BrainConfig(enable_thinking=True, max_tokens=2048))
        brain_on._client = _FakeClient()  # type: ignore[assignment]
        items_on = [x async for x in brain_on.step_stream("test", [_dummy_frame()], [], [])]
        assert items_on == [("msg", "测试")]
        await brain_on.step("test", [_dummy_frame()], [], [])

        brain_off = VLMStreamBrain(BrainConfig(enable_thinking=False, max_tokens=2048))
        brain_off._client = _FakeClient()  # type: ignore[assignment]
        items = [x async for x in brain_off.step_stream("test", [_dummy_frame()], [], [])]
        assert items == [("msg", "测试")]
        await brain_off.step("test", [_dummy_frame()], [], [])

        brain_none = VLMStreamBrain(BrainConfig(enable_thinking=None, max_tokens=2048))
        brain_none._client = _FakeClient()  # type: ignore[assignment]
        _ = [x async for x in brain_none.step_stream("test", [_dummy_frame()], [], [])]
        await brain_none.step("test", [_dummy_frame()], [], [])

    asyncio.run(_run())
    assert len(captured) == 6
    assert captured[0]["chat_template_kwargs"] == {"enable_thinking": True}
    assert captured[0]["max_tokens"] == 2048
    assert captured[1]["chat_template_kwargs"] == {"enable_thinking": True}
    assert captured[2]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured[2]["max_tokens"] == 512
    assert captured[3]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in captured[4]
    assert "chat_template_kwargs" not in captured[5]


def test_vlm_stream_filters_reasoning_content_and_cross_chunk_think_tags() -> None:
    chunks = [
        {"choices": [{"delta": {"reasoning_content": "click 10,10\n思考过程"}}]},
        {"choices": [{"delta": {"content": "<thi"}}]},
        {"choices": [{"delta": {"content": "nk>click 20,20\n</th"}}]},
        {"choices": [{"delta": {"content": "ink>\nmsg 精确定位\nclick 500,600\n"}}]},
    ]

    class _FakeStreamResp:
        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self):
            for ch in chunks:
                yield f"data: {json.dumps(ch, ensure_ascii=False)}"
            yield "data: [DONE]"

    class _FakeClient:
        @asynccontextmanager
        async def stream(self, _method: str, _url: str, json: Dict[str, Any]):
            yield _FakeStreamResp()

    async def _run():
        brain = VLMStreamBrain(BrainConfig(enable_thinking=True, max_tokens=2048))
        brain._client = _FakeClient()  # type: ignore[assignment]
        return [x async for x in brain.step_stream("test", [_dummy_frame()], [], [])]

    items = asyncio.run(_run())
    assert len(items) == 2
    assert items[0] == ("msg", "精确定位")
    assert items[1][0] == "action"
    assert items[1][1].type == ActionType.CLICK
    assert abs(items[1][1].x - 0.5) < 1e-6
    assert abs(items[1][1].y - 0.6) < 1e-6


def test_tier2_safety_disables_thinking_when_configured() -> None:
    captured: List[Dict[str, Any]] = []

    class _FakeAsyncClient:
        def __init__(self, **_kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _url: str, json: Dict[str, Any]):
            captured.append(json)

            class _Resp:
                def raise_for_status(self) -> None:
                    return None

                def json(self_inner):
                    return {
                        "choices": [
                            {"message": {"content": json_dump({"allow": False, "reason": "blocked"})}}
                        ]
                    }

            return _Resp()

    json_dump = json.dumps
    action = ActionCommand(type=ActionType.TYPE, text="rm -rf /important")

    async def _run() -> None:
        stack_on = TwoTierSafetyStack(
            SafetyConfig(),
            BrainConfig(api_key="EMPTY", base_url="http://127.0.0.1:8000/v1", enable_thinking=True),
        )
        stack_off = TwoTierSafetyStack(
            SafetyConfig(),
            BrainConfig(api_key="EMPTY", base_url="http://127.0.0.1:8000/v1", enable_thinking=False),
        )
        stack_none = TwoTierSafetyStack(
            SafetyConfig(),
            BrainConfig(api_key="EMPTY", base_url="http://127.0.0.1:8000/v1", enable_thinking=None),
        )
        with patch("owndive.safety.two_tier.httpx.AsyncClient", _FakeAsyncClient):
            v0 = await stack_on.evaluate(action, goal="clean up")
            v1 = await stack_off.evaluate(action, goal="clean up")
            v2 = await stack_none.evaluate(action, goal="clean up")
        assert v0.level == RiskLevel.BLOCK
        assert v1.level == RiskLevel.BLOCK
        assert v2.level == RiskLevel.BLOCK

    asyncio.run(_run())
    assert len(captured) == 3
    assert captured[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in captured[2]


def test_dsl_prompt_no_hardcoded_greeting_and_coord_spaces() -> None:
    from owndive.brain.base import SKYDIVE_DSL_PROMPT
    from owndive.protocol import parse_dsl_line

    assert "中午好" not in SKYDIVE_DSL_PROMPT
    assert "NEVER invent" in SKYDIVE_DSL_PROMPT
    assert "10." in SKYDIVE_DSL_PROMPT

    k1, a1 = parse_dsl_line("click 879, 896")  # type: ignore[misc]
    assert k1 == "action" and a1.type == ActionType.CLICK
    assert abs(a1.x - 0.879) < 1e-6 and abs(a1.y - 0.896) < 1e-6

    k2, a2 = parse_dsl_line("drag 100, 200 300, 400")  # type: ignore[misc]
    assert k2 == "action" and a2.type == ActionType.DRAG
    assert abs(a2.x - 0.1) < 1e-6 and abs(a2.y - 0.2) < 1e-6
    assert abs(a2.to_x - 0.3) < 1e-6 and abs(a2.to_y - 0.4) < 1e-6

    k3, a3 = parse_dsl_line("annotate circle 500, 500 目标")  # type: ignore[misc]
    assert k3 == "action" and a3.type == ActionType.ANNOTATE
    assert abs(a3.x - 0.5) < 1e-6 and abs(a3.y - 0.5) < 1e-6
    assert a3.label == "目标"


def test_reasoning_loop_no_duplicate_tick_after_done() -> None:
    from owndive.config import FeedbackConfig, OwnDiveConfig, OverlayConfig
    from owndive.engine import OwnDiveEngine

    calls = 0

    class _DoneBrain:
        async def connect(self) -> None:
            return None

        async def close(self) -> None:
            return None

        async def step_stream(self, **_kwargs):
            nonlocal calls
            calls += 1
            yield ("action", ActionCommand(type=ActionType.DONE, text="ok"))

        async def step(self, **_kwargs):
            raise AssertionError("step should not be called")

    async def _run() -> None:
        cfg = OwnDiveConfig(
            brain=BrainConfig(min_tick_interval_sec=0.0, auto_manage_server=False),
            overlay=OverlayConfig(enabled=False),
            feedback=FeedbackConfig(enabled=False, tts_enabled=False, chimes_enabled=False),
        )
        engine = OwnDiveEngine(cfg)
        engine.brain = _DoneBrain()  # type: ignore[assignment]
        engine.frame_buffer.push(_dummy_frame())

        task = asyncio.create_task(engine._reasoning_loop())
        # Wait slightly so the loop enters frame_queue.get(), then submit intent
        await asyncio.sleep(0.03)
        await engine.submit_intent("打开飞书", source="voice")
        await asyncio.sleep(0.15)
        engine._stop_event.set()
        await asyncio.wait_for(task, timeout=2.0)

    asyncio.run(_run())
    assert calls == 1


def test_screen_streamer_hd_frame_higher_resolution() -> None:
    from PIL import Image
    from owndive.capture.screen import ScreenStreamer
    from owndive.config import CaptureConfig

    class _FakeRaw:
        def __init__(self, w: int, h: int) -> None:
            self.size = (w, h)
            self.bgra = Image.new("RGBA", (w, h), (40, 90, 160, 255)).tobytes("raw", "BGRA")

    class _FakeMSS:
        def grab(self, _monitor: dict) -> _FakeRaw:
            return _FakeRaw(1920, 1080)

    q: asyncio.Queue = asyncio.Queue(maxsize=4)
    streamer = ScreenStreamer(
        CaptureConfig(target_width=1024, target_height=576, diff_threshold=0.0, heartbeat_sec=0.0),
        q,
    )
    sct = _FakeMSS()
    mon = {"left": 0, "top": 0, "width": 1920, "height": 1080}

    cruise_first = streamer._grab_and_process(sct, mon)
    assert cruise_first is not None
    assert (cruise_first.width, cruise_first.height) == (1024, 576)

    streamer.request_immediate_frame(hd=True)
    hd_frame = streamer._grab_and_process(sct, mon)
    assert hd_frame is not None
    assert (hd_frame.width, hd_frame.height) == (1600, 900)

    cruise_next = streamer._grab_and_process(sct, mon)
    assert cruise_next is not None
    assert (cruise_next.width, cruise_next.height) == (1024, 576)


def test_window_selection_prefers_native_app_over_edge_doc_tab() -> None:
    from owndive.control.windows import _clean_window_title, _select_best_window

    dirty = "\ufeff\u200b\u2060ImgEdit-Bench 调研 - 飞书云文档 和另外 7 个页面 - Microsoft\u200b Edge"
    cleaned = _clean_window_title(dirty)
    assert "\ufeff" not in cleaned and "\u200b" not in cleaned and "\u2060" not in cleaned
    assert cleaned == "ImgEdit-Bench 调研 - 飞书云文档 和另外 7 个页面 - Microsoft Edge"

    both = [
        (101, dirty),
        (202, "飞书"),
    ]
    assert _select_best_window("飞书", both) == (202, "飞书")

    edge_only = [(101, dirty)]
    assert _select_best_window("飞书", edge_only) is None
    assert _select_best_window("飞书云文档", edge_only) == (101, cleaned)


def test_config_720p_cruise_resolution() -> None:
    with patch("owndive.config.load_dotenv"):
        cfg = load_config("config.yaml")
    assert cfg.capture.target_width == 1280
    assert cfg.capture.target_height == 720
    assert cfg.capture.jpeg_quality == 88


def test_window_selection_prefers_larger_real_window_over_tiny_helper() -> None:
    from owndive.control.windows import _select_best_window

    cands = [
        (1, "飞书", 100),
        (2, "飞书", 1920 * 1080),
    ]
    assert _select_best_window("飞书", cands) == (2, "飞书")


def test_reasoning_loop_breaks_repeated_focus_window_loop() -> None:
    from owndive.config import FeedbackConfig, OwnDiveConfig, OverlayConfig
    from owndive.engine import OwnDiveEngine

    hid_calls: List[str] = []

    class _LoopFocusBrain:
        async def connect(self) -> None:
            return None

        async def close(self) -> None:
            return None

        async def step_stream(self, **_kwargs):
            yield ("action", ActionCommand(type=ActionType.FOCUS_WINDOW, text="飞书"))

        async def step(self, **_kwargs):
            raise AssertionError("step should not be called")

    async def _run() -> OwnDiveEngine:
        cfg = OwnDiveConfig(
            brain=BrainConfig(min_tick_interval_sec=0.0, auto_manage_server=False),
            overlay=OverlayConfig(enabled=False),
            feedback=FeedbackConfig(enabled=False, tts_enabled=False, chimes_enabled=False),
        )
        engine = OwnDiveEngine(cfg)
        engine.brain = _LoopFocusBrain()  # type: ignore[assignment]

        async def fake_execute(action, _geom):
            hid_calls.append(f"{action.type.value}:{action.text}")
            return f"focus_window({action.text!r})"

        engine.hid.execute = fake_execute  # type: ignore[method-assign]
        engine.frame_buffer.push(_dummy_frame())
        await engine.submit_intent("打开飞书发消息", source="voice")

        with patch("owndive.engine.is_app_in_foreground", return_value=False):
            task = asyncio.create_task(engine._reasoning_loop())
            for _ in range(150):
                if engine._awaiting_user_reply:
                    break
                await asyncio.sleep(0.02)
            engine._stop_event.set()
            await asyncio.wait_for(task, timeout=2.0)
        return engine

    engine = asyncio.run(_run())
    assert len(hid_calls) == 2
    assert engine._awaiting_user_reply is True
    assert "飞书" in engine._pending_question


def test_focus_loop_skips_ask_when_app_already_foreground() -> None:
    from owndive.config import FeedbackConfig, OwnDiveConfig, OverlayConfig
    from owndive.engine import OwnDiveEngine

    calls = 0

    class _LoopFocusBrain:
        async def connect(self) -> None:
            return None

        async def close(self) -> None:
            return None

        async def step_stream(self, **_kwargs):
            nonlocal calls
            calls += 1
            if calls <= 3:
                yield ("action", ActionCommand(type=ActionType.FOCUS_WINDOW, text="飞书"))
            else:
                yield ("action", ActionCommand(type=ActionType.DONE, text="ok"))

        async def step(self, **_kwargs):
            raise AssertionError("step should not be called")

    async def _run() -> OwnDiveEngine:
        cfg = OwnDiveConfig(
            brain=BrainConfig(min_tick_interval_sec=0.0, auto_manage_server=False),
            overlay=OverlayConfig(enabled=False),
            feedback=FeedbackConfig(enabled=False, tts_enabled=False, chimes_enabled=False),
        )
        engine = OwnDiveEngine(cfg)
        engine.brain = _LoopFocusBrain()  # type: ignore[assignment]

        async def fake_execute(action, _geom):
            return f"focus_window({action.text!r})"

        engine.hid.execute = fake_execute  # type: ignore[method-assign]
        engine.frame_buffer.push(_dummy_frame())
        await engine.submit_intent("打开飞书发消息", source="voice")

        with patch("owndive.engine.is_app_in_foreground", return_value=True):
            task = asyncio.create_task(engine._reasoning_loop())
            for _ in range(150):
                if calls >= 4 and not engine.current_goal:
                    break
                await asyncio.sleep(0.02)
            engine._stop_event.set()
            await asyncio.wait_for(task, timeout=2.0)
        return engine

    engine = asyncio.run(_run())
    assert engine._awaiting_user_reply is False
    assert any("ALREADY OPEN AND ACTIVE" in h for h in engine.action_history)


def test_human_yield_auto_recovers_and_does_not_overwrite_idle_hud() -> None:
    from owndive.config import ControlConfig, FeedbackConfig, OwnDiveConfig, OverlayConfig
    from owndive.engine import OwnDiveEngine

    statuses: List[str] = []

    async def _run() -> None:
        cfg = OwnDiveConfig(
            brain=BrainConfig(min_tick_interval_sec=0.0, auto_manage_server=False),
            control=ControlConfig(human_yield_sec=0.15),
            overlay=OverlayConfig(enabled=False),
            feedback=FeedbackConfig(enabled=False, tts_enabled=False, chimes_enabled=False),
        )
        engine = OwnDiveEngine(cfg)
        engine.overlay.set_status = lambda msg: statuses.append(msg)  # type: ignore[method-assign]

        # (a) Idle move does NOT overwrite HUD
        engine._handle_human_yield()
        assert engine._human_yield_shown is False
        assert not any("已让权" in s for s in statuses)

        # (b) Active yield sets flag and auto-recovers once human_yield_sec expires
        engine.current_goal = "打开飞书"
        engine.guard.handle_physical_mouse_event(injected=False)
        assert engine._human_yield_shown is True
        assert engine.guard.is_paused() is True

        task = asyncio.create_task(engine._reasoning_loop())
        await asyncio.sleep(0.28)
        engine._stop_event.set()
        await asyncio.wait_for(task, timeout=2.0)
        assert engine._human_yield_shown is False
        assert any("已恢复" in s for s in statuses)

        # (c) submit_intent clears active yield pause immediately
        engine.guard.handle_physical_mouse_event(injected=False)
        assert engine.guard.is_paused() is True
        await engine.submit_intent("继续操作", source="voice")
        assert engine.guard.is_paused() is False
        assert engine._human_yield_shown is False

    asyncio.run(_run())


def test_reasoning_loop_aborts_single_turn_repeated_click_spam() -> None:
    from owndive.config import FeedbackConfig, OwnDiveConfig, OverlayConfig
    from owndive.engine import OwnDiveEngine

    clicks: List[str] = []
    turns = 0

    class _SpamClickBrain:
        async def connect(self) -> None:
            return None

        async def close(self) -> None:
            return None

        async def step_stream(self, **_kwargs):
            nonlocal turns
            turns += 1
            if turns == 1:
                for _ in range(50):
                    yield ("action", ActionCommand(type=ActionType.CLICK, x=0.08, y=0.205))
            else:
                yield ("action", ActionCommand(type=ActionType.DONE, text="ok"))

        async def step(self, **_kwargs):
            raise AssertionError("step should not be called")

    async def _run() -> OwnDiveEngine:
        cfg = OwnDiveConfig(
            brain=BrainConfig(min_tick_interval_sec=0.0, auto_manage_server=False),
            overlay=OverlayConfig(enabled=False),
            feedback=FeedbackConfig(enabled=False, tts_enabled=False, chimes_enabled=False),
        )
        engine = OwnDiveEngine(cfg)
        engine.brain = _SpamClickBrain()  # type: ignore[assignment]

        async def fake_execute(action, _geom):
            clicks.append(f"{action.type.value}:{action.x},{action.y}")
            return f"click({action.x},{action.y})"

        engine.hid.execute = fake_execute  # type: ignore[method-assign]
        engine.frame_buffer.push(_dummy_frame())
        await engine.submit_intent("发消息", source="voice")

        task = asyncio.create_task(engine._reasoning_loop())
        for _ in range(150):
            if turns >= 2 and not engine.current_goal:
                break
            await asyncio.sleep(0.02)
        engine._stop_event.set()
        await asyncio.wait_for(task, timeout=2.0)
        return engine

    engine = asyncio.run(_run())
    assert len(clicks) == 1
    assert turns == 2
    assert any("ABORTED repeated click" in h for h in engine.action_history)


def test_parse_dsl_line_tolerant_formats() -> None:
    from owndive.protocol import parse_dsl_line

    k, a = parse_dsl_line("click(739, 763)")  # type: ignore[misc]
    assert k == "action" and a.type == ActionType.CLICK and abs(a.x - 0.739) < 1e-6 and abs(a.y - 0.763) < 1e-6

    k, a = parse_dsl_line("double_click(148, 710)")  # type: ignore[misc]
    assert k == "action" and a.type == ActionType.DOUBLE_CLICK and abs(a.x - 0.148) < 1e-6 and abs(a.y - 0.710) < 1e-6

    k, a = parse_dsl_line("- click 500, 600")  # type: ignore[misc]
    assert k == "action" and a.type == ActionType.CLICK and abs(a.x - 0.5) < 1e-6 and abs(a.y - 0.6) < 1e-6

    k, a = parse_dsl_line("1. focus_window('飞书')")  # type: ignore[misc]
    assert k == "action" and a.type == ActionType.FOCUS_WINDOW and a.text == "飞书"

    k, a = parse_dsl_line('`open_app("QQ音乐")`')  # type: ignore[misc]
    assert k == "action" and a.type == ActionType.OPEN_APP and a.text == "QQ音乐"

    k, a = parse_dsl_line("hotkey(win+d)")  # type: ignore[misc]
    assert k == "action" and a.type == ActionType.HOTKEY and a.keys == ["win", "d"]

    k, a = parse_dsl_line("wait(1.5s)")  # type: ignore[misc]
    assert k == "action" and a.type == ActionType.WAIT and abs(a.duration_sec - 1.5) < 1e-6

    k, a = parse_dsl_line("click 500 600")  # type: ignore[misc]
    assert k == "action" and a.type == ActionType.CLICK and abs(a.x - 0.5) < 1e-6 and abs(a.y - 0.6) < 1e-6


def test_vlm_stream_json_fallback_when_no_dsl() -> None:
    payload_str = json.dumps({"thought": "ok", "message": "fallback msg", "actions": [{"type": "click", "x": 0.4, "y": 0.7}]})

    class _FakeStreamResp:
        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self):
            yield f'data: {json.dumps({"choices": [{"delta": {"content": payload_str}}]})}'
            yield "data: [DONE]"

    class _FakeClient:
        @asynccontextmanager
        async def stream(self, _method: str, _url: str, json: Dict[str, Any]):
            yield _FakeStreamResp()

    async def _run():
        brain = VLMStreamBrain(BrainConfig())
        brain._client = _FakeClient()  # type: ignore[assignment]
        return [x async for x in brain.step_stream("test", [_dummy_frame()], [], [])]

    items = asyncio.run(_run())
    assert len(items) == 2
    assert items[0] == ("msg", "fallback msg")
    assert items[1][0] == "action" and items[1][1].type == ActionType.CLICK


def test_reasoning_loop_stops_on_repeated_empty_turns() -> None:
    from owndive.config import FeedbackConfig, OwnDiveConfig, OverlayConfig
    from owndive.engine import OwnDiveEngine

    turns = 0

    class _EmptyBrain:
        async def connect(self) -> None:
            return None

        async def close(self) -> None:
            return None

        async def step_stream(self, **_kwargs):
            nonlocal turns
            turns += 1
            if False:
                yield ("msg", "")

        async def step(self, **_kwargs):
            raise AssertionError("step should not be called")

    async def _run() -> OwnDiveEngine:
        cfg = OwnDiveConfig(
            brain=BrainConfig(min_tick_interval_sec=0.0, auto_manage_server=False),
            overlay=OverlayConfig(enabled=False),
            feedback=FeedbackConfig(enabled=False, tts_enabled=False, chimes_enabled=False),
        )
        engine = OwnDiveEngine(cfg)
        engine.brain = _EmptyBrain()  # type: ignore[assignment]
        engine.frame_buffer.push(_dummy_frame())
        await engine.submit_intent("点一下播放", source="voice")

        task = asyncio.create_task(engine._reasoning_loop())
        for _ in range(200):
            if engine._awaiting_user_reply:
                break
            await asyncio.sleep(0.02)
        engine._stop_event.set()
        await asyncio.wait_for(task, timeout=2.0)
        return engine

    engine = asyncio.run(_run())
    assert turns == 4
    assert engine._awaiting_user_reply is True
    assert any("NO valid DSL command" in h for h in engine.action_history)


def test_window_selection_strips_quotes_and_supports_qqmusic() -> None:
    from owndive.control.windows import _select_best_window

    edge_cands = [(10, "Agnes Video - Microsoft Edge", 1920 * 1080)]
    assert _select_best_window('"Agnes Video - Microsoft Edge"', edge_cands) == (10, "Agnes Video - Microsoft Edge")

    qq_cands = [(20, "QQMusic", 1280 * 720)]
    assert _select_best_window("QQ音乐", qq_cands) == (20, "QQMusic")






