"""Unit tests for the OwnDive Harness upgrade (crosshair, immediate frame, anti-self-interrupt)."""

import asyncio
from types import SimpleNamespace

import numpy as np
from PIL import Image

from owndive.capture.screen import ScreenStreamer, draw_action_marker
from owndive.config import CaptureConfig, ControlConfig, load_config
from owndive.control import HumanInterruptGuard


def test_draw_action_marker_overlays_without_mutating_original() -> None:
    base = Image.new("RGB", (200, 100), (20, 40, 60))
    marked = draw_action_marker(base, 0.5, 0.5)
    # Original remains untouched
    assert base.getpixel((100, 50)) == (20, 40, 60)
    # Marked image differs around (100, 50)
    assert marked.getpixel((100, 50)) != (20, 40, 60)
    assert marked.getpixel((100, 40)) == (255, 45, 45)


def test_request_immediate_frame_bypasses_diff_threshold() -> None:
    q = asyncio.Queue(maxsize=4)
    streamer = ScreenStreamer(
        CaptureConfig(target_width=64, target_height=64, diff_threshold=50.0, heartbeat_sec=60.0),
        q,
    )

    class _FakeRaw:
        size = (64, 64)
        bgra = bytes([30, 30, 30, 255] * (64 * 64))

    class _FakeSct:
        def grab(self, _mon):
            return _FakeRaw()

    f1 = streamer._grab_and_process(_FakeSct(), {})
    assert f1 is not None
    # Identical frame suppressed normally
    assert streamer._grab_and_process(_FakeSct(), {}) is None
    # Forced emission emits immediately even with diff_score == 0
    streamer.request_immediate_frame()
    f2 = streamer._grab_and_process(_FakeSct(), {})
    assert f2 is not None
    assert f2.diff_score == 0.0


def test_guard_ignores_move_during_synthetic_window_but_yields_to_click() -> None:
    yields = []
    guard = HumanInterruptGuard(
        ControlConfig(human_yield_sec=2.0),
        on_yield=lambda: yields.append("yield"),
    )
    guard.mark_synthetic(1.0)
    # Simulated on_move (injected=None) is suppressed during _synthetic_until
    assert guard.handle_physical_mouse_event(injected=None) is False
    assert guard.is_paused() is False
    # Genuine hardware click (injected=False) still interrupts immediately
    assert guard.handle_physical_mouse_event(injected=False) is True
    assert guard.is_paused() is True
    assert yields == ["yield"]


def test_upgraded_config_defaults_loaded() -> None:
    cfg = load_config("config.yaml")
    assert cfg.brain.temporal_window_frames == 2
    assert cfg.capture.diff_threshold == 1.2
    assert cfg.capture.heartbeat_sec == 1.5
    assert cfg.control.mouse_speed == "fast"
