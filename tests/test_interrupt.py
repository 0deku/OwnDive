"""Unit tests for HumanInterruptGuard (physical override + Double-Esc kill switch)."""

from owndive.config import ControlConfig
from owndive.control import HumanInterruptGuard


def test_physical_mouse_yields_but_synthetic_is_ignored() -> None:
    guard = HumanInterruptGuard(ControlConfig(human_yield_sec=2.0))
    guard.mark_synthetic(1.0)
    assert guard.handle_physical_mouse_event() is False
    assert guard.is_paused() is False

    # After synthetic window expires, physical movement pauses the agent
    future_ts = guard._synthetic_until + 0.5
    assert guard.handle_physical_mouse_event(now=future_ts) is True
    assert guard.is_paused(now=future_ts + 0.1) is True
    assert guard.is_paused(now=future_ts + 2.5) is False


def test_double_esc_kills_session() -> None:
    killed_called = {"count": 0}
    guard = HumanInterruptGuard(
        ControlConfig(double_esc_window_sec=1.0),
        on_kill=lambda: killed_called.__setitem__("count", killed_called["count"] + 1),
    )

    assert guard.handle_key_press("esc", now=10.0) == "yield"
    assert guard.killed is False

    assert guard.handle_key_press("esc", now=10.4) == "kill"
    assert guard.killed is True
    assert killed_called["count"] == 1
