"""Unit tests for Windows DPI/multi-monitor offsets, Win32 injected flags, Ctrl+Space & CJK paste."""

from owndive.config import ControlConfig
from owndive.control import (
    HumanInterruptGuard,
    MonitorGeometry,
    is_win32_injected_keyboard,
    is_win32_injected_mouse,
    needs_clipboard_paste,
)


def test_monitor_geometry_secondary_negative_offset() -> None:
    # Secondary monitor placed to the left of primary display (negative X offset)
    geom = MonitorGeometry(left=-1920, top=120, width=1920, height=1080)
    assert geom.normalized_to_pixel(0.0, 0.0) == (-1920, 120)
    assert geom.normalized_to_pixel(0.5, 0.5) == (-960, 660)
    assert geom.normalized_to_pixel(1.0, 1.0) == (-1, 1199)


def test_win32_injected_hook_flags() -> None:
    # Mouse: LLMHF_INJECTED = 0x01, LLMHF_LOWER_IL_INJECTED = 0x02
    assert is_win32_injected_mouse(0x00) is False
    assert is_win32_injected_mouse(0x01) is True
    assert is_win32_injected_mouse(0x02) is True

    # Keyboard: LLKHF_INJECTED = 0x10, LLKHF_LOWER_IL_INJECTED = 0x02
    assert is_win32_injected_keyboard(0x00) is False
    assert is_win32_injected_keyboard(0x10) is True
    assert is_win32_injected_keyboard(0x02) is True


def test_ctrl_space_global_hotkey_toggles_pause() -> None:
    toggled = []
    guard = HumanInterruptGuard(
        ControlConfig(),
        on_toggle_pause=lambda p: toggled.append(p),
    )

    assert guard.handle_key_press("ctrl_l", injected=False) == "ignored"
    assert guard.handle_key_press("space", injected=False) == "toggle_pause"
    assert guard.manual_paused is True
    assert guard.is_paused() is True

    # Toggle back off
    assert guard.handle_key_press("space", injected=False) == "toggle_pause"
    assert guard.manual_paused is False
    guard.handle_key_release("ctrl_l")
    assert toggled == [True, False]


def test_injected_flag_precisely_ignores_synthetic_without_timing() -> None:
    guard = HumanInterruptGuard(ControlConfig(human_yield_sec=2.0))
    # Even without mark_synthetic(), injected=True is ignored immediately
    assert guard.handle_physical_mouse_event(injected=True) is False
    assert guard.handle_key_press("a", injected=True) == "ignored"
    assert guard.is_paused() is False

    # Hardware input (injected=False) overrides even inside synthetic time window
    guard.mark_synthetic(5.0)
    assert guard.handle_physical_mouse_event(injected=False) is True
    assert guard.is_paused() is True


def test_needs_clipboard_paste_for_chinese_and_long_text() -> None:
    assert needs_clipboard_paste("hello") is False
    assert needs_clipboard_paste("打开记事本并输入测试") is True
    assert needs_clipboard_paste("line1\nline2") is True
    assert needs_clipboard_paste("this is a much longer ascii sentence") is True
