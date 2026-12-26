"""OS-level synthetic HID control, DPI/multi-monitor display mapping, clipboard, and interrupt guard."""

from .clipboard import get_clipboard_text, needs_clipboard_paste, set_clipboard_text
from .display import MonitorGeometry, enable_high_dpi_awareness
from .hid import HIDExecutor
from .interrupt import (
    HumanInterruptGuard,
    is_win32_injected_keyboard,
    is_win32_injected_mouse,
)
from .windows import focus_window_by_title, launch_app_by_name, list_visible_windows

__all__ = [
    "HIDExecutor",
    "HumanInterruptGuard",
    "MonitorGeometry",
    "enable_high_dpi_awareness",
    "focus_window_by_title",
    "launch_app_by_name",
    "list_visible_windows",
    "needs_clipboard_paste",
    "set_clipboard_text",
    "get_clipboard_text",
    "is_win32_injected_mouse",
    "is_win32_injected_keyboard",
]
