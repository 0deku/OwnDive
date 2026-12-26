"""Cross-platform synthetic mouse & keyboard executor with multi-monitor & CJK paste support."""

from __future__ import annotations

import asyncio
import logging
import platform
import time
from typing import Callable, Optional, Tuple, Union

from owndive.config import ControlConfig
from owndive.control.clipboard import (
    get_clipboard_text,
    needs_clipboard_paste,
    set_clipboard_text,
)
from owndive.control.display import MonitorGeometry
from owndive.control.windows import focus_window_by_title, launch_app_by_name
from owndive.protocol import ActionCommand, ActionType

logger = logging.getLogger(__name__)

_SPEED_STEPS = {
    "deliberate": (24, 0.012),
    "balanced": (12, 0.006),
    "fast": (3, 0.002),
}


def _win32_move_cursor(x: int, y: int) -> bool:
    """Move cursor via Win32 SendInput so LLMHF_INJECTED is set natively.

    Unlike SetCursorPos (used by pynput's mouse.position setter), SendInput tags
    mouse movement as injected so low-level hooks cleanly distinguish AI movement
    from physical human mouse input.
    """
    try:
        import ctypes
        from ctypes import wintypes

        SM_XVIRTUALSCREEN = 76
        SM_YVIRTUALSCREEN = 77
        SM_CXVIRTUALSCREEN = 78
        SM_CYVIRTUALSCREEN = 79
        INPUT_MOUSE = 0
        MOUSEEVENTF_MOVE = 0x0001
        MOUSEEVENTF_ABSOLUTE = 0x8000
        MOUSEEVENTF_VIRTUALDESK = 0x4000

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [
                ("uMsg", wintypes.DWORD),
                ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD),
            ]

        class _INPUTUNION(ctypes.Union):
            _fields_ = [
                ("mi", MOUSEINPUT),
                ("ki", KEYBDINPUT),
                ("hi", HARDWAREINPUT),
            ]

        class INPUT(ctypes.Structure):
            _fields_ = [
                ("type", wintypes.DWORD),
                ("union", _INPUTUNION),
            ]

        user32 = ctypes.windll.user32
        vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
        vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
        vw = max(2, user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
        vh = max(2, user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))

        norm_x = int(round((x - vx) * 65535.0 / (vw - 1)))
        norm_y = int(round((y - vy) * 65535.0 / (vh - 1)))
        norm_x = max(0, min(65535, norm_x))
        norm_y = max(0, min(65535, norm_y))

        inp = INPUT(
            type=INPUT_MOUSE,
            union=_INPUTUNION(
                mi=MOUSEINPUT(
                    dx=norm_x,
                    dy=norm_y,
                    mouseData=0,
                    dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )
        sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        return sent == 1
    except Exception as exc:
        logger.debug("Win32 SendInput move failed: %s", exc)
        return False


def _win32_type_unicode(text: str) -> bool:
    """Inject UTF-16 characters directly via Win32 SendInput (KEYEVENTF_UNICODE).

    Avoids clipboard races and IME interference for short Chinese/Unicode strings
    such as app names or search queries while natively marking LLKHF_INJECTED.
    """
    try:
        import ctypes
        from ctypes import wintypes

        INPUT_KEYBOARD = 1
        KEYEVENTF_KEYUP = 0x0002
        KEYEVENTF_UNICODE = 0x0004

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [
                ("uMsg", wintypes.DWORD),
                ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD),
            ]

        class _INPUTUNION(ctypes.Union):
            _fields_ = [
                ("mi", MOUSEINPUT),
                ("ki", KEYBDINPUT),
                ("hi", HARDWAREINPUT),
            ]

        class INPUT(ctypes.Structure):
            _fields_ = [
                ("type", wintypes.DWORD),
                ("union", _INPUTUNION),
            ]

        raw_u16 = text.encode("utf-16-le")
        code_units = [
            int.from_bytes(raw_u16[i : i + 2], "little")
            for i in range(0, len(raw_u16), 2)
        ]
        if not code_units:
            return True

        events = (INPUT * (len(code_units) * 2))()
        for idx, cu in enumerate(code_units):
            events[idx * 2] = INPUT(
                type=INPUT_KEYBOARD,
                union=_INPUTUNION(
                    ki=KEYBDINPUT(wVk=0, wScan=cu, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=0)
                ),
            )
            events[idx * 2 + 1] = INPUT(
                type=INPUT_KEYBOARD,
                union=_INPUTUNION(
                    ki=KEYBDINPUT(
                        wVk=0,
                        wScan=cu,
                        dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                        time=0,
                        dwExtraInfo=0,
                    )
                ),
            )

        user32 = ctypes.windll.user32
        sent = user32.SendInput(len(events), events, ctypes.sizeof(INPUT))
        return sent == len(events)
    except Exception as exc:
        logger.debug("Win32 KEYEVENTF_UNICODE failed: %s", exc)
        return False


class HIDExecutor:
    """Dispatches synthetic mouse and keyboard events via pynput.

    - Supports `MonitorGeometry` (multi-monitor offsets + Windows Per-Monitor DPI V2).
    - Automatically uses clipboard + Ctrl+V / Cmd+V for Chinese/Unicode or long text.
    - Marks synthetic events via `mark_synthetic` (fallback for non-Windows hosts where
      Win32 `LLMHF_INJECTED` / `LLKHF_INJECTED` flags are unavailable).
    """

    def __init__(
        self,
        config: ControlConfig,
        mark_synthetic: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.config = config
        self._mark_synthetic = mark_synthetic or (lambda _dur: None)
        self._mouse = None
        self._keyboard = None
        self._button_cls = None
        self._key_cls = None

    def _ensure_controllers(self) -> None:
        if self._mouse is not None:
            return
        from pynput.keyboard import Controller as KeyController
        from pynput.keyboard import Key
        from pynput.mouse import Button
        from pynput.mouse import Controller as MouseController

        self._mouse = MouseController()
        self._keyboard = KeyController()
        self._button_cls = Button
        self._key_cls = Key

    @staticmethod
    def _coerce_geometry(
        screen_or_geom: Union[MonitorGeometry, Tuple[int, int]]
    ) -> MonitorGeometry:
        if isinstance(screen_or_geom, MonitorGeometry):
            return screen_or_geom
        w, h = screen_or_geom
        return MonitorGeometry(left=0, top=0, width=w, height=h)

    async def execute(
        self,
        action: ActionCommand,
        screen_or_geom: Union[MonitorGeometry, Tuple[int, int]],
    ) -> str:
        """Execute a single ActionCommand. Returns a concise human-readable log entry."""
        geom = self._coerce_geometry(screen_or_geom)
        if self.config.dry_run:
            px, py = geom.normalized_to_pixel(action.x or 0.0, action.y or 0.0)
            return f"[DRY-RUN] {action.type.value} ({px}, {py}) text={action.text!r}"

        if action.type == ActionType.WAIT:
            await asyncio.sleep(max(0.05, min(action.duration_sec or 0.5, 5.0)))
            return f"wait({action.duration_sec:.2f}s)"

        if action.type in {ActionType.DONE, ActionType.ANNOTATE}:
            return f"{action.type.value}"

        return await asyncio.to_thread(self._execute_sync, action, geom)

    def _execute_sync(self, action: ActionCommand, geom: MonitorGeometry) -> str:
        self._ensure_controllers()
        assert self._mouse is not None
        assert self._keyboard is not None
        assert self._button_cls is not None
        assert self._key_cls is not None

        if action.type in {
            ActionType.MOVE,
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.RIGHT_CLICK,
            ActionType.DRAG,
        }:
            tx, ty = geom.normalized_to_pixel(action.x or 0.0, action.y or 0.0)
            self._smooth_move(tx, ty)

            if action.type == ActionType.CLICK:
                self._mark_synthetic(0.25)
                self._mouse.click(self._button_cls.left, 1)
                time.sleep(0.12)
                return f"click({tx}, {ty})"
            if action.type == ActionType.DOUBLE_CLICK:
                self._mark_synthetic(0.30)
                self._mouse.click(self._button_cls.left, 2)
                time.sleep(0.12)
                return f"double_click({tx}, {ty})"
            if action.type == ActionType.RIGHT_CLICK:
                self._mark_synthetic(0.15)
                self._mouse.click(self._button_cls.right, 1)
                return f"right_click({tx}, {ty})"
            if action.type == ActionType.DRAG:
                ex, ey = geom.normalized_to_pixel(action.to_x or 0.0, action.to_y or 0.0)
                self._mark_synthetic(0.4)
                self._mouse.press(self._button_cls.left)
                self._smooth_move(ex, ey)
                self._mouse.release(self._button_cls.left)
                return f"drag(({tx},{ty})->({ex},{ey}))"
            return f"move({tx}, {ty})"

        if action.type == ActionType.FOCUS_WINDOW and action.text:
            matched = focus_window_by_title(action.text)
            time.sleep(0.25)
            return f"focus_window({matched or 'NOT_FOUND:' + action.text!r})"

        if action.type == ActionType.OPEN_APP and action.text:
            matched = focus_window_by_title(action.text)
            if matched:
                time.sleep(0.25)
                return f"open_app(focused:{matched!r})"
            launched = launch_app_by_name(action.text)
            if not launched:
                return f"open_app(NOT_FOUND:{action.text!r})"
            deadline = time.monotonic() + 3.0
            focused = None
            while time.monotonic() < deadline:
                time.sleep(0.25)
                focused = focus_window_by_title(action.text)
                if focused:
                    time.sleep(0.4)
                    return f"open_app(launched_and_focused:{focused!r})"
            return f"open_app(launched:{action.text!r})"

        if action.type == ActionType.TYPE and action.text:
            return self._type_text(action.text)

        if action.type == ActionType.HOTKEY and action.keys:
            resolved = [self._resolve_key(k) for k in action.keys]
            self._mark_synthetic(0.50)
            for k in resolved:
                self._keyboard.press(k)
                time.sleep(0.02)
            time.sleep(0.03)
            for k in reversed(resolved):
                self._keyboard.release(k)
                time.sleep(0.01)
            time.sleep(0.35)
            return f"hotkey({'+'.join(action.keys)})"

        if action.type == ActionType.SCROLL:
            if action.x is not None and action.y is not None:
                tx, ty = geom.normalized_to_pixel(action.x, action.y)
                self._smooth_move(tx, ty)
            self._mark_synthetic(0.15)
            self._mouse.scroll(action.dx, action.dy)
            return f"scroll({action.dx}, {action.dy})"

        return f"noop({action.type.value})"

    def _type_text(self, text: str) -> str:
        assert self._keyboard is not None and self._key_cls is not None
        if platform.system() == "Windows" and "\n" not in text and len(text) <= 32:
            self._mark_synthetic(max(0.35, len(text) * 0.03))
            if _win32_type_unicode(text):
                time.sleep(0.08)
                return f"unicode_type({text[:30]!r})"

        if needs_clipboard_paste(text):
            prev_clip = get_clipboard_text()
            if set_clipboard_text(text):
                time.sleep(0.03)
                mod = self._key_cls.cmd if platform.system() == "Darwin" else self._key_cls.ctrl
                self._mark_synthetic(0.60)
                self._keyboard.press(mod)
                time.sleep(0.02)
                self._keyboard.press("v")
                time.sleep(0.03)
                self._keyboard.release("v")
                time.sleep(0.02)
                self._keyboard.release(mod)
                time.sleep(0.30)
                if prev_clip is not None:
                    set_clipboard_text(prev_clip)
                return f"paste({text[:30]!r})"

        self._mark_synthetic(max(0.2, len(text) * 0.015))
        self._keyboard.type(text)
        return f"type({text[:30]!r})"

    def _smooth_move(self, target_x: int, target_y: int) -> None:
        assert self._mouse is not None
        steps, step_delay = _SPEED_STEPS.get(self.config.mouse_speed, _SPEED_STEPS["balanced"])
        start_x, start_y = self._mouse.position
        self._mark_synthetic(steps * step_delay + 0.25)
        is_win = platform.system() == "Windows"

        for i in range(1, steps + 1):
            frac = i / steps
            nx = int(start_x + (target_x - start_x) * frac)
            ny = int(start_y + (target_y - start_y) * frac)
            if not (is_win and _win32_move_cursor(nx, ny)):
                self._mouse.position = (nx, ny)
            time.sleep(step_delay)

    def _resolve_key(self, name: str):
        assert self._key_cls is not None
        lower = name.lower().strip()
        aliases = {
            "ctrl": self._key_cls.ctrl,
            "control": self._key_cls.ctrl,
            "cmd": self._key_cls.cmd,
            "command": self._key_cls.cmd,
            "win": self._key_cls.cmd,
            "alt": self._key_cls.alt,
            "option": self._key_cls.alt,
            "shift": self._key_cls.shift,
            "enter": self._key_cls.enter,
            "return": self._key_cls.enter,
            "tab": self._key_cls.tab,
            "esc": self._key_cls.esc,
            "escape": self._key_cls.esc,
            "space": self._key_cls.space,
            "backspace": self._key_cls.backspace,
            "delete": self._key_cls.delete,
            "up": self._key_cls.up,
            "down": self._key_cls.down,
            "left": self._key_cls.left,
            "right": self._key_cls.right,
            "home": self._key_cls.home,
            "end": self._key_cls.end,
            "page_up": self._key_cls.page_up,
            "page_down": self._key_cls.page_down,
        }
        for n in range(1, 13):
            fk = getattr(self._key_cls, f"f{n}", None)
            if fk is not None:
                aliases[f"f{n}"] = fk
        if lower in aliases:
            return aliases[lower]
        return lower[0] if len(lower) >= 1 else lower
