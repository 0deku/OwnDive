"""Human-Input-Priority supervisor: Win32 hardware flags, Ctrl+Space hotkey & Double-Esc."""

from __future__ import annotations

import logging
import platform
import threading
import time
from typing import Callable, Optional

from owndive.config import ControlConfig

logger = logging.getLogger(__name__)

# Win32 low-level hook injection flags
LLMHF_INJECTED = 0x00000001
LLMHF_LOWER_IL_INJECTED = 0x00000002
LLKHF_INJECTED = 0x00000010
LLKHF_LOWER_IL_INJECTED = 0x00000002


def is_win32_injected_mouse(flags: int) -> bool:
    """Return True if MSLLHOOKSTRUCT.flags marks a software-injected mouse event."""
    return bool(flags & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED))


def is_win32_injected_keyboard(flags: int) -> bool:
    """Return True if KBDLLHOOKSTRUCT.flags marks a software-injected key event."""
    return bool(flags & (LLKHF_INJECTED | LLKHF_LOWER_IL_INJECTED))


class HumanInterruptGuard:
    """Monitors physical mouse/keyboard input so the human always wins control.

    - On Windows, uses Win32 `LLMHF_INJECTED` / `LLKHF_INJECTED` hook flags to
      distinguish physical hardware input from OwnDive's synthetic HID events
      with zero timing ambiguity.
    - On macOS/Linux, falls back to the `mark_synthetic` window.
    - Pressing `Ctrl + Space` globally toggles pause/resume.
    - Pressing `Esc` twice within `double_esc_window_sec` kills the session immediately.
    """

    def __init__(
        self,
        config: ControlConfig,
        on_kill: Optional[Callable[[], None]] = None,
        on_yield: Optional[Callable[[], None]] = None,
        on_toggle_pause: Optional[Callable[[bool], None]] = None,
        on_summon: Optional[Callable[[], None]] = None,
    ) -> None:
        self.config = config
        self._on_kill = on_kill
        self._on_yield = on_yield
        self._on_toggle_pause = on_toggle_pause
        self._on_summon = on_summon

        self._lock = threading.Lock()
        self._synthetic_until = 0.0
        self._paused_until = 0.0
        self._last_esc_ts = 0.0
        self._killed = False
        self._manual_paused = False
        self._ctrl_down = False
        self._shift_down = False

        self._mouse_listener = None
        self._key_listener = None

    @property
    def killed(self) -> bool:
        with self._lock:
            return self._killed

    @property
    def manual_paused(self) -> bool:
        with self._lock:
            return self._manual_paused

    def is_paused(self, now: Optional[float] = None) -> bool:
        ts = now if now is not None else time.monotonic()
        with self._lock:
            return self._killed or self._manual_paused or (ts < self._paused_until)

    def toggle_manual_pause(self) -> bool:
        with self._lock:
            self._manual_paused = not self._manual_paused
            paused = self._manual_paused
        if self._on_toggle_pause:
            self._on_toggle_pause(paused)
        return paused

    def clear_yield(self) -> None:
        """Clear temporary human-yield pause immediately without affecting manual pause/kill."""
        with self._lock:
            self._paused_until = 0.0

    def mark_synthetic(self, duration_sec: float) -> None:
        """Ignore input events during synthetic HID injection window (non-Win32 fallback)."""
        now = time.monotonic()
        with self._lock:
            self._synthetic_until = max(self._synthetic_until, now + duration_sec)

    def handle_physical_mouse_event(
        self,
        now: Optional[float] = None,
        injected: Optional[bool] = None,
    ) -> bool:
        """Process a mouse event. Returns True if treated as a physical human override."""
        if injected is True:
            return False
        ts = now if now is not None else time.monotonic()
        triggered = False
        with self._lock:
            if injected is False or ts > self._synthetic_until:
                self._paused_until = ts + self.config.human_yield_sec
                triggered = True
        if triggered and self._on_yield:
            self._on_yield()
        return triggered

    def handle_key_release(self, key_name: str) -> None:
        normalized = key_name.lower().strip()
        if normalized in {"ctrl", "ctrl_l", "ctrl_r", "control", "key.ctrl", "key.ctrl_l", "key.ctrl_r"}:
            with self._lock:
                self._ctrl_down = False
        elif normalized in {"shift", "shift_l", "shift_r", "key.shift", "key.shift_l", "key.shift_r"}:
            with self._lock:
                self._shift_down = False

    def handle_key_press(
        self,
        key_name: str,
        now: Optional[float] = None,
        injected: Optional[bool] = None,
    ) -> str:
        """Process a keypress name. Returns 'kill' | 'toggle_pause' | 'yield' | 'ignored'."""
        if injected is True:
            return "ignored"

        ts = now if now is not None else time.monotonic()
        normalized = key_name.lower().strip()

        if normalized in {"ctrl", "ctrl_l", "ctrl_r", "control", "key.ctrl", "key.ctrl_l", "key.ctrl_r"}:
            with self._lock:
                self._ctrl_down = True
            return "ignored"
        if normalized in {"shift", "shift_l", "shift_r", "key.shift", "key.shift_l", "key.shift_r"}:
            with self._lock:
                self._shift_down = True
            return "ignored"

        # Official Windows Skydive hotkey: Ctrl+Shift+Space summons/focuses HUD
        # Ctrl+Space toggles manual pause/resume
        if normalized in {"space", " ", "key.space"}:
            with self._lock:
                is_ctrl = self._ctrl_down
                is_shift = self._shift_down
            if is_ctrl and is_shift:
                logger.info("Global Ctrl+Shift+Space hotkey summoned OwnDive HUD.")
                if self._on_summon:
                    self._on_summon()
                return "summon"
            if is_ctrl:
                paused = self.toggle_manual_pause()
                logger.info("Global Ctrl+Space hotkey toggled pause -> %s", paused)
                return "toggle_pause"

        if normalized in {"esc", "escape", "key.esc"}:
            should_kill = False
            with self._lock:
                if (ts - self._last_esc_ts) <= self.config.double_esc_window_sec:
                    self._killed = True
                    should_kill = True
                self._last_esc_ts = ts
            if should_kill:
                logger.warning("Double-Esc kill switch triggered!")
                if self._on_kill:
                    self._on_kill()
                return "kill"
            with self._lock:
                self._paused_until = ts + self.config.human_yield_sec
            return "yield"

        with self._lock:
            if injected is None and ts <= self._synthetic_until:
                return "ignored"
            self._paused_until = ts + self.config.human_yield_sec
        if self._on_yield:
            self._on_yield()
        return "yield"

    def start(self) -> None:
        """Start background pynput listeners (using Win32 injected-flag filtering on Windows)."""
        try:
            from pynput import keyboard, mouse
        except Exception as exc:
            logger.warning("Could not start pynput listeners: %s", exc)
            return

        is_win = platform.system() == "Windows"

        last_move_pos: list[Optional[tuple[int, int]]] = [None]

        def on_move(x: int, y: int) -> None:
            # Ignore tiny optical sensor jitter (< 6 px) so yield countdown doesn't stay pinned.
            prev = last_move_pos[0]
            last_move_pos[0] = (x, y)
            if prev is not None and abs(x - prev[0]) + abs(y - prev[1]) < 6:
                return
            # Always respect _synthetic_until on move events as defense-in-depth
            # alongside Win32 LLMHF_INJECTED filtering.
            self.handle_physical_mouse_event(injected=None)

        def on_click(_x: int, _y: int, _btn: object, pressed: bool) -> None:
            if pressed:
                self.handle_physical_mouse_event(injected=False if is_win else None)

        def on_press(key: object) -> None:
            name = getattr(key, "name", None) or getattr(key, "char", None) or str(key)
            self.handle_key_press(str(name), injected=False if is_win else None)

        def on_release(key: object) -> None:
            name = getattr(key, "name", None) or getattr(key, "char", None) or str(key)
            self.handle_key_release(str(name))

        mouse_kwargs = {}
        key_kwargs = {}
        if is_win:
            # Returning False from win32_event_filter skips Python callbacks for injected events
            # without blocking the event from reaching the target OS window.
            mouse_kwargs["win32_event_filter"] = (
                lambda _msg, data: not is_win32_injected_mouse(getattr(data, "flags", 0))
            )
            key_kwargs["win32_event_filter"] = (
                lambda _msg, data: not is_win32_injected_keyboard(getattr(data, "flags", 0))
            )

        try:
            self._mouse_listener = mouse.Listener(
                on_move=on_move, on_click=on_click, **mouse_kwargs
            )
            self._key_listener = keyboard.Listener(
                on_press=on_press, on_release=on_release, **key_kwargs
            )
            self._mouse_listener.start()
            self._key_listener.start()
        except Exception as exc:
            logger.warning("Failed to bind OS input hooks (headless?): %s", exc)

    def stop(self) -> None:
        if self._mouse_listener is not None:
            self._mouse_listener.stop()
            self._mouse_listener = None
        if self._key_listener is not None:
            self._key_listener.stop()
            self._key_listener = None
