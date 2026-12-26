"""Cross-platform transparent click-through HUD overlay + clickable floating control bar.

Renders two coordinated windows on a dedicated GUI thread modeled after OpenAI Skydive:
1. Full-screen click-through transparent Canvas (Windows WS_EX_TRANSPARENT &
   macOS Cocoa NSWindow.setIgnoresMouseEvents_) showing:
   - Color-coded glowing screen-edge state border (listening / working / paused / done / error)
   - Floating Narration & Completion Toast card beneath the top Control Bar
   - Target ripple rings, boxes, and labels at agent interaction points
2. Compact top-center clickable floating Control Bar with live colored status dot,
   readable status label, inline command input box, Pause/Resume (Ctrl+Space), and Stop.
"""

from __future__ import annotations

import logging
import platform
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from owndive.config import OverlayConfig

logger = logging.getLogger(__name__)

_STATE_COLORS = {
    "ready": "#475569",      # slate dot (no edge glow)
    "listening": "#38BDF8",  # cyan glow
    "asking": "#38BDF8",     # cyan glow
    "working": "#3B82F6",    # electric blue glow
    "paused": "#F59E0B",     # amber glow
    "warning": "#F59E0B",    # amber glow
    "done": "#10B981",       # emerald green glow
    "error": "#EF4444",      # red glow
}

_TOAST_COLORS = {
    "info": "#3B82F6",
    "listening": "#38BDF8",
    "working": "#3B82F6",
    "warning": "#F59E0B",
    "done": "#10B981",
    "error": "#EF4444",
}


@dataclass
class _DrawItem:
    kind: str  # "circle" | "box" | "text"
    x: int
    y: int
    label: str
    expires_at: float


@dataclass
class _ToastItem:
    title: str
    detail: str
    level: str
    expires_at: float


class ScreenOverlayHUD:
    """Unified Skydive HUD: uses PySide6 Qt6 glass UI when available, else tkinter fallback."""

    def __init__(
        self,
        config: OverlayConfig,
        on_submit_text: Optional[Callable[[str], None]] = None,
        on_toggle_pause: Optional[Callable[[], None]] = None,
        on_stop: Optional[Callable[[], None]] = None,
        on_toggle_mic: Optional[Callable[[], None]] = None,
        on_select_mic_device: Optional[Callable[[Optional[int]], None]] = None,
        on_toggle_tts: Optional[Callable[[bool], None]] = None,
        on_toggle_chimes: Optional[Callable[[bool], None]] = None,
        on_review_approve: Optional[Callable[[], None]] = None,
        on_review_cancel: Optional[Callable[[], None]] = None,
        get_input_devices: Optional[Callable[[], List[Tuple[int, str]]]] = None,
        initial_tts_enabled: bool = True,
        initial_chimes_enabled: bool = True,
        initial_device_index: Optional[int] = None,
        force_tk: bool = False,
    ) -> None:
        self.config = config
        self._on_submit_text = on_submit_text
        self._on_toggle_pause = on_toggle_pause
        self._on_stop = on_stop
        self._qt_hud: Optional[object] = None

        if not force_tk and config.enabled:
            try:
                from owndive.overlay.qt_hud import QtSkydiveHUD

                self._qt_hud = QtSkydiveHUD(
                    config=config,
                    on_submit_text=on_submit_text,
                    on_toggle_pause=on_toggle_pause,
                    on_stop=on_stop,
                    on_toggle_mic=on_toggle_mic,
                    on_select_mic_device=on_select_mic_device,
                    on_toggle_tts=on_toggle_tts,
                    on_toggle_chimes=on_toggle_chimes,
                    on_review_approve=on_review_approve,
                    on_review_cancel=on_review_cancel,
                    get_input_devices=get_input_devices,
                    initial_tts_enabled=initial_tts_enabled,
                    initial_chimes_enabled=initial_chimes_enabled,
                    initial_device_index=initial_device_index,
                )
            except Exception as exc:
                logger.info("PySide6 HUD unavailable (%s); falling back to tkinter HUD.", exc)

        self._cmd_queue: "queue.Queue[Tuple[str, object]]" = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._items: List[_DrawItem] = []
        self._toast: Optional[_ToastItem] = None
        self._status_text = "OwnDive · 就绪待命"
        self._state = "ready"
        self._state_expires_at: Optional[float] = None
        self._paused = False

    def start(self) -> None:
        if not self.config.enabled:
            return
        if self._qt_hud is not None:
            self._qt_hud.start()  # type: ignore[attr-defined]
            return
        self._thread = threading.Thread(target=self._run_tk_loop, name="owndive-hud", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._qt_hud is not None:
            self._qt_hud.stop()  # type: ignore[attr-defined]
            return
        self._stop_event.set()
        self._cmd_queue.put(("quit", None))

    def set_status(self, text: str) -> None:
        if not self.config.enabled:
            return
        if self._qt_hud is not None:
            self._qt_hud.set_status(text)  # type: ignore[attr-defined]
            return
        self._cmd_queue.put(("status", text))

    def set_state(self, state: str, ttl_sec: Optional[float] = None) -> None:
        """Update visual state dot & glowing screen-edge border."""
        if not self.config.enabled:
            return
        if self._qt_hud is not None:
            self._qt_hud.set_state(state, ttl_sec=ttl_sec)  # type: ignore[attr-defined]
            return
        normalized = state if state in _STATE_COLORS else "ready"
        if ttl_sec is None:
            if normalized == "done":
                ttl_sec = 4.5
            elif normalized == "error":
                ttl_sec = 3.5
        expires_at = (time.monotonic() + ttl_sec) if ttl_sec is not None else None
        self._cmd_queue.put(("state", (normalized, expires_at)))

    def show_toast(
        self,
        title: str,
        detail: str = "",
        level: str = "info",
        ttl_sec: float = 4.5,
    ) -> None:
        """Display a sleek floating narration / completion toast below the Control Bar."""
        if not self.config.enabled:
            return
        if self._qt_hud is not None:
            self._qt_hud.show_toast(title, detail=detail, level=level, ttl_sec=ttl_sec)  # type: ignore[attr-defined]
            return
        item = _ToastItem(
            title=title.strip(),
            detail=detail.strip(),
            level=level if level in _TOAST_COLORS else "info",
            expires_at=time.monotonic() + max(0.5, ttl_sec),
        )
        self._cmd_queue.put(("toast", item))

    def set_paused_state(self, paused: bool) -> None:
        if not self.config.enabled:
            return
        if self._qt_hud is not None:
            self._qt_hud.set_paused_state(paused)  # type: ignore[attr-defined]
            return
        self._cmd_queue.put(("paused", paused))

    def add_annotation(
        self,
        kind: str,
        x: int,
        y: int,
        label: str = "",
        ttl_sec: Optional[float] = None,
    ) -> None:
        if not self.config.enabled:
            return
        if self._qt_hud is not None:
            self._qt_hud.add_annotation(kind=kind, x=x, y=y, label=label, ttl_sec=ttl_sec)  # type: ignore[attr-defined]
            return
        ttl = ttl_sec if ttl_sec is not None else self.config.annotation_ttl_sec
        item = _DrawItem(kind=kind, x=x, y=y, label=label, expires_at=time.monotonic() + ttl)
        self._cmd_queue.put(("annotate", item))

    def set_audio_level(self, rms: float) -> None:
        if self._qt_hud is not None:
            self._qt_hud.set_audio_level(rms)  # type: ignore[attr-defined]

    def set_mic_muted(self, muted: bool) -> None:
        if self._qt_hud is not None:
            self._qt_hud.set_mic_muted(muted)  # type: ignore[attr-defined]

    def add_transcript(self, role: str, text: str) -> None:
        if self._qt_hud is not None:
            self._qt_hud.add_transcript(role, text)  # type: ignore[attr-defined]

    def show_review_card(self, title: str, detail: str, duration_sec: float) -> None:
        if self._qt_hud is not None:
            self._qt_hud.show_review_card(title, detail, duration_sec)  # type: ignore[attr-defined]

    def hide_review_card(self) -> None:
        if self._qt_hud is not None:
            self._qt_hud.hide_review_card()  # type: ignore[attr-defined]

    def summon(self) -> None:
        if self._qt_hud is not None:
            self._qt_hud.summon()  # type: ignore[attr-defined]

    def _run_tk_loop(self) -> None:
        try:
            import tkinter as tk
        except Exception as exc:
            logger.warning("tkinter unavailable; HUD overlay disabled: %s", exc)
            return

        try:
            root = tk.Tk()
        except Exception as exc:
            logger.warning("Cannot open display for HUD overlay (headless?): %s", exc)
            return

        system = platform.system()
        font_family = "Microsoft YaHei UI" if system == "Windows" else "Helvetica"

        # 1) Full-screen click-through annotation & state-glow layer
        root.title("OwnDive Overlay")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", self.config.opacity)

        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()
        root.geometry(f"{screen_w}x{screen_h}+0+0")

        transparent_key = "#010101"
        if system == "Windows":
            root.attributes("-transparentcolor", transparent_key)
            self._enable_win32_click_through(root)
        elif system == "Darwin":
            try:
                root.attributes("-transparent", True)
                transparent_key = "systemTransparent"
            except Exception:
                pass
            self._enable_macos_click_through(root)

        canvas = tk.Canvas(
            root,
            width=screen_w,
            height=screen_h,
            bg=transparent_key,
            highlightthickness=0,
        )
        canvas.pack(fill="both", expand=True)

        # 2) Separate clickable floating Control Bar (top-center)
        bar = tk.Toplevel(root)
        bar.title("OwnDive Control Bar")
        bar.overrideredirect(True)
        bar.attributes("-topmost", True)
        bar.attributes("-alpha", min(0.96, self.config.opacity + 0.04))
        bar.configure(bg="#0F172A", highlightbackground=self.config.accent_color, highlightthickness=1)

        bar_w = min(760, max(560, screen_w - 80))
        bar_h = 48
        bar_x = max(0, (screen_w - bar_w) // 2)
        bar_y = 12
        bar.geometry(f"{bar_w}x{bar_h}+{bar_x}+{bar_y}")

        # Live colored status dot
        dot_canvas = tk.Canvas(bar, width=16, height=16, bg="#0F172A", highlightthickness=0)
        dot_id = dot_canvas.create_oval(3, 3, 13, 13, fill=_STATE_COLORS["ready"], outline="")
        dot_canvas.pack(side="left", padx=(12, 4), pady=16)

        status_var = tk.StringVar(value=self._status_text)
        status_lbl = tk.Label(
            bar,
            textvariable=status_var,
            bg="#0F172A",
            fg="#E2E8F0",
            font=(font_family, 9, "bold"),
            width=24,
            anchor="w",
        )
        status_lbl.pack(side="left", padx=(2, 8), pady=6)

        entry_var = tk.StringVar()
        entry = tk.Entry(
            bar,
            textvariable=entry_var,
            bg="#1E293B",
            fg="#F8FAFC",
            insertbackground="#F8FAFC",
            relief="flat",
            font=(font_family, 9),
        )
        entry.pack(side="left", fill="x", expand=True, padx=4, pady=9)

        def submit_entry(_event: object = None) -> None:
            val = entry_var.get().strip()
            if val:
                entry_var.set("")
                if self._on_submit_text:
                    self._on_submit_text(val)

        entry.bind("<Return>", submit_entry)

        pause_btn_var = tk.StringVar(value="Pause")

        def click_pause() -> None:
            if self._on_toggle_pause:
                self._on_toggle_pause()

        pause_btn = tk.Button(
            bar,
            textvariable=pause_btn_var,
            command=click_pause,
            bg="#334155",
            fg="#F8FAFC",
            activebackground="#475569",
            relief="flat",
            font=(font_family, 9, "bold"),
            padx=10,
        )
        pause_btn.pack(side="left", padx=(6, 4), pady=8)

        def click_stop() -> None:
            if self._on_stop:
                self._on_stop()

        stop_btn = tk.Button(
            bar,
            text="Stop",
            command=click_stop,
            bg="#DC2626",
            fg="#FFFFFF",
            activebackground="#B91C1C",
            relief="flat",
            font=(font_family, 9, "bold"),
            padx=12,
        )
        stop_btn.pack(side="left", padx=(0, 10), pady=8)

        def draw_toast(toast: _ToastItem) -> None:
            accent = _TOAST_COLORS.get(toast.level, "#3B82F6")
            toast_w = min(560, max(360, bar_w - 140))
            toast_h = 62 if toast.detail else 40
            tx1 = (screen_w - toast_w) // 2
            ty1 = bar_y + bar_h + 10
            tx2 = tx1 + toast_w
            ty2 = ty1 + toast_h

            canvas.create_rectangle(
                tx1, ty1, tx2, ty2,
                fill="#0F172A",
                outline=accent,
                width=2,
            )
            # Left colored accent strip
            canvas.create_rectangle(tx1, ty1, tx1 + 6, ty2, fill=accent, outline="")
            canvas.create_text(
                tx1 + 18,
                ty1 + (18 if toast.detail else 20),
                text=toast.title[:48],
                anchor="w",
                fill="#FFFFFF",
                font=(font_family, 10, "bold"),
            )
            if toast.detail:
                canvas.create_text(
                    tx1 + 18,
                    ty1 + 42,
                    text=toast.detail[:72],
                    anchor="w",
                    fill="#CBD5E1",
                    font=(font_family, 9),
                )

        def tick() -> None:
            if self._stop_event.is_set():
                root.destroy()
                return

            while True:
                try:
                    cmd, payload = self._cmd_queue.get_nowait()
                except queue.Empty:
                    break
                if cmd == "quit":
                    root.destroy()
                    return
                if cmd == "status":
                    self._status_text = str(payload)
                    status_var.set(self._status_text[:30])
                elif cmd == "state" and isinstance(payload, tuple):
                    self._state, self._state_expires_at = payload  # type: ignore[assignment]
                elif cmd == "toast" and isinstance(payload, _ToastItem):
                    self._toast = payload
                elif cmd == "paused":
                    self._paused = bool(payload)
                    pause_btn_var.set("Resume" if self._paused else "Pause")
                elif cmd == "annotate" and isinstance(payload, _DrawItem):
                    self._items.append(payload)

            now = time.monotonic()
            if self._state_expires_at is not None and now >= self._state_expires_at:
                self._state = "ready"
                self._state_expires_at = None

            state_color = _STATE_COLORS.get(self._state, _STATE_COLORS["ready"])
            dot_canvas.itemconfig(dot_id, fill=state_color)
            bar.configure(highlightbackground=state_color if self._state != "ready" else self.config.accent_color)

            self._items = [it for it in self._items if it.expires_at > now]
            if self._toast is not None and self._toast.expires_at <= now:
                self._toast = None

            canvas.delete("all")

            # Glowing 4px screen-edge state border (hidden when ready)
            if self._state != "ready":
                bw = 4
                canvas.create_rectangle(
                    bw // 2,
                    bw // 2,
                    screen_w - bw // 2,
                    screen_h - bw // 2,
                    outline=state_color,
                    width=bw,
                )

            # Floating Skydive Narration / Completion Toast
            if self._toast is not None:
                draw_toast(self._toast)

            # Active target ripple rings / boxes / labels
            for item in self._items:
                if item.kind == "box":
                    canvas.create_rectangle(
                        item.x - 45,
                        item.y - 25,
                        item.x + 45,
                        item.y + 25,
                        outline=self.config.accent_color,
                        width=3,
                    )
                elif item.kind == "circle":
                    # Outer soft ripple ring + inner crisp ring + center dot
                    canvas.create_oval(
                        item.x - 36,
                        item.y - 36,
                        item.x + 36,
                        item.y + 36,
                        outline="#38BDF8",
                        width=2,
                    )
                    canvas.create_oval(
                        item.x - 22,
                        item.y - 22,
                        item.x + 22,
                        item.y + 22,
                        outline=self.config.accent_color,
                        width=3,
                    )
                    canvas.create_oval(
                        item.x - 4,
                        item.y - 4,
                        item.x + 4,
                        item.y + 4,
                        fill="#FFFFFF",
                        outline=self.config.accent_color,
                        width=1,
                    )
                if item.label:
                    est_w = max(84, sum(15 if ord(ch) > 127 else 8 for ch in item.label) + 24)
                    lx1 = min(screen_w - est_w - 10, item.x + 32)
                    ly1 = max(8, item.y - 16)
                    canvas.create_rectangle(
                        lx1,
                        ly1,
                        lx1 + est_w,
                        ly1 + 30,
                        fill="#0F172A",
                        outline=self.config.accent_color,
                        width=1,
                    )
                    canvas.create_text(
                        lx1 + 12,
                        ly1 + 15,
                        text=item.label,
                        anchor="w",
                        fill="#FFFFFF",
                        font=(font_family, 10, "bold"),
                    )

            root.after(50, tick)

        root.after(50, tick)
        root.mainloop()

    @staticmethod
    def _enable_win32_click_through(root: object) -> None:
        """Apply WS_EX_LAYERED | WS_EX_TRANSPARENT on Windows so clicks pass through annotations."""
        try:
            import ctypes

            hwnd = ctypes.windll.user32.GetParent(root.winfo_id())  # type: ignore[attr-defined]
            gwl_exstyle = -20
            ws_ex_layered = 0x00080000
            ws_ex_transparent = 0x00000020
            style = ctypes.windll.user32.GetWindowLongW(hwnd, gwl_exstyle)
            ctypes.windll.user32.SetWindowLongW(
                hwnd, gwl_exstyle, style | ws_ex_layered | ws_ex_transparent
            )
        except Exception as exc:
            logger.debug("Win32 click-through setup skipped: %s", exc)

    @staticmethod
    def _enable_macos_click_through(root: object) -> None:
        """Enable Cocoa NSWindow.setIgnoresMouseEvents_(True) on macOS when PyObjC is installed."""
        try:
            from AppKit import NSApp  # type: ignore[import-not-found]

            root.update_idletasks()  # type: ignore[attr-defined]
            for win in NSApp.windows():
                if win.title() == "OwnDive Overlay":
                    win.setIgnoresMouseEvents_(True)
                    logger.info("Enabled macOS Cocoa click-through for OwnDive Overlay.")
                    break
        except Exception as exc:
            logger.debug("macOS Cocoa click-through skipped (install pyobjc-framework-Cocoa): %s", exc)
