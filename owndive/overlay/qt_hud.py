"""Authentic OpenAI Skydive-style desktop frontend built with PySide6 (Qt6).

Components coordinated on a dedicated Qt GUI thread:
1. SkydivePillWindow: draggable frosted-glass floating capsule at top-center
   - Live 7-bar animated voice waveform button (click to mute/unmute mic)
   - Colored pulsing status pill + inline text input
   - Transcript Drawer toggle, Mic/Settings popover menu, Pause/Resume & Stop
2. SkydiveDrawerWindow: collapsible transcript & step-history drawer under the pill
3. SkydiveOverlayCanvas: full-screen click-through anti-aliased Glass Annotations layer
   - Soft multi-layer screen-edge aura glow reflecting live agent state
   - Floating narration / completion toast banner (shown when drawer is collapsed)
   - Glass boxes, pulsing target ripples, and pill labels
4. SkydiveReviewCard: interactive high-consequence Review Pause confirmation card
   with countdown bar and clickable "立即放行" / "取消" buttons.
"""

from __future__ import annotations

import logging
import math
import platform
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import QObject, QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from owndive.config import OverlayConfig

logger = logging.getLogger(__name__)

_STATE_HEX = {
    "ready": "#64748B",
    "listening": "#38BDF8",
    "asking": "#38BDF8",
    "working": "#3B82F6",
    "paused": "#F59E0B",
    "warning": "#F59E0B",
    "done": "#10B981",
    "error": "#EF4444",
}

_STATE_LABELS = {
    "ready": "就绪",
    "listening": "聆听中",
    "asking": "等待回答",
    "working": "执行中",
    "paused": "已暂停",
    "warning": "待确认",
    "done": "已完成",
    "error": "异常",
}

_ROLE_META = {
    "user": ("我", "#38BDF8", "rgba(56, 189, 248, 28)"),
    "ask": ("提问", "#38BDF8", "rgba(56, 189, 248, 34)"),
    "agent": ("AI", "#60A5FA", "rgba(59, 130, 246, 26)"),
    "action": ("动作", "#94A3B8", "rgba(148, 163, 184, 20)"),
    "done": ("完成", "#34D399", "rgba(16, 185, 129, 34)"),
    "warning": ("警告", "#FBBF24", "rgba(245, 158, 11, 32)"),
    "error": ("拦截", "#F87171", "rgba(239, 68, 68, 32)"),
}


@dataclass
class _AnnotationItem:
    kind: str
    x: int
    y: int
    label: str
    created_at: float
    expires_at: float


@dataclass
class _ToastItem:
    title: str
    detail: str
    level: str
    expires_at: float


class _HUDBridge(QObject):
    """Thread-safe signal bridge from asyncio/audio threads into the Qt GUI thread."""

    status_changed = Signal(str)
    state_changed = Signal(str, object)
    toast_requested = Signal(str, str, str, float)
    paused_changed = Signal(bool)
    annotation_added = Signal(str, int, int, str, float)
    audio_level_changed = Signal(float)
    mic_muted_changed = Signal(bool)
    transcript_added = Signal(str, str, str)
    review_shown = Signal(str, str, float)
    review_hidden = Signal()
    summon_requested = Signal()
    quit_requested = Signal()


class _WaveformButton(QPushButton):
    """Interactive 7-bar live microphone waveform button (click to mute/unmute)."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(46, 32)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("点击开启 / 静音麦克风")
        self.setStyleSheet("background: transparent; border: none;")
        self._muted = False
        self._level = 0.0
        self._smoothed = 0.0
        self._phase = 0.0
        self._accent = QColor("#38BDF8")

    def set_level(self, rms: float) -> None:
        # Map typical speech RMS (0.004 - 0.12) into visual [0.0, 1.0]
        scaled = min(1.0, max(0.0, (rms - 0.003) / 0.085))
        self._level = scaled

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        self.update()

    def set_accent(self, hex_color: str) -> None:
        self._accent = QColor(hex_color)
        self.update()

    def step_animation(self) -> None:
        target = 0.0 if self._muted else self._level
        alpha = 0.48 if target > self._smoothed else 0.18
        self._smoothed += (target - self._smoothed) * alpha
        self._phase += 0.28 + self._smoothed * 0.45
        self.update()

    def paintEvent(self, _event: object) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(1, 1, self.width() - 2, self.height() - 2)
        bg = QColor(239, 68, 68, 42) if self._muted else QColor(30, 41, 59, 210)
        border = QColor(239, 68, 68, 160) if self._muted else QColor(self._accent.red(), self._accent.green(), self._accent.blue(), 130)
        p.setBrush(bg)
        p.setPen(QPen(border, 1.2))
        p.drawRoundedRect(rect, 15, 15)

        bar_count = 7
        bar_w = 2.6
        gap = 2.6
        total_w = bar_count * bar_w + (bar_count - 1) * gap
        start_x = (self.width() - total_w) / 2.0
        center_y = self.height() / 2.0

        weights = [0.42, 0.72, 0.92, 1.0, 0.92, 0.72, 0.42]
        bar_color = QColor("#F87171") if self._muted else self._accent
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bar_color)

        for i in range(bar_count):
            if self._muted:
                h = 3.0
            else:
                wave = 0.5 + 0.5 * math.sin(self._phase + i * 0.85)
                idle = 3.2 + wave * 2.2
                active = self._smoothed * weights[i] * (11.5 + wave * 5.0)
                h = min(20.0, idle + active)
            x = start_x + i * (bar_w + gap)
            p.drawRoundedRect(QRectF(x, center_y - h / 2.0, bar_w, h), 1.3, 1.3)

        if self._muted:
            p.setPen(QPen(QColor("#FCA5A5"), 1.6))
            p.drawLine(12, 24, 34, 8)
        p.end()


class _SkydiveOverlayCanvas(QWidget):
    """Full-screen click-through anti-aliased glass overlay & edge aura glow."""

    def __init__(self, accent_color: str) -> None:
        super().__init__()
        self._accent = QColor(accent_color)
        self._state = "ready"
        self._state_expires_at: Optional[float] = None
        self._items: List[_AnnotationItem] = []
        self._toast: Optional[_ToastItem] = None
        self._toast_anchor_y: int = 74
        self._show_toast_enabled: bool = True

        self.setWindowTitle("OwnDive Overlay")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())
        self._apply_win32_click_through()

    def _apply_win32_click_through(self) -> None:
        if platform.system() != "Windows":
            return
        try:
            import ctypes

            hwnd = int(self.winId())
            gwl_exstyle = -20
            ws_ex_layered = 0x00080000
            ws_ex_transparent = 0x00000020
            ws_ex_toolwindow = 0x00000080
            style = ctypes.windll.user32.GetWindowLongW(hwnd, gwl_exstyle)
            ctypes.windll.user32.SetWindowLongW(
                hwnd,
                gwl_exstyle,
                style | ws_ex_layered | ws_ex_transparent | ws_ex_toolwindow,
            )
        except Exception as exc:
            logger.debug("Qt Win32 click-through skipped: %s", exc)

    def set_state(self, state: str, expires_at: Optional[float]) -> None:
        self._state = state if state in _STATE_HEX else "ready"
        self._state_expires_at = expires_at
        self.update()

    def set_toast(self, item: _ToastItem) -> None:
        self._toast = item
        self.update()

    def set_toast_visible(self, enabled: bool, anchor_y: int) -> None:
        self._show_toast_enabled = enabled
        self._toast_anchor_y = anchor_y
        self.update()

    def add_annotation(self, item: _AnnotationItem) -> None:
        self._items.append(item)
        self.update()

    def tick(self) -> None:
        now = time.monotonic()
        dirty = False
        if self._state_expires_at is not None and now >= self._state_expires_at:
            self._state = "ready"
            self._state_expires_at = None
            dirty = True
        new_items = [it for it in self._items if it.expires_at > now]
        if len(new_items) != len(self._items):
            self._items = new_items
            dirty = True
        elif self._items:
            dirty = True
        if self._toast is not None and self._toast.expires_at <= now:
            self._toast = None
            dirty = True
        if dirty:
            self.update()

    def paintEvent(self, _event: object) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        now = time.monotonic()

        # 1. Soft multi-layered screen-edge aura glow
        if self._state != "ready":
            base = QColor(_STATE_HEX.get(self._state, "#3B82F6"))
            for thickness, alpha in [(12, 34), (7, 72), (3, 195)]:
                c = QColor(base.red(), base.green(), base.blue(), alpha)
                p.setPen(QPen(c, thickness))
                p.setBrush(Qt.BrushStyle.NoBrush)
                ins = thickness / 2.0
                p.drawRect(QRectF(ins, ins, w - thickness, h - thickness))

        # 2. Floating glass toast banner (when drawer is collapsed)
        if self._show_toast_enabled and self._toast is not None:
            toast = self._toast
            accent = QColor(_STATE_HEX.get(toast.level, "#3B82F6"))
            tw = min(520, max(320, w - 120))
            th = 64 if toast.detail else 42
            tx = (w - tw) / 2.0
            ty = float(self._toast_anchor_y)
            card_rect = QRectF(tx, ty, tw, th)

            p.setBrush(QColor(15, 23, 42, 236))
            p.setPen(QPen(QColor(accent.red(), accent.green(), accent.blue(), 190), 1.5))
            p.drawRoundedRect(card_rect, 14, 14)

            # Left accent pill
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(accent)
            p.drawRoundedRect(QRectF(tx + 8, ty + 10, 4, th - 20), 2, 2)

            p.setPen(QColor("#F8FAFC"))
            p.setFont(QFont("Microsoft YaHei UI", 10, QFont.Weight.Bold))
            p.drawText(
                QRectF(tx + 22, ty + 8, tw - 36, 22),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                toast.title[:48],
            )
            if toast.detail:
                p.setPen(QColor("#CBD5E1"))
                p.setFont(QFont("Microsoft YaHei UI", 9))
                p.drawText(
                    QRectF(tx + 22, ty + 31, tw - 36, 24),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    toast.detail[:72],
                )

        # 3. Glass annotations & animated target ripples
        for item in self._items:
            age = max(0.0, now - item.created_at)
            life = max(0.1, item.expires_at - item.created_at)
            fade = max(0.15, min(1.0, (item.expires_at - now) / min(0.6, life)))
            c_main = QColor(self._accent.red(), self._accent.green(), self._accent.blue(), int(220 * fade))
            c_fill = QColor(self._accent.red(), self._accent.green(), self._accent.blue(), int(38 * fade))

            if item.kind == "box":
                rect = QRectF(item.x - 46, item.y - 26, 92, 52)
                p.setBrush(c_fill)
                p.setPen(QPen(c_main, 2.5))
                p.drawRoundedRect(rect, 10, 10)
            elif item.kind == "circle":
                pulse = min(1.0, age / 0.45)
                r_outer = 16 + pulse * 26
                c_rip = QColor(56, 189, 248, int((1.0 - pulse * 0.55) * 190 * fade))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(c_rip, 2.0))
                p.drawEllipse(QRectF(item.x - r_outer, item.y - r_outer, r_outer * 2, r_outer * 2))

                p.setBrush(c_fill)
                p.setPen(QPen(c_main, 2.4))
                p.drawEllipse(QRectF(item.x - 16, item.y - 16, 32, 32))

                p.setBrush(QColor(255, 255, 255, int(245 * fade)))
                p.setPen(QPen(c_main, 1.5))
                p.drawEllipse(QRectF(item.x - 4, item.y - 4, 8, 8))

            if item.label:
                p.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
                metrics = p.fontMetrics()
                lw = max(56, metrics.horizontalAdvance(item.label) + 22)
                lx = min(w - lw - 12, item.x + 26)
                ly = max(12, item.y - 14)
                pill = QRectF(lx, ly, lw, 26)
                p.setBrush(QColor(15, 23, 42, int(230 * fade)))
                p.setPen(QPen(c_main, 1.2))
                p.drawRoundedRect(pill, 13, 13)
                p.setPen(QColor(248, 250, 252, int(255 * fade)))
                p.drawText(pill, Qt.AlignmentFlag.AlignCenter, item.label)

        p.end()


class _SkydiveDrawerWindow(QWidget):
    """Collapsible Transcript & Execution Steps Drawer anchored beneath the pill."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("OwnDive Transcript")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(560)
        self.setMaximumHeight(300)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        container = QWidget()
        container.setStyleSheet(
            "background-color: rgba(15, 23, 42, 238);"
            "border: 1px solid rgba(71, 85, 105, 175);"
            "border-radius: 16px;"
        )
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(12, 10, 12, 10)
        vbox.setSpacing(6)

        header = QHBoxLayout()
        title = QLabel("对话与执行记录")
        title.setStyleSheet(
            "color: #E2E8F0; font-family: 'Microsoft YaHei UI'; font-size: 12px; font-weight: bold;"
            "background: transparent; border: none;"
        )
        header.addWidget(title)
        header.addStretch()

        clear_btn = QPushButton("清空")
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.setStyleSheet(
            "QPushButton { color: #94A3B8; background: rgba(51,65,85,150); border: none;"
            "border-radius: 8px; padding: 2px 10px; font-family: 'Microsoft YaHei UI'; font-size: 11px; }"
            "QPushButton:hover { color: #F8FAFC; background: rgba(71,85,105,210); }"
        )
        clear_btn.clicked.connect(self.clear_entries)
        header.addWidget(clear_btn)
        vbox.addLayout(header)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self._scroll.setMaximumHeight(230)

        self._list_host = QWidget()
        self._list_host.setStyleSheet("background: transparent; border: none;")
        self._list_layout = QVBoxLayout(self._list_host)
        self._list_layout.setContentsMargins(0, 0, 4, 0)
        self._list_layout.setSpacing(5)
        self._list_layout.addStretch()

        self._scroll.setWidget(self._list_host)
        vbox.addWidget(self._scroll)
        outer.addWidget(container)
        self._entry_count = 0

    def add_entry(self, role: str, text: str, timestamp_str: str) -> None:
        tag, color, bg = _ROLE_META.get(role, ("INFO", "#94A3B8", "rgba(148,163,184,20)"))
        card = QLabel(f"<span style='color:{color}; font-weight:bold;'>[{tag}]</span> "
                      f"<span style='color:#64748B; font-size:10px;'>{timestamp_str}</span><br/>"
                      f"<span style='color:#F1F5F9;'>{text}</span>")
        card.setWordWrap(True)
        card.setTextFormat(Qt.TextFormat.RichText)
        card.setStyleSheet(
            f"background-color: {bg}; border: 1px solid rgba(100,116,139,70);"
            "border-radius: 10px; padding: 6px 9px; font-family: 'Microsoft YaHei UI'; font-size: 11px;"
        )
        # Insert before trailing stretch
        self._list_layout.insertWidget(self._list_layout.count() - 1, card)
        self._entry_count += 1
        while self._entry_count > 60:
            item = self._list_layout.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()
            self._entry_count -= 1

        QTimer.singleShot(
            20,
            lambda: self._scroll.verticalScrollBar().setValue(
                self._scroll.verticalScrollBar().maximum()
            ),
        )

    def clear_entries(self) -> None:
        while self._list_layout.count() > 1:
            item = self._list_layout.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()
        self._entry_count = 0


class _SkydiveReviewCard(QWidget):
    """Interactive Review Pause confirmation card with countdown and Approve/Cancel."""

    def __init__(
        self,
        on_approve: Optional[Callable[[], None]] = None,
        on_cancel: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__()
        self._on_approve = on_approve
        self._on_cancel = on_cancel
        self._start_ts = 0.0
        self._total_sec = 3.0

        self.setWindowTitle("OwnDive Review")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(440)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        box = QWidget()
        box.setStyleSheet(
            "background-color: rgba(15, 23, 42, 244);"
            "border: 1.5px solid #F59E0B;"
            "border-radius: 16px;"
        )
        v = QVBoxLayout(box)
        v.setContentsMargins(16, 12, 16, 12)
        v.setSpacing(8)

        self._title = QLabel("高风险操作待确认")
        self._title.setStyleSheet(
            "color: #FCD34D; font-family: 'Microsoft YaHei UI'; font-size: 13px; font-weight: bold; border: none;"
        )
        self._detail = QLabel("")
        self._detail.setWordWrap(True)
        self._detail.setStyleSheet(
            "color: #E2E8F0; font-family: 'Microsoft YaHei UI'; font-size: 11px; border: none;"
        )

        self._bar = QWidget()
        self._bar.setFixedHeight(5)
        self._bar.setStyleSheet("background-color: rgba(245, 158, 11, 220); border-radius: 2px; border: none;")

        btns = QHBoxLayout()
        btns.addStretch()
        cancel_btn = QPushButton("取消")
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.setStyleSheet(
            "QPushButton { background: #334155; color: #F8FAFC; border: none; border-radius: 10px;"
            "padding: 5px 14px; font-family: 'Microsoft YaHei UI'; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background: #475569; }"
        )
        cancel_btn.clicked.connect(lambda: self._on_cancel and self._on_cancel())

        approve_btn = QPushButton("立即放行")
        approve_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        approve_btn.setStyleSheet(
            "QPushButton { background: #D97706; color: #FFFFFF; border: none; border-radius: 10px;"
            "padding: 5px 14px; font-family: 'Microsoft YaHei UI'; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background: #F59E0B; }"
        )
        approve_btn.clicked.connect(lambda: self._on_approve and self._on_approve())

        btns.addWidget(cancel_btn)
        btns.addWidget(approve_btn)

        v.addWidget(self._title)
        v.addWidget(self._detail)
        v.addWidget(self._bar)
        v.addLayout(btns)
        outer.addWidget(box)

    def show_prompt(self, title: str, detail: str, duration_sec: float, x: int, y: int) -> None:
        self._title.setText(title)
        self._detail.setText(detail)
        self._start_ts = time.monotonic()
        self._total_sec = max(0.2, duration_sec)
        self.move(x, y)
        self.show()
        self.raise_()

    def tick_progress(self) -> None:
        if not self.isVisible():
            return
        elapsed = time.monotonic() - self._start_ts
        frac = max(0.0, 1.0 - elapsed / self._total_sec)
        self._bar.setFixedWidth(max(4, int(408 * frac)))


class _SkydivePillWindow(QWidget):
    """Draggable dark-glass floating Skydive pill at top-center."""

    def __init__(
        self,
        accent_color: str,
        on_submit_text: Optional[Callable[[str], None]],
        on_toggle_pause: Optional[Callable[[], None]],
        on_stop: Optional[Callable[[], None]],
        on_toggle_mic: Optional[Callable[[], None]],
        on_toggle_drawer: Callable[[], None],
        on_build_settings_menu: Callable[[QMenu], None],
        on_moved: Callable[[], None],
    ) -> None:
        super().__init__()
        self._accent_color = accent_color
        self._state = "ready"
        self._on_submit_text = on_submit_text
        self._on_toggle_pause = on_toggle_pause
        self._on_stop = on_stop
        self._on_toggle_mic = on_toggle_mic
        self._on_toggle_drawer = on_toggle_drawer
        self._on_build_settings_menu = on_build_settings_menu
        self._on_moved = on_moved
        self._drag_offset: Optional[QPoint] = None

        self.setWindowTitle("OwnDive Control Bar")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedHeight(54)
        self.setFixedWidth(790)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._shell = QWidget()
        self._shell.setObjectName("skydiveShell")
        h = QHBoxLayout(self._shell)
        h.setContentsMargins(10, 8, 10, 8)
        h.setSpacing(7)

        # 1. Live animated waveform button (click toggles mic)
        self.waveform = _WaveformButton()
        self.waveform.clicked.connect(lambda: self._on_toggle_mic and self._on_toggle_mic())
        h.addWidget(self.waveform)

        # 2. Compact colored status badge
        self._status_lbl = QLabel("就绪")
        self._status_lbl.setMinimumWidth(86)
        self._status_lbl.setMaximumWidth(150)
        self._status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_lbl.setStyleSheet(
            "color: #E2E8F0; background: rgba(51,65,85,175); border-radius: 12px;"
            "padding: 4px 10px; font-family: 'Microsoft YaHei UI'; font-size: 11px; font-weight: bold;"
            "border: none;"
        )
        h.addWidget(self._status_lbl)

        # 3. Inline text prompt box
        self.input_box = QLineEdit()
        self.input_box.setPlaceholderText("直接说话，或输入指令回车...")
        self.input_box.setStyleSheet(
            "QLineEdit { background: rgba(30, 41, 59, 220); color: #F8FAFC;"
            "border: 1px solid rgba(71, 85, 105, 150); border-radius: 14px;"
            "padding: 5px 12px; font-family: 'Microsoft YaHei UI'; font-size: 11px; }"
            "QLineEdit:focus { border: 1px solid #38BDF8; }"
        )
        self.input_box.returnPressed.connect(self._submit)
        h.addWidget(self.input_box, stretch=1)

        # 4. Transcript drawer toggle
        self._drawer_btn = QPushButton("记录")
        self._drawer_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._drawer_btn.setToolTip("展开 / 收起对话与执行记录")
        self._drawer_btn.setStyleSheet(self._pill_btn_css("#334155", "#475569"))
        self._drawer_btn.clicked.connect(self._on_toggle_drawer)
        h.addWidget(self._drawer_btn)

        # 5. Settings / Mic menu button
        self._cfg_btn = QPushButton("⚙")
        self._cfg_btn.setFixedWidth(32)
        self._cfg_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cfg_btn.setToolTip("切换麦克风与语音设置")
        self._cfg_btn.setStyleSheet(self._pill_btn_css("#334155", "#475569"))
        self._cfg_btn.clicked.connect(self._open_settings_menu)
        h.addWidget(self._cfg_btn)

        # 6. Pause / Resume button
        self._pause_btn = QPushButton("暂停")
        self._pause_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pause_btn.setStyleSheet(self._pill_btn_css("#334155", "#475569"))
        self._pause_btn.clicked.connect(lambda: self._on_toggle_pause and self._on_toggle_pause())
        h.addWidget(self._pause_btn)

        # 7. Red Stop button
        stop_btn = QPushButton("停止")
        stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        stop_btn.setStyleSheet(self._pill_btn_css("#DC2626", "#B91C1C"))
        stop_btn.clicked.connect(lambda: self._on_stop and self._on_stop())
        h.addWidget(stop_btn)

        outer.addWidget(self._shell)
        self.apply_state("ready")

    @staticmethod
    def _pill_btn_css(bg: str, hover: str) -> str:
        return (
            f"QPushButton {{ background: {bg}; color: #F8FAFC; border: none;"
            "border-radius: 13px; padding: 5px 11px; font-family: 'Microsoft YaHei UI';"
            "font-size: 11px; font-weight: bold; }"
            f"QPushButton:hover {{ background: {hover}; }}"
        )

    def _submit(self) -> None:
        text = self.input_box.text().strip()
        if text:
            self.input_box.clear()
            if self._on_submit_text:
                self._on_submit_text(text)

    def _open_settings_menu(self) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #0F172A; color: #F1F5F9;"
            "border: 1px solid #334155; border-radius: 10px; padding: 4px;"
            "font-family: 'Microsoft YaHei UI'; font-size: 11px; }"
            "QMenu::item { padding: 6px 20px; border-radius: 6px; }"
            "QMenu::item:selected { background-color: #1E293B; }"
            "QMenu::separator { height: 1px; background: #334155; margin: 4px 8px; }"
        )
        self._on_build_settings_menu(menu)
        pos = self._cfg_btn.mapToGlobal(QPoint(0, self._cfg_btn.height() + 6))
        menu.exec(pos)

    def apply_state(self, state: str) -> None:
        self._state = state if state in _STATE_HEX else "ready"
        color = _STATE_HEX[self._state]
        self.waveform.set_accent(color if self._state != "ready" else "#38BDF8")
        self._shell.setStyleSheet(
            "#skydiveShell {"
            "background-color: rgba(15, 23, 42, 236);"
            f"border: 1.5px solid {color};"
            "border-radius: 26px;"
            "}"
        )
        if self._state in _STATE_LABELS:
            self._status_lbl.setText(_STATE_LABELS[self._state])

    def set_status_text(self, text: str) -> None:
        short = text.strip()
        if short.startswith("OwnDive · "):
            short = short[len("OwnDive · ") :]
        self._status_lbl.setText(short[:14])
        self._status_lbl.setToolTip(text)

    def set_paused(self, paused: bool) -> None:
        self._pause_btn.setText("继续" if paused else "暂停")

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            self._on_moved()
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        self._drag_offset = None
        event.accept()


class QtSkydiveHUD:
    """Thread-safe PySide6 Skydive frontend replicating Official ChatGPT Skydive UX."""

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
    ) -> None:
        self.config = config
        self._on_submit_text = on_submit_text
        self._on_toggle_pause = on_toggle_pause
        self._on_stop = on_stop
        self._on_toggle_mic = on_toggle_mic
        self._on_select_mic_device = on_select_mic_device
        self._on_toggle_tts = on_toggle_tts
        self._on_toggle_chimes = on_toggle_chimes
        self._on_review_approve = on_review_approve
        self._on_review_cancel = on_review_cancel
        self._get_input_devices = get_input_devices or (lambda: [])
        self._tts_enabled = initial_tts_enabled
        self._chimes_enabled = initial_chimes_enabled
        self._device_index = initial_device_index

        self._bridge: Optional[_HUDBridge] = None
        self._ready_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._stopped = False

    def start(self) -> None:
        if not self.config.enabled:
            return
        self._stopped = False
        self._ready_event.clear()
        self._thread = threading.Thread(target=self._run_qt_loop, name="owndive-qt-hud", daemon=True)
        self._thread.start()
        self._ready_event.wait(timeout=4.0)

    def stop(self) -> None:
        self._stopped = True
        bridge = self._bridge
        if bridge is not None:
            bridge.quit_requested.emit()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None

    def set_status(self, text: str) -> None:
        if self._bridge is not None and not self._stopped:
            self._bridge.status_changed.emit(text)

    def set_state(self, state: str, ttl_sec: Optional[float] = None) -> None:
        if self._bridge is None or self._stopped:
            return
        norm = state if state in _STATE_HEX else "ready"
        if ttl_sec is None:
            if norm == "done":
                ttl_sec = 4.5
            elif norm == "error":
                ttl_sec = 3.5
        exp = (time.monotonic() + ttl_sec) if ttl_sec is not None else None
        self._bridge.state_changed.emit(norm, exp)

    def show_toast(
        self,
        title: str,
        detail: str = "",
        level: str = "info",
        ttl_sec: float = 4.5,
    ) -> None:
        if self._bridge is not None and not self._stopped:
            self._bridge.toast_requested.emit(title, detail, level, max(0.5, ttl_sec))

    def set_paused_state(self, paused: bool) -> None:
        if self._bridge is not None and not self._stopped:
            self._bridge.paused_changed.emit(bool(paused))

    def add_annotation(
        self,
        kind: str,
        x: int,
        y: int,
        label: str = "",
        ttl_sec: Optional[float] = None,
    ) -> None:
        if self._bridge is not None and not self._stopped:
            ttl = ttl_sec if ttl_sec is not None else self.config.annotation_ttl_sec
            self._bridge.annotation_added.emit(kind, int(x), int(y), label, float(ttl))

    def set_audio_level(self, rms: float) -> None:
        if self._bridge is not None and not self._stopped:
            self._bridge.audio_level_changed.emit(float(rms))

    def set_mic_muted(self, muted: bool) -> None:
        if self._bridge is not None and not self._stopped:
            self._bridge.mic_muted_changed.emit(bool(muted))

    def add_transcript(self, role: str, text: str) -> None:
        if self._bridge is not None and not self._stopped and text.strip():
            ts = time.strftime("%H:%M:%S")
            self._bridge.transcript_added.emit(role, text.strip(), ts)

    def show_review_card(self, title: str, detail: str, duration_sec: float) -> None:
        if self._bridge is not None and not self._stopped:
            self._bridge.review_shown.emit(title, detail, float(duration_sec))

    def hide_review_card(self) -> None:
        if self._bridge is not None and not self._stopped:
            self._bridge.review_hidden.emit()

    def summon(self) -> None:
        if self._bridge is not None and not self._stopped:
            self._bridge.summon_requested.emit()

    def _run_qt_loop(self) -> None:
        app = QApplication.instance()
        owns_app = app is None
        if app is None:
            app = QApplication([])
        app.setQuitOnLastWindowClosed(False)

        bridge = _HUDBridge()
        self._bridge = bridge

        canvas = _SkydiveOverlayCanvas(self.config.accent_color)
        drawer = _SkydiveDrawerWindow()
        review_card = _SkydiveReviewCard(
            on_approve=self._on_review_approve,
            on_cancel=self._on_review_cancel,
        )

        def sync_positions() -> None:
            px = pill.x() + (pill.width() - drawer.width()) // 2
            py = pill.y() + pill.height() + 8
            drawer.move(max(8, px), max(8, py))
            canvas.set_toast_visible(not drawer.isVisible(), py)

        def toggle_drawer() -> None:
            if drawer.isVisible():
                drawer.hide()
            else:
                sync_positions()
                drawer.show()
                drawer.raise_()
            canvas.set_toast_visible(not drawer.isVisible(), pill.y() + pill.height() + 8)

        def build_settings_menu(menu: QMenu) -> None:
            mic_menu = menu.addMenu("麦克风输入设备")
            group = QActionGroup(mic_menu)
            group.setExclusive(True)

            act_default = QAction("系统默认麦克风", mic_menu, checkable=True)
            act_default.setChecked(self._device_index is None)
            act_default.triggered.connect(lambda _c: _choose_mic(None))
            group.addAction(act_default)
            mic_menu.addAction(act_default)

            for dev_idx, label in self._get_input_devices():
                act = QAction(label[:56], mic_menu, checkable=True)
                act.setChecked(self._device_index == dev_idx)
                act.triggered.connect(lambda _c, idx=dev_idx: _choose_mic(idx))
                group.addAction(act)
                mic_menu.addAction(act)

            menu.addSeparator()

            act_tts = QAction("中文语音播报 (TTS)", menu, checkable=True)
            act_tts.setChecked(self._tts_enabled)
            act_tts.triggered.connect(lambda checked: _toggle_tts(checked))
            menu.addAction(act_tts)

            act_chime = QAction("状态提示音", menu, checkable=True)
            act_chime.setChecked(self._chimes_enabled)
            act_chime.triggered.connect(lambda checked: _toggle_chimes(checked))
            menu.addAction(act_chime)

        def _choose_mic(idx: Optional[int]) -> None:
            self._device_index = idx
            if self._on_select_mic_device:
                self._on_select_mic_device(idx)

        def _toggle_tts(checked: bool) -> None:
            self._tts_enabled = checked
            if self._on_toggle_tts:
                self._on_toggle_tts(checked)

        def _toggle_chimes(checked: bool) -> None:
            self._chimes_enabled = checked
            if self._on_toggle_chimes:
                self._on_toggle_chimes(checked)

        pill = _SkydivePillWindow(
            accent_color=self.config.accent_color,
            on_submit_text=self._on_submit_text,
            on_toggle_pause=self._on_toggle_pause,
            on_stop=self._on_stop,
            on_toggle_mic=self._on_toggle_mic,
            on_toggle_drawer=toggle_drawer,
            on_build_settings_menu=build_settings_menu,
            on_moved=sync_positions,
        )

        # Position pill top-center on primary screen
        screen = app.primaryScreen()
        sw = screen.geometry().width() if screen is not None else 1920
        pill.move(max(12, (sw - pill.width()) // 2), 14)

        canvas.show()
        pill.show()
        sync_positions()
        logger.info("Skydive Qt6 glass HUD started.")

        # Connect thread-safe signals
        bridge.status_changed.connect(pill.set_status_text)
        bridge.state_changed.connect(lambda st, exp: (pill.apply_state(st), canvas.set_state(st, exp)))
        bridge.toast_requested.connect(
            lambda title, detail, level, ttl: canvas.set_toast(
                _ToastItem(title=title, detail=detail, level=level, expires_at=time.monotonic() + ttl)
            )
        )
        bridge.paused_changed.connect(pill.set_paused)
        bridge.annotation_added.connect(
            lambda kind, x, y, label, ttl: canvas.add_annotation(
                _AnnotationItem(
                    kind=kind,
                    x=x,
                    y=y,
                    label=label,
                    created_at=time.monotonic(),
                    expires_at=time.monotonic() + ttl,
                )
            )
        )
        bridge.audio_level_changed.connect(pill.waveform.set_level)
        bridge.mic_muted_changed.connect(pill.waveform.set_muted)
        bridge.transcript_added.connect(drawer.add_entry)
        bridge.review_shown.connect(
            lambda title, detail, dur: review_card.show_prompt(
                title,
                detail,
                dur,
                max(12, (sw - review_card.width()) // 2),
                pill.y() + pill.height() + 14,
            )
        )
        bridge.review_hidden.connect(review_card.hide)
        bridge.summon_requested.connect(
            lambda: (pill.show(), pill.raise_(), pill.activateWindow(), pill.input_box.setFocus())
        )

        # 30fps lightweight animation timer for waveform, aura glow, ripples & countdown
        anim_timer = QTimer()
        anim_timer.setInterval(33)
        anim_timer.timeout.connect(
            lambda: (pill.waveform.step_animation(), canvas.tick(), review_card.tick_progress())
        )
        anim_timer.start()

        def do_quit() -> None:
            anim_timer.stop()
            review_card.close()
            drawer.close()
            pill.close()
            canvas.close()
            if owns_app:
                app.quit()

        bridge.quit_requested.connect(do_quit)
        self._ready_event.set()
        app.exec()
        self._bridge = None
