"""High-DPI awareness (Windows Per-Monitor V2) and multi-monitor coordinate mapping."""

from __future__ import annotations

import logging
import platform
from dataclasses import dataclass
from typing import Tuple

logger = logging.getLogger(__name__)

# Windows DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4


@dataclass(frozen=True)
class MonitorGeometry:
    """Virtual-desktop bounding box of the captured monitor (supports negative offsets)."""

    left: int = 0
    top: int = 0
    width: int = 1920
    height: int = 1080

    def normalized_to_pixel(self, x: float, y: float) -> Tuple[int, int]:
        """Map normalized [0.0, 1.0] coordinates to virtual desktop pixel coordinates."""
        clamped_x = max(0.0, min(1.0, float(x)))
        clamped_y = max(0.0, min(1.0, float(y)))
        px = self.left + int(round(clamped_x * max(1, self.width - 1)))
        py = self.top + int(round(clamped_y * max(1, self.height - 1)))
        return px, py

    def to_dict(self) -> dict:
        return {
            "left": self.left,
            "top": self.top,
            "screen_width": self.width,
            "screen_height": self.height,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MonitorGeometry":
        return cls(
            left=int(data.get("left", 0)),
            top=int(data.get("top", 0)),
            width=int(data.get("screen_width", data.get("width", 1920))),
            height=int(data.get("screen_height", data.get("height", 1080))),
        )


def enable_high_dpi_awareness() -> bool:
    """Enable Windows Per-Monitor DPI Awareness V2 so mss & pynput share exact physical pixels."""
    if platform.system() != "Windows":
        return False

    try:
        import ctypes

        user32 = ctypes.windll.user32
        # Preferred on Windows 10 1703+ / Windows 11
        try:
            user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            user32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
            if user32.SetProcessDpiAwarenessContext(
                ctypes.c_void_p(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
            ):
                logger.info("Enabled Windows Per-Monitor DPI Awareness V2.")
                return True
        except Exception:
            pass

        # Fallback: Windows 8.1+ Shcore
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
            logger.info("Enabled Windows Per-Monitor DPI Awareness (Shcore).")
            return True
        except Exception:
            pass

        # Last resort: legacy system DPI aware
        user32.SetProcessDPIAware()
        logger.info("Enabled legacy Windows System DPI Awareness.")
        return True
    except Exception as exc:
        logger.debug("High-DPI awareness setup skipped: %s", exc)
        return False
