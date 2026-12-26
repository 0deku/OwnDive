"""High-FPS desktop screen streamer with perceptual frame-diff gating & multi-monitor geometry."""

from __future__ import annotations

import asyncio
import base64
import io
import threading
import time
from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from owndive.config import CaptureConfig
from owndive.control.display import MonitorGeometry
from owndive.protocol import FrameEvent


def compute_frame_diff(prev_rgb: Optional[np.ndarray], curr_rgb: np.ndarray) -> float:
    """Compute mean absolute pixel difference (0-255) on downsampled thumbnails."""
    if prev_rgb is None or prev_rgb.shape != curr_rgb.shape:
        return 255.0
    diff = np.abs(
        curr_rgb[::4, ::4].astype(np.int16) - prev_rgb[::4, ::4].astype(np.int16)
    )
    return float(diff.mean())


def encode_jpeg_b64(img: Image.Image, quality: int = 75) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def draw_action_marker(img: Image.Image, x_norm: float, y_norm: float) -> Image.Image:
    """Return a copy of img with a crisp red crosshair marking the previous action point."""
    marked = img.copy()
    draw = ImageDraw.Draw(marked)
    w, h = marked.size
    cx = int(round(max(0.0, min(1.0, x_norm)) * max(1, w - 1)))
    cy = int(round(max(0.0, min(1.0, y_norm)) * max(1, h - 1)))
    r = 10
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 45, 45), width=2)
    draw.line((cx - r - 6, cy, cx + r + 6, cy), fill=(255, 45, 45), width=2)
    draw.line((cx, cy - r - 6, cx, cy + r + 6), fill=(255, 45, 45), width=2)
    draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=(255, 255, 255), outline=(255, 45, 45))
    return marked


class TemporalFrameBuffer:
    """Fixed-size sliding window of recent desktop frames for temporal grounding."""

    def __init__(self, max_frames: int = 4) -> None:
        self._frames: Deque[FrameEvent] = deque(maxlen=max(1, max_frames))

    def push(self, frame: FrameEvent) -> None:
        self._frames.append(frame)

    def snapshot(self) -> List[FrameEvent]:
        return list(self._frames)

    def latest(self) -> Optional[FrameEvent]:
        return self._frames[-1] if self._frames else None

    def __len__(self) -> int:
        return len(self._frames)


class ScreenStreamer:
    """Continuously captures the desktop and pushes changed frames to an asyncio queue."""

    def __init__(self, config: CaptureConfig, out_queue: asyncio.Queue[FrameEvent]) -> None:
        self.config = config
        self.out_queue = out_queue
        self._stop_event = asyncio.Event()
        self._prev_arr: Optional[np.ndarray] = None
        self._frame_id = 0
        self._last_emit_ts = 0.0
        self._force_emit = threading.Event()
        self._force_hd = threading.Event()
        self._last_marker: Optional[Tuple[float, float]] = None
        self._marker_lock = threading.Lock()
        self.monitor_geometry = MonitorGeometry(
            left=0, top=0, width=config.target_width, height=config.target_height
        )
        self.screen_size: Tuple[int, int] = (config.target_width, config.target_height)

    def stop(self) -> None:
        self._stop_event.set()

    def set_last_action_marker(self, x_norm: Optional[float], y_norm: Optional[float]) -> None:
        """Set or clear normalized coordinates of the last pointer action for VLM self-check."""
        with self._marker_lock:
            if x_norm is None or y_norm is None:
                self._last_marker = None
            else:
                self._last_marker = (float(x_norm), float(y_norm))

    def request_immediate_frame(self, hd: bool = False) -> None:
        """Force the next capture iteration to emit a frame regardless of diff_threshold."""
        if hd:
            self._force_hd.set()
        self._force_emit.set()

    async def run(self) -> None:
        """Main capture loop using mss in a worker thread to avoid blocking asyncio."""
        try:
            import mss
        except ImportError as exc:
            raise RuntimeError("mss is required for desktop capture: pip install mss") from exc

        interval = 1.0 / max(1.0, self.config.capture_fps)

        mss_cls = getattr(mss, "MSS", mss.mss)
        with mss_cls() as sct:
            monitors = sct.monitors
            idx = min(self.config.monitor_index, len(monitors) - 1)
            monitor = monitors[idx]
            self.monitor_geometry = MonitorGeometry(
                left=int(monitor.get("left", 0)),
                top=int(monitor.get("top", 0)),
                width=int(monitor["width"]),
                height=int(monitor["height"]),
            )
            self.screen_size = (self.monitor_geometry.width, self.monitor_geometry.height)

            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                frame = await asyncio.to_thread(self._grab_and_process, sct, monitor)
                if frame is not None:
                    if self.out_queue.full():
                        try:
                            self.out_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    await self.out_queue.put(frame)

                elapsed = time.perf_counter() - t0
                sleep_for = max(0.0, interval - elapsed)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_for)
                except asyncio.TimeoutError:
                    pass

    def _grab_and_process(self, sct: object, monitor: dict) -> Optional[FrameEvent]:
        raw = sct.grab(monitor)  # type: ignore[attr-defined]
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        screen_w, screen_h = img.size

        now = time.time()
        forced = self._force_emit.is_set()
        want_hd = self._force_hd.is_set()
        if want_hd:
            self._force_hd.clear()
        heartbeat_due = (now - self._last_emit_ts) >= self.config.heartbeat_sec

        if want_hd:
            forced = True
            self._force_emit.clear()
            hd_max_w = 1600
            if screen_w > hd_max_w:
                hd_h = max(1, int(round(screen_h * (hd_max_w / screen_w))))
                encoded_base = img.resize((hd_max_w, hd_h), Image.Resampling.LANCZOS)
            else:
                encoded_base = img
            diff_score = 255.0
            jpeg_quality = max(self.config.jpeg_quality, 85)
        else:
            if (screen_w, screen_h) != (self.config.target_width, self.config.target_height):
                resized = img.resize(
                    (self.config.target_width, self.config.target_height),
                    Image.Resampling.BILINEAR,
                )
            else:
                resized = img

            curr_arr = np.asarray(resized)
            diff_score = compute_frame_diff(self._prev_arr, curr_arr)

            if not forced and diff_score < self.config.diff_threshold and not heartbeat_due:
                return None
            if forced:
                self._force_emit.clear()

            self._prev_arr = curr_arr
            encoded_base = resized
            jpeg_quality = self.config.jpeg_quality

        self._last_emit_ts = now
        self._frame_id += 1

        with self._marker_lock:
            marker = self._last_marker
        encoded_img = (
            draw_action_marker(encoded_base, marker[0], marker[1])
            if marker is not None
            else encoded_base
        )

        return FrameEvent(
            timestamp=now,
            frame_id=self._frame_id,
            width=encoded_base.width,
            height=encoded_base.height,
            screen_width=screen_w,
            screen_height=screen_h,
            jpeg_b64=encode_jpeg_b64(encoded_img, quality=jpeg_quality),
            diff_score=diff_score,
        )
