"""aiortc MediaStreamTrack implementations for 30fps H.264 desktop video & mic audio."""

from __future__ import annotations

import asyncio
import fractions
import logging
import queue
import time
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from owndive.config import AudioConfig, CaptureConfig
from owndive.control.display import MonitorGeometry

logger = logging.getLogger(__name__)

VIDEO_CLOCK_RATE = 90000
VIDEO_TIME_BASE = fractions.Fraction(1, VIDEO_CLOCK_RATE)

try:
    from aiortc import MediaStreamTrack as _BaseMediaTrack
    from aiortc import VideoStreamTrack as _BaseVideoTrack
except ImportError:  # Allows importing & unit-testing without aiortc installed
    class _BaseVideoTrack:  # type: ignore[no-redef]
        kind = "video"

        def stop(self) -> None:
            pass

    class _BaseMediaTrack:  # type: ignore[no-redef]
        kind = "audio"

        def stop(self) -> None:
            pass


class DesktopVideoTrack(_BaseVideoTrack):
    """Continuous desktop video track feeding aiortc's H.264 RTP encoder."""

    kind = "video"

    def __init__(
        self,
        capture_config: CaptureConfig,
        fps: float = 30.0,
        synthetic: bool = False,
    ) -> None:
        super().__init__()
        self.capture_config = capture_config
        self.fps = max(1.0, fps)
        self.synthetic = synthetic
        self.width = capture_config.target_width - (capture_config.target_width % 2)
        self.height = capture_config.target_height - (capture_config.target_height % 2)
        self.monitor_geometry = MonitorGeometry(
            left=0, top=0, width=self.width, height=self.height
        )
        self.screen_size: Tuple[int, int] = (self.width, self.height)

        self._start_ts: Optional[float] = None
        self._frame_count = 0
        self._sct = None
        self._monitor: Optional[dict] = None

    def _ensure_mss(self) -> None:
        if self._sct is not None or self.synthetic:
            return
        import mss

        self._sct = mss.mss()
        monitors = self._sct.monitors
        idx = min(self.capture_config.monitor_index, len(monitors) - 1)
        self._monitor = monitors[idx]
        self.monitor_geometry = MonitorGeometry(
            left=int(self._monitor.get("left", 0)),
            top=int(self._monitor.get("top", 0)),
            width=int(self._monitor["width"]),
            height=int(self._monitor["height"]),
        )
        self.screen_size = (self.monitor_geometry.width, self.monitor_geometry.height)

    def capture_rgb_array(self) -> np.ndarray:
        """Capture one RGB uint8 frame of shape (height, width, 3)."""
        if self.synthetic:
            arr = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            x = (self._frame_count * 12) % max(1, self.width - 80)
            arr[40:120, x : x + 80, :] = (37, 99, 235)
            return arr

        self._ensure_mss()
        assert self._sct is not None and self._monitor is not None
        raw = self._sct.grab(self._monitor)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        self.monitor_geometry = MonitorGeometry(
            left=int(self._monitor.get("left", 0)),
            top=int(self._monitor.get("top", 0)),
            width=img.width,
            height=img.height,
        )
        self.screen_size = img.size
        if img.size != (self.width, self.height):
            img = img.resize((self.width, self.height), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.uint8)

    async def recv(self):
        """Return the next `av.VideoFrame` paced to `self.fps`."""
        from av import VideoFrame

        frame_interval = 1.0 / self.fps
        if self._start_ts is None:
            self._start_ts = time.perf_counter()
        else:
            target_ts = self._start_ts + self._frame_count * frame_interval
            wait = target_ts - time.perf_counter()
            if wait > 0:
                await asyncio.sleep(wait)

        rgb = await asyncio.to_thread(self.capture_rgb_array)
        frame = VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = int(self._frame_count * (VIDEO_CLOCK_RATE / self.fps))
        frame.time_base = VIDEO_TIME_BASE
        self._frame_count += 1
        return frame

    def stop(self) -> None:
        super().stop()
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None


class MicrophoneAudioTrack(_BaseMediaTrack):
    """Continuous microphone audio track for WebRTC Opus/PCM streaming."""

    kind = "audio"

    def __init__(
        self,
        audio_config: AudioConfig,
        synthetic: bool = False,
    ) -> None:
        super().__init__()
        self.audio_config = audio_config
        self.synthetic = synthetic
        self.sample_rate = audio_config.sample_rate
        self.samples_per_frame = int(self.sample_rate * 0.02)
        self._time_base = fractions.Fraction(1, self.sample_rate)
        self._pts = 0
        self._start_ts: Optional[float] = None
        self._frame_count = 0
        self._pcm_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=64)
        self._stream = None

    def _ensure_input_stream(self) -> None:
        if self._stream is not None or self.synthetic:
            return
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "WebRTC microphone track requires `sounddevice`: pip install sounddevice"
            ) from exc

        def callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            mono = indata[:, 0] if indata.ndim > 1 else indata
            pcm16 = np.clip(mono * 32767.0, -32768, 32767).astype(np.int16)
            if self._pcm_queue.full():
                try:
                    self._pcm_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._pcm_queue.put_nowait(pcm16)
            except queue.Full:
                pass

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.samples_per_frame,
            callback=callback,
        )
        self._stream.start()
        logger.info("WebRTC MicrophoneAudioTrack started (%d Hz).", self.sample_rate)

    def next_pcm16_samples(self) -> np.ndarray:
        """Return one 20ms mono int16 array of shape (samples_per_frame,)."""
        if self.synthetic:
            t = (np.arange(self.samples_per_frame) + self._pts) / float(self.sample_rate)
            return (np.sin(2.0 * np.pi * 440.0 * t) * 500.0).astype(np.int16)

        self._ensure_input_stream()
        try:
            chunk = self._pcm_queue.get(timeout=0.05)
            if chunk.size == self.samples_per_frame:
                return chunk
            if chunk.size > self.samples_per_frame:
                return chunk[: self.samples_per_frame]
            padded = np.zeros(self.samples_per_frame, dtype=np.int16)
            padded[: chunk.size] = chunk
            return padded
        except queue.Empty:
            return np.zeros(self.samples_per_frame, dtype=np.int16)

    async def recv(self):
        """Return the next `av.AudioFrame` paced at 20ms intervals."""
        from av import AudioFrame

        frame_interval = 0.02
        if self._start_ts is None:
            self._start_ts = time.perf_counter()
        else:
            target_ts = self._start_ts + self._frame_count * frame_interval
            wait = target_ts - time.perf_counter()
            if wait > 0:
                await asyncio.sleep(wait)

        pcm16 = await asyncio.to_thread(self.next_pcm16_samples)
        frame = AudioFrame.from_ndarray(pcm16.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = self.sample_rate
        frame.pts = self._pts
        frame.time_base = self._time_base
        self._pts += self.samples_per_frame
        self._frame_count += 1
        return frame

    def stop(self) -> None:
        super().stop()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
