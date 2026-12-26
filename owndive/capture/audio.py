"""Continuous microphone audio capture with live RMS levels, mute & device switching."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Callable, List, Optional, Tuple

import numpy as np

from owndive.config import AudioConfig

logger = logging.getLogger(__name__)


def list_input_devices() -> List[Tuple[int, str]]:
    """Return available audio input devices as (device_index, readable_label)."""
    try:
        import sounddevice as sd

        hostapis = sd.query_hostapis()
        devices = sd.query_devices()
        result: List[Tuple[int, str]] = []
        for idx, dev in enumerate(devices):
            if int(dev.get("max_input_channels", 0)) <= 0:
                continue
            api_idx = int(dev.get("hostapi", -1))
            api_name = ""
            if 0 <= api_idx < len(hostapis):
                api_name = str(hostapis[api_idx].get("name", ""))
            # Prefer cleaner MME/WASAPI labels first while keeping all valid inputs
            label = str(dev.get("name", f"Input {idx}")).strip()
            if api_name:
                label = f"{label} ({api_name})"
            result.append((idx, label))
        return result
    except Exception as exc:
        logger.debug("Could not enumerate audio devices: %s", exc)
        return []


class AudioStreamer:
    """Streams PCM16 audio chunks with live RMS level callback, mute & hot device switch."""

    def __init__(
        self,
        config: AudioConfig,
        pcm_queue: asyncio.Queue[bytes],
        on_level: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.config = config
        self.pcm_queue = pcm_queue
        self._on_level = on_level
        self._stop_event = asyncio.Event()
        self._restart_event = asyncio.Event()
        self._state_lock = threading.Lock()
        self._muted: bool = False
        self._device_index: Optional[int] = config.device_index
        self._speaking = False
        self._last_voice_ts = 0.0

    @property
    def is_muted(self) -> bool:
        with self._state_lock:
            return self._muted

    @property
    def device_index(self) -> Optional[int]:
        with self._state_lock:
            return self._device_index

    def set_muted(self, muted: bool) -> None:
        with self._state_lock:
            self._muted = bool(muted)
            self._speaking = False
        if muted and self._on_level is not None:
            self._on_level(0.0)

    def set_device(self, device_index: Optional[int]) -> None:
        with self._state_lock:
            if self._device_index == device_index:
                return
            self._device_index = device_index
        self.config.device_index = device_index
        self._restart_event.set()

    def stop(self) -> None:
        self._stop_event.set()
        self._restart_event.set()

    async def run(self) -> None:
        if not self.config.enabled:
            return

        try:
            import sounddevice as sd
        except ImportError:
            logger.warning(
                "Audio enabled in config, but `sounddevice` is not installed. "
                "Install with `pip install sounddevice` to enable live voice input."
            )
            return

        loop = asyncio.get_running_loop()
        blocksize = max(160, int(self.config.sample_rate * self.config.chunk_ms / 1000))

        def callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            if status:
                logger.debug("Audio input status: %s", status)
            mono = indata[:, 0] if indata.ndim > 1 else indata
            if self.is_muted:
                if self._on_level is not None:
                    self._on_level(0.0)
                return

            rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float32))))
            if self._on_level is not None:
                self._on_level(rms)

            if self.config.stt_enabled:
                pcm16 = np.clip(mono * 32767.0, -32768, 32767).astype(np.int16).tobytes()
                loop.call_soon_threadsafe(self._enqueue_nonblocking, pcm16)
                return

            now = time.time()
            if rms >= self.config.vad_energy_threshold:
                self._speaking = True
                self._last_voice_ts = now
            elif self._speaking and (now - self._last_voice_ts) > self.config.silence_timeout_sec:
                self._speaking = False

            if self._speaking:
                pcm16 = np.clip(mono * 32767.0, -32768, 32767).astype(np.int16).tobytes()
                loop.call_soon_threadsafe(self._enqueue_nonblocking, pcm16)

        while not self._stop_event.is_set():
            self._restart_event.clear()
            dev = self.device_index
            try:
                with sd.InputStream(
                    samplerate=self.config.sample_rate,
                    channels=self.config.channels,
                    dtype="float32",
                    blocksize=blocksize,
                    device=dev,
                    callback=callback,
                ):
                    logger.info(
                        "Live microphone stream started (%d Hz, device=%s).",
                        self.config.sample_rate,
                        "default" if dev is None else dev,
                    )
                    await self._restart_event.wait()
            except Exception as exc:
                logger.error("Failed to open microphone (device=%s): %s", dev, exc)
                if dev is not None:
                    # Fall back to system default device if selected device fails
                    with self._state_lock:
                        self._device_index = None
                    await asyncio.sleep(0.3)
                else:
                    break

    def _enqueue_nonblocking(self, pcm_bytes: bytes) -> None:
        if self.pcm_queue.full():
            try:
                self.pcm_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self.pcm_queue.put_nowait(pcm_bytes)
        except asyncio.QueueFull:
            pass
