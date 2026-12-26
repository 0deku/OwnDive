"""Streaming VAD utterance segmentation, voice barge-in, and Faster-Whisper STT."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Callable, Deque, List, Optional

import numpy as np

from owndive.config import AudioConfig

logger = logging.getLogger(__name__)
_DLL_DIR_HANDLES: List[object] = []
_NVIDIA_DLLS_REGISTERED = False


def _register_nvidia_dll_dirs() -> None:
    """Register pip-installed NVIDIA CUDA 12 / cuDNN bin directories on Windows."""
    global _NVIDIA_DLLS_REGISTERED
    if _NVIDIA_DLLS_REGISTERED or os.name != "nt":
        return
    _NVIDIA_DLLS_REGISTERED = True

    seen: set[str] = set()
    search_roots: List[Path] = []
    for entry in sys.path:
        if not entry:
            continue
        p = Path(entry) / "nvidia"
        if p.is_dir():
            search_roots.append(p)

    for root in search_roots:
        for bin_dir in root.glob("*/bin"):
            if not bin_dir.is_dir():
                continue
            s = str(bin_dir.resolve())
            if s in seen:
                continue
            seen.add(s)
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(s))
            except Exception as exc:
                logger.debug("add_dll_directory(%s) skipped: %s", s, exc)
            if s not in os.environ.get("PATH", ""):
                os.environ["PATH"] = s + os.pathsep + os.environ.get("PATH", "")
            logger.debug("Registered NVIDIA DLL dir: %s", s)


def pcm16_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert little-endian signed 16-bit PCM bytes into normalized [-1, 1] float32."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    return samples / 32768.0


def resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Fast lightweight linear resampler (avoids extra scipy/librosa dependency)."""
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    dst_len = max(1, int(round(samples.size * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def normalize_utterance_audio(audio_16k: np.ndarray, target_peak: float = 0.75) -> np.ndarray:
    """Boost quiet microphone speech gently to Whisper's optimal input gain."""
    if audio_16k.size == 0:
        return audio_16k
    peak = float(np.max(np.abs(audio_16k)))
    if 0.008 < peak < target_peak:
        gain = min(target_peak / peak, 12.0)
        return np.clip(audio_16k * gain, -0.98, 0.98).astype(np.float32)
    return audio_16k.astype(np.float32, copy=False)


def _merge_hotwords(*parts: Optional[str], max_chars: int = 220) -> Optional[str]:
    tokens: List[str] = []
    seen: set[str] = set()
    for part in parts:
        if not part:
            continue
        for tok in part.replace(",", " ").replace("，", " ").split():
            cleaned = tok.strip()
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            tokens.append(cleaned)
    if not tokens:
        return None
    merged = " ".join(tokens)
    return merged[:max_chars].strip() or None


class UtteranceSegmenter:
    """Segments a continuous 16kHz float32 audio stream into discrete spoken utterances.

    Supports an optional pre-roll ring buffer (`config.pre_roll_sec`) so soft initial
    consonants (e.g., Chinese 'n'/'c'/'g') are preserved before the VAD threshold trips.
    """

    def __init__(
        self,
        config: AudioConfig,
        on_speech_start: Optional[Callable[[], None]] = None,
        on_speech_cancel: Optional[Callable[[], None]] = None,
    ) -> None:
        self.config = config
        self._on_speech_start = on_speech_start
        self._on_speech_cancel = on_speech_cancel
        self._in_speech = False
        self._barge_in_fired = False
        self._chunks: List[np.ndarray] = []
        self._speech_samples = 0
        self._silence_samples = 0
        self._min_speech_samples = int(config.sample_rate * config.min_speech_sec)
        self._barge_in_onset_samples = max(
            0, int(config.sample_rate * max(0.0, config.barge_in_onset_sec))
        )
        self._silence_limit_samples = int(config.sample_rate * config.silence_timeout_sec)
        self._pre_roll_limit_samples = max(0, int(config.sample_rate * max(0.0, config.pre_roll_sec)))
        self._pre_roll: Deque[np.ndarray] = deque()
        self._pre_roll_samples = 0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def feed(self, samples_16k: np.ndarray) -> Optional[np.ndarray]:
        """Feed a chunk of 16kHz mono float32 audio.

        Returns a complete utterance array when trailing silence finishes a
        spoken phrase, or None while still listening/idle.
        """
        if samples_16k.size == 0:
            return None

        rms = float(np.sqrt(np.mean(np.square(samples_16k, dtype=np.float32))))
        is_voiced = rms >= self.config.vad_energy_threshold

        if is_voiced:
            if not self._in_speech:
                self._in_speech = True
                self._barge_in_fired = False
                self._chunks.clear()
                if self._pre_roll:
                    self._chunks.extend(self._pre_roll)
                    self._pre_roll.clear()
                    self._pre_roll_samples = 0
                self._speech_samples = 0
                self._silence_samples = 0
            self._chunks.append(samples_16k)
            self._speech_samples += samples_16k.size
            self._silence_samples = 0
            if (
                not self._barge_in_fired
                and self._speech_samples >= self._barge_in_onset_samples
            ):
                self._barge_in_fired = True
                if self._on_speech_start is not None:
                    self._on_speech_start()
            return None

        if self._in_speech:
            self._chunks.append(samples_16k)
            self._silence_samples += samples_16k.size
            if self._silence_samples >= self._silence_limit_samples:
                utterance = np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)
                valid = self._speech_samples >= self._min_speech_samples
                was_fired = self._barge_in_fired
                self.reset()
                if not valid:
                    if was_fired and self._on_speech_cancel is not None:
                        self._on_speech_cancel()
                    return None
                return utterance
        elif self._pre_roll_limit_samples > 0:
            self._pre_roll.append(samples_16k)
            self._pre_roll_samples += samples_16k.size
            while self._pre_roll and self._pre_roll_samples > self._pre_roll_limit_samples:
                dropped = self._pre_roll.popleft()
                self._pre_roll_samples -= dropped.size

        return None

    def reset(self) -> None:
        self._in_speech = False
        self._barge_in_fired = False
        self._chunks.clear()
        self._pre_roll.clear()
        self._pre_roll_samples = 0
        self._speech_samples = 0
        self._silence_samples = 0


class FasterWhisperSTT:
    """Lazy-loaded local Faster-Whisper transcription engine."""

    def __init__(
        self,
        config: AudioConfig,
        transcribe_override: Optional[Callable[[np.ndarray], str]] = None,
    ) -> None:
        self.config = config
        self._override = transcribe_override
        self._model = None
        self._active_device: str = self.config.stt_device
        self._load_lock = threading.Lock()

    def _ensure_model(self) -> None:
        if self._model is not None or self._override is not None:
            return
        with self._load_lock:
            if self._model is not None or self._override is not None:
                return
            _register_nvidia_dll_dirs()
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    "Local STT requires `faster-whisper`: pip install faster-whisper"
                ) from exc

            logger.info(
                "Loading Faster-Whisper model '%s' (device=%s, compute=%s)...",
                self.config.stt_model_size,
                self.config.stt_device,
                self.config.stt_compute_type,
            )
            try:
                self._model = WhisperModel(
                    self.config.stt_model_size,
                    device=self.config.stt_device,
                    compute_type=self.config.stt_compute_type,
                )
                self._active_device = self.config.stt_device
            except Exception as exc:
                if self.config.stt_device == "cpu":
                    raise
                logger.warning(
                    "Faster-Whisper failed on device='%s' (%s); falling back to CPU (int8).",
                    self.config.stt_device,
                    exc,
                )
                self._model = WhisperModel(
                    self.config.stt_model_size,
                    device="cpu",
                    compute_type="int8",
                )
                self._active_device = "cpu"

    def _fallback_to_cpu(self, reason: Exception) -> None:
        with self._load_lock:
            if self._active_device == "cpu":
                return
            from faster_whisper import WhisperModel

            logger.warning(
                "Faster-Whisper runtime failed on device='%s' (%s); rebuilding on CPU (int8).",
                self._active_device,
                reason,
            )
            self._model = WhisperModel(
                self.config.stt_model_size,
                device="cpu",
                compute_type="int8",
            )
            self._active_device = "cpu"

    def transcribe_sync(
        self,
        audio_16k: np.ndarray,
        hotwords: Optional[str] = None,
    ) -> str:
        """Synchronously transcribe a 16kHz mono float32 utterance."""
        if audio_16k.size == 0:
            return ""
        if self._override is not None:
            return self._override(audio_16k).strip()

        self._ensure_model()
        assert self._model is not None

        audio_norm = normalize_utterance_audio(audio_16k)
        merged_hotwords = _merge_hotwords(self.config.stt_hotwords, hotwords)

        def _run_once() -> str:
            assert self._model is not None
            segments, _info = self._model.transcribe(
                audio_norm,
                language=self.config.stt_language,
                initial_prompt=self.config.stt_initial_prompt,
                hotwords=merged_hotwords,
                condition_on_previous_text=False,
                hallucination_silence_threshold=0.8,
                vad_filter=True,
                beam_size=max(1, int(self.config.stt_beam_size)),
            )
            return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

        try:
            return _run_once()
        except Exception as exc:
            msg = str(exc).lower()
            is_gpu_err = any(
                k in msg for k in ("cuda", "cublas", "cudnn", "dll", "gpu")
            )
            if self._active_device != "cpu" and is_gpu_err:
                self._fallback_to_cpu(exc)
                return _run_once()
            raise

    async def preload(self) -> None:
        """Warm/preload the Faster-Whisper model on a worker thread at startup."""
        await asyncio.to_thread(self._ensure_model)

    async def transcribe(
        self,
        audio_16k: np.ndarray,
        hotwords: Optional[str] = None,
    ) -> str:
        """Run Faster-Whisper in a worker thread so the async event loop stays non-blocking."""
        return await asyncio.to_thread(self.transcribe_sync, audio_16k, hotwords)
