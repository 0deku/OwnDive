"""Screen and audio continuous capture pipelines plus local Faster-Whisper STT."""

from .audio import AudioStreamer, list_input_devices
from .screen import ScreenStreamer, TemporalFrameBuffer, compute_frame_diff
from .stt import FasterWhisperSTT, UtteranceSegmenter, pcm16_bytes_to_float32, resample_linear

__all__ = [
    "ScreenStreamer",
    "TemporalFrameBuffer",
    "compute_frame_diff",
    "AudioStreamer",
    "list_input_devices",
    "UtteranceSegmenter",
    "FasterWhisperSTT",
    "pcm16_bytes_to_float32",
    "resample_linear",
]
