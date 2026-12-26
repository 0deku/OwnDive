"""Configuration dataclasses and YAML/environment loader for OwnDive."""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import yaml
from dotenv import load_dotenv


def should_bypass_proxy(url: str) -> bool:
    """Return True for loopback/private/link-local hosts so system proxies don't intercept LAN endpoints."""
    host = (urlparse(url).hostname or "").strip().lower()
    if not host:
        return False
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_private or ip.is_loopback or ip.is_link_local)
    except ValueError:
        return False


@dataclass
class BrainConfig:
    backend: str = "vlm_stream"  # "vlm_stream" | "realtime_ws"
    model: str = "gpt-4o"
    safety_model: str = "gpt-4o-mini"
    realtime_model: str = "gpt-4o-realtime-preview"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    enable_thinking: Optional[bool] = None
    auto_manage_server: bool = True
    lifecycle_heartbeat_sec: float = 20.0
    lifecycle_startup_timeout_sec: float = 240.0
    temperature: Optional[float] = 0.1
    max_tokens: int = 512
    temporal_window_frames: int = 4
    min_tick_interval_sec: float = 0.35


@dataclass
class CaptureConfig:
    monitor_index: int = 1
    capture_fps: float = 10.0
    target_width: int = 1024
    target_height: int = 640
    jpeg_quality: int = 75
    diff_threshold: float = 2.5
    heartbeat_sec: float = 3.0


@dataclass
class WebRTCConfig:
    server_host: str = "0.0.0.0"
    server_port: int = 8765
    signaling_url: str = "http://127.0.0.1:8765/webrtc/offer"
    video_fps: float = 30.0
    preferred_codec: str = "H264"
    bitrate_kbps: int = 2500
    data_channel_label: str = "owndive-control"
    stun_servers: List[str] = field(
        default_factory=lambda: ["stun:stun.l.google.com:19302"]
    )
    synthetic_video: bool = False
    synthetic_audio: bool = False


@dataclass
class AudioConfig:
    enabled: bool = False
    sample_rate: int = 16000
    channels: int = 1
    chunk_ms: int = 50
    device_index: Optional[int] = None
    vad_energy_threshold: float = 0.015
    silence_timeout_sec: float = 0.7
    min_speech_sec: float = 0.25
    pre_roll_sec: float = 0.0
    barge_in_onset_sec: float = 0.0
    barge_in_enabled: bool = True
    # Local Faster-Whisper STT settings (used on WebRTC server or local vlm_stream mode)
    stt_enabled: bool = True
    stt_model_size: str = "small"  # tiny | base | small | medium | large-v3-turbo
    stt_device: str = "auto"       # auto | cuda | cpu
    stt_compute_type: str = "int8" # float16 | int8 | int8_float16
    stt_language: Optional[str] = None  # None = auto-detect (zh/en)
    stt_initial_prompt: Optional[str] = None
    stt_hotwords: Optional[str] = None
    stt_beam_size: int = 2


@dataclass
class ControlConfig:
    mouse_speed: str = "balanced"  # "deliberate" | "balanced" | "fast"
    dry_run: bool = False
    human_yield_sec: float = 3.0
    double_esc_window_sec: float = 1.0


@dataclass
class SafetyConfig:
    enabled: bool = True
    enable_tier2_reviewer: bool = True
    review_pause_enabled: bool = True
    review_pause_sec: float = 3.0


@dataclass
class OverlayConfig:
    enabled: bool = True
    opacity: float = 0.92
    accent_color: str = "#2563EB"
    annotation_ttl_sec: float = 4.0


@dataclass
class FeedbackConfig:
    enabled: bool = True
    tts_enabled: bool = True
    chimes_enabled: bool = True
    speak_progress: bool = True
    speak_completion: bool = True
    tts_rate: int = 1
    mic_echo_cooldown_sec: float = 0.5


@dataclass
class OwnDiveConfig:
    brain: BrainConfig = field(default_factory=BrainConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    webrtc: WebRTCConfig = field(default_factory=WebRTCConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)


def _merge_dataclass(instance: Any, data: Dict[str, Any]) -> Any:
    for key, value in data.items():
        if hasattr(instance, key):
            setattr(instance, key, value)
    return instance


def load_config(config_path: Optional[str | Path] = None) -> OwnDiveConfig:
    """Load configuration from YAML file and override with environment variables."""
    load_dotenv()
    cfg = OwnDiveConfig()

    if config_path is not None:
        path = Path(config_path)
        if path.exists():
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            if "brain" in raw:
                _merge_dataclass(cfg.brain, raw["brain"])
            if "capture" in raw:
                _merge_dataclass(cfg.capture, raw["capture"])
            if "webrtc" in raw:
                _merge_dataclass(cfg.webrtc, raw["webrtc"])
            if "audio" in raw:
                _merge_dataclass(cfg.audio, raw["audio"])
            if "control" in raw:
                _merge_dataclass(cfg.control, raw["control"])
            if "safety" in raw:
                _merge_dataclass(cfg.safety, raw["safety"])
            if "overlay" in raw:
                _merge_dataclass(cfg.overlay, raw["overlay"])
            if "feedback" in raw:
                _merge_dataclass(cfg.feedback, raw["feedback"])

    # Environment variable overrides
    if env_key := os.getenv("OPENAI_API_KEY"):
        cfg.brain.api_key = env_key
    if env_url := os.getenv("OPENAI_BASE_URL"):
        cfg.brain.base_url = env_url.rstrip("/")
    if env_model := os.getenv("OWNDIVE_MODEL"):
        cfg.brain.model = env_model
    if env_safety := os.getenv("OWNDIVE_SAFETY_MODEL"):
        cfg.brain.safety_model = env_safety
    if env_rt := os.getenv("OWNDIVE_REALTIME_MODEL"):
        cfg.brain.realtime_model = env_rt
    if env_sig := os.getenv("OWNDIVE_SIGNALING_URL"):
        cfg.webrtc.signaling_url = env_sig
    if (env_think := os.getenv("OWNDIVE_ENABLE_THINKING")) is not None:
        val = env_think.strip().lower()
        if val in {"true", "1", "yes"}:
            cfg.brain.enable_thinking = True
        elif val in {"false", "0", "no"}:
            cfg.brain.enable_thinking = False
        elif val in {"", "null", "none"}:
            cfg.brain.enable_thinking = None
    if (env_auto := os.getenv("OWNDIVE_AUTO_MANAGE_SERVER")) is not None:
        val = env_auto.strip().lower()
        if val in {"true", "1", "yes"}:
            cfg.brain.auto_manage_server = True
        elif val in {"false", "0", "no"}:
            cfg.brain.auto_manage_server = False

    return cfg
