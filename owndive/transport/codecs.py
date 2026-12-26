"""WebRTC codec negotiation helpers (H.264 preference & SDP bitrate control)."""

from __future__ import annotations

import logging
from typing import Any, List, Sequence

logger = logging.getLogger(__name__)


def filter_preferred_codecs(
    codecs: Sequence[Any],
    preferred_name: str = "H264",
) -> List[Any]:
    """Reorder RTP codec capabilities so preferred_name (e.g., H264) comes first.

    Preserves RTX / FEC / fallback codecs after the preferred codec so WebRTC
    retransmission and compatibility continue working cleanly.
    """
    target = f"video/{preferred_name.lower()}"
    preferred = [c for c in codecs if getattr(c, "mimeType", "").lower() == target]
    others = [c for c in codecs if getattr(c, "mimeType", "").lower() != target]
    return preferred + others


def prefer_video_codec(transceiver: Any, preferred_name: str = "H264") -> bool:
    """Apply preferred video codec (default: H.264) to an aiortc RTCRtpTransceiver."""
    try:
        from aiortc import RTCRtpSender
    except ImportError:
        logger.warning("aiortc not installed; cannot set codec preferences.")
        return False

    caps = RTCRtpSender.getCapabilities("video")
    if not caps or not caps.codecs:
        return False

    ordered = filter_preferred_codecs(caps.codecs, preferred_name=preferred_name)
    if not ordered:
        return False

    transceiver.setCodecPreferences(ordered)
    top_mime = getattr(ordered[0], "mimeType", "unknown")
    logger.info("Configured WebRTC video transceiver codec preference: %s", top_mime)
    return top_mime.lower() == f"video/{preferred_name.lower()}"


def inject_sdp_bitrate(sdp: str, bitrate_kbps: int) -> str:
    """Insert a `b=AS:<kbps>` bandwidth line into the video media section of an SDP."""
    if bitrate_kbps <= 0:
        return sdp

    lines = sdp.splitlines()
    out: List[str] = []
    in_video = False
    inserted = False

    for line in lines:
        if line.startswith("m=video"):
            in_video = True
            inserted = False
            out.append(line)
            continue
        if line.startswith("m=") and not line.startswith("m=video"):
            in_video = False
        if in_video and line.startswith("b=AS:"):
            # Replace existing bandwidth cap
            out.append(f"b=AS:{bitrate_kbps}")
            inserted = True
            continue
        out.append(line)
        if in_video and not inserted and line.startswith("c=IN "):
            out.append(f"b=AS:{bitrate_kbps}")
            inserted = True

    sep = "\r\n" if "\r\n" in sdp else "\n"
    trailing = sep if sdp.endswith(("\r\n", "\n")) else ""
    return sep.join(out) + trailing
