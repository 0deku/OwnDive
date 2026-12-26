"""Unit tests for WebRTC H.264 codec negotiation, SDP bitrate, DataChannel & tracks."""

from types import SimpleNamespace

from owndive.config import CaptureConfig
from owndive.protocol import ActionCommand, ActionType
from owndive.transport.codecs import filter_preferred_codecs, inject_sdp_bitrate
from owndive.transport.signaling import (
    DataChannelMessage,
    MessageType,
    deserialize_actions,
    serialize_actions,
)
from owndive.transport.tracks import DesktopVideoTrack


def test_filter_preferred_codecs_prioritizes_h264() -> None:
    codecs = [
        SimpleNamespace(mimeType="video/VP8"),
        SimpleNamespace(mimeType="video/H264"),
        SimpleNamespace(mimeType="video/rtx"),
        SimpleNamespace(mimeType="video/H264"),
    ]
    ordered = filter_preferred_codecs(codecs, preferred_name="H264")
    assert [c.mimeType for c in ordered] == [
        "video/H264",
        "video/H264",
        "video/VP8",
        "video/rtx",
    ]


def test_inject_sdp_bitrate_adds_and_replaces_video_bandwidth() -> None:
    sdp = (
        "v=0\r\n"
        "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n"
        "c=IN IP4 0.0.0.0\r\n"
        "m=video 9 UDP/TLS/RTP/SAVPF 96\r\n"
        "c=IN IP4 0.0.0.0\r\n"
        "a=rtpmap:96 H264/90000\r\n"
    )
    updated = inject_sdp_bitrate(sdp, 2500)
    assert "m=video 9 UDP/TLS/RTP/SAVPF 96\r\nc=IN IP4 0.0.0.0\r\nb=AS:2500\r\n" in updated
    # Audio section should not be modified
    assert "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\nc=IN IP4 0.0.0.0\r\nm=video" in updated


def test_datachannel_message_roundtrip() -> None:
    actions = [
        ActionCommand(type=ActionType.CLICK, x=0.25, y=0.75, reason="Click submit", high_consequence=True),
        ActionCommand(type=ActionType.ANNOTATE, x=0.5, y=0.5, shape="box", label="Look here"),
    ]
    msg = DataChannelMessage(
        type=MessageType.ACTION_BATCH,
        payload={"message": "Step 1", "actions": serialize_actions(actions)},
    )
    decoded = DataChannelMessage.from_json(msg.to_json())
    assert decoded.type == MessageType.ACTION_BATCH
    restored = deserialize_actions(decoded.payload["actions"])
    assert len(restored) == 2
    assert restored[0].type == ActionType.CLICK
    assert restored[0].high_consequence is True
    assert restored[1].label == "Look here"


def test_desktop_video_track_synthetic_rgb_even_dimensions() -> None:
    # Odd input dimensions must be rounded down to even for H.264 yuv420p
    track = DesktopVideoTrack(
        CaptureConfig(target_width=641, target_height=361),
        fps=30.0,
        synthetic=True,
    )
    assert track.width == 640
    assert track.height == 360
    frame_rgb = track.capture_rgb_array()
    assert frame_rgb.shape == (360, 640, 3)
