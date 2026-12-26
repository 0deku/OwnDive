"""Unit tests for perceptual frame-diff gating and TemporalFrameBuffer."""

import numpy as np

from owndive.capture import TemporalFrameBuffer, compute_frame_diff
from owndive.protocol import FrameEvent


def test_compute_frame_diff_identical_vs_changed() -> None:
    a = np.zeros((128, 128, 3), dtype=np.uint8)
    b = np.zeros((128, 128, 3), dtype=np.uint8)
    assert compute_frame_diff(a, b) == 0.0

    b[0:64, 0:64, :] = 200
    assert compute_frame_diff(a, b) > 20.0


def test_temporal_frame_buffer_sliding_window() -> None:
    buf = TemporalFrameBuffer(max_frames=3)
    for i in range(5):
        buf.push(
            FrameEvent(
                timestamp=float(i),
                frame_id=i,
                width=640,
                height=400,
                screen_width=1920,
                screen_height=1080,
                jpeg_b64="",
                diff_score=5.0,
            )
        )
    assert len(buf) == 3
    assert [f.frame_id for f in buf.snapshot()] == [2, 3, 4]
    assert buf.latest() is not None and buf.latest().frame_id == 4
