"""Landmark replay source: feeds recorded dataset clips through the live pipeline.

Used for (1) GUI demos without a camera/MediaPipe, (2) end-to-end tests and
(3) tools/replay_eval.py. Rest gaps are SYNTHETIC (hands absent), so results on
stitched clips are an optimistic check of segmentation/decoding logic, NOT a
measure of real continuous signing.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np

from app.segmenter import Frame


def rest_frames(last: np.ndarray, n: int) -> list[np.ndarray]:
    r = last.copy()
    r[33:] = 0.0                       # hands down / out of view
    return [r.copy() for _ in range(n)]


def stitch(clips: list[np.ndarray], fps: float = 30.0, sign_gap_s: float = 0.8,
           lead_s: float = 1.0, tail_s: float = 4.0, src_fps: float = 30.0,
           t0: float = 0.0) -> Iterator[Frame]:
    """Yield Frames for clips signed one after another with rest gaps in between."""
    step = max(1, int(round(src_fps / fps)))
    seq: list[np.ndarray] = []
    first = clips[0][0]
    seq += rest_frames(first, int(lead_s * fps))
    for i, c in enumerate(clips):
        seq += list(c[::step])
        gap = tail_s if i == len(clips) - 1 else sign_gap_s
        seq += rest_frames(c[-1], int(gap * fps))
    for i, raw in enumerate(seq):
        yield Frame(t0 + i / fps, raw.astype(np.float32), True)
