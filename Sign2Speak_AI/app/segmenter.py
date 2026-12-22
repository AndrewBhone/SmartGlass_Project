"""Sign boundary detection from the landmark stream (FPS-independent, time based)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import N_HAND, N_POSE, Settings

L_WRIST, R_WRIST = N_POSE, N_POSE + N_HAND


@dataclass
class Frame:
    t: float                 # seconds (monotonic)
    raw: np.ndarray          # (75,2), zeros = absent
    has_person: bool = True


@dataclass
class Segment:
    t_start: float
    t_end: float
    raw: np.ndarray          # (n,75,2)

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


def hands_raised(raw: np.ndarray, threshold: float) -> bool:
    """True if at least one detected hand is above `threshold` shoulder-widths below the shoulders."""
    sh_l, sh_r = raw[11], raw[12]
    width = float(np.linalg.norm(sh_l - sh_r))
    if width < 1e-3:
        return False
    sh_y = (sh_l[1] + sh_r[1]) / 2
    for w in (L_WRIST, R_WRIST):
        if np.abs(raw[w]).sum() > 1e-9 and (raw[w, 1] - sh_y) / width < threshold:
            return True
    return False


class SignSegmenter:
    IDLE, ACTIVE = "idle", "active"

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.state = self.IDLE
        self._pre: deque[Frame] = deque()
        self._cand: list[Frame] = []
        self._frames: list[Frame] = []
        self._last_active_t = 0.0

    @property
    def active(self) -> bool:
        return self.state == self.ACTIVE

    @property
    def start_time(self) -> Optional[float]:
        return self._frames[0].t if self._frames else None

    def snapshot(self) -> Optional[np.ndarray]:
        if not self._frames:
            return None
        return np.stack([f.raw for f in self._frames])

    def push(self, f: Frame) -> Optional[Segment]:
        c = self.cfg
        act = f.has_person and hands_raised(f.raw, c.raise_threshold)
        if self.state == self.IDLE:
            self._pre.append(f)
            while self._pre and f.t - self._pre[0].t > c.preroll_s + c.start_hold_s:
                self._pre.popleft()
            if act:
                self._cand.append(f)
                if f.t - self._cand[0].t >= c.start_hold_s:
                    pre = [p for p in self._pre if p.t < self._cand[0].t and p.has_person]
                    self._frames = pre + self._cand
                    self._cand = []
                    self.state = self.ACTIVE
                    self._last_active_t = f.t
            else:
                self._cand = []
            return None
        # ACTIVE
        self._frames.append(f)
        if act:
            self._last_active_t = f.t
        too_long = f.t - self._frames[0].t >= c.max_sign_s
        if (f.t - self._last_active_t >= c.end_gap_s) or too_long:
            return self._finish(too_long)
        return None

    def _finish(self, forced: bool) -> Optional[Segment]:
        c = self.cfg
        end_t = self._last_active_t if not forced else self._frames[-1].t
        keep = [fr for fr in self._frames if fr.t <= end_t + 0.1 and fr.has_person]
        t0 = self._frames[0].t
        self.reset()
        if len(keep) < 4 or (end_t - t0) < c.min_sign_s:
            return None
        return Segment(t0, end_t, np.stack([fr.raw for fr in keep]))
