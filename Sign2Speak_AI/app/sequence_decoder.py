"""Turns per-sign predictions into a stable gloss sequence / sentences.

Result categories (spec §6):
    RECOGNIZED  confident → appended to the sentence
    UNCERTAIN   plausible but below threshold → shown, NOT appended
    UNKNOWN     very low confidence (likely outside the 184-sign vocabulary) → ignored
    INCOMPLETE  sign still in progress (provisional only, handled by the pipeline)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from app.recognition import Prediction
from config import Settings

RECOGNIZED, UNCERTAIN, UNKNOWN, INCOMPLETE = "recognized", "uncertain", "unknown", "incomplete"


@dataclass
class Sentence:
    glosses: list[str]
    confs: list[float]
    t_start: float
    t_end: float


@dataclass
class DecodeResult:
    status: str
    pred: Prediction
    appended: bool = False
    duplicate: bool = False


class SequenceDecoder:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.glosses: list[str] = []
        self.confs: list[float] = []
        self._t_first = 0.0
        self._t_last_end = 0.0
        self._last_gloss: Optional[str] = None

    def classify(self, pred: Prediction) -> str:
        c = self.cfg
        if pred.source in ("custom", "manual"):      # already accepted by the taught-sign matcher / the user
            return RECOGNIZED
        if pred.conf >= c.accept_conf and pred.margin >= c.accept_margin:
            return RECOGNIZED
        if pred.conf >= c.uncertain_conf:
            return UNCERTAIN
        return UNKNOWN

    def update(self, pred: Prediction, t_start: float, t_end: float) -> DecodeResult:
        status = self.classify(pred)
        if status != RECOGNIZED:
            return DecodeResult(status, pred)
        if (self._last_gloss == pred.gloss and t_start - self._t_last_end < self.cfg.duplicate_window_s):
            self._t_last_end = t_end            # same sign split by a tracking dropout → merge
            return DecodeResult(status, pred, duplicate=True)
        if not self.glosses:
            self._t_first = t_start
        self.glosses.append(pred.gloss)
        self.confs.append(pred.conf)
        self._last_gloss, self._t_last_end = pred.gloss, t_end
        return DecodeResult(status, pred, appended=True)

    def append_manual(self, gloss: str, now: float) -> DecodeResult:
        """User tapped a suggestion: add it as if recognised with full confidence."""
        pred = Prediction(gloss, 1.0, 1.0, [(gloss, 1.0)], source="manual")
        if not self.glosses:
            self._t_first = now
        self.glosses.append(gloss); self.confs.append(1.0)
        self._last_gloss, self._t_last_end = gloss, now
        return DecodeResult(RECOGNIZED, pred, appended=True)

    def undo_last(self) -> None:
        if self.glosses:
            self.glosses.pop(); self.confs.pop()
            self._last_gloss = self.glosses[-1] if self.glosses else None

    def tick(self, now: float, signing: bool) -> Optional[Sentence]:
        """Close the sentence after `sentence_timeout_s` of no signing."""
        if self.glosses and not signing and now - self._t_last_end >= self.cfg.sentence_timeout_s:
            s = Sentence(list(self.glosses), list(self.confs), self._t_first, self._t_last_end)
            self.reset()
            return s
        return None

    def flush(self) -> Optional[Sentence]:
        if not self.glosses:
            return None
        s = Sentence(list(self.glosses), list(self.confs), self._t_first, self._t_last_end)
        self.reset()
        return s
