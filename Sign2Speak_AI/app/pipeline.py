"""Frame-by-frame recognition pipeline (no GUI / camera dependency → fully testable)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from app.recognition import Prediction, SignRecognizer
from app.segmenter import Frame, SignSegmenter
from app.sequence_decoder import Sentence, SequenceDecoder
from config import Settings

NO_PERSON, WAITING, SIGNING = "no_person", "waiting", "signing"


@dataclass
class Event:
    kind: str                     # provisional | sign | sentence
    t: float
    status: str = ""              # for kind == "sign": recognized | uncertain | unknown
    pred: Optional[Prediction] = None
    appended: bool = False
    duplicate: bool = False
    sentence: Optional[Sentence] = None
    duration: float = 0.0
    raw: Optional[object] = None          # the segment landmarks (used by "Teach a sign")
    glosses: Optional[list] = None        # for kind == "live"


class RecognitionPipeline:
    PROVISIONAL_EVERY_S = 0.4
    PROVISIONAL_MIN_S = 0.5

    def __init__(self, cfg: Settings, recognizer: Optional[SignRecognizer]):
        self.cfg, self.rec = cfg, recognizer
        self.seg = SignSegmenter(cfg)
        self.dec = SequenceDecoder(cfg)
        self.state = NO_PERSON
        self._last_prov = 0.0

    def reset(self) -> None:
        self.seg.reset()
        self.dec.reset()
        self._last_prov = 0.0

    def push(self, f: Frame) -> list[Event]:
        ev: list[Event] = []
        seg = self.seg.push(f)
        self.state = SIGNING if self.seg.active else (WAITING if f.has_person else NO_PERSON)
        if self.rec is None:
            return ev
        if self.seg.active and f.t - (self.seg.start_time or f.t) >= self.PROVISIONAL_MIN_S \
                and f.t - self._last_prov >= self.PROVISIONAL_EVERY_S:
            self._last_prov = f.t
            p = self.rec.predict(self.seg.snapshot())
            if p:
                ev.append(Event("provisional", f.t, pred=p))
        if seg is not None:
            p = self.rec.predict(seg.raw)
            if p:
                r = self.dec.update(p, seg.t_start, seg.t_end)
                ev.append(Event("sign", seg.t_end, r.status, p, r.appended, r.duplicate, duration=seg.duration, raw=seg.raw))
        s = self.dec.tick(f.t, self.seg.active)
        if s:
            ev.append(Event("sentence", f.t, sentence=s))
        return ev

    def tick(self, now: float) -> list[Event]:
        """Call periodically even without frames (e.g. camera hiccup) so sentences still close."""
        s = self.dec.tick(now, self.seg.active)
        return [Event("sentence", now, sentence=s)] if s else []

    def manual(self, gloss: str, now: float) -> list[Event]:
        r = self.dec.append_manual(gloss, now)
        return [Event("sign", now, r.status, r.pred, True, False)]

    def undo(self, now: float) -> list[Event]:
        self.dec.undo_last()
        return [Event("live", now, glosses=list(self.dec.glosses))]

    def flush(self) -> list[Event]:
        s = self.dec.flush()
        return [Event("sentence", 0.0, sentence=s)] if s else []
