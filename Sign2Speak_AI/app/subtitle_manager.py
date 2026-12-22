"""Holds what the subtitle UI shows and the saved history."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class HistoryItem:
    time: str
    glosses: list[str]
    confidences: list[float]
    english: str
    source: str            # baseline | gemini
    note: str = ""


class SubtitleManager:
    MAX_HISTORY = 200

    def __init__(self):
        self.history: list[HistoryItem] = []
        self.live_glosses: list[str] = []
        self.live_text = ""

    def set_live(self, glosses: list[str], text: str) -> None:
        self.live_glosses, self.live_text = list(glosses), text

    def commit(self, glosses, confs, english, source, note="") -> HistoryItem:
        item = HistoryItem(time.strftime("%H:%M:%S"), list(glosses), [round(float(c), 3) for c in confs],
                           english, source, note)
        self.history.append(item)
        self.history = self.history[-self.MAX_HISTORY:]
        self.live_glosses, self.live_text = [], ""
        return item

    def clear(self) -> None:
        self.history.clear()
        self.live_glosses, self.live_text = [], ""

    def save(self, path: str) -> None:
        p = Path(path)
        if p.suffix.lower() == ".json":
            p.write_text(json.dumps([asdict(h) for h in self.history], indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            lines = [f"[{h.time}] {h.english}    (signs: {' '.join(h.glosses)} | {h.source})" for h in self.history]
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
