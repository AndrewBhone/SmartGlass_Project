"""Transparent BASELINE gloss → English renderer (offline).

It does NOT understand Thai Sign Language grammar. It shows the recognised
vocabulary items in signing order, using readable English labels. Use the optional
Gemini post-editor for smoother wording; both keep the original meaning only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from config import GLOSS_DICT_PATH


class BaselineTranslator:
    def __init__(self, path: Path = GLOSS_DICT_PATH):
        try:
            self.dict: dict[str, str] = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            self.dict = {}

    def word(self, gloss: str) -> str:
        return self.dict.get(gloss, gloss)

    def translate(self, glosses: list[str]) -> str:
        if not glosses:
            return ""
        return " · ".join(self.word(g) for g in glosses)

    @staticmethod
    def gloss_line(glosses: list[str]) -> str:
        return " ".join(re.sub(r"\s*\(.*?\)", "", g).upper().replace(" ", "_") for g in glosses)
