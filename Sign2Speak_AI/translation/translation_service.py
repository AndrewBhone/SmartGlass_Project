"""English output for a finished gloss sequence: offline baseline + optional Gemini refinement.

Privacy: only the recognised gloss NAMES (text) – and, if the user enables it, the
previous English sentence – are sent to Gemini. No video, images or landmarks, ever.
Any failure (offline, bad key, quota, odd answer) silently falls back to the baseline.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from config import Settings, user_dir
from translation.tsl_to_english import BaselineTranslator

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"

SYSTEM_PROMPT = (
    "You post-edit the output of a Thai Sign Language (TSL) word-recognition system. "
    "You receive an ordered list of recognised sign labels (English glosses; the recogniser can make mistakes "
    "and only knows 184 isolated signs such as family members, numbers, sports, places, foods and Thai letters). "
    "Write the shortest natural English phrase or sentence that expresses exactly those signs in that order. "
    "STRICT RULES: add no facts, names, places, times, or emotions that are not in the list; do not guess missing "
    "signs; if the list does not form a clear sentence, output the labels as a simple comma-separated phrase; "
    "keep proper nouns as given; do not add commentary. "
    'Respond ONLY with JSON: {"english": "<text>", "is_literal": <true|false>}')


@dataclass
class TranslationResult:
    text: str
    source: str            # "baseline" | "gemini"
    note: str = ""


def _clean_labels(glosses: list[str]) -> list[str]:
    return [g.strip() for g in glosses if g and g.strip()]


class TranslationService:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.baseline = BaselineTranslator()
        self._prev_text = ""

    def baseline_text(self, glosses: list[str]) -> str:
        return self.baseline.translate(glosses)

    # ---- user phrases: exact sign sequence -> your own sentence (works offline) -----------------
    def phrases(self) -> dict[str, str]:
        """%APPDATA%\\Sign2Speak\\user_phrases.json, e.g. {"Mom|Dad": "My parents are here."}"""
        try:
            raw = json.loads((user_dir() / "user_phrases.json").read_text(encoding="utf-8"))
            return {"|".join(k.strip().lower() for k in key.split("|")): str(v) for key, v in raw.items()}
        except Exception:  # noqa: BLE001
            return {}

    def phrase_for(self, glosses: list[str]) -> Optional[str]:
        return self.phrases().get("|".join(g.strip().lower() for g in glosses))

    def translate(self, glosses: list[str]) -> TranslationResult:
        glosses = _clean_labels(glosses)
        base = self.baseline_text(glosses)
        if not glosses:
            return TranslationResult("", "baseline")
        phrase = self.phrase_for(glosses)
        if phrase:
            return TranslationResult(phrase, "phrase", "your saved phrase")
        if not (self.cfg.use_gemini and self.cfg.api_key()):
            return TranslationResult(base, "baseline", "offline baseline (word order = signing order)")
        try:
            out = self._gemini(glosses)
            if out:
                self._prev_text = out
                return TranslationResult(out, "gemini")
            return TranslationResult(base, "baseline", "Gemini answer rejected → baseline")
        except Exception as e:  # noqa: BLE001
            return TranslationResult(base, "baseline", f"Gemini unavailable ({type(e).__name__}) → baseline")

    # ---- Gemini ---------------------------------------------------------------------------------
    def _gemini(self, glosses: list[str]) -> Optional[str]:
        import requests
        user = "Recognised signs, in order: " + json.dumps(glosses, ensure_ascii=False)
        if self.cfg.send_prev_context and self._prev_text:
            user += "\nPrevious sentence (context only, do not repeat it): " + json.dumps(self._prev_text)
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 200,
                                 "responseMimeType": "application/json"},
        }
        url = f"{API_ROOT}/models/{self.cfg.gemini_model}:generateContent"
        r = requests.post(url, json=body, timeout=self.cfg.gemini_timeout_s,
                          headers={"x-goog-api-key": self.cfg.api_key(), "Content-Type": "application/json"})
        r.raise_for_status()
        return self.parse_response(r.json(), glosses)

    @staticmethod
    def parse_response(data: dict, glosses: list[str]) -> Optional[str]:
        try:
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError):
            return None
        text = text.strip()
        try:
            text = str(json.loads(text).get("english", "")).strip()
        except Exception:  # noqa: BLE001
            pass                                    # model returned plain text
        # sanity guard against hallucinated long output
        if not text or len(text.split()) > 4 * len(glosses) + 8 or "\n\n" in text:
            return None
        return text

    @staticmethod
    def list_models(api_key: str, timeout: float = 8.0) -> list[str]:
        import requests
        r = requests.get(f"{API_ROOT}/models", params={"pageSize": 100},
                         headers={"x-goog-api-key": api_key}, timeout=timeout)
        r.raise_for_status()
        return sorted(m["name"].split("/", 1)[1] for m in r.json().get("models", [])
                      if "generateContent" in m.get("supportedGenerationMethods", []))
