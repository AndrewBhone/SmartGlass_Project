"""Personal vocabulary: teach the app extra signs (e.g. "Hello") from a few examples.

Few-shot matching in the recognizer's learned embedding space (NOT retraining):
each taught sign is stored as ≥3 recorded examples; a new sign is accepted when it is close
enough to one taught sign and clearly closer than to any other.
Measured on words the network had never seen (tools/custom_sign_eval.py, templates from
*different* people, so harder than teaching it yourself): ~92 % correct among 6 taught
words, ~1-2 % false accepts on other words at the default cut-off.
Recordings (landmarks only, never video) stay on this PC: %APPDATA%\\Sign2Speak\\custom_signs.npz
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np

from config import user_dir

CUT_MIN, CUT_MAX, LOO_FACTOR = 0.25, 0.35, 1.5
MIN_MARGIN = 0.02


def class_distance(d: np.ndarray) -> float:
    d = np.sort(d)
    return float(d[:2].mean() if len(d) >= 3 else d[0])


class CustomSigns:
    MIN_EXAMPLES = 3

    def __init__(self, embed_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None):
        self.embed_fn = embed_fn
        self.clips: dict[str, list[np.ndarray]] = {}   # name -> raw clips (n,75,2)
        self.emb: dict[str, np.ndarray] = {}           # name -> (k,D) unit vectors
        self.cut: dict[str, float] = {}

    @property
    def names(self) -> list[str]:
        return list(self.clips)

    def count(self, name: str) -> int:
        return len(self.clips.get(name, []))

    def ready(self) -> bool:
        return bool(self.cut)

    def add(self, name: str, raws: list[np.ndarray]) -> None:
        name = name.strip()
        self.clips.setdefault(name, []).extend(np.asarray(r, np.float32) for r in raws)
        self.recompute()

    def remove(self, name: str) -> None:
        self.clips.pop(name, None)
        self.recompute()

    def remove_last_example(self, name: str) -> None:
        if self.clips.get(name):
            self.clips[name].pop()
            if not self.clips[name]:
                self.clips.pop(name)
            self.recompute()

    def recompute(self) -> None:
        if self.embed_fn is None:
            self.emb, self.cut = {}, {}
            return
        emb = {n: np.stack([self.embed_fn(c) for c in cl]) for n, cl in self.clips.items()}
        cut = {}
        for n, E in emb.items():
            if len(E) < self.MIN_EXAMPLES:
                continue
            loo = [class_distance(1 - np.delete(E, i, 0) @ E[i]) for i in range(len(E))]
            cut[n] = float(np.clip(LOO_FACTOR * max(loo), CUT_MIN, CUT_MAX))
        self.emb, self.cut = emb, cut          # swap in one step: the recognition thread never sees a half-built state

    def match(self, emb: np.ndarray) -> Optional[tuple[str, float, float]]:
        """-> (name, score, margin); score ≤ 1 means inside that sign's acceptance radius."""
        if not self.cut:
            return None
        ds = {n: class_distance(1 - self.emb[n] @ emb) for n in self.cut}
        order = sorted(ds, key=ds.get)
        n1 = order[0]
        margin = (ds[order[1]] - ds[n1]) if len(order) > 1 else 1.0
        return n1, float(ds[n1] / self.cut[n1]), float(margin)

    # ---- persistence -------------------------------------------------------------------------
    @staticmethod
    def default_path() -> Path:
        return user_dir() / "custom_signs.npz"

    def save(self, path: Optional[Path] = None) -> None:
        arrays = {}
        for i, (n, cl) in enumerate(self.clips.items()):
            for j, c in enumerate(cl):
                arrays[f"c{i}_{j}"] = c.astype(np.float16)
        np.savez_compressed(path or self.default_path(), names=np.array(list(self.clips), dtype=object), **arrays)

    def load(self, path: Optional[Path] = None) -> "CustomSigns":
        p = Path(path or self.default_path())
        self.clips = {}
        if p.exists():
            try:
                z = np.load(p, allow_pickle=True)
                for i, n in enumerate(z["names"]):
                    j, cl = 0, []
                    while f"c{i}_{j}" in z.files:
                        cl.append(z[f"c{i}_{j}"].astype(np.float32)); j += 1
                    if cl:
                        self.clips[str(n)] = cl
            except Exception:  # noqa: BLE001
                self.clips = {}
        self.recompute()
        return self
