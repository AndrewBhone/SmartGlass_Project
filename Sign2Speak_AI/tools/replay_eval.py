"""Sequence-level check on STITCHED held-out-signer clips (synthetic continuous streams).

    python -m tools.replay_eval [--n 200] [--fps 15]
Reports sentence-level exact match and gloss error rate (WER over glosses).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.pipeline import RecognitionPipeline  # noqa: E402
from app.recognition import SignRecognizer  # noqa: E402
from app.replay import stitch  # noqa: E402
from config import PROCESSED_DIR, Settings  # noqa: E402


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    z = np.load(PROCESSED_DIR / "tsl_one_s.npz")
    glosses = json.loads((PROCESSED_DIR / "labels.json").read_text(encoding="utf-8"))
    off = z["offsets"]; fr = z["frames"]
    te = np.where(z["split"] == "test")[0]
    rng = np.random.RandomState(a.seed)
    rec = SignRecognizer(); cfg = Settings()
    errs = tot = exact = 0
    inserted = deleted = 0
    t0 = time.time(); n_frames = 0
    for _ in range(a.n):
        k = rng.randint(2, 5)
        ids = rng.choice(te, k, replace=False)
        while len({glosses[z['labels'][i]] for i in ids}) < k:
            ids = rng.choice(te, k, replace=False)
        ref = [glosses[z["labels"][i]] for i in ids]
        clips = [fr[off[i]:off[i + 1]] for i in ids]
        pipe = RecognitionPipeline(cfg, rec)
        hyp: list[str] = []
        for f in stitch(clips, fps=a.fps):
            n_frames += 1
            for e in pipe.push(f):
                if e.kind == "sentence":
                    hyp += e.sentence.glosses
        for e in pipe.flush():
            hyp += e.sentence.glosses
        d = edit_distance(ref, hyp)
        errs += d; tot += len(ref); exact += hyp == ref
    print(json.dumps({"streams": a.n, "fps": a.fps, "gloss_error_rate": errs / tot,
                      "sentence_exact_match": exact / a.n,
                      "pipeline_ms_per_frame": (time.time() - t0) / n_frames * 1000,
                      "caveat": "synthetic stitched held-out-signer clips; rejected low-confidence signs count as deletions"},
                     indent=2))


if __name__ == "__main__":
    main()
