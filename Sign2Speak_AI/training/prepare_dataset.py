"""Turn the raw TSL-ONE-S download into a compact training set with a
SIGNER-INDEPENDENT split.

IMPORTANT (verified on the real files): the split shipped in tsl_one_s_dataset.json
contains the SAME signers in train/val/test (clip id = SS_CC_GGGG, SS = signer id).
Evaluating on it measures clip-level, not signer-independent, accuracy. This script
therefore ignores it and builds its own split by signer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PROCESSED_DIR, RAW_DIR  # noqa: E402


def main(n_test: int = 4, n_val: int = 3, seed: int = 7) -> None:
    import py7zr

    pose_dir = RAW_DIR / "TSL-ONE-Pose"
    if not pose_dir.exists():
        print("Extracting archive …")
        with py7zr.SevenZipFile(RAW_DIR / "TSL-ONE-Pose.7z") as z:
            z.extractall(RAW_DIR)
    meta = json.loads((RAW_DIR / "tsl_one_s_dataset.json").read_text(encoding="utf-8"))
    glosses = sorted(g["gloss"] for g in meta)
    gloss_idx = {g: i for i, g in enumerate(glosses)}

    clips = []
    for g in meta:
        for inst in g["instances"]:
            vid = inst["video_id"]
            f = pose_dir / f"{vid}.npy"
            if f.exists():
                clips.append((vid, g["gloss"], vid.split("_")[0], inst["split"]))
    clips.sort()
    signers = sorted({c[2] for c in clips})
    rng = np.random.RandomState(seed)
    order = list(rng.permutation(signers))
    test_s, val_s = set(order[:n_test]), set(order[n_test:n_test + n_val])
    split_of = lambda s: "test" if s in test_s else "val" if s in val_s else "train"

    arrays, offsets, labels, sig, split, ids = [], [0], [], [], [], []
    for vid, gloss, s, _official in clips:
        a = np.load(RAW_DIR / "TSL-ONE-Pose" / f"{vid}.npy").astype(np.float32).reshape(-1, 75, 2)
        arrays.append(a)
        offsets.append(offsets[-1] + len(a))
        labels.append(gloss_idx[gloss]); sig.append(s); split.append(split_of(s)); ids.append(vid)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED_DIR / "tsl_one_s.npz", frames=np.concatenate(arrays),
                        offsets=np.array(offsets), labels=np.array(labels),
                        signers=np.array(sig), split=np.array(split), ids=np.array(ids))
    (PROCESSED_DIR / "labels.json").write_text(json.dumps(glosses, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = {k: int(sum(1 for s in split if s == k)) for k in ("train", "val", "test")}
    info = {"clips": len(clips), "glosses": len(glosses), "signers": len(signers),
            "test_signers": sorted(test_s), "val_signers": sorted(val_s), "counts": counts, "seed": seed}
    (PROCESSED_DIR / "split_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
