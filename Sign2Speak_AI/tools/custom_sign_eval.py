"""How reliable is "teach a sign"?  Simulation with words the network has NEVER seen.

Needs the experiment checkpoint:  python -m training.train --epochs 40 --seed 5 --tag ho --holdout-glosses 20
Templates = 5 clips from 5 DIFFERENT training signers (harder than teaching it yourself);
queries = clips from the 4 held-out test signers.
    python -m tools.custom_sign_eval
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.custom_signs import MIN_MARGIN, CustomSigns  # noqa: E402
from app.features import N_FEATURES, build_features  # noqa: E402
from training.model import SignNet  # noqa: E402
from training.train import CKPT_DIR, load_data  # noqa: E402


def main(trials: int = 15, n_custom: int = 6, shots: int = 5) -> None:
    clips, lab, spl, sig = load_data()
    held = np.array(json.loads((CKPT_DIR / "heldout_ho.json").read_text()))
    m = SignNet(N_FEATURES, 184); m.load_state_dict(torch.load(CKPT_DIR / "best_ho.pt")); m.eval()
    cache = {}

    def embed(raw):
        k = id(raw)
        if k not in cache:
            with torch.no_grad():
                e = m.features(torch.tensor(build_features(raw))[None])[0].numpy()
            cache[k] = e / np.linalg.norm(e)
        return cache[k]

    rng = np.random.RandomState(0)
    tr = np.where(spl == "train")[0]; te = np.where(spl == "test")[0]
    tp = n_pos = wrong = fa = n_neg = 0
    q_emb = {i: embed(clips[i]) for i in te}
    for _ in range(trials):
        cs = CustomSigns(embed); ok = []
        for c in rng.choice(held, n_custom, replace=False):
            seen, pick = set(), []
            for i in rng.permutation([i for i in tr if lab[i] == c]):
                if sig[i] not in seen:
                    seen.add(sig[i]); pick.append(i)
                if len(pick) == shots:
                    break
            if len(pick) == shots:
                cs.clips[str(c)] = [clips[i] for i in pick]; ok.append(c)
        cs.recompute()
        for i in te:
            r = cs.match(q_emb[i])
            acc = r is not None and r[1] <= 1.0 and r[2] >= MIN_MARGIN
            if lab[i] in ok:
                n_pos += 1; tp += acc and r[0] == str(lab[i]); wrong += acc and r[0] != str(lab[i])
            else:
                n_neg += 1; fa += acc
    print(f"unseen words, cross-signer, {shots} templates, {n_custom} taught words, {trials} trials")
    print(f"correct accept {tp / n_pos:.1%} | accepted as WRONG taught word {wrong / n_pos:.1%} | "
          f"other words wrongly accepted {fa / n_neg:.1%}")


if __name__ == "__main__":
    main()
