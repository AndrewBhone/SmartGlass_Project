"""Train the TSL word-level recognizer on signer-independent splits.

Resumable: run repeatedly (or with --time-budget) until it prints DONE.
    python -m training.train --epochs 60
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.features import N_FEATURES, build_features  # noqa: E402
from config import MODEL_DIR, PROCESSED_DIR  # noqa: E402
from training.augment import augment  # noqa: E402
from training.model import SignNet  # noqa: E402

CKPT_DIR = Path(__file__).resolve().parents[1] / "models" / "checkpoints"


def load_data():
    z = np.load(PROCESSED_DIR / "tsl_one_s.npz")
    frames, off = z["frames"], z["offsets"]
    clips = [frames[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    return clips, z["labels"], z["split"], z["signers"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--time-budget", type=float, default=0, help="stop (and save) after N seconds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout-glosses", type=int, default=0, help="EXPERIMENT ONLY: never train on K random words")
    ap.add_argument("--tag", default="s0", help="checkpoint tag (one per ensemble member)")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    clips, labels, split, _signers = load_data()
    n_classes = int(labels.max()) + 1
    tr = np.where(split == "train")[0]
    va = np.where(split == "val")[0]
    if args.holdout_glosses:
        held = np.random.RandomState(123).choice(n_classes, args.holdout_glosses, replace=False)
        tr, va = tr[~np.isin(labels[tr], held)], va[~np.isin(labels[va], held)]
        (CKPT_DIR / f"heldout_{args.tag}.json").write_text(json.dumps([int(h) for h in held]))
    # fixed (un-augmented) val features
    Xva = torch.tensor(np.stack([build_features(clips[i]) for i in va]))
    yva = torch.tensor(labels[va])

    model = SignNet(N_FEATURES, n_classes)
    ck = CKPT_DIR / f"last_{args.tag}.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * ((len(tr) + args.batch - 1) // args.batch), pct_start=0.1)
    epoch0, best = 0, 0.0
    if ck.exists():
        s = torch.load(ck, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        epoch0, best = s["epoch"], s["best"]
        print(f"resumed at epoch {epoch0}, best val {best:.4f}")
    else:  # standardisation statistics from un-augmented TRAIN clips only
        F = np.concatenate([build_features(clips[i]) for i in tr])
        model.mean.copy_(torch.tensor(F.mean(0))); model.std.copy_(torch.tensor(F.std(0) + 1e-3))

    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    t0 = time.time()
    for ep in range(epoch0, args.epochs):
        rng = np.random.RandomState(args.seed * 1000 + ep)
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for b in range(0, len(perm), args.batch):
            ids = perm[b:b + args.batch]
            x = torch.tensor(np.stack([build_features(augment(clips[i], rng)) for i in ids]))
            y = torch.tensor(labels[ids])
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss) * len(ids)
        model.eval()
        with torch.no_grad():
            acc = float((model(Xva).argmax(1) == yva).float().mean())
        if acc >= best:
            best = acc
            torch.save(model.state_dict(), CKPT_DIR / f"best_{args.tag}.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep + 1, "best": best}, ck)
        print(f"epoch {ep + 1:3d}/{args.epochs} loss {tot / len(tr):.3f} val_acc {acc:.4f} best {best:.4f}", flush=True)
        if args.time_budget and time.time() - t0 > args.time_budget and ep + 1 < args.epochs:
            print("PAUSED (time budget) – run again to continue")
            return
    (CKPT_DIR / f"train_done_{args.tag}.json").write_text(json.dumps({"best_val": best, "epochs": args.epochs}))
    print("DONE")


if __name__ == "__main__":
    main()
