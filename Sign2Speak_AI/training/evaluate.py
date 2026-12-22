"""Evaluate the best checkpoint on HELD-OUT SIGNERS and export ONNX.

Reports real numbers only; nothing is hard-coded. Writes models/pretrained/*.
    python -m training.evaluate
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.features import N_FEATURES, build_features  # noqa: E402
from config import MODEL_DIR, PROCESSED_DIR, SEQ_LEN  # noqa: E402
from training.model import SignNet  # noqa: E402
from training.train import CKPT_DIR, load_data  # noqa: E402


def main() -> None:
    from sklearn.metrics import precision_recall_fscore_support

    clips, labels, split, signers = load_data()
    glosses = json.loads((PROCESSED_DIR / "labels.json").read_text(encoding="utf-8"))
    tags = sorted(p.stem.split("best_")[1] for p in CKPT_DIR.glob("best_s*.pt"))
    models = []
    for t in tags:
        m = SignNet(N_FEATURES, len(glosses))
        m.load_state_dict(torch.load(CKPT_DIR / f"best_{t}.pt"))
        models.append(m.eval())

    te = np.where(split == "test")[0]
    X = torch.tensor(np.stack([build_features(clips[i]) for i in te]))
    y = labels[te]
    with torch.no_grad():
        member_probs = [torch.softmax(m(X), 1).numpy() for m in models]
    probs = np.mean(member_probs, axis=0)                  # ensemble = mean of softmax outputs
    singles = {t: float((pr.argmax(1) == y).mean()) for t, pr in zip(tags, member_probs)}
    pred = probs.argmax(1)
    top5 = np.argsort(-probs, 1)[:, :5]
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    conf = probs.max(1)
    sel = {}
    for th in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        m = conf >= th
        sel[str(th)] = {"coverage": float(m.mean()),
                        "accuracy_on_accepted": float((pred[m] == y[m]).mean()) if m.any() else None}
    per_signer = {s: float((pred[signers[te] == s] == y[signers[te] == s]).mean()) for s in sorted(set(signers[te]))}

    # ONNX export of every ensemble member + parity check + latency
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for old in MODEL_DIR.glob("sign2speak_tsl*.onnx"):
        old.unlink()
    import onnxruntime as ort
    dummy = torch.zeros(1, SEQ_LEN, N_FEATURES)
    sessions, max_diff = [], 0.0
    for i, m in enumerate(models):
        path = MODEL_DIR / f"sign2speak_tsl_{i}.onnx"
        class _Both(torch.nn.Module):          # logits + embedding (used for taught signs)
            def __init__(self, net):
                super().__init__(); self.net = net
            def forward(self, x):
                f = self.net.features(x)
                return self.net.head(f), f
        torch.onnx.export(_Both(m).eval(), dummy, str(path), input_names=["features"],
                          output_names=["logits", "embedding"],
                          dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
                          opset_version=17, dynamo=False)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"features": X[:32].numpy()})[0]
        with torch.no_grad():
            max_diff = max(max_diff, float(np.abs(out - m(X[:32]).numpy()).max()))
        sessions.append(sess)
    ts = []
    for i in range(60):
        xi = X[i % len(X):i % len(X) + 1].numpy()
        t = time.perf_counter(); [s_.run(None, {"features": xi}) for s_ in sessions]
        ts.append((time.perf_counter() - t) * 1000)
    tf = []
    for i in range(60):
        t = time.perf_counter(); build_features(clips[te[i % len(te)]]); tf.append((time.perf_counter() - t) * 1000)

    metrics = {
        "protocol": "signer-independent: test signers never seen in training or validation",
        "test_clips": int(len(te)), "test_signers": sorted(set(signers[te])), "n_classes": len(glosses),
        "top1_accuracy": float((pred == y).mean()),
        "top5_accuracy": float(np.mean([y[i] in top5[i] for i in range(len(y))])),
        "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f1),
        "confidence_threshold_tradeoff": sel, "per_signer_top1": per_signer,
        "ensemble_members": len(models), "single_model_top1": singles,
        "onnx_vs_torch_max_abs_logit_diff": max_diff,
        "latency_ms_onnx_ensemble_per_sign_median_this_machine": float(np.median(ts)),
        "latency_ms_feature_build_median_this_machine": float(np.median(tf)),
        "note": ("Isolated-word classification of 184 TSL-ONE-S glosses. Sequence accuracy, WER and "
                 "translation quality are NOT measured: no public continuous/sentence TSL data was used."),
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez(MODEL_DIR / "feature_stats.npz", mean=models[0].mean.numpy(), std=models[0].std.numpy())
    (MODEL_DIR / "labels.json").write_text(json.dumps(glosses, ensure_ascii=False, indent=1), encoding="utf-8")
    (MODEL_DIR / "model_info.json").write_text(json.dumps({
        "name": "Sign2Speak SignNet ensemble x%d (TSL-ONE-S, 184 glosses)" % len(models), "seq_len": SEQ_LEN, "n_features": N_FEATURES,
        "source_dataset": "TSL-ONE-S (https://tsl-one.github.io) – non-commercial research data; check its terms before any commercial use",
        "hand_order": "left hand then right hand, in a NON-mirrored camera image"}, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("confidence_threshold_tradeoff",)}, indent=2))
    print(json.dumps(sel, indent=2))


if __name__ == "__main__":
    main()
