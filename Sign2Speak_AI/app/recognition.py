"""ONNX Runtime wrapper: ensemble of small models + optional personal (taught) signs."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from app.custom_signs import MIN_MARGIN, CustomSigns
from app.features import N_FEATURES, build_features
from config import LABELS_PATH, MODEL_DIR, ONNX_GLOB


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class Prediction:
    gloss: str
    conf: float
    margin: float                       # top1 - top2 probability
    top: list[tuple[str, float]]        # top-5
    source: str = "model"               # model | custom | manual


class SignRecognizer:
    def __init__(self, model_path: Path = MODEL_DIR, labels_path: Path = LABELS_PATH):
        d = Path(model_path)
        d = d.parent if d.suffix == ".onnx" else d
        files = sorted(d.glob(ONNX_GLOB)) if d.exists() else []
        if not files or not Path(labels_path).exists():
            raise ModelUnavailable(
                f"Recognition model not found in {d}. Run the training pipeline (README → Training) "
                "or copy the trained sign2speak_tsl_*.onnx files and labels.json there.")
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            so.log_severity_level = 3
            self.sessions = [ort.InferenceSession(str(f), so, providers=["CPUExecutionProvider"]) for f in files]
            self.labels: list[str] = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            raise ModelUnavailable(f"Could not load model: {e}") from e
        for s in self.sessions:
            if s.get_inputs()[0].shape[-1] != N_FEATURES:
                raise ModelUnavailable(f"Model expects {s.get_inputs()[0].shape[-1]} features, app produces {N_FEATURES}.")
            if s.get_outputs()[0].shape[-1] != len(self.labels):
                raise ModelUnavailable("labels.json does not match the model's number of classes.")
        self.custom = CustomSigns(self.embed)
        self.custom.load()

    # ---- inference -----------------------------------------------------------------------------
    def _run(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = build_features(raw)[None]
        probs, embs = [], []
        for s in self.sessions:
            outs = s.run(None, {"features": x})
            logits = outs[0][0]
            e = np.exp(logits - logits.max()); probs.append(e / e.sum())
            if len(outs) > 1:
                v = outs[1][0]; embs.append(v / (np.linalg.norm(v) + 1e-9))
        emb = np.concatenate(embs) / np.sqrt(len(embs)) if embs else np.zeros(1, np.float32)
        return np.mean(probs, axis=0), emb

    def embed(self, raw: np.ndarray) -> np.ndarray:
        return self._run(raw)[1]

    def predict(self, raw: np.ndarray) -> Optional[Prediction]:
        """raw (n,75,2) clip -> Prediction (custom taught sign wins when it clearly matches)."""
        if raw is None or len(raw) < 4:
            return None
        p, emb = self._run(raw)
        order = np.argsort(-p)[:5]
        pred = Prediction(self.labels[order[0]], float(p[order[0]]), float(p[order[0]] - p[order[1]]),
                          [(self.labels[i], float(p[i])) for i in order])
        cm = self.custom.match(emb) if self.custom.ready() else None
        if cm:
            name, score, margin = cm
            if score <= 1.0 and margin >= MIN_MARGIN and not (pred.conf >= 0.9 and score > 0.6):
                conf = float(np.clip(0.95 - 0.35 * score, 0.6, 0.95))
                return Prediction(name, conf, max(margin, 0.3), [(name, conf)] + pred.top[:4], source="custom")
        return pred
