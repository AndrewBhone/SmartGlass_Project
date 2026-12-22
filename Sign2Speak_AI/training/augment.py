"""Landmark-space data augmentation (operates on raw (n,75,2) clips)."""
from __future__ import annotations

import numpy as np

from app.features import mirror_sequence


def augment(raw: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    a = raw.copy()
    n = len(a)
    # --- temporal: crop, speed change, low-FPS simulation (webcams are often 10-15 fps)
    c0 = rng.randint(0, max(1, int(0.08 * n)) + 1)
    c1 = rng.randint(0, max(1, int(0.08 * n)) + 1)
    if n - c0 - c1 >= 8:
        a = a[c0:n - c1]
    step = rng.choice([1, 1, 2, 3])
    a = a[::step] if len(a) // step >= 6 else a
    speed = rng.uniform(0.75, 1.3)
    idx = np.clip(np.round(np.arange(0, len(a) - 1 + 1e-6, speed)).astype(int), 0, len(a) - 1)
    a = a[idx]
    # --- mirror (left-handed signers / mirrored conventions)
    if rng.rand() < 0.25:
        a = mirror_sequence(a)
    present = np.abs(a).sum(-1) > 1e-9
    # --- affine jitter around image centre
    ang = np.deg2rad(rng.uniform(-8, 8))
    sx, sy = rng.uniform(0.88, 1.12, 2)
    R = np.array([[np.cos(ang) * sx, -np.sin(ang)], [np.sin(ang), np.cos(ang) * sy]], np.float32)
    shift = rng.uniform(-0.05, 0.05, 2).astype(np.float32)
    b = (a - 0.5) @ R.T + 0.5 + shift
    b += rng.normal(0, 0.002, b.shape).astype(np.float32)
    a = np.where(present[..., None], b, 0.0).astype(np.float32)
    # --- tracking failures: drop a hand for a few frames
    if rng.rand() < 0.3 and len(a) > 10:
        k = rng.randint(1, max(2, len(a) // 6))
        s = rng.randint(0, len(a) - k)
        sl = slice(33, 54) if rng.rand() < 0.5 else slice(54, 75)
        a[s:s + k, sl] = 0.0
    return a
