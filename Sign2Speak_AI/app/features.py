"""Landmark feature engineering shared by training AND live inference.

Input layout (identical to the TSL-ONE-S skeletal .npy files, verified):
    raw: float array (n_frames, 75, 2) = normalised image x,y of
         [0:33]  MediaPipe pose,  [33:54] LEFT hand (signer's left, image-right
         in a NON-mirrored frame), [54:75] RIGHT hand.
    A hand that was not detected is all zeros.
"""
from __future__ import annotations

import numpy as np

from config import N_HAND, N_POINTS, N_POSE, SEQ_LEN

POSE_KEEP = list(range(0, 17))          # nose, eyes, ears, mouth, shoulders, elbows, wrists
L_SH, R_SH = 11, 12
HAND_L = slice(N_POSE, N_POSE + N_HAND)
HAND_R = slice(N_POSE + N_HAND, N_POINTS)


def _swap_perm() -> np.ndarray:
    p = np.arange(N_POSE)
    for a, b in [(1, 4), (2, 5), (3, 6), (7, 8)] + [(i, i + 1) for i in range(9, 33, 2)]:
        p[a], p[b] = b, a
    return p


POSE_SWAP = _swap_perm()
# coords(118) + velocity(118) + hand-local(84) + hand-present masks(2)
N_FEATURES = (len(POSE_KEEP) + 2 * N_HAND) * 2 * 2 + 2 * N_HAND * 2 + 2   # 322


def hand_present(block: np.ndarray) -> np.ndarray:
    """block (n,21,2) -> bool (n,)"""
    return (np.abs(block).sum(axis=(1, 2)) > 1e-9)


def mirror_sequence(raw: np.ndarray) -> np.ndarray:
    """Left/right mirror (used for augmentation and left-handed signers)."""
    out = raw.copy()
    present = np.abs(raw).sum(-1) > 1e-9
    out[..., 0] = np.where(present, 1.0 - raw[..., 0], 0.0)
    pose = out[:, :N_POSE][:, POSE_SWAP]
    hl, hr = out[:, HAND_L].copy(), out[:, HAND_R].copy()
    out[:, :N_POSE] = pose
    out[:, HAND_L], out[:, HAND_R] = hr, hl
    return out


def resample(raw: np.ndarray, T: int = SEQ_LEN) -> np.ndarray:
    """Time-normalise a variable-length clip to exactly T frames.

    Linear interpolation per body-part block when both neighbouring frames
    contain it, nearest frame otherwise (so missing hands are never blended
    towards the origin).
    """
    n = raw.shape[0]
    if n == 0:
        return np.zeros((T, N_POINTS, 2), np.float32)
    if n == 1:
        return np.repeat(raw.astype(np.float32), T, axis=0)
    t = np.linspace(0, n - 1, T)
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (t - lo).astype(np.float32)[:, None, None]
    out = np.zeros((T, N_POINTS, 2), np.float32)
    for sl in (slice(0, N_POSE), HAND_L, HAND_R):
        blk = raw[:, sl].astype(np.float32)
        pres = hand_present(blk) if sl is not slice(0, N_POSE) else np.ones(n, bool)
        a, b = blk[lo], blk[hi]
        pa, pb = pres[lo][:, None, None], pres[hi][:, None, None]
        out[:, sl] = np.where(pa & pb, a * (1 - w) + b * w,
                              np.where(pa, a, np.where(pb, b, 0.0)))
    return out


def build_features(raw: np.ndarray, T: int = SEQ_LEN) -> np.ndarray:
    """raw (n,75,2) -> features (T, N_FEATURES) float32."""
    seq = resample(np.asarray(raw, dtype=np.float32), T)
    pose = seq[:, POSE_KEEP]
    # segment-level body frame: centre = mid-shoulders, scale = shoulder width
    sh_l, sh_r = seq[:, L_SH], seq[:, R_SH]
    centre = np.median((sh_l + sh_r) / 2.0, axis=0)
    scale = float(np.median(np.linalg.norm(sh_l - sh_r, axis=1)))
    scale = max(scale, 1e-3)

    def norm(p):  # (T,k,2)
        return (p - centre) / scale

    hl, hr = seq[:, HAND_L], seq[:, HAND_R]
    ml, mr = hand_present(hl), hand_present(hr)
    nl = np.where(ml[:, None, None], norm(hl), 0.0)
    nr = np.where(mr[:, None, None], norm(hr), 0.0)
    coords = np.concatenate([norm(pose), nl, nr], axis=1)           # (T,59,2)

    vel = np.zeros_like(coords)
    vel[1:] = coords[1:] - coords[:-1]
    # zero velocity where a hand just appeared/disappeared (avoid fake jumps)
    pl = np.r_[False, ml[:-1]] & ml
    pr = np.r_[False, mr[:-1]] & mr
    vel[:, len(POSE_KEEP):len(POSE_KEEP) + N_HAND] *= pl[:, None, None]
    vel[:, len(POSE_KEEP) + N_HAND:] *= pr[:, None, None]

    def local(h, m):  # hand shape independent of position: wrist-relative, size-normalised
        rel = h - h[:, :1]
        size = np.linalg.norm(h[:, 9] - h[:, 0], axis=1) + 1e-4   # wrist -> middle MCP
        out = rel / size[:, None, None]
        return np.where(m[:, None, None], np.clip(out, -6, 6), 0.0)

    hloc = np.concatenate([local(hl, ml), local(hr, mr)], axis=1)   # (T,42,2)
    masks = np.stack([ml, mr], axis=1).astype(np.float32)
    feat = np.concatenate([coords.reshape(T, -1), vel.reshape(T, -1) * 4.0,
                           hloc.reshape(T, -1), masks], axis=1).astype(np.float32)
    return feat



