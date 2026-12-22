"""Draw tracked landmarks (works for live frames and for replay canvases)."""
from __future__ import annotations

import cv2
import numpy as np

from config import N_HAND, N_POSE

HAND_CONN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
             (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE_CONN = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 11), (0, 12)]


def draw_landmarks(img: np.ndarray, raw: np.ndarray) -> None:
    """raw (75,2) normalised, zeros = absent. Draws in place on a BGR image (NOT mirrored)."""
    h, w = img.shape[:2]
    pts = (raw * np.array([w, h])).astype(int)
    ok = np.abs(raw).sum(-1) > 1e-9
    for a, b in POSE_CONN:
        if ok[a] and ok[b]:
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), (255, 200, 80), 2, cv2.LINE_AA)
    for i in range(17):
        if ok[i]:
            cv2.circle(img, tuple(pts[i]), 3, (255, 230, 140), -1, cv2.LINE_AA)
    for base, col in ((N_POSE, (120, 255, 160)), (N_POSE + N_HAND, (120, 160, 255))):
        for a, b in HAND_CONN:
            if ok[base + a] and ok[base + b]:
                cv2.line(img, tuple(pts[base + a]), tuple(pts[base + b]), col, 2, cv2.LINE_AA)
        for i in range(N_HAND):
            if ok[base + i]:
                cv2.circle(img, tuple(pts[base + i]), 3, (255, 255, 255), -1, cv2.LINE_AA)
