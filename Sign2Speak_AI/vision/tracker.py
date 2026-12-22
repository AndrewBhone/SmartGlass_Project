"""MediaPipe (Tasks API) pose + hand tracking → the 75x2 landmark layout used by the model."""
from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from config import (HAND_MODEL_PATH, HAND_MODEL_URL, N_HAND, N_POINTS, N_POSE,
                    POSE_MODEL_PATH, POSE_MODEL_URL)


class TrackerError(RuntimeError):
    pass


def ensure_models(progress: Optional[Callable[[str], None]] = None) -> None:
    """Download the two official MediaPipe model bundles once (≈ 30 MB total)."""
    for url, path in ((POSE_MODEL_URL, POSE_MODEL_PATH), (HAND_MODEL_URL, HAND_MODEL_PATH)):
        if path.exists() and path.stat().st_size > 100_000:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if progress:
            progress(f"Downloading {path.name} …")
        tmp = Path(str(path) + ".part")
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(path)
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            raise TrackerError(
                f"Could not download {path.name} ({e}). Connect to the internet once, or download\n{url}\n"
                f"manually and place it in {path.parent}") from e


def assign_hands(pose_xy: Optional[np.ndarray], hands: list[np.ndarray]) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Decide which detected hand is the signer's LEFT and which is RIGHT.

    Uses distance to the pose wrists (15=left, 16=right) in a NON-mirrored image,
    which is independent of MediaPipe's handedness-label mirroring convention.
    Falls back to x position (signer's left hand appears on the image's right).
    """
    hands = hands[:2]
    if not hands:
        return None, None
    wr = [h[0] for h in hands]
    if pose_xy is not None:
        lw, rw = pose_xy[15], pose_xy[16]
        if len(hands) == 2:
            keep = np.linalg.norm(wr[0] - lw) + np.linalg.norm(wr[1] - rw)
            swap = np.linalg.norm(wr[1] - lw) + np.linalg.norm(wr[0] - rw)
            return (hands[0], hands[1]) if keep <= swap else (hands[1], hands[0])
        dl, dr = np.linalg.norm(wr[0] - lw), np.linalg.norm(wr[0] - rw)
        if min(dl, dr) < 0.35:
            return (hands[0], None) if dl <= dr else (None, hands[0])
        mid = (pose_xy[11, 0] + pose_xy[12, 0]) / 2
    else:
        mid = 0.5
    if len(hands) == 2:
        a, b = (hands[0], hands[1]) if wr[0][0] > wr[1][0] else (hands[1], hands[0])
        return a, b
    return (hands[0], None) if wr[0][0] > mid else (None, hands[0])


class LandmarkTracker:
    """Per-frame tracker. process() takes a NON-mirrored BGR frame."""

    POSE_HOLD_FRAMES = 6

    def __init__(self, progress: Optional[Callable[[str], None]] = None):
        ensure_models(progress)
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mpp
            from mediapipe.tasks.python import vision as mpv
        except Exception as e:  # noqa: BLE001
            raise TrackerError(f"MediaPipe is not installed correctly: {e}") from e
        self._mp = mp
        try:
            self._pose = mpv.PoseLandmarker.create_from_options(mpv.PoseLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_path=str(POSE_MODEL_PATH)),
                running_mode=mpv.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5))
            self._hands = mpv.HandLandmarker.create_from_options(mpv.HandLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
                running_mode=mpv.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5))
        except Exception as e:  # noqa: BLE001
            raise TrackerError(f"Could not start MediaPipe trackers: {e}") from e
        self._last_ms = -1
        self._last_pose: Optional[np.ndarray] = None
        self._pose_age = 999

    def process(self, bgr: np.ndarray, t_s: float, run_pose: bool = True) -> tuple[np.ndarray, bool]:
        import cv2
        ms = max(int(t_s * 1000), self._last_ms + 1)
        self._last_ms = ms
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        hr = self._hands.detect_for_video(img, ms)
        pose = None
        if not run_pose and self._last_pose is not None:       # slow-laptop mode: reuse the last body pose
            pose, pr = self._last_pose, None
        else:
            pr = self._pose.detect_for_video(img, ms)
        if pr is not None and pr.pose_landmarks:
            pose = np.array([[p.x, p.y] for p in pr.pose_landmarks[0]], np.float32)
            self._last_pose, self._pose_age = pose, 0
        elif pr is not None:
            self._pose_age += 1
            if self._last_pose is not None and self._pose_age <= self.POSE_HOLD_FRAMES:
                pose = self._last_pose
        hands = [np.array([[p.x, p.y] for p in h], np.float32) for h in (hr.hand_landmarks or [])]
        raw = np.zeros((N_POINTS, 2), np.float32)
        if pose is None:
            return raw, False
        raw[:N_POSE] = pose
        left, right = assign_hands(pose, hands)
        if left is not None:
            raw[N_POSE:N_POSE + N_HAND] = left
        if right is not None:
            raw[N_POSE + N_HAND:] = right
        return raw, True

    def close(self) -> None:
        for t in (self._pose, self._hands):
            try:
                t.close()
            except Exception:  # noqa: BLE001
                pass
