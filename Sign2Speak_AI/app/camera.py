"""Webcam access with clear errors (permission denied, busy, unplugged)."""
from __future__ import annotations

import sys
from typing import Optional

import numpy as np


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        self.index, self.width, self.height = index, width, height
        self.cap = None
        self._fails = 0

    def open(self) -> None:
        import cv2
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for be in backends:
            cap = cv2.VideoCapture(self.index, be)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, _ = cap.read()
                if ok:
                    self.cap = cap
                    return
            cap.release()
        raise CameraError(
            f"Cannot open camera {self.index}. Close other apps using the webcam (Teams, Zoom, browser), "
            "check Windows Settings → Privacy → Camera (allow desktop apps), or choose another camera index in Settings.")

    def read(self) -> Optional[np.ndarray]:
        if self.cap is None:
            raise CameraError("Camera is not open.")
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self._fails += 1
            if self._fails > 30:
                raise CameraError("Camera stopped delivering frames (unplugged or taken by another app).")
            return None
        self._fails = 0
        return frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
