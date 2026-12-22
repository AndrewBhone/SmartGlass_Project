"""Background thread: camera → tracking → recognition → Qt signals."""
from __future__ import annotations

import time
from collections import deque
from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage

from app.camera import Camera, CameraError
from app.pipeline import RecognitionPipeline
from app.recognition import ModelUnavailable, SignRecognizer
from app.segmenter import Frame
from config import Settings
from vision.draw import draw_landmarks
from vision.tracker import LandmarkTracker, TrackerError


def to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class RecognitionWorker(QThread):
    frame_ready = pyqtSignal(QImage)
    status = pyqtSignal(dict)            # fps, state, paused, model_ok
    pipeline_event = pyqtSignal(object)  # app.pipeline.Event
    message = pyqtSignal(str, bool)      # text, is_error
    stopped = pyqtSignal()

    def __init__(self, cfg: Settings, replay_clips: Optional[list] = None, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.replay_clips = replay_clips
        self._run = True
        self.paused = False
        self._clear = False
        self.rec: Optional[SignRecognizer] = None
        self._cmds: deque = deque()          # ("flush",) | ("manual", gloss) | ("undo",)  – run on this thread
        self.pose_stride = max(1, cfg.pose_stride)

    def stop(self) -> None:
        self._run = False

    def request_reset(self) -> None:
        self._clear = True

    def request_flush(self) -> None:
        self._cmds.append(("flush",))

    def request_manual(self, gloss: str) -> None:
        self._cmds.append(("manual", gloss))

    def request_undo(self) -> None:
        self._cmds.append(("undo",))

    # ------------------------------------------------------------------------------------------
    def run(self) -> None:  # noqa: C901
        rec = None
        try:
            rec = SignRecognizer()
        except ModelUnavailable as e:
            self.message.emit(str(e), True)
        self.rec = rec
        pipe = RecognitionPipeline(self.cfg, rec)
        try:
            if self.replay_clips is not None:
                self._run_replay(pipe, rec is not None)
            else:
                self._run_camera(pipe, rec is not None)
        except (CameraError, TrackerError) as e:
            self.message.emit(str(e), True)
        except Exception as e:  # noqa: BLE001
            self.message.emit(f"Unexpected error: {type(e).__name__}: {e}", True)
        finally:
            self.stopped.emit()

    def _handle(self, pipe, f: Frame, model_ok: bool, fps: float) -> None:
        if self._clear:
            pipe.reset(); self._clear = False
        events = []
        while self._cmds:
            cmd = self._cmds.popleft()
            if cmd[0] == "flush":
                events += pipe.flush()
            elif cmd[0] == "manual":
                events += pipe.manual(cmd[1], f.t)
            elif cmd[0] == "undo":
                events += pipe.undo(f.t)
        if self.paused:
            pipe.state = "paused"
            events += pipe.tick(f.t)
        else:
            events += pipe.push(f)
        for e in events:
            self.pipeline_event.emit(e)
        self.status.emit({"fps": fps, "state": pipe.state, "paused": self.paused, "model_ok": model_ok})

    def _run_camera(self, pipe: RecognitionPipeline, model_ok: bool) -> None:
        self.message.emit("Preparing hand/body tracker (first run downloads ~30 MB) …", False)
        tracker = LandmarkTracker(progress=lambda m: self.message.emit(m, False))
        cam = Camera(self.cfg.camera_index, self.cfg.camera_width, self.cfg.camera_height)
        cam.open()
        self.message.emit("Camera ready.", False)
        n, t_fps, fps, i_frame, lite_stage, slow_for = 0, time.monotonic(), 0.0, 0, 0, 0
        track_w = self.cfg.track_width
        try:
            while self._run:
                frame = cam.read()
                if frame is None:
                    time.sleep(0.005); continue
                t = time.monotonic()
                h, w = frame.shape[:2]
                small = cv2.resize(frame, (track_w, int(h * track_w / w))) if w > track_w else frame
                i_frame += 1
                raw, has = tracker.process(small, t, run_pose=(i_frame % self.pose_stride == 0))
                if self.cfg.show_landmarks and has:
                    draw_landmarks(frame, raw)
                if self.cfg.mirror_preview:
                    frame = cv2.flip(frame, 1)
                self.frame_ready.emit(to_qimage(frame))
                n += 1
                if t - t_fps >= 1.0:
                    fps, n, t_fps = n / (t - t_fps), 0, t
                    slow_for = slow_for + 1 if fps < 9 else 0
                    if self.cfg.auto_lite and slow_for >= 3 and lite_stage < 2:     # laptop too slow → lighten
                        lite_stage += 1; slow_for = 0
                        if lite_stage == 1:
                            track_w = min(track_w, 320)
                            self.message.emit("Slow computer detected → using a smaller tracking image.", False)
                        else:
                            self.pose_stride = 2
                            self.message.emit("Still slow → body tracker runs every 2nd frame.", False)
                self._handle(pipe, Frame(t, raw, has), model_ok, fps)
        finally:
            cam.close(); tracker.close()

    def _run_replay(self, pipe: RecognitionPipeline, model_ok: bool) -> None:
        from app.replay import stitch
        self.message.emit("REPLAY MODE: recorded landmark clips, no camera.", False)
        fps = 20.0
        t0 = time.monotonic()
        canvas = np.zeros((480, 640, 3), np.uint8)
        while self._run:
            for f in stitch(self.replay_clips, fps=fps, t0=0.0, tail_s=4.0):
                if not self._run:
                    return
                f.t += t0
                img = canvas.copy()
                draw_landmarks(img, f.raw)
                self.frame_ready.emit(to_qimage(img))
                self._handle(pipe, f, model_ok, fps)
                time.sleep(1 / fps)
            t0 = time.monotonic()
