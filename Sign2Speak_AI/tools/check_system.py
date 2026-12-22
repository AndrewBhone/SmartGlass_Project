"""Self-check: run `python main.py --check` on the Windows laptop before first use."""
from __future__ import annotations

import sys
import time
import traceback

OK, BAD = "[ OK ]", "[FAIL]"


def _step(name, fn):
    try:
        msg = fn()
        print(f"{OK} {name}" + (f" – {msg}" if msg else ""))
        return True
    except Exception as e:  # noqa: BLE001
        print(f"{BAD} {name} – {type(e).__name__}: {e}")
        if "-v" in sys.argv:
            traceback.print_exc()
        return False


def run() -> int:
    import numpy as np
    res = []
    print(f"Python {sys.version.split()[0]} on {sys.platform}")

    def imports():
        import cv2, mediapipe, onnxruntime, PyQt6, requests  # noqa: F401,E401
        return f"opencv {cv2.__version__}, mediapipe {mediapipe.__version__}, onnxruntime {onnxruntime.__version__}"
    res.append(_step("Python imports", imports))

    def model():
        from app.recognition import SignRecognizer
        r = SignRecognizer()
        from app.features import build_features
        x = np.random.rand(40, 75, 2).astype(np.float32)
        t = time.perf_counter(); r.predict(x); ms = (time.perf_counter() - t) * 1000
        return f"{len(r.labels)} classes, {ms:.1f} ms per sign"
    res.append(_step("Recognition model loads + runs", model))

    def tracker():
        from vision.tracker import LandmarkTracker
        tr = LandmarkTracker(progress=lambda m: print("       ", m))
        blank = np.zeros((360, 480, 3), np.uint8)
        raw, has = tr.process(blank, 0.0)
        tr.close()
        return f"tracker starts, landmark array {raw.shape} (no person in blank image → has_person={has})"
    res.append(_step("MediaPipe pose+hand tracker (downloads models on first run)", tracker))

    def cam():
        from app.camera import Camera
        c = Camera(0); c.open()
        t = time.perf_counter(); n = 0
        while time.perf_counter() - t < 2:
            if c.read() is not None:
                n += 1
        c.close()
        return f"{n / 2:.1f} fps from camera 0"
    res.append(_step("Webcam opens and delivers frames", cam))

    def tracked_cam():
        from app.camera import Camera
        from vision.tracker import LandmarkTracker
        tr = LandmarkTracker(); c = Camera(0); c.open()
        t0 = time.perf_counter(); n = people = hands = 0
        while time.perf_counter() - t0 < 4:
            f = c.read()
            if f is None:
                continue
            raw, has = tr.process(f, time.monotonic())
            n += 1; people += has; hands += int(np.abs(raw[33:]).sum() > 0)
        c.close(); tr.close()
        return f"{n / 4:.1f} tracked fps; person seen in {people}/{n} frames, hands in {hands}/{n} (raise your hands!)"
    res.append(_step("Live tracking speed on this laptop", tracked_cam))

    def gui():
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen") if "--offscreen" in sys.argv else None
        from PyQt6.QtWidgets import QApplication
        from config import Settings
        from interface.main_window import MainWindow
        app = QApplication.instance() or QApplication([])
        w = MainWindow(Settings()); w.show(); app.processEvents(); w.close()
        return "main window builds"
    res.append(_step("GUI starts", gui))
    print("\nALL CHECKS PASSED" if all(res) else "\nSome checks failed – see messages above and README → Troubleshooting.")
    return 0 if all(res) else 1


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("tools", 1)[0])
    raise SystemExit(run())
