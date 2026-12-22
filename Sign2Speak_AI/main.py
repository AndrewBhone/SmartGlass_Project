"""Sign2Speak AI – Thai Sign Language → English subtitles (smart-glass simulator).

    python main.py                      start the GUI with your webcam
    python main.py --replay DIR         GUI demo using recorded landmark clips (no camera)
    python main.py --check              system self-check (no GUI)
"""
from __future__ import annotations

import argparse
import sys


def load_replay(n: int = 12):
    import json
    import numpy as np
    from config import PROCESSED_DIR
    z = np.load(PROCESSED_DIR / "tsl_one_s.npz")
    te = np.where(z["split"] == "test")[0]
    rng = np.random.RandomState(5)
    ids = rng.choice(te, n, replace=False)
    off, fr = z["offsets"], z["frames"]
    return [fr[off[i]:off[i + 1]] for i in ids]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", action="store_true", help="demo with recorded dataset clips (needs prepared data)")
    ap.add_argument("--check", action="store_true", help="run self-check and exit")
    args = ap.parse_args()
    if args.check:
        from tools.check_system import run
        return run()
    from PyQt6.QtWidgets import QApplication
    from config import load_settings
    from interface.main_window import MainWindow
    app = QApplication(sys.argv)
    clips = None
    if args.replay:
        try:
            clips = load_replay()
        except Exception as e:  # noqa: BLE001
            print(f"Replay data not available ({e}). Run: python -m training.download_data && python -m training.prepare_dataset")
            return 2
    win = MainWindow(load_settings(), clips)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
