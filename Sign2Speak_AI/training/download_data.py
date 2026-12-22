"""Download the TSL-ONE-S skeletal landmark data (public, verified).

Source: https://github.com/TSL-ONE/TSL-ONE.github.io  (project page https://tsl-one.github.io)
  * data/TSL-ONE-Pose.7z            4,152 MediaPipe landmark clips (75 points x (x,y))
  * tsl_one_s_dataset.json          gloss -> clip ids (+ the authors' split)
  * tsl_one_s_id_to_label.json      id -> gloss name in the authors' glossary
Raw MP4 videos are NOT public: the dataset owners provide them on request for
non-commercial research (see the project page contact form).

Pinned to a commit so results are reproducible.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW_DIR  # noqa: E402

COMMIT = "9f75a2497fdc83b76b97a7f1396d51c7454b5562"
BASE = f"https://raw.githubusercontent.com/TSL-ONE/TSL-ONE.github.io/{COMMIT}/"
FILES = ["data/TSL-ONE-Pose.7z", "tsl_one_s_dataset.json", "tsl_one_s_id_to_label.json"]


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} already downloaded")
        return
    print(f"[get ] {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r       {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="")
    print()
    tmp.replace(dest)


def main() -> None:
    for rel in FILES:
        download(BASE + rel, RAW_DIR / Path(rel).name)
    print("Done. Next: python -m training.prepare_dataset")


if __name__ == "__main__":
    main()
