"""Central configuration for Sign2Speak AI.

User-editable settings are persisted as JSON in the user's profile directory
(%APPDATA%\\Sign2Speak on Windows, ~/.sign2speak elsewhere). The Gemini API key
is read from the GEMINI_API_KEY environment variable first; it is only written
to disk if the user explicitly ticks "remember key" in Settings.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "pretrained"
TRACKER_DIR = BASE_DIR / "models" / "pretrained" / "mediapipe"
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

ONNX_GLOB = "sign2speak_tsl*.onnx"          # one file per ensemble member
FEATURE_STATS_PATH = MODEL_DIR / "feature_stats.npz"
LABELS_PATH = MODEL_DIR / "labels.json"
MODEL_INFO_PATH = MODEL_DIR / "model_info.json"
GLOSS_DICT_PATH = BASE_DIR / "translation" / "gloss_dictionary.json"

# Official MediaPipe model bundles (downloaded on first run, never uploaded anywhere).
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")
POSE_MODEL_PATH = TRACKER_DIR / "pose_landmarker_lite.task"
HAND_MODEL_PATH = TRACKER_DIR / "hand_landmarker.task"

# Feature/model constants – MUST match the model in models/pretrained.
SEQ_LEN = 32            # frames every sign segment is resampled to
N_POSE = 33
N_HAND = 21
N_POINTS = N_POSE + 2 * N_HAND   # 75 points: pose(33) + left hand(21) + right hand(21)


def user_dir() -> Path:
    root = os.environ.get("APPDATA")
    d = Path(root) / "Sign2Speak" if root else Path.home() / ".sign2speak"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class Settings:
    # camera
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    track_width: int = 480            # frames are downscaled to this width for tracking (CPU)
    mirror_preview: bool = True
    show_landmarks: bool = True
    # segmentation (seconds – independent of camera FPS)
    raise_threshold: float = 1.5      # wrist must be above this many shoulder-widths below shoulders
    start_hold_s: float = 0.12
    end_gap_s: float = 0.35
    min_sign_s: float = 0.35
    max_sign_s: float = 5.0
    preroll_s: float = 0.15
    # decoding
    accept_conf: float = 0.60
    accept_margin: float = 0.20
    uncertain_conf: float = 0.35
    duplicate_window_s: float = 0.8
    sentence_timeout_s: float = 3.0
    # translation
    use_gemini: bool = False          # OFF by default: nothing leaves the laptop
    gemini_model: str = "gemini-flash-latest"
    gemini_api_key: str = ""
    remember_key: bool = False
    send_prev_context: bool = False
    gemini_timeout_s: float = 8.0
    # output / usability
    speak_mode: str = "off"           # off | sentence | word  (uses the computer's built-in voice)
    overlay_on: bool = False          # floating always-on-top subtitle bar
    # performance
    auto_lite: bool = True            # automatically lighten tracking if the laptop is too slow
    pose_stride: int = 1              # run the (slower) body tracker every N frames

    def api_key(self) -> str:
        return os.environ.get("GEMINI_API_KEY", "") or self.gemini_api_key


def _settings_path() -> Path:
    return user_dir() / "settings.json"


def load_settings() -> Settings:
    s = Settings()
    p = _settings_path()
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            names = {f.name for f in fields(Settings)}
            for k, v in data.items():
                if k in names:
                    setattr(s, k, v)
        except Exception:
            pass  # corrupt settings → defaults
    return s


def save_settings(s: Settings) -> None:
    d = asdict(s)
    if not s.remember_key:
        d["gemini_api_key"] = ""
    _settings_path().write_text(json.dumps(d, indent=2), encoding="utf-8")
