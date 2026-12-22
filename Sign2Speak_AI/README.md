# Sign2Speak AI – Thai Sign Language → English subtitles (smart-glass simulator)

Runs **entirely on a Windows laptop CPU** (webcam = glasses camera, screen = glasses display).
Local pipeline: webcam → MediaPipe pose + hands → sign segmentation → ONNX recognizer → sequence decoder → English subtitles.
Optional: **Gemini API** polishes the English wording (only sign *names* are sent – never video or landmarks; off by default).

---
## 1. READ THIS FIRST – what it can and cannot do (honest status)

**Version 2 adds:** spoken output, a floating subtitle bar, *Finish Sentence* / *Undo* / tap-a-suggestion, **Teach a Sign** (add your own signs such as "Hello"), saved phrases, a 3-model ensemble, faster sentence end (0.35 s pause), automatic slow-laptop mode, and a window that fits 1366x768 screens.

| | Status |
|---|---|
| Recognizes **184 isolated Thai Sign Language words** (family members, numbers 0-10, countries, Bangkok places, sports, foods, Thai-alphabet signs) | ✅ trained, measured |
| Continuous operation: no key presses, sliding capture, boundary detection, duplicate suppression, confidence gating, sentence accumulation | ✅ implemented + tested |
| Recognized / uncertain / unknown / in-progress states shown separately | ✅ |
| Full conversational TSL ("HELLO", "HOW ARE YOU", "I WANT TO GO HOME") | ❌ **not possible today** – these words are *not in the 184-word vocabulary* and no public sentence-level TSL dataset exists that I could verify |
| Real TSL grammar / facial grammar / classifiers / fingerspelling sequences | ❌ not modelled (no training data) |
| Signing without pauses (true co-articulated continuous signing) | ❌ the user must briefly lower hands (~0.45 s) between signs |
| Translation of meaning | ⚠️ Baseline = vocabulary words in signing order. Gemini only re-words them; it is told never to add information. It cannot "know" TSL. |

**Not verified on a real webcam (I had no camera and no access to Google's model host in my build environment):** the live MediaPipe tracker and webcam capture were written against the installed MediaPipe API and unit-tested with mocks, but the first end-to-end live run happens on *your* laptop. Run `python main.py --check` – it tells you exactly what works. Expect lower accuracy live than on the benchmark (different camera, lighting, tracker version).

### Resources I verified (and ones I could not)
* ✅ **TSL-ONE-S** – real, public landmarks: https://github.com/TSL-ONE/TSL-ONE.github.io (4,152 clips, 184 glosses, 29 signers; paper in IEEE Access 2026). Raw videos only on request, non-commercial. `training/download_data.py` downloads a pinned commit.
* ❌ `github.com/ardha27/AIdeaLab-Thai-Sign-Language-Transformer` → GitHub API returned **404**; `ardha27/AIdeaLab-TSL-ONE-S` could not be verified; Hugging Face `AIdeaLab/TSL-ONE-S` and `AIdeaLab/TSL-51` could not be reached/found by search. **I found no verified pretrained TSL weights and no verified TSL-51**, so I did not use or invent any. The model here was trained by me on TSL-ONE-S. If you find working links, tell me and I'll integrate them.
* ✅ MediaPipe Pose-Lite / Hand Landmarker bundles (Apache-2.0) from Google's official storage URLs, downloaded on first run.

### Measured results (nothing hand-written – see `models/pretrained/metrics.json`)
Signer-independent: 4 test signers never seen in training/validation (the dataset's own split reuses signers, so I ignored it). Model = ensemble of 3 small networks.

| Metric (649 test clips, 184 classes) | Value |
|---|---|
| Top-1 accuracy | **81.7 %** (single models 77.5–80.9 %; per signer 83.2 / 82.6 / 74.3 / 89.1 %) |
| Top-5 accuracy | 94.3 % |
| Macro precision / recall / F1 | 83.5 % / 81.9 % / 81.1 % |
| Accepting only confidence ≥ 0.6 | 68 % of signs accepted, **93.4 %** of those correct |
| Recognition latency (3 ONNX models, my build machine) | ≈ 1.9 ms/sign + 0.4 ms features – your A8 will be slower, but tracking dominates |

Stitched-stream test (`python -m tools.replay_eval`, held-out signers joined with *synthetic* rest gaps, so optimistic): correct number of signs found in 148/150 streams; 65 % of signs accepted, **92 % of accepted signs correct**; for the rest the app shows "uncertain" and the correct word is among the 3 tap-to-pick suggestions **85 %** of the time.
Not measured (no suitable data): accuracy on real continuous signing, WER, translation quality, live FPS on your laptop (run `python main.py --check`).

### "Teach a Sign" – how reliable? (`python -m tools.custom_sign_eval`)
Tested on words the network **never saw in training**, with only 5 examples from *different* people (harder than teaching it yourself): 70.6 % of signs accepted as the right word, 0 % accepted as a different taught word, 5.2 % of unrelated words wrongly accepted. Teaching with your own signing should be more consistent, but I could not measure that. It is template matching, not a certified vocabulary – the signs you teach are only as correct as the person who shows them.

---
## 2. Install on Windows 10 (Python 3.12)
1. Install Python 3.12 from python.org (tick **Add python.exe to PATH**).
2. Unzip this folder, double-click **`install_windows.bat`** (creates `.venv`, installs packages, runs the self-check; first run downloads ~30 MB MediaPipe models).
3. Double-click **`run_sign2speak.bat`** (or `python main.py`).

Camera tips: sit 0.5–1.5 m away, shoulders and both hands in view, bright even front light, plain background, one person. Return hands down between signs; hold the pause ≈ half a second.

### Gemini (optional)
Set the `GEMINI_API_KEY` environment variable, or paste it in **Settings** and tick "Use Gemini". Model default `gemini-flash-latest`; press *List models available to my key* to see valid names (model names change often). Failures/offline → automatic fallback to the baseline.

---
## 3. Using the app
**Saved phrases (optional):** create `%APPDATA%\Sign2Speak\user_phrases.json`, e.g. `{"Mom|Friend": "My mom and my friend are here."}` – when exactly that sign sequence is recognised, your sentence is shown (and spoken) instead; works offline.
Left: live camera + landmarks. Right: model/tracking state, FPS, sign in progress (*incomplete*), last sign with confidence (*recognized ✔ / uncertain ? / unknown ✖*), top candidates, current sequence. Bottom: large subtitles + history. Buttons: Start/Stop Camera, Pause/Resume Recognition, Clear Translation, Save Translation History (.txt/.json), Settings.
Top row = controls (always visible). **Finish Sentence (Enter)** says it immediately; **Undo Last Word (Backspace)**; when a sign is uncertain, tap one of the **Did you mean** buttons; **Speak** reads subtitles aloud (off / each sentence / each word) with the Windows voice; **Floating Subtitles** shows a big draggable always-on-top bar (double-click to hide); **Teach a Sign** records your own signs. Sentences otherwise close after 3 s without signing (Settings). No-camera demo with recorded clips: `python main.py --replay` (needs the dataset prepared, §4).

## 4. Training pipeline
```
pip install -r requirements-train.txt
python -m training.download_data      # pinned TSL-ONE-S landmarks (~100 MB)
python -m training.prepare_dataset    # signer-independent split → data/processed
python -m training.train --epochs 50 --seed 0 --tag s0   # resumable; CPU ≈ 8 min each
python -m training.train --epochs 50 --seed 1 --tag s1   # ensemble members (s0,s1,s2)
python -m training.train --epochs 50 --seed 2 --tag s2
python -m training.evaluate           # real metrics + ONNX export → models/pretrained
python -m tools.replay_eval           # stitched-stream sequence check
pytest -q                             # 30 tests
```
## 5. Architecture
`app/custom_signs.py` taught signs (embedding few-shot) · `app/speech.py` spoken output · `interface/overlay.py`, `teach_dialog.py` · `app/features.py` shared train/live features (32-frame time-normalised, shoulder-normalised body + hand-local shape + velocity) · `vision/tracker.py` MediaPipe Tasks · `app/segmenter.py` time-based sign boundaries · `app/recognition.py` ONNX · `app/sequence_decoder.py` thresholds/duplicates/sentences · `translation/` baseline + Gemini · `app/worker.py` + `interface/` PyQt6 GUI. Landmark layout (verified on the data): 33 pose + 21 left hand + 21 right hand, x/y in a **non-mirrored** image; the preview is mirrored only for display.

## 6. What is still needed for real conversation (roadmap)
1. A sentence-level, continuously signed TSL corpus with Deaf signers and gloss + Thai/English annotation (none public that I could verify). 2. Larger vocabulary incl. everyday words. 3. A CTC / sequence-to-sequence continuous model + facial/body grammar features (add a face tracker once data exists). 4. Collect your own consented webcam data to fine-tune for your camera. 5. Evaluation with Deaf TSL users before any real-world reliance. 6. Hardware port (smart-glass camera/display) via the existing `Camera`/subtitle interfaces.

## 7. Troubleshooting
*Camera won't open*: close Teams/Zoom/browser tabs; Windows → Privacy → Camera → allow desktop apps; try camera index 1 in Settings. *Tracker download fails*: download the two `.task` URLs printed in the error into `models/pretrained/mediapipe/`. *Slow*: the app lightens itself automatically when below ~9 fps; you can also lower `track_width` in `%APPDATA%\Sign2Speak\settings.json` (e.g. 320), close other apps. *Nothing recognized*: raise hands above chest level, pause between signs, check "TRACKING" shows "Signing detected".
