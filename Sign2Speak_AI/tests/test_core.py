import json
import os
from unittest import mock

import numpy as np
import pytest

from app.features import N_FEATURES, build_features, mirror_sequence, resample
from app.pipeline import RecognitionPipeline
from app.recognition import ModelUnavailable, Prediction, SignRecognizer
from app.replay import rest_frames, stitch
from app.segmenter import Frame, SignSegmenter
from app.sequence_decoder import RECOGNIZED, UNCERTAIN, UNKNOWN, SequenceDecoder
from app.subtitle_manager import SubtitleManager
from config import MODEL_DIR, ONNX_GLOB, Settings
from translation.translation_service import TranslationService
from vision.tracker import assign_hands


def person(n=1, hands=True, y=0.55):
    """Synthetic upper body: shoulders at y=0.4, width 0.2; hands optional (raised wrist y≈0.55)."""
    a = np.zeros((n, 75, 2), np.float32)
    a[:, :33] = 0.5
    a[:, 11] = (0.6, 0.4); a[:, 12] = (0.4, 0.4); a[:, 0] = (0.5, 0.25)
    a[:, 15] = (0.6, y); a[:, 16] = (0.4, y)
    if hands:
        rng = np.random.RandomState(0)
        a[:, 33:54] = np.array([0.6, y]) + rng.rand(21, 2) * 0.05
        a[:, 54:75] = np.array([0.4, y]) + rng.rand(21, 2) * 0.05
    return a


def stream(sign_s=1.0, gap_s=1.0, fps=20, k=1):
    clips = [person(int(sign_s * fps)) + np.random.RandomState(i).rand(int(sign_s * fps), 75, 2).astype(np.float32) * 0.01 * (person(1)[0] != 0)
             for i in range(k)]
    return list(stitch(clips, fps=fps, sign_gap_s=gap_s, lead_s=0.5, tail_s=4.0, src_fps=fps))


# ---------------- features ----------------
def test_features_shape_and_finite():
    f = build_features(person(57))
    assert f.shape == (32, N_FEATURES) and np.isfinite(f).all()


def test_features_missing_hands_and_tiny_clip():
    assert np.isfinite(build_features(person(40, hands=False))).all()
    assert build_features(person(1)).shape == (32, N_FEATURES)


def test_mirror_involution():
    a = person(10)
    assert np.allclose(mirror_sequence(mirror_sequence(a)), a, atol=1e-6)


def test_resample_does_not_blend_missing_hand_to_origin():
    a = person(10)
    a[5:, 33:54] = 0
    r = resample(a, 32)
    present = np.abs(r[:, 33:54]).sum((1, 2)) > 0
    assert (r[present, 33:54, 0] > 0.3).all()


# ---------------- hand assignment ----------------
def test_assign_hands_by_wrist_distance():
    pose = np.zeros((33, 2), np.float32); pose[15] = (0.65, 0.6); pose[16] = (0.35, 0.6)
    hl = np.tile([0.64, 0.6], (21, 1)).astype(np.float32); hr = np.tile([0.36, 0.6], (21, 1)).astype(np.float32)
    l, r = assign_hands(pose, [hr, hl])
    assert np.allclose(l, hl) and np.allclose(r, hr)
    l, r = assign_hands(pose, [hr])
    assert l is None and np.allclose(r, hr)


def test_assign_hands_without_pose_uses_x():
    h_img_right = np.tile([0.8, 0.5], (21, 1)).astype(np.float32)
    l, r = assign_hands(None, [h_img_right])
    assert l is not None and r is None


# ---------------- segmenter ----------------
def test_segmenter_one_sign():
    seg = SignSegmenter(Settings()); out = []
    for f in stream(1.0):
        s = seg.push(f)
        if s: out.append(s)
    assert len(out) == 1 and 0.8 < out[0].duration < 1.3


def test_segmenter_ignores_brief_blip_and_two_signs():
    seg = SignSegmenter(Settings()); out = []
    for f in stream(0.15):                      # shorter than min sign
        s = seg.push(f)
        if s: out.append(s)
    assert out == []
    seg = SignSegmenter(Settings())
    out = [s for f in stream(1.0, gap_s=0.8, k=3) if (s := seg.push(f))]
    assert len(out) == 3


def test_segmenter_hands_resting_low_not_a_sign():
    seg = SignSegmenter(Settings())
    low = person(100, y=0.4 + 0.2 * 2.5)        # wrists 2.5 shoulder-widths below shoulders
    assert not any(seg.push(Frame(i / 20, low[i])) for i in range(100))


# ---------------- decoder ----------------
def P(g, c, m=0.5):
    return Prediction(g, c, m, [(g, c)])


def test_decoder_thresholds_and_duplicates():
    d = SequenceDecoder(Settings())
    assert d.classify(P("a", 0.9)) == RECOGNIZED
    assert d.classify(P("a", 0.5)) == UNCERTAIN
    assert d.classify(P("a", 0.1)) == UNKNOWN
    assert d.classify(P("a", 0.9, m=0.05)) == UNCERTAIN
    assert d.update(P("Mom", 0.9), 0, 1).appended
    r = d.update(P("Mom", 0.9), 1.2, 2.0)
    assert r.duplicate and d.glosses == ["Mom"]
    assert d.update(P("Dad", 0.9), 2.2, 3.0).appended
    assert d.update(P("Dad", 0.9), 9.0, 10.0).appended          # same sign much later is legit


def test_decoder_sentence_timeout():
    d = SequenceDecoder(Settings())
    d.update(P("Mom", 0.9), 0, 1)
    assert d.tick(2.0, False) is None and d.tick(10, True) is None
    s = d.tick(5.0, False)
    assert s and s.glosses == ["Mom"] and d.glosses == []


# ---------------- translation ----------------
def test_baseline_translation_offline_no_network():
    svc = TranslationService(Settings())
    with mock.patch("requests.post") as post:
        r = svc.translate(["Mom", "Friend"])
    post.assert_not_called()
    assert r.source == "baseline" and "Mom" in r.text and "Friend" in r.text


def _gem_cfg():
    c = Settings(); c.use_gemini = True; c.gemini_api_key = "k"; return c


def _resp(text):
    m = mock.Mock(); m.raise_for_status = lambda: None
    m.json.return_value = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    return m


def test_gemini_success_sends_only_gloss_text():
    svc = TranslationService(_gem_cfg())
    with mock.patch("requests.post", return_value=_resp('{"english": "My mom and my friend.", "is_literal": false}')) as post:
        r = svc.translate(["Mom", "Friend"])
    assert r.source == "gemini" and r.text == "My mom and my friend."
    body = json.dumps(post.call_args.kwargs["json"])
    assert "Mom" in body and "image" not in body.lower() and "landmark" not in body.lower()
    assert post.call_args.kwargs["headers"]["x-goog-api-key"] == "k"


def test_gemini_failures_fall_back():
    svc = TranslationService(_gem_cfg())
    with mock.patch("requests.post", side_effect=ConnectionError("offline")):
        assert svc.translate(["Mom"]).source == "baseline"
    with mock.patch("requests.post", return_value=_resp('{"english": "' + "word " * 80 + '"}')):
        assert svc.translate(["Mom"]).source == "baseline"       # hallucination length guard
    with mock.patch("requests.post", return_value=mock.Mock(json=lambda: {}, raise_for_status=lambda: None)):
        assert svc.translate(["Mom"]).source == "baseline"


# ---------------- subtitles ----------------
def test_subtitle_history_save(tmp_path):
    s = SubtitleManager(); s.commit(["Mom"], [0.9], "Mom", "baseline")
    s.save(str(tmp_path / "h.json")); s.save(str(tmp_path / "h.txt"))
    assert json.loads((tmp_path / "h.json").read_text())[0]["english"] == "Mom"
    s.clear(); assert s.history == []


# ---------------- recognition / pipeline ----------------
def test_missing_model_is_graceful(tmp_path):
    with pytest.raises(ModelUnavailable):
        SignRecognizer(tmp_path / "nope.onnx", tmp_path / "nope.json")


needs_model = pytest.mark.skipif(not list(MODEL_DIR.glob(ONNX_GLOB)), reason="trained model not present")


@needs_model
def test_recognizer_predicts_valid_distribution():
    r = SignRecognizer()
    p = r.predict(person(40))
    assert p.gloss in r.labels and 0 <= p.conf <= 1 and len(p.top) == 5
    assert abs(sum(c for _, c in p.top) - 1) < 1.0


@needs_model
def test_pipeline_end_to_end_emits_sign_and_sentence():
    pipe = RecognitionPipeline(Settings(), SignRecognizer())
    kinds = []
    for f in stream(1.2):
        kinds += [e.kind for e in pipe.push(f)]
    assert "sign" in kinds and "provisional" in kinds


def test_pipeline_without_model_does_not_crash():
    pipe = RecognitionPipeline(Settings(), None)
    for f in stream(1.0):
        assert pipe.push(f) == []


def test_camera_error_is_clear():
    from app.camera import Camera, CameraError
    with pytest.raises(CameraError) as e:
        Camera(97).open()
    assert "camera" in str(e.value).lower()


def test_gui_smoke():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    from interface.main_window import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow(Settings()); w.show(); app.processEvents()
    assert not w.b_stop.isEnabled() and w.b_start.isEnabled()
    w.clear(); w.close()
