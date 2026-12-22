import json
import os
from unittest import mock

import numpy as np
import pytest

from app.custom_signs import CustomSigns
from app.pipeline import RecognitionPipeline
from app.recognition import Prediction, SignRecognizer
from app.sequence_decoder import RECOGNIZED, SequenceDecoder
from app.speech import Speaker
from config import MODEL_DIR, ONNX_GLOB, Settings
from tests.test_core import person, stream
from translation.translation_service import TranslationService

needs_model = pytest.mark.skipif(not list(MODEL_DIR.glob(ONNX_GLOB)), reason="trained model not present")


# ---------------- custom signs (synthetic embeddings) ----------------
def fake_embed(raw):
    """Deterministic fake embedding: direction chosen by the clip's mean x-position."""
    v = np.zeros(8, np.float32)
    k = int(np.clip(raw[:, 0, 0].mean() * 8, 0, 7))
    v[k] = 1.0
    v += np.random.RandomState(int(raw.sum() * 1000) % 2**31).normal(0, 0.03, 8).astype(np.float32)
    return v / np.linalg.norm(v)


def clip_at(x, seed):
    c = person(20)
    c[:, 0, 0] = x
    return c + np.random.RandomState(seed).rand(20, 75, 2).astype(np.float32) * 1e-4


def test_custom_sign_teach_match_and_persistence(tmp_path):
    cs = CustomSigns(fake_embed)
    cs.add("Hello", [clip_at(0.1, i) for i in range(5)])
    cs.add("Thanks", [clip_at(0.6, i) for i in range(5)])
    assert cs.ready() and set(cs.names) == {"Hello", "Thanks"}
    name, score, margin = cs.match(fake_embed(clip_at(0.1, 99)))
    assert name == "Hello" and score <= 1.0 and margin > 0.1
    name2, score2, _ = cs.match(fake_embed(clip_at(0.9, 98)))      # unrelated direction
    assert score2 > 1.0
    p = tmp_path / "c.npz"; cs.save(p)
    cs2 = CustomSigns(fake_embed).load(p)
    assert cs2.count("Hello") == 5 and cs2.match(fake_embed(clip_at(0.6, 7)))[0] == "Thanks"
    cs2.remove("Hello"); assert cs2.names == ["Thanks"]


def test_custom_sign_needs_three_examples():
    cs = CustomSigns(fake_embed); cs.add("Hi", [clip_at(0.2, 1), clip_at(0.2, 2)])
    assert not cs.ready()


@needs_model
def test_recognizer_ensemble_and_taught_sign_override(tmp_path):
    r = SignRecognizer()
    assert len(r.sessions) == 3 and r.embed(person(30)).shape[0] == 3 * 256
    r.custom = CustomSigns(r.embed)
    base = [person(30) + np.random.RandomState(i).rand(30, 75, 2).astype(np.float32) * 0.003 * (person(1)[0] != 0) for i in range(5)]
    r.custom.add("Hello", base)
    p = r.predict(base[0])
    assert p.gloss == "Hello" and p.source == "custom" and p.conf >= 0.6
    d = SequenceDecoder(Settings())
    assert d.classify(p) == RECOGNIZED


# ---------------- manual pick / undo / finish ----------------
def test_manual_append_undo_flush():
    pipe = RecognitionPipeline(Settings(), None)
    ev = pipe.manual("Mom", 1.0)
    assert ev[0].appended and pipe.dec.glosses == ["Mom"]
    pipe.manual("Dad", 2.0)
    ev = pipe.undo(2.5)
    assert ev[0].kind == "live" and ev[0].glosses == ["Mom"]
    ev = pipe.flush()
    assert ev[0].kind == "sentence" and ev[0].sentence.glosses == ["Mom"] and pipe.dec.glosses == []


@needs_model
def test_sign_events_carry_landmarks_for_teaching():
    pipe = RecognitionPipeline(Settings(), SignRecognizer())
    raws = [e.raw for f in stream(1.2) for e in pipe.push(f) if e.kind == "sign"]
    assert raws and raws[0].shape[1:] == (75, 2)


# ---------------- speech ----------------
def test_speaker_passes_text_via_environment_not_command_line():
    s = Speaker()
    with mock.patch("sys.platform", "win32"), mock.patch("subprocess.Popen") as popen:
        assert s.speak('He said "hi"; rm -rf /')
    args, kwargs = popen.call_args
    assert 'rm -rf' not in " ".join(args[0])
    assert kwargs["env"]["S2S_TEXT"] == 'He said "hi"; rm -rf /'


def test_speaker_empty_and_missing_voice():
    s = Speaker()
    assert not s.speak("   ")
    with mock.patch("sys.platform", "linux"), mock.patch("shutil.which", return_value=None):
        assert not s.available() and not s.speak("hello")


# ---------------- phrases ----------------
def test_user_phrase_overrides_translation(tmp_path, monkeypatch):
    (tmp_path / "user_phrases.json").write_text(json.dumps({"Mom|Dad": "My parents are here."}), encoding="utf-8")
    monkeypatch.setattr("translation.translation_service.user_dir", lambda: tmp_path)
    svc = TranslationService(Settings())
    r = svc.translate(["mom", "DAD"])
    assert r.text == "My parents are here." and r.source == "phrase"
    assert svc.translate(["Mom"]).source == "baseline"


# ---------------- GUI ----------------
def test_gui_new_controls_and_small_screen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from interface.main_window import MainWindow
    app = QApplication.instance() or QApplication([])
    cfg = Settings(); cfg.speak_mode = "off"
    w = MainWindow(cfg); w.show(); app.processEvents()
    w.speaker = mock.Mock(available=lambda: True)          # never really speak / write user settings in tests
    assert not w.b_finish.isEnabled() and w.b_teach.isEnabled()
    with mock.patch("interface.main_window.save_settings"):
        w.cycle_speak()
    assert cfg.speak_mode == "sentence"
    w._set_overlay(True); app.processEvents(); assert w.overlay.isVisible()
    w._set_overlay(False); assert not w.overlay.isVisible()
    w._on_event(type("E", (), dict(kind="live", glosses=["Mom"], t=0))())
    assert "Mom" in w.sub_panel.live.text()
    w.close()
