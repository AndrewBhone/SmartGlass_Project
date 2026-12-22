"""Smart-glass simulator main window."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (QApplication, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow,
                             QMessageBox, QProgressBar, QPushButton, QScrollArea, QVBoxLayout, QWidget)

from app.pipeline import Event
from app.recognition import ModelUnavailable, SignRecognizer
from app.speech import Speaker
from app.subtitle_manager import SubtitleManager
from app.worker import RecognitionWorker
from config import Settings, save_settings
from interface.overlay import SubtitleOverlay
from interface.settings_dialog import SettingsDialog
from interface.subtitle_panel import SubtitlePanel
from interface.teach_dialog import TeachDialog
from interface.theme import STYLE
from interface.webcam_panel import WebcamPanel
from translation.translation_service import TranslationService

STATE_TEXT = {"no_person": "No person in view", "waiting": "Ready – hands down", "signing": "Signing detected …",
              "paused": "Recognition paused", "": "—"}
SPEAK_MODES = ["off", "sentence", "word"]


class _Bridge(QObject):
    translated = pyqtSignal(object, object)     # sentence, TranslationResult


class MainWindow(QMainWindow):
    def __init__(self, cfg: Settings, replay_clips: Optional[list] = None):
        super().__init__()
        self.cfg, self.replay_clips = cfg, replay_clips
        self.setWindowTitle("Sign2Speak AI – Smart Glass Simulator")
        avail = QApplication.primaryScreen().availableGeometry()           # fits small laptop screens
        self.resize(min(1280, avail.width() - 20), min(800, avail.height() - 50))
        self.setStyleSheet(STYLE)
        self.worker: Optional[RecognitionWorker] = None
        self.subs = SubtitleManager()
        self.translator = TranslationService(cfg)
        self.speaker = Speaker()
        self.overlay = SubtitleOverlay()
        self.overlay.closed.connect(lambda: self._set_overlay(False))
        self.teach: Optional[TeachDialog] = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.bridge = _Bridge(); self.bridge.translated.connect(self._on_translated)
        self._final_shown = False
        self._chip_timer = QTimer(self); self._chip_timer.setSingleShot(True)
        self._chip_timer.timeout.connect(lambda: self.sub_panel.set_candidates([]))

        root = QWidget(); root.setObjectName("root")
        grid = QGridLayout(root); grid.setSpacing(10); grid.setContentsMargins(12, 12, 12, 12)
        self.cam_panel = WebcamPanel()
        grid.addLayout(self._build_controls(), 0, 0, 1, 5)          # controls on top: always visible
        grid.addWidget(self.cam_panel, 1, 0, 1, 3)
        grid.addWidget(self._build_status(), 1, 3, 1, 2)
        self.sub_panel = SubtitlePanel()
        self.sub_panel.candidate_chosen.connect(self._pick_candidate)
        grid.addWidget(self.sub_panel, 2, 0, 1, 5)
        grid.setRowStretch(1, 5); grid.setColumnStretch(0, 3); grid.setColumnStretch(3, 2)
        scroll = QScrollArea(); scroll.setObjectName("scroll"); scroll.setWidgetResizable(True); scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(root); self.setCentralWidget(scroll)       # scrolls instead of hiding buttons

        QShortcut(QKeySequence("Return"), self, activated=self.finish_sentence)
        QShortcut(QKeySequence("Enter"), self, activated=self.finish_sentence)
        QShortcut(QKeySequence("Backspace"), self, activated=self.undo_word)
        self._set_running(False)
        self._update_speak_button()
        self._check_model()

    # ----- UI construction -------------------------------------------------------------------
    def _row(self, title: str):
        t = QLabel(title); t.setObjectName("title"); v = QLabel("—"); v.setObjectName("value"); v.setWordWrap(True)
        return t, v

    def _build_status(self) -> QFrame:
        f = QFrame(); f.setObjectName("glass"); lay = QVBoxLayout(f)
        h = QLabel("RECOGNITION STATUS"); h.setObjectName("title"); lay.addWidget(h)
        self.v = {}
        for key, title in [("model", "MODEL"), ("state", "TRACKING"), ("fps", "FPS"),
                           ("detect", "DETECTING (in progress)"), ("last", "LAST SIGN"),
                           ("cands", "TOP CANDIDATES"), ("seq", "SIGN SEQUENCE (this sentence)")]:
            t, v = self._row(title); self.v[key] = v; lay.addWidget(t); lay.addWidget(v)
        self.bar = QProgressBar(); self.bar.setRange(0, 100); self.bar.setValue(0); self.bar.setTextVisible(False)
        lay.insertWidget(lay.indexOf(self.v["last"]) + 1, self.bar)
        self.msg = QLabel(""); self.msg.setWordWrap(True); self.msg.setStyleSheet("color:#7f93b8;")
        lay.addStretch(1); lay.addWidget(self.msg)
        return f

    def _build_controls(self) -> QVBoxLayout:
        box = QVBoxLayout(); box.setSpacing(8)
        r1, r2 = QHBoxLayout(), QHBoxLayout()
        def btn(row, text, slot, name="", tip=""):
            b = QPushButton(text); b.clicked.connect(slot); b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            if name: b.setObjectName(name)
            if tip: b.setToolTip(tip)
            row.addWidget(b); return b
        self.b_start = btn(r1, "▶  Start Camera", self.start, "primary")
        self.b_stop = btn(r1, "■  Stop Camera", self.stop, "danger")
        self.b_pause = btn(r1, "⏸  Pause Recognition", lambda: self._pause(True))
        self.b_resume = btn(r1, "⏵  Resume Recognition", lambda: self._pause(False))
        self.b_clear = btn(r1, "Clear Translation", self.clear)
        self.b_save = btn(r1, "Save Translation History", self.save_history)
        self.b_set = btn(r1, "⚙  Settings", self.open_settings)
        self.b_finish = btn(r2, "⏎  Finish Sentence", self.finish_sentence, "primary", "Say it now instead of waiting (Enter key)")
        self.b_undo = btn(r2, "⌫  Undo Last Word", self.undo_word, "", "Remove the last word (Backspace key)")
        self.b_speak = btn(r2, "🔊  Speak: off", self.cycle_speak, "", "Read subtitles aloud with the computer's voice")
        self.b_overlay = btn(r2, "▭  Floating Subtitles", lambda: self._set_overlay(not self.overlay.isVisible()),
                             "", "Big always-on-top subtitle bar you can drag anywhere")
        self.b_teach = btn(r2, "✚  Teach a Sign", self.open_teach, "", "Add your own signs, e.g. Hello")
        box.addLayout(r1); box.addLayout(r2)
        return box

    def _set_running(self, running: bool, paused: bool = False) -> None:
        self.b_start.setEnabled(not running); self.b_stop.setEnabled(running)
        self.b_pause.setEnabled(running and not paused); self.b_resume.setEnabled(running and paused)
        for b in (self.b_finish, self.b_undo):
            b.setEnabled(running)

    def _check_model(self) -> None:
        try:
            r = SignRecognizer()
            n = r.custom.names
            extra = f" + {len(n)} taught" if n else ""
            self.v["model"].setText(f"Ready · {len(r.labels)} Thai Sign Language words (isolated signs){extra}")
            self.v["model"].setStyleSheet("color:#7dffb0;")
        except ModelUnavailable as e:
            self.v["model"].setText("NOT FOUND – tracking only")
            self.v["model"].setStyleSheet("color:#ff8a8a;")
            self.msg.setText(str(e))

    # ----- actions -------------------------------------------------------------------------------
    def start(self) -> None:
        if self.worker:
            return
        self.worker = RecognitionWorker(self.cfg, self.replay_clips)
        w = self.worker
        w.frame_ready.connect(self.cam_panel.show_frame)
        w.status.connect(self._on_status)
        w.pipeline_event.connect(self._on_event)
        w.message.connect(self._on_message)
        w.stopped.connect(self._on_stopped)
        w.start()
        self._set_running(True)
        self.cam_panel.cam_status.setText("Camera: starting …")

    def stop(self) -> None:
        if self.worker:
            self.worker.stop(); self.worker.wait(4000)
            self.worker = None
        self._set_running(False)
        self.cam_panel.clear(); self.cam_panel.cam_status.setText("Camera: off")
        self.v["state"].setText("—"); self.v["fps"].setText("—"); self.v["detect"].setText("—")

    def _on_stopped(self) -> None:
        if self.worker and not self.worker.isRunning():
            self.worker = None
            self._set_running(False)
            self.cam_panel.cam_status.setText("Camera: off")

    def _pause(self, p: bool) -> None:
        if self.worker:
            self.worker.paused = p
            self._set_running(True, paused=p)

    def clear(self) -> None:
        self.subs.clear(); self.sub_panel.clear(); self.speaker.stop(); self._final_shown = False
        for k in ("last", "cands", "seq", "detect"):
            self.v[k].setText("—")
        self.bar.setValue(0)
        if self.worker:
            self.worker.request_reset()

    def finish_sentence(self) -> None:
        if self.worker:
            self.worker.request_flush()

    def undo_word(self) -> None:
        if self.worker:
            self.worker.request_undo()

    def _pick_candidate(self, gloss: str) -> None:
        self.sub_panel.set_candidates([])
        if self.worker and gloss:
            self.worker.request_manual(gloss)

    # ----- speech / floating bar ------------------------------------------------------------------
    def cycle_speak(self) -> None:
        self.cfg.speak_mode = SPEAK_MODES[(SPEAK_MODES.index(self.cfg.speak_mode) + 1) % 3]
        save_settings(self.cfg)
        self._update_speak_button()
        if self.cfg.speak_mode != "off":
            self.speaker.speak("Speech on")

    def _update_speak_button(self) -> None:
        self.b_speak.setText(f"🔊  Speak: {self.cfg.speak_mode}")
        if not self.speaker.available():
            self.b_speak.setEnabled(False); self.b_speak.setToolTip("No text-to-speech voice found on this computer")

    def _set_overlay(self, on: bool) -> None:
        self.cfg.overlay_on = on
        if on:
            self.overlay.show_text(self.subs.live_text or "Floating subtitles ready", 4000)
        else:
            self.overlay.hide()

    def _show_sub(self, text: str, hint: str = "") -> None:
        self.sub_panel.set_live(text, hint)
        if self.cfg.overlay_on:
            self.overlay.show_text(text)

    # ----- teach / history / settings ------------------------------------------------------------------
    def open_teach(self) -> None:
        def get_custom():
            if self.worker and self.worker.rec:
                return self.worker.rec.custom
            try:
                r = SignRecognizer(); self._tmp_rec = r; return r.custom       # camera off: can still manage the list
            except ModelUnavailable:
                return None
        if self.teach is None:
            self.teach = TeachDialog(get_custom, lambda: self.worker is not None, self)
        self.teach.show(); self.teach.raise_()

    def save_history(self) -> None:
        if not self.subs.history:
            QMessageBox.information(self, "Save", "There is no translation history yet."); return
        path, _ = QFileDialog.getSaveFileName(self, "Save translation history", "translation_history.txt",
                                              "Text (*.txt);;JSON (*.json)")
        if path:
            try:
                self.subs.save(path)
            except OSError as e:
                QMessageBox.warning(self, "Save", f"Could not save: {e}")

    def open_settings(self) -> None:
        if SettingsDialog(self.cfg, self).exec():
            self.translator = TranslationService(self.cfg)
            self._update_speak_button()
            self.msg.setText("Settings saved. Camera/tracking changes apply on next Start.")

    # ----- worker signals ----------------------------------------------------------------------
    def _on_message(self, text: str, is_error: bool) -> None:
        self.msg.setText(text)
        self.msg.setStyleSheet("color:#ff8a8a;" if is_error else "color:#7f93b8;")
        if "Camera ready" in text:
            self.cam_panel.cam_status.setText("Camera: live")

    def _on_status(self, s: dict) -> None:
        self.v["state"].setText(STATE_TEXT.get(s["state"], s["state"]))
        self.v["fps"].setText(f"{s['fps']:.1f}")
        if s["state"] != "signing":
            self.v["detect"].setText("—")

    def _update_live(self, glosses: list, hint: str) -> None:
        self.subs.set_live(glosses, self.translator.baseline_text(glosses) if glosses else "")
        self.v["seq"].setText(" → ".join(glosses) if glosses else "—")
        self._show_sub(self.subs.live_text, hint)

    def _on_event(self, e: Event) -> None:
        if e.kind == "provisional":
            p = e.pred
            self.v["detect"].setText(f"{p.gloss}  ({p.conf:.0%}) – sign not finished")
            if p.conf >= 0.7 and not self.subs.live_text.startswith(p.gloss):
                self.sub_panel.sub.setText(f"hearing “{p.gloss}” …")
        elif e.kind == "live":
            self._update_live(e.glosses or [], "removed last word" if e.glosses is not None else "")
        elif e.kind == "sign":
            if self.teach is not None and self.teach.recording and e.raw is not None:
                self.teach.on_segment(e.raw)                     # recording a taught sign – do not translate it
                return
            p = e.pred
            label = {"recognized": "✔ recognized", "uncertain": "? uncertain – not added",
                     "unknown": "✖ unknown / outside vocabulary"}[e.status]
            if p.source == "custom":
                label = "✔ your taught sign"
            elif p.source == "manual":
                label = "✔ chosen by you"
            if e.duplicate:
                label += " (duplicate merged)"
            self.v["last"].setText(f"{p.gloss}  ·  {p.conf:.0%}\n{label}")
            self.bar.setValue(int(p.conf * 100))
            self.v["cands"].setText("\n".join(f"{g}  {c:.0%}" for g, c in p.top[:3]))
            self.v["detect"].setText("—")
            self.sub_panel.set_candidates([])
            if e.appended:
                if self._final_shown:
                    self.subs.set_live([], ""); self._final_shown = False
                self._update_live(self.subs.live_glosses + [p.gloss], "listening …")
                if self.cfg.speak_mode == "word":
                    self.speaker.speak(self.translator.baseline.word(p.gloss))
            elif e.status != "recognized":
                self._show_sub(self.subs.live_text, f"unsure about “{p.gloss}” ({p.conf:.0%}) – tap a suggestion or repeat")
                if e.status == "uncertain":
                    self.sub_panel.set_candidates([g for g, _ in p.top[:3]])
                    self._chip_timer.start(7000)
        elif e.kind == "sentence" and e.sentence:
            s = e.sentence
            self.sub_panel.set_candidates([])
            self.sub_panel.sub.setText("translating …")
            fut = self.pool.submit(self.translator.translate, s.glosses)
            fut.add_done_callback(lambda f, s=s: self.bridge.translated.emit(s, f.result()))

    def _on_translated(self, s, res) -> None:
        item = self.subs.commit(s.glosses, s.confs, res.text, res.source, res.note)
        self._show_sub(res.text, f"{res.source}" + (f" – {res.note}" if res.note else ""))
        self.sub_panel.add_history(f"[{item.time}] {res.text}")
        self.v["seq"].setText("—")
        self._final_shown = True
        if self.cfg.speak_mode == "sentence":
            self.speaker.speak(res.text)

    def closeEvent(self, ev) -> None:  # noqa: N802
        if self.worker:
            self.worker.stop(); self.worker.wait(4000)
        self.speaker.stop(); self.overlay.hide()
        self.pool.shutdown(wait=False, cancel_futures=True)
        ev.accept()
