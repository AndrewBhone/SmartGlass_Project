from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel,
                             QLineEdit, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QApplication)

from config import Settings, save_settings
from translation.translation_service import TranslationService


class SettingsDialog(QDialog):
    def __init__(self, cfg: Settings, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.setWindowTitle("Settings")
        self.setMinimumWidth(520)
        f = QFormLayout()
        self.cam = QSpinBox(); self.cam.setRange(0, 9); self.cam.setValue(cfg.camera_index)
        self.landmarks = QCheckBox("Show hand / body landmarks"); self.landmarks.setChecked(cfg.show_landmarks)
        self.mirror = QCheckBox("Mirror preview (selfie view)"); self.mirror.setChecked(cfg.mirror_preview)
        self.conf = QDoubleSpinBox(); self.conf.setRange(0.2, 0.99); self.conf.setSingleStep(0.05); self.conf.setValue(cfg.accept_conf)
        self.timeout = QDoubleSpinBox(); self.timeout.setRange(1.0, 10.0); self.timeout.setSingleStep(0.5); self.timeout.setValue(cfg.sentence_timeout_s)
        self.gap = QDoubleSpinBox(); self.gap.setRange(0.2, 1.5); self.gap.setSingleStep(0.05); self.gap.setValue(cfg.end_gap_s)
        self.speak = QComboBox(); self.speak.addItems(["off", "sentence", "word"])
        self.speak.setCurrentText(cfg.speak_mode)
        self.lite = QCheckBox("Automatically lighten tracking on slow computers"); self.lite.setChecked(cfg.auto_lite)
        f.addRow("Camera index", self.cam)
        f.addRow("Speak subtitles aloud", self.speak); f.addRow("", self.lite)
        f.addRow("", self.landmarks); f.addRow("", self.mirror)
        f.addRow("Accept sign at confidence ≥", self.conf)
        f.addRow("Pause between signs (s)", self.gap)
        f.addRow("Sentence ends after silence (s)", self.timeout)

        self.use_g = QCheckBox("Use Gemini to polish the English (sends sign NAMES only)")
        self.use_g.setChecked(cfg.use_gemini)
        self.key = QLineEdit(cfg.api_key()); self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText("or set the GEMINI_API_KEY environment variable")
        self.remember = QCheckBox("Remember key on this PC (plain text file – off is safer)"); self.remember.setChecked(cfg.remember_key)
        self.model = QLineEdit(cfg.gemini_model)
        self.ctx = QCheckBox("Also send my previous sentence as context"); self.ctx.setChecked(cfg.send_prev_context)
        lst = QPushButton("List models available to my key"); lst.clicked.connect(self._list)
        f.addRow(self.use_g); f.addRow("Gemini API key", self.key); f.addRow("", self.remember)
        f.addRow("Gemini model", self.model); f.addRow(self.ctx); f.addRow(lst)
        note = QLabel("Privacy: video and landmarks never leave this computer. With Gemini off, "
                      "everything works offline. With it on, only the recognised sign names "
                      "(text) are sent when a sentence finishes.")
        note.setWordWrap(True); note.setStyleSheet("color:#7f93b8;")
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._save); bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self); lay.addLayout(f); lay.addWidget(note); lay.addWidget(bb)

    def _list(self):
        key = self.key.text().strip()
        if not key:
            QMessageBox.information(self, "Gemini", "Enter an API key first."); return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            names = TranslationService.list_models(key)
            QMessageBox.information(self, "Models for generateContent", "\n".join(names[:60]) or "None returned.")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Gemini", f"Could not list models: {e}")
        finally:
            QApplication.restoreOverrideCursor()

    def _save(self):
        c = self.cfg
        c.camera_index = self.cam.value(); c.show_landmarks = self.landmarks.isChecked()
        c.mirror_preview = self.mirror.isChecked(); c.accept_conf = self.conf.value()
        c.sentence_timeout_s = self.timeout.value(); c.end_gap_s = self.gap.value()
        c.use_gemini = self.use_g.isChecked(); c.gemini_api_key = self.key.text().strip()
        c.remember_key = self.remember.isChecked(); c.gemini_model = self.model.text().strip() or c.gemini_model
        c.send_prev_context = self.ctx.isChecked()
        c.speak_mode = self.speak.currentText(); c.auto_lite = self.lite.isChecked()
        save_settings(c)
        self.accept()
