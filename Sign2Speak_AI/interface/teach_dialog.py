"""Teach the app your own signs (e.g. "Hello", "Thank you") by recording a few examples."""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox,
                             QPushButton, QVBoxLayout)

from app.custom_signs import CustomSigns


class TeachDialog(QDialog):
    def __init__(self, get_custom: Callable[[], Optional[CustomSigns]], camera_running: Callable[[], bool], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Teach a sign")
        self.setMinimumWidth(480)
        self.get_custom, self.camera_running = get_custom, camera_running
        self.pending: list[np.ndarray] = []
        self.recording = False
        lay = QVBoxLayout(self)
        intro = QLabel("1. Type what the sign means (what should appear in the subtitles).\n"
                       "2. Press “Record example”, then make the sign. Repeat at least 5 times – vary "
                       "distance, speed and position slightly.\n3. Press “Save sign”.\n"
                       "Recordings are landmarks only (no video) and stay on this PC. Have the sign shown by "
                       "someone who knows the correct Thai Sign Language form.")
        intro.setWordWrap(True); intro.setStyleSheet("color:#aab8d6;")
        self.name = QLineEdit(); self.name.setPlaceholderText("e.g. Hello")
        self.info = QLabel("Examples recorded: 0"); self.info.setObjectName("value")
        self.btn_rec = QPushButton("●  Record example"); self.btn_rec.clicked.connect(self._toggle)
        self.btn_undo = QPushButton("Remove last example"); self.btn_undo.clicked.connect(self._remove_last)
        self.btn_save = QPushButton("Save sign"); self.btn_save.setObjectName("primary"); self.btn_save.clicked.connect(self._save)
        row = QHBoxLayout(); [row.addWidget(b) for b in (self.btn_rec, self.btn_undo, self.btn_save)]
        self.saved = QListWidget(); self.saved.setMaximumHeight(130)
        self.btn_del = QPushButton("Delete selected taught sign"); self.btn_del.setObjectName("danger"); self.btn_del.clicked.connect(self._delete)
        for w in (intro, self.name, self.info): lay.addWidget(w)
        lay.addLayout(row); lay.addWidget(QLabel("Taught signs:")); lay.addWidget(self.saved); lay.addWidget(self.btn_del)
        self._refresh()

    def _refresh(self) -> None:
        self.saved.clear()
        c = self.get_custom()
        if c:
            for n in c.names:
                ok = "" if c.count(n) >= c.MIN_EXAMPLES else "  (needs ≥3 examples)"
                self.saved.addItem(f"{n}  –  {c.count(n)} examples{ok}")

    def _toggle(self) -> None:
        if not self.camera_running():
            QMessageBox.information(self, "Teach a sign", "Start the camera first (main window → Start Camera)."); return
        self.recording = not self.recording
        self.btn_rec.setText("■  Stop recording" if self.recording else "●  Record example")
        self.info.setText(f"Examples recorded: {len(self.pending)}" + ("   – sign now …" if self.recording else ""))

    def on_segment(self, raw: np.ndarray) -> None:
        """Called by the main window with each detected sign while recording."""
        self.pending.append(np.asarray(raw, np.float32))
        self.info.setText(f"Examples recorded: {len(self.pending)}   – sign again, or Save when ≥5")

    def _remove_last(self) -> None:
        if self.pending:
            self.pending.pop(); self.info.setText(f"Examples recorded: {len(self.pending)}")

    def _save(self) -> None:
        name, c = self.name.text().strip(), self.get_custom()
        if c is None:
            QMessageBox.warning(self, "Teach a sign", "The recognition model is not loaded."); return
        if not name:
            QMessageBox.information(self, "Teach a sign", "Type the meaning of the sign first."); return
        if len(self.pending) < c.MIN_EXAMPLES:
            QMessageBox.information(self, "Teach a sign", f"Record at least {c.MIN_EXAMPLES} examples (5+ is better)."); return
        c.add(name, self.pending); c.save()
        self.pending = []; self.recording = False
        self.btn_rec.setText("●  Record example"); self.info.setText(f"Saved “{name}”. Try signing it!")
        self._refresh()

    def _delete(self) -> None:
        it, c = self.saved.currentItem(), self.get_custom()
        if it and c:
            c.remove(it.text().split("  –  ")[0]); c.save(); self._refresh()

    def closeEvent(self, e):  # noqa: N802
        self.recording = False
        super().closeEvent(e)
