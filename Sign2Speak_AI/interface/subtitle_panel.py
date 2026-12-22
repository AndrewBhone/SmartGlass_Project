from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QListWidget, QPushButton, QVBoxLayout


class SubtitlePanel(QFrame):
    candidate_chosen = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("glass")
        lay = QVBoxLayout(self)
        t = QLabel("LIVE ENGLISH SUBTITLES"); t.setObjectName("title")
        self.live = QLabel("…"); self.live.setWordWrap(True)
        self.live.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.live.setMinimumHeight(70)
        self.live.setStyleSheet("font-size: 36px; font-weight: 700; color: #ffffff;")
        self.sub = QLabel(""); self.sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sub.setStyleSheet("font-size: 13px; color: #7f93b8;")
        self.chips = QHBoxLayout(); self.chip_label = QLabel("Did you mean:"); self.chip_label.setObjectName("title")
        self.chip_label.hide(); self.chips.addStretch(1); self.chips.addWidget(self.chip_label)
        self._chip_btns = []
        for _ in range(3):
            b = QPushButton(); b.setFocusPolicy(Qt.FocusPolicy.NoFocus); b.hide()
            b.clicked.connect(lambda _=False, b=b: self.candidate_chosen.emit(b.text()))
            self.chips.addWidget(b); self._chip_btns.append(b)
        self.chips.addStretch(1)
        self.history = QListWidget(); self.history.setMaximumHeight(64)
        lay.addWidget(t); lay.addWidget(self.live); lay.addWidget(self.sub); lay.addLayout(self.chips); lay.addWidget(self.history)

    def set_live(self, text: str, hint: str = "") -> None:
        self.live.setText(text or "…")
        self.sub.setText(hint)

    def set_candidates(self, names: list) -> None:
        for b, n in zip(self._chip_btns, list(names) + [None] * 3):
            b.setText(n or ""); b.setVisible(bool(n))
        self.chip_label.setVisible(bool(names))

    def add_history(self, line: str) -> None:
        self.history.addItem(line)
        self.history.scrollToBottom()

    def clear(self) -> None:
        self.history.clear(); self.set_live("", ""); self.set_candidates([])
