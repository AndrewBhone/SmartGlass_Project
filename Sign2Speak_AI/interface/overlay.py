"""Floating, always-on-top subtitle bar (the closest thing to the glasses display on a laptop)."""
from PyQt6.QtCore import QPoint, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget


class SubtitleOverlay(QWidget):
    closed = pyqtSignal()

    def __init__(self):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.label = QLabel("")
        self.label.setWordWrap(True)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setStyleSheet("color:#ffffff; font-size:36px; font-weight:700; font-family:'Segoe UI';")
        lay = QVBoxLayout(self); lay.setContentsMargins(26, 14, 26, 14); lay.addWidget(self.label)
        self._drag: QPoint | None = None
        self._hide = QTimer(self); self._hide.setSingleShot(True); self._hide.timeout.connect(self.hide)
        self.setToolTip("Drag to move · double-click to hide")
        self._place()

    def _place(self) -> None:
        g = QApplication.primaryScreen().availableGeometry()
        w = int(g.width() * 0.7)
        self.setFixedWidth(w)
        self.move(g.x() + (g.width() - w) // 2, g.y() + g.height() - 190)

    def show_text(self, text: str, linger_ms: int = 9000) -> None:
        text = (text or "").strip()
        if not text or text == "…":
            return
        self.label.setText(text)
        self.adjustSize()
        if not self.isVisible():
            self.show()
        self._hide.start(linger_ms)

    def paintEvent(self, _):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(8, 12, 22, 215)); p.setPen(QColor(140, 180, 255, 120))
        p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 22, 22)

    def mousePressEvent(self, e):  # noqa: N802
        self._drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e):  # noqa: N802
        if self._drag is not None:
            self.move(e.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, _):  # noqa: N802
        self._drag = None

    def mouseDoubleClickEvent(self, _):  # noqa: N802
        self.hide(); self.closed.emit()
