from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout


class WebcamPanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("glass")
        lay = QVBoxLayout(self)
        t = QLabel("CAMERA  ·  SIGN TRACKING"); t.setObjectName("title")
        self.video = QLabel("Camera is off.\nPress “Start Camera”.")
        self.video.setObjectName("video")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(320, 220)
        self.video.setSizePolicy(self.video.sizePolicy().horizontalPolicy().Ignored, self.video.sizePolicy().verticalPolicy().Ignored)
        self.cam_status = QLabel("Camera: off"); self.cam_status.setObjectName("title")
        lay.addWidget(t); lay.addWidget(self.video, 1); lay.addWidget(self.cam_status)

    def show_frame(self, img: QImage) -> None:
        pm = QPixmap.fromImage(img).scaled(self.video.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation)
        self.video.setPixmap(pm)

    def clear(self, text="Camera is off.\nPress “Start Camera”.") -> None:
        self.video.setPixmap(QPixmap()); self.video.setText(text)
