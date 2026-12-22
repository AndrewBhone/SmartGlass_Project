"""Dark, glass-style theme."""
STYLE = """
* { font-family: 'Segoe UI', 'Inter', sans-serif; color: #e8eefc; }
QMainWindow, QDialog, QWidget#root, QScrollArea#scroll { background: #070b14; }
QScrollBar:vertical { background: #0b1120; width: 10px; } QScrollBar::handle:vertical { background: #25324f; border-radius: 5px; }
QFrame#glass { background: rgba(255,255,255,0.045); border: 1px solid rgba(140,180,255,0.22); border-radius: 16px; }
QLabel { background: transparent; }
QLabel#title { font-size: 11px; letter-spacing: 2px; color: #7f93b8; }
QLabel#value { font-size: 13px; font-weight: 600; }
QLabel#video { background: #02040a; border-radius: 12px; color: #55627d; }
QPushButton { background: rgba(120,170,255,0.14); border: 1px solid rgba(140,180,255,0.35);
              border-radius: 10px; padding: 8px 14px; font-weight: 600; }
QPushButton:hover { background: rgba(120,170,255,0.28); }
QPushButton:disabled { color: #4b5873; border-color: rgba(140,180,255,0.12); background: rgba(255,255,255,0.02); }
QPushButton#primary { background: #2f6bff; border: 1px solid #5b8cff; }
QPushButton#primary:disabled { background: #1a2748; }
QPushButton#danger { background: rgba(255,90,90,0.18); border-color: rgba(255,120,120,0.5); }
QProgressBar { background: rgba(255,255,255,0.07); border: none; border-radius: 5px; height: 10px; text-align: center; }
QProgressBar::chunk { background: #4d8dff; border-radius: 5px; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: rgba(255,255,255,0.07); border: 1px solid rgba(140,180,255,0.3);
              border-radius: 8px; padding: 5px; }
QCheckBox { spacing: 8px; }
QListWidget { background: transparent; border: none; }
QListWidget::item { padding: 4px 2px; color: #aab8d6; }
"""
