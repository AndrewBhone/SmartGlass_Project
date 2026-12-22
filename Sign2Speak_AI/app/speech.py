"""Speak the English subtitles aloud with the computer's own voice (no extra packages, offline).

Windows: built-in System.Speech via PowerShell. macOS: `say`. Linux: spd-say / espeak if installed.
The text is passed through an environment variable (never spliced into a command line).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from typing import Optional

PS_SCRIPT = ("Add-Type -AssemblyName System.Speech; "
             "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
             "$s.Rate = 1; $s.Speak($env:S2S_TEXT)")


class Speaker:
    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    def _command(self, text: str):
        if sys.platform == "win32":
            return ["powershell", "-NoProfile", "-NonInteractive", "-Command", PS_SCRIPT], {"S2S_TEXT": text}
        if sys.platform == "darwin":
            return ["say", text], {}
        for exe in ("spd-say", "espeak"):
            if shutil.which(exe):
                return [exe, text], {}
        return None, {}

    def available(self) -> bool:
        return self._command("x")[0] is not None

    def speak(self, text: str, interrupt: bool = True) -> bool:
        text = (text or "").strip()
        if not text:
            return False
        cmd, extra = self._command(text)
        if cmd is None:
            return False
        with self._lock:
            if interrupt:
                self.stop()
            try:
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
                self._proc = subprocess.Popen(cmd, env={**os.environ, **extra}, creationflags=flags,
                                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
            except Exception:  # noqa: BLE001
                self._proc = None
                return False

    def stop(self) -> None:
        p, self._proc = self._proc, None
        if p and p.poll() is None:
            try:
                p.terminate()
            except Exception:  # noqa: BLE001
                pass
