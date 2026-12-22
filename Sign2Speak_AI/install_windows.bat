@echo off
REM Creates a virtual environment, installs dependencies and runs the self-check.
cd /d "%~dp0"
py -3.12 -m venv .venv 2>nul || python -m venv .venv
if errorlevel 1 ( echo Python 3.12 not found. Install from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^) & pause & exit /b 1 )
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 ( echo Install failed - see README Troubleshooting. & pause & exit /b 1 )
echo.
echo ===== Self-check (first run downloads ~30 MB of MediaPipe models) =====
python main.py --check
pause
