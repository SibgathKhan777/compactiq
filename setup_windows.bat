@echo off
REM One-time setup: creates a virtual environment and installs dependencies.
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.10-3.13 from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" in the installer, then run this again.
  exit /b 1
)
echo Creating virtual environment...
python -m venv venv
if errorlevel 1 exit /b 1
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Install failed. Most common cause: Python 3.14+ - use Python 3.10-3.13.
  exit /b 1
)
echo.
echo Setup complete. Next: run_dashboard.bat  (web UI)  or  run_cli.bat  (interactive checker)
