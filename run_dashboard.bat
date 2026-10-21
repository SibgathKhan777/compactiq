@echo off
REM Starts the web dashboard. Open http://localhost:5050 in your browser.
set PYTHONUTF8=1
if not exist venv\Scripts\activate.bat (
  echo Run setup_windows.bat first.
  exit /b 1
)
call venv\Scripts\activate.bat
echo.
echo Starting CompactIQ dashboard... first start takes ~15 seconds.
echo When you see "Running on http://127.0.0.1:5050", open: http://localhost:5050
echo Press Ctrl+C to stop.
echo.
python app.py
