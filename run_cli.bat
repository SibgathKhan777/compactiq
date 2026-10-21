@echo off
REM Interactive checker: shows your system, then asks for a project folder or GitHub repo.
set PYTHONUTF8=1
if not exist venv\Scripts\activate.bat (
  echo Run setup_windows.bat first.
  exit /b 1
)
call venv\Scripts\activate.bat
python compactiq %*
