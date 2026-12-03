@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m datacourt gui
) else if exist "..\..\work\.venv\Scripts\python.exe" (
  "..\..\work\.venv\Scripts\python.exe" -m datacourt gui
) else (
  echo First set up DataCourt using the README instructions.
  echo Create .venv here, then install with: .venv\Scripts\python.exe -m pip install -e ".[dev]"
)
pause
