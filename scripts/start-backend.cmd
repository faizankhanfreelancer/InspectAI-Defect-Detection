@echo off
setlocal
pushd "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Run scripts\setup-windows.cmd first.
  popd
  exit /b 1
)
set "PYTHONDONTWRITEBYTECODE=1"
echo InspectAI API: http://127.0.0.1:8000/api
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
set "INSPECTAI_EXIT=%errorlevel%"
popd
exit /b %INSPECTAI_EXIT%
