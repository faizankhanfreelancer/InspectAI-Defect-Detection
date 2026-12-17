@echo off
setlocal
pushd "%~dp0"
if not exist "frontend\dist\index.html" (
  echo Run scripts\setup-windows.cmd to install dependencies and build InspectAI.
  popd
  exit /b 1
)
echo InspectAI: http://127.0.0.1:8000/
call scripts\start-backend.cmd
set "INSPECTAI_EXIT=%errorlevel%"
popd
exit /b %INSPECTAI_EXIT%
