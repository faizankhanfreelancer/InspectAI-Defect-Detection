@echo off
setlocal
pushd "%~dp0..\frontend"
if not exist "node_modules\.bin\vite.cmd" (
  echo Run scripts\setup-windows.cmd first.
  popd
  exit /b 1
)
call npm.cmd run dev
set "INSPECTAI_EXIT=%errorlevel%"
popd
exit /b %INSPECTAI_EXIT%
