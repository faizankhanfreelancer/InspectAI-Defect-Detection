@echo off
setlocal
pushd "%~dp0.."
if exist ".venv\Scripts\python.exe" goto dependencies

py -3.13 -c "import sys; print(sys.version)" >nul 2>&1
if errorlevel 1 goto portable
py -3.13 -m venv .venv
if errorlevel 1 goto failed
goto dependencies

:portable
if not exist ".runtime" mkdir ".runtime"
if exist ".runtime\python313\tools\python.exe" goto create_venv
echo Downloading the official portable CPython 3.13.17 package...
curl.exe --fail --location --show-error --output ".runtime\python.nupkg" "https://api.nuget.org/v3-flatcontainer/python/3.13.17/python.3.13.17.nupkg"
if errorlevel 1 goto failed
python -m zipfile -e ".runtime\python.nupkg" ".runtime\python313"
if errorlevel 1 goto failed
:create_venv
".runtime\python313\tools\python.exe" -m venv .venv
if errorlevel 1 goto failed

:dependencies
set "PYTHONDONTWRITEBYTECODE=1"
".venv\Scripts\python.exe" -c "import sys; assert sys.version_info[:2] == (3, 13), 'InspectAI requires Python 3.13'"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu -r backend\requirements-cpu.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r backend\requirements.txt -r backend\requirements-test.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" scripts\verify_model.py
if errorlevel 1 goto failed
pushd frontend
call npm.cmd ci --no-audit --no-fund
if errorlevel 1 (popd & goto failed)
call npm.cmd run build
if errorlevel 1 (popd & goto failed)
popd
popd
exit /b 0

:failed
echo InspectAI setup failed. See the error above.
popd
exit /b 1
