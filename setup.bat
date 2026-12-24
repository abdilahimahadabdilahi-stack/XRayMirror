@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>&1
if errorlevel 1 (
    echo Python 3.10-3.14 is required. Install it from https://www.python.org/downloads/
    exit /b 1
)

if not exist ".venv" (
    echo Creating virtual environment...
    py -3.14 -m venv .venv 2>nul || py -3 -m venv .venv
    if errorlevel 1 exit /b 1
)

echo Installing dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

echo.
echo Setup complete. Run run_app.bat to start X-Ray Mirror.
endlocal
