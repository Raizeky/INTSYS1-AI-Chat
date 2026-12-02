@echo off
REM ==========================================================
REM  Barangay Assistant - one-click launcher (Windows)
REM  First run: creates .venv and installs the packages.
REM  Every run: starts the web server and opens the browser.
REM ==========================================================
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [setup] Creating virtual environment in .venv ...
    py -3.12 -m venv .venv 2>nul
    if not exist ".venv\Scripts\python.exe" py -3 -m venv .venv 2>nul
    if not exist ".venv\Scripts\python.exe" python -m venv .venv 2>nul
    if not exist ".venv\Scripts\python.exe" (
        echo.
        echo [error] Python was not found. Install Python 3.12 from https://www.python.org/downloads/
        echo         and tick "Add python.exe to PATH" in the installer, then run this file again.
        pause
        exit /b 1
    )
    echo [setup] Installing packages ^(this takes a few minutes the first time^) ...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [error] Package installation failed. Read the message above, fix it, then run this file again.
        rmdir /s /q .venv
        pause
        exit /b 1
    )
)

set BARANGAY_OPEN_BROWSER=1
".venv\Scripts\python.exe" server.py
echo.
echo Server stopped.
pause
