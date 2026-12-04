@echo off
rem Starts the desktop application (gui.py) without a console window.
setlocal
cd /d "%~dp0"
set "PYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYW%" (
    echo Python environment not found: %PYW%
    echo Follow the setup steps in README.md first.
    pause
    exit /b 1
)
if not defined YAWDD_DIR if not exist "%~dp0data\YawDD" if exist "%~dp0..\YawDD dataset" set "YAWDD_DIR=%~dp0..\YawDD dataset"
start "" "%PYW%" gui.py %*
endlocal
