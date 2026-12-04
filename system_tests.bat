@echo off
setlocal
cd /d "%~dp0"
title System tests and evaluation (work packages 4, 5 and 7)
set "PY=%~dp0.venv\Scripts\python.exe"
set "LOG=%~dp0app_log.txt"

if not exist "%PY%" (
    echo Python environment not found: %PY%
    pause
    goto done
)

rem Direct choice: system_tests.bat 7  (no menu)
if not "%~1"=="" (
    set "CHOICE_NO=%~1"
    goto run
)

:menu
cls
echo ==========================================================
echo   SYSTEM TESTS AND EVALUATION (WORK PACKAGES 4, 5 AND 7)
echo ==========================================================
echo.
echo   1  Controlled head drop test (camera, privacy mode, 10 trials)
echo   2  Build the measurement cache of all YawDD videos (once, takes a while)
echo   3  Download the YawDD+ labels (76 MB, from the authors)
echo   4  Convert the YawDD+ labels (after option 3)
echo   5  Evaluate yawn detection against YawDD+ (precision, recall, F1)
echo   6  Search the yawn thresholds with cross-validation
echo   7  False alarm rate of the complete system (normal driving videos)
echo   8  PERCLOS on UTA-RLDD (alert / drowsy videos)
echo   9  Performance report (tables and charts in docs)
echo   A  Head angle check against a phone inclinometer (about 5 minutes)
echo   B  Integration test of the application on 14 videos (WP7, about 25 minutes)
echo   C  Integration test on 14 videos and 30 s of camera (sit in front of the camera at the end)
echo   Q  Quit
echo.
echo   Head test: nod your head forward at the HIGH beep, hold it until the LOW beep. No image is saved.
echo   Options 5-9 need option 2 (and 3 + 4 for options 5 and 6) to be done first.
echo.
choice /c 123456789ABCQ /n /m "Choice: "
if errorlevel 13 goto done
set "CHOICE_NO=%errorlevel%"

:run
set "COMMAND="
if "%CHOICE_NO%"=="1" set "COMMAND=tools\head_test.py"
if "%CHOICE_NO%"=="2" set "COMMAND=tools\build_series_cache.py"
if "%CHOICE_NO%"=="3" set "COMMAND=tools\yawddplus.py download"
if "%CHOICE_NO%"=="4" set "COMMAND=tools\yawddplus.py convert"
if "%CHOICE_NO%"=="5" set "COMMAND=tools\evaluate_yawns_plus.py"
if "%CHOICE_NO%"=="6" set "COMMAND=tools\tune_yawn.py"
if "%CHOICE_NO%"=="7" set "COMMAND=tools\evaluate_system.py"
if "%CHOICE_NO%"=="8" set "COMMAND=tools\perclos_uta.py"
if "%CHOICE_NO%"=="9" set "COMMAND=tools\performance_report.py"
if "%CHOICE_NO%"=="10" set "COMMAND=tools\head_angle_check.py"
if "%CHOICE_NO%"=="11" set "COMMAND=tools\integration_test.py"
if "%CHOICE_NO%"=="12" set "COMMAND=tools\integration_test.py --camera 0 --camera-seconds 30"

if not defined COMMAND (
    echo Invalid choice: %CHOICE_NO%
    pause
    goto done
)
if defined SYSTEM_DRY_RUN (
    echo [DRY RUN] python %COMMAND%
    goto done
)
"%PY%" %COMMAND% 2>>"%LOG%"
echo.
pause
if not "%~1"=="" goto done
goto menu

:done
endlocal
