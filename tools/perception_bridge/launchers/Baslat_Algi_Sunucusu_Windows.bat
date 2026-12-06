@echo off
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
set "PYTHON_EXE="
set "CLI_PY="
set "MODEL_PATH="

if exist "%SCRIPT_DIR%..\python\python.exe" (
    set "PYTHON_EXE=%SCRIPT_DIR%..\python\python.exe"
) else if exist "%SCRIPT_DIR%..\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%SCRIPT_DIR%..\.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

if exist "%SCRIPT_DIR%..\bridge\multisensor\cli.py" (
    set "CLI_PY=%SCRIPT_DIR%..\bridge\multisensor\cli.py"
) else if exist "%SCRIPT_DIR%..\multisensor\cli.py" (
    set "CLI_PY=%SCRIPT_DIR%..\multisensor\cli.py"
)

if exist "%SCRIPT_DIR%..\models\pose_landmarker.task" (
    set "MODEL_PATH=%SCRIPT_DIR%..\models\pose_landmarker.task"
) else if exist "%SCRIPT_DIR%..\..\perception_bridge\models\pose_landmarker.task" (
    set "MODEL_PATH=%SCRIPT_DIR%..\..\perception_bridge\models\pose_landmarker.task"
)

if "%CLI_PY%"=="" (
    echo [ERROR] Could not locate multisensor\cli.py relative to "%SCRIPT_DIR%".
    pause
    exit /b 1
)

echo ============================================================================
echo RayTrophi Perception Server (Windows)
echo ============================================================================
echo Python : %PYTHON_EXE%
echo CLI    : %CLI_PY%
if not "%MODEL_PATH%"=="" (
    echo Model  : %MODEL_PATH%
) else (
    echo Model  : [not auto-detected; pass --model if running live hardware mode]
)
echo Privacy: Local-LAN-only / no-recording defaults (memory-only frames)
echo ============================================================================
echo.

if "%~1"=="" goto :run_defaults

set "MODEL_ARG="
if not "%MODEL_PATH%"=="" (
    set "MODEL_ARG=--model "%MODEL_PATH%""
)
"%PYTHON_EXE%" "%CLI_PY%" server %MODEL_ARG% %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [ERROR] Perception server exited with code %RC%.
    pause
)
exit /b %RC%

:run_defaults
set "DEFAULT_RIG=%SCRIPT_DIR%room_rig.v1.json"
if not exist "%DEFAULT_RIG%" (
    echo [ERROR] Default rig file not found: "%DEFAULT_RIG%"
    echo.
    echo To create a default single/multi-camera rig file next to this launcher, run:
    echo   "%PYTHON_EXE%" "%CLI_PY%" calibrate --init-default --cameras 1 --kinds rgb --output "%DEFAULT_RIG%"
    echo.
    echo Or pass your own rig path and camera options directly:
    echo   %~nx0 --rig "C:\path\to\room_rig.v1.json" --driver opencv --sources 0
    echo.
    pause
    exit /b 2
)

if "%MODEL_PATH%"=="" (
    echo [ERROR] pose_landmarker.task was not found. Pass --model explicitly or place it in models\pose_landmarker.task.
    pause
    exit /b 2
)

echo Web UI : http://127.0.0.1:9710
echo Rig    : %DEFAULT_RIG%
echo.
"%PYTHON_EXE%" "%CLI_PY%" server --rig "%DEFAULT_RIG%" --driver opencv --sources 0 --model "%MODEL_PATH%" --host 127.0.0.1 --control-port 9700 --card-port 9701 --web-port 9710
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [ERROR] Perception server exited with code %RC%.
    pause
)
exit /b %RC%
