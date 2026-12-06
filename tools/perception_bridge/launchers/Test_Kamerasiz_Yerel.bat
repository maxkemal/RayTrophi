@echo off
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
set "PYTHON_EXE="
set "CLI_PY="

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

if "%CLI_PY%"=="" (
    echo [ERROR] Could not locate multisensor\cli.py relative to "%SCRIPT_DIR%".
    pause
    exit /b 1
)

echo ============================================================================
echo RayTrophi Perception - Kamerasiz Yerel Synthetic Test
echo ============================================================================
echo Python : %PYTHON_EXE%
echo CLI    : %CLI_PY%
echo Web UI : http://127.0.0.1:9710
echo Privacy: Local-only (127.0.0.1) - no disk recording (memory-only frames)
echo.
echo [INFO] Starting synthetic 2-camera server (rgbd,rgb, 4 synthetic children)...
echo [WARN] RayTrophiPlayer.exe should be running so the local relay can connect
echo        to the Windows Named Pipe (\\.\pipe\RayTrophiPlayer).
echo ============================================================================
echo.

start "RayTrophi Synthetic Perception Server" "%PYTHON_EXE%" "%CLI_PY%" server --synthetic --cameras 2 --kinds rgbd,rgb --children 4 --host 127.0.0.1 --control-port 9700 --card-port 9701 --web-port 9710

timeout /t 2 /nobreak >nul

echo [INFO] Starting local Player relay (card mode)... Press Ctrl+C to stop relay.
"%PYTHON_EXE%" "%CLI_PY%" relay --server-host 127.0.0.1 --control-port 9700 --representation card --want-card
set "RC=%ERRORLEVEL%"

if not "%RC%"=="0" (
    echo.
    echo [ERROR] Relay exited with code %RC%. Ensure RayTrophiPlayer.exe is running.
    pause
)

exit /b %RC%
