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

set "SERVER_HOST=%~1"
if "%SERVER_HOST%"=="" set "SERVER_HOST=127.0.0.1"

set "REPRESENTATION=%~2"
if "%REPRESENTATION%"=="" set "REPRESENTATION=card"

set "CARD_FLAG="
if /I "%REPRESENTATION%"=="card" set "CARD_FLAG=--want-card"
if /I "%REPRESENTATION%"=="hybrid" set "CARD_FLAG=--want-card"

echo ============================================================================
echo RayTrophi Player Perception Relay (Windows)
echo ============================================================================
echo Python         : %PYTHON_EXE%
echo CLI            : %CLI_PY%
echo Server Host    : %SERVER_HOST%:9700
echo Representation : %REPRESENTATION%
echo Privacy        : Local-LAN-only / no-recording defaults
echo [INFO] Ensure RayTrophiPlayer.exe is running for Named Pipe delivery.
echo ============================================================================
echo.

"%PYTHON_EXE%" "%CLI_PY%" relay --server-host "%SERVER_HOST%" --control-port 9700 --representation "%REPRESENTATION%" %CARD_FLAG%
set "RC=%ERRORLEVEL%"

if not "%RC%"=="0" (
    echo.
    echo [ERROR] Player relay exited with code %RC%. Ensure RayTrophiPlayer.exe and the perception server are running.
    pause
)

exit /b %RC%
