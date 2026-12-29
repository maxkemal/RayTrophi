@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
if not defined VSCMD_VER (
    call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
)
if /i not "%VSCMD_ARG_TGT_ARCH%"=="x64" (
    echo Run from an x64 Native Tools Command Prompt.
    exit /b 1
)
set "SRC=RayTrophiStudio\source"
set "OUT=%TEMP%\rt_user_muscle_pose_port"
if not exist "%OUT%" mkdir "%OUT%" || exit /b 1
cl /nologo /std:c++20 /O2 /W3 /EHsc /MD /DNOMINMAX /DRT_PCH_SKIP /utf-8 ^
  /I"%SRC%\include" /I"%SRC%\external" /Fo"%OUT%\\" /Fe"%OUT%\muscle_pose_port.exe" ^
  tests\muscle_pose_port.cpp ^
  "%SRC%\src\Animation\MusclePose.cpp" ^
  "%SRC%\src\Animation\BodyCage.cpp" ^
  "%SRC%\src\Animation\RigMotionSolver.cpp" ^
  "%SRC%\src\Animation\BirdPose.cpp" ^
  "%SRC%\src\Animation\BirdBody.cpp" || exit /b 1
python -B scripts\test\check_muscle_pose_port.py --exe "%OUT%\muscle_pose_port.exe"
exit /b %errorlevel%
