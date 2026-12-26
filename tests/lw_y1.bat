@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "RT=%~dp0..\RayTrophiStudio"
set "OBJ=%RT%\x64\Release"
set "OUT=%TEMP%\lw_y1"
if not exist "%OUT%" mkdir "%OUT%"
set "INC=%RT%\source\src\Core"
if not "%~1"=="" set "INC=%~1"
cl /nologo /std:c++20 /O2 /DNOMINMAX /DNDEBUG /EHsc /MD /I"%INC%" /I"%RT%\source\include" /I"%RT%\source\src" /I"%RT%\external" /Fo"%OUT%\test.obj" /Fe"%OUT%\test.exe" "%~dp0lw_y1.cpp" "%OBJ%\JoltWorld.obj" "%OBJ%\Jolt\*.obj" "%OBJ%\Vec3.obj" "%OBJ%\Matrix4x4.obj" "%OBJ%\PerfProfile.obj" "%OBJ%\RtPch.obj" /link /LTCG /OPT:REF || exit /b 1
"%OUT%\test.exe"
