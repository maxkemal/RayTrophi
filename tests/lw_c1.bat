@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "RT=%~dp0..\RayTrophiStudio"
set "OBJ=%RT%\x64\Release"
set "OUT=%TEMP%\lw_c1"
if not exist "%OUT%" mkdir "%OUT%"
set "INC=%RT%\source\src\LiveWorld"
if not "%~1"=="" set "INC=%~1"
cl /nologo /std:c++20 /O2 /DNOMINMAX /DNDEBUG /EHsc /MD /I"%RT%\source\src\LiveWorld" /I"%RT%\source\include" /I"%RT%\source\src" /I"%RT%\external" /Fo"%OUT%\\" /Fe"%OUT%\test.exe" "%~dp0lw_c1.cpp" "%INC%\AnimalBodies.cpp" "%OBJ%\JoltWorld.obj" "%OBJ%\Jolt\*.obj" "%OBJ%\Vec3.obj" "%OBJ%\Matrix4x4.obj" "%OBJ%\PerfProfile.obj" "%OBJ%\RtPch.obj" /link /LTCG /OPT:REF || exit /b 1
"%OUT%\test.exe"
