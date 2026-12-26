@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "RT=%~dp0..\RayTrophiStudio"
set "OBJ=%RT%\x64\Release"
set "OUT=%TEMP%\lw_w4_jolt"
if not exist "%OUT%" mkdir "%OUT%"
set "SPAWN=%RT%\source\src\LiveWorld\SceneSpawns.cpp"
if not "%~1"=="" set "SPAWN=%~1"
cl /nologo /I"%RT%\source\src" /std:c++20 /O2 /DNOMINMAX /DNDEBUG /EHsc /MD /I"%RT%\source\include" /I"%RT%\source\src\Physics" /Fo"%OUT%\\" /Fe"%OUT%\test.exe" "%~dp0lw_w4_jolt.cpp" "%SPAWN%" "%RT%\source\src\LiveWorld\SpawnBodies.cpp" "%OBJ%\Vec2.obj" "%OBJ%\JoltWorld.obj" "%OBJ%\Jolt\*.obj" "%OBJ%\Vec3.obj" "%OBJ%\Matrix4x4.obj" "%OBJ%\PerfProfile.obj" "%OBJ%\RtPch.obj" /link /LTCG /OPT:REF || exit /b 1
"%OUT%\test.exe"
