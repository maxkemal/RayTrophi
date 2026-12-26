@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "OUT=%TEMP%\rt_vegetation_visibility"
if not exist "%OUT%" mkdir "%OUT%"
cl /nologo /std:c++20 /W4 /EHsc /O2 /DNOMINMAX /I"%~dp0..\RayTrophiStudio\source\include" /Fo"%OUT%\test.obj" /Fe"%OUT%\test.exe" "%~dp0vegetation_visibility_test.cpp" || exit /b 1
"%OUT%\test.exe"
