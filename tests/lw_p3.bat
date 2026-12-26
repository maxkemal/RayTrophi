@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "R=%~dp0..\RayTrophiStudio"
set "S=%R%\source"
set "OUT=%TEMP%\rt_lw_p3"
if not exist "%OUT%" mkdir "%OUT%"
cl /nologo /std:c++20 /MP3 /O2 /EHsc /MD /DNOMINMAX /utf-8 /I"%S%\include" /I"%S%\src" /I"%R%\external" /I"%R%\external\imgui" /I"%R%\..\vcpkg\installed\x64-windows\include" /Fo"%OUT%\\" /Fe"%OUT%\test.exe" "%~dp0lw_p3.cpp" "%S%\src\Vegetation\ScatterAttractors.cpp" "%S%\src\Math\Vec3.cpp"  || exit /b 1
"%OUT%\test.exe"
