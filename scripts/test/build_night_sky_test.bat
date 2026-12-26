@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROOT=%~dp0..\..
set SRC=%ROOT%\RayTrophiStudio\source
set OUT=%TEMP%\rt_night_sky_test
if not exist "%OUT%" mkdir "%OUT%"
set FLAGS=/nologo /std:c++20 /W4 /O2 /EHsc /MD /DNOMINMAX /I"%SRC%\include"

cl %FLAGS% /Fo"%OUT%\\" /Fe"%OUT%\night_sky_test.exe" ^
  "%ROOT%\tests\night_sky_test.cpp" ^
  "%SRC%\src\Atmosphere\NightSky.cpp" ^
  "%SRC%\src\Math\Vec3.cpp" || exit /b 1

"%OUT%\night_sky_test.exe" || exit /b 1
