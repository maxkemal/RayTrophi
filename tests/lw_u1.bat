@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROOT=%~dp0..
set SRC=%ROOT%\RayTrophiStudio\source
set OUT=%TEMP%\rt_lw_u1
if not exist "%OUT%" mkdir "%OUT%"
set FLAGS=/nologo /std:c++20 /W4 /O2 /EHsc /MD /DNOMINMAX /I"%SRC%\include" /I"%ROOT%\tests\u1_fake_imgui"

cl %FLAGS% /Fo"%OUT%\\" /Fe"%OUT%\lw_u1.exe" ^
  "%ROOT%\tests\lw_u1.cpp" ^
  "%SRC%\src\UI\WorldMemoryUI.cpp" || exit /b 1

"%OUT%\lw_u1.exe" || exit /b 1
