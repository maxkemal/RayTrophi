@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROOT=%~dp0..
set SRC=%ROOT%\RayTrophiStudio\source
set OUT=%TEMP%\rt_fauna_test
if not exist "%OUT%" mkdir "%OUT%"

cl /nologo /std:c++20 /W4 /O2 /EHsc /MD /DNOMINMAX /I"%SRC%\include" /Fo"%OUT%\\" /Fe"%OUT%\lw_e4.exe" ^
  "%ROOT%\tests\lw_e4.cpp" ^
  "%SRC%\src\Game\Inventory.cpp" ^
  "%SRC%\src\Game\InventoryDrops.cpp" ^
  "%SRC%\src\Math\Vec3.cpp" || exit /b 1

"%OUT%\lw_e4.exe" || exit /b 1
