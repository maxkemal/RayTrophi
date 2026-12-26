@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "R=%~dp0..\RayTrophiStudio"
set "S=%R%\source"
set "OUT=%TEMP%\rt_lw_z1"
if not exist "%OUT%" mkdir "%OUT%"
pushd "%R%" || exit /b 1
cl /nologo /std:c++20 /MP2 /O2 /EHsc /MD /DNOMINMAX /utf-8 /I"%~dp0lw_z1" /I"%S%\include" /I"%S%\src" /I"%S%\src\Vegetation" /I"%R%\external" /I"%R%\external\imgui" /I"%R%\..\vcpkg\installed\x64-windows\include" /Fo"%OUT%\\" /Fe"%OUT%\test.exe" "%~dp0lw_z1.cpp" "%S%\src\LiveWorld/WorldStateHost.cpp" "%S%\src\LiveWorld/LedgerIO.cpp" "%S%\src\LiveWorld/Calendar.cpp" "%S%\src\Api/RtApiWorldTime.cpp" "%S%\src\Api/RtIpcWorldTime.cpp" "%S%\src\Math\Vec3.cpp" || (popd & exit /b 1)
"%OUT%\test.exe" || (popd & exit /b 1)
popd
