@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "R=%~dp0..\..\RayTrophiStudio"
set "S=%R%\source"
set "OUT=%TEMP%\rt_fauna_test"
if not exist "%OUT%" mkdir "%OUT%"
pushd "%R%" || exit /b 1
cl /nologo /std:c++20 /W4 /O2 /EHsc /MD /DNOMINMAX /utf-8 /I"%S%\include" /I"%S%\src" /I"%S%\src\Vegetation" /I"%R%\external" /I"%R%\external\imgui" /I"%R%\..\vcpkg\installed\x64-windows\include" /Fo"%OUT%\\" /Fe"%OUT%\fauna_m2_pasture.exe" "%~dp0..\..\tests\fauna_m2_pasture.cpp" "%S%\src\Vegetation\PastureMap.cpp" "%S%\src\Math\Vec3.cpp" || (popd & exit /b 1)
"%OUT%\fauna_m2_pasture.exe" || (popd & exit /b 1)
popd
