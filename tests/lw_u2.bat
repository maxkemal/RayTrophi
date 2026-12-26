@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "R=%~dp0..\RayTrophiStudio"
set "S=%R%\source"
set "OUT=%TEMP%\rt_lw_u2"
if not exist "%OUT%" mkdir "%OUT%"
set "EXTRA=/I%~dp0lw_u2"
if "%~1"=="ui" set EXTRA=/DREAL_UI "%R%\external\imgui\imgui.cpp" "%R%\external\imgui\imgui_draw.cpp" "%R%\external\imgui\imgui_widgets.cpp" "%R%\external\imgui\imgui_tables.cpp"
pushd "%R%" || exit /b 1
cl /nologo /std:c++20 /MP2 /O2 /EHsc /MD /DNOMINMAX /utf-8 %EXTRA% /I"%S%\include" /I"%S%\src" /I"%S%\src\Vegetation" /I"%R%\external" /I"%R%\external\imgui" /I"%R%\..\vcpkg\installed\x64-windows\include" /Fo"%OUT%\\" /Fe"%OUT%\test.exe" "%~dp0lw_u2.cpp" "%S%\src\UI/AnimalsUI.cpp" "%S%\src\UI/WorldTimeUI.cpp" "%S%\src\Fauna/Population/Population.cpp" "%S%\src\Math\Vec3.cpp" || (popd & exit /b 1)
"%OUT%\test.exe" || (popd & exit /b 1)
popd
