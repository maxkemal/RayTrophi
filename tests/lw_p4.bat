@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "R=%~dp0..\RayTrophiStudio"
set "S=%R%\source"
set "OUT=%TEMP%\rt_lw_p4"
if not exist "%OUT%" mkdir "%OUT%"
set "EXTRA="
if "%~1"=="ui" set EXTRA=/DLW_REAL_UI "%R%\external\imgui\imgui.cpp" "%R%\external\imgui\imgui_draw.cpp" "%R%\external\imgui\imgui_tables.cpp" "%R%\external\imgui\imgui_widgets.cpp"
cl /nologo /std:c++20 /MP3 /O2 /EHsc /MD /DNOMINMAX /utf-8 /I"%S%\include" /I"%S%\src" /I"%R%\external" /I"%R%\external\imgui" /I"%R%\..\vcpkg\installed\x64-windows\include" /Fo"%OUT%\\" /Fe"%OUT%\test.exe" %EXTRA% "%~dp0lw_p4.cpp" "%S%\src/UI/FaunaUI.cpp" "%S%\src\Math\Vec3.cpp"  || exit /b 1
"%OUT%\test.exe"
