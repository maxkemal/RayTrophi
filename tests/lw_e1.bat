@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "R=%~dp0..\RayTrophiStudio"
set "S=%R%\source"
set "OUT=%TEMP%\rt_lw_e1"
if not exist "%OUT%" mkdir "%OUT%"
pushd "%R%" || exit /b 1
cl /nologo /std:c++20 /MP2 /O2 /EHsc /MD /DNOMINMAX /utf-8 /I"%S%\include" /I"%S%\src" /I"%S%\src\Vegetation" /I"%R%\external" /I"%R%\external\imgui" /I"%R%\..\vcpkg\installed\x64-windows\include" /Fo"%OUT%\\" /Fe"%OUT%\test.exe" "%~dp0lw_e1.cpp" "%R%\external\imgui\imgui.cpp" "%R%\external\imgui\imgui_draw.cpp" "%R%\external\imgui\imgui_widgets.cpp" "%R%\external\imgui\imgui_tables.cpp" "%S%\src\Vegetation/BiomeRules.cpp" "%S%\src\Api/RtApiEcosystem.cpp" "%S%\src\Api/EcosystemWhy.cpp" "%S%\src\Fauna/Animals/AnimalSpecies.cpp" "%S%\src\Api/RtIpcEcosystem.cpp" "%S%\src\UI/WorldEcosystemUI.cpp" "%S%\src\Math\Vec3.cpp" || (popd & exit /b 1)
"%OUT%\test.exe" || (popd & exit /b 1)
popd
