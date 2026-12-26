@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "R=%~dp0..\RayTrophiStudio"
set "S=%R%\source"
set "OUT=%TEMP%\rt_lw_r2"
if not exist "%OUT%" mkdir "%OUT%"
pushd "%R%" || exit /b 1
set "HOST=%S%\src\Fauna\FaunaHost.cpp"
cl /nologo /std:c++20 /MP2 /O2 /EHsc /MD /DNOMINMAX /utf-8 /I"%S%\include" /I"%S%\src" /I"%S%\src\Fauna" /I"%S%\src\Fauna\Insects" /I"%R%\external" /I"%R%\external\imgui" /I"%R%\..\vcpkg\installed\x64-windows\include" /Fo"%OUT%\\" /Fe"%OUT%\test.exe" "%~dp0lw_r2.cpp" "%HOST%" "%S%\src\Api\RtApiFauna.cpp" "%S%\src\Api\RtIpcFauna.cpp" "%S%\src\Fauna\Insects\InsectSpecies.cpp" "%S%\src\Fauna\Insects\InsectWorldImpl.cpp" "%S%\src\LiveWorld\EngineEnvironment.cpp" "%S%\src\Vegetation\ScatterAttractors.cpp" "%S%\src\Math\Vec3.cpp" || (popd & exit /b 1)
"%OUT%\test.exe" "%OUT%\one.json" || (popd & exit /b 1)
"%OUT%\test.exe" "%OUT%\two.json" >nul || (popd & exit /b 1)
fc /b "%OUT%\one.json" "%OUT%\two.json" >nul || (popd & exit /b 1)
popd
echo PASS R2.3 two processes
