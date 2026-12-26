@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "ROOT=%~dp0..\.."
set "OUT=%TEMP%\rt_creature_model_raster_probe"
if not exist "%OUT%" mkdir "%OUT%"
cl /nologo /std:c++20 /utf-8 /O2 /EHsc /MD /DNOMINMAX /I"%VULKAN_SDK%\Include" /Fo"%OUT%\\" /Fe"%OUT%\creature_model_raster_probe.exe" "%ROOT%\tests\creature_model_raster_probe.cpp" "%VULKAN_SDK%\Lib\vulkan-1.lib" || exit /b 1
"%OUT%\creature_model_raster_probe.exe" "%ROOT%\RayTrophiStudio\source\shaders\fauna_model.spv" "%ROOT%\RayTrophiStudio\source\shaders\fauna_model_frag.spv" %1
