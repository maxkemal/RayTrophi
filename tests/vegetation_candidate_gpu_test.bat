@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "SRC=%~dp0..\RayTrophiStudio\source"
set "OUT=%TEMP%\vegetation_candidate_gpu_test"
"%VULKAN_SDK%\Bin\glslc.exe" "%SRC%\shaders\foliage_scatter_terrain_accept.comp" -o "%OUT%.spv" || exit /b 1
cl /nologo /std:c++20 /EHsc /O2 /DNOMINMAX /I"%SRC%\include" /I"%VULKAN_SDK%\Include" /Fo"%OUT%.obj" /Fe"%OUT%.exe" "%~dp0vegetation_candidate_gpu_test.cpp" "%VULKAN_SDK%\Lib\vulkan-1.lib" || exit /b 1
"%OUT%.exe" "%OUT%.spv"
