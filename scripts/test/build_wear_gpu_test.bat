@echo off
rem Builds and runs tests\wear_gpu_test.cpp: the wear rays on the graphics card against the processor.
rem Shares the Manifold objects of build_wear_test.bat; run that once before.
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROOT=%~dp0..\..
set SRC=%ROOT%\RayTrophiStudio\source
if not defined RT_VULKAN set RT_VULKAN=E:\RayTrophi_projesi\external_dependencies\1.3.275.0
set OUT=%TEMP%\rt_wear_gpu
if not exist "%OUT%" mkdir "%OUT%"
set MAN=%TEMP%\rt_model_gen\man4
if not exist "%MAN%\impl.obj" call "%~dp0build_wear_test.bat" norun || exit /b 1
cl /nologo /std:c++20 /O2 /EHsc /MD /MP8 /W3 /DNOMINMAX /D_USE_MATH_DEFINES /DMANIFOLD_PAR=-1 /I"%ROOT%\RayTrophiStudio\external\manifold\include" /I"%SRC%\include" /I"%RT_VULKAN%\Include" /Fo"%OUT%\\" /Fe"%OUT%\wear_gpu_test.exe" "%ROOT%\tests\wear_gpu_test.cpp" "%SRC%\src\Wear\WearPaint.cpp" "%SRC%\src\Wear\WearDamage.cpp" "%SRC%\src\MeshEdit\MeshBoolean.cpp" "%MAN%\*.obj" "%RT_VULKAN%\Lib\vulkan-1.lib" || exit /b 1
"%OUT%\wear_gpu_test.exe" "%SRC%\shaders\wear_open_sky.spv"
