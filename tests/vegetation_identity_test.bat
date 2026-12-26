@echo off
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
setlocal
pushd "%~dp0..\RayTrophiStudio"
set FLAGS=/nologo /std:c++20 /utf-8 /EHsc /MD /DNOMINMAX /DNDEBUG /bigobj /I"%VULKAN_SDK%\Include" /I..\vcpkg\installed\x64-windows\include /I"%SDL2_ROOT%\include" /I"%SDL2_IMAGE_ROOT%\include" /I"%OIDN_ROOT%\include" /I"%OPTIX_ROOT%\include" /I"%CUDA_PATH%\include" /I"%EMBREE_ROOT%\include" /Isource\include /Iexternal /Iexternal\imgui /Iexternal\JoltPhysics /Iexternal\cgltf /Iexternal\ozz-animation\include /Isource\src /Isource\src\UI /Isource\src\Scene /Isource\src\Physics /Isource\src\Render /Isource\src\Core /Isource\src\Math /Isource\src\Utils
set "OUT=%TEMP%\rt_vegetation_identity"
if not exist "%OUT%" mkdir "%OUT%"
cl %FLAGS% /MP3 /O2 /Gy /Gw /Zc:inline /Fo"%OUT%\\" /Fe"%OUT%\test.exe" ..\tests\vegetation_identity_test.cpp source\src\Scene\InstanceGroup.cpp source\src\Math\Vec3.cpp source\src\Math\Matrix4x4.cpp source\src\Scene\Triangle.cpp source\src\Math\Vec2.cpp /link /OPT:REF /OPT:ICF
set RESULT=%ERRORLEVEL%
popd
if not "%RESULT%"=="0" exit /b %RESULT%
"%OUT%\test.exe"
