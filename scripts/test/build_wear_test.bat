@echo off
rem Builds and runs tests\wear_test.cpp outside the engine. Arguments: folder for pictures, one model.
rem "norun" only builds. Shares the Manifold objects of
rem build_model_gen_test.bat in %TEMP%\rt_model_gen.
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROOT=%~dp0..\..
set SRC=%ROOT%\RayTrophiStudio\source
set MAN=%ROOT%\RayTrophiStudio\external\manifold
set OUT=%TEMP%\rt_model_gen
if not exist "%OUT%\man4" mkdir "%OUT%\man4"
if not exist "%OUT%\wear" mkdir "%OUT%\wear"
set XA=%ROOT%\RayTrophiStudio\external\xatlas
set FLAGS=/nologo /std:c++20 /O2 /EHsc /MD /MP8 /DNOMINMAX /D_USE_MATH_DEFINES /DMANIFOLD_PAR=-1 /I"%MAN%\include"
if not exist "%OUT%\man4\impl.obj" cl %FLAGS% /w /wd4267 /c /Fo"%OUT%\man4\\" "%MAN%\src\*.cpp" || exit /b 1
if not exist "%OUT%\xatlas.obj" cl %FLAGS% /w /c /Fo"%OUT%\xatlas.obj" "%XA%\xatlas.cpp" || exit /b 1
cl %FLAGS% /W3 /DRAYTROPHI_HAS_XATLAS=1 /I"%XA%" /I"%SRC%\include" /Fo"%OUT%\wear\\" /Fe"%OUT%\wear_test.exe" "%ROOT%\tests\wear_test.cpp" "%SRC%\src\Wear\*.cpp" "%SRC%\src\ModelGen\*.cpp" "%SRC%\src\UV\UvLayout.cpp" "%SRC%\src\UV\UvCornerRemap.cpp" "%SRC%\src\UV\UvXatlasBackend.cpp" "%SRC%\src\Math\Vec2.cpp" "%SRC%\src\Math\Vec3.cpp" "%SRC%\src\MeshEdit\MeshBoolean.cpp" "%OUT%\xatlas.obj" "%OUT%\man4\*.obj" || exit /b 1
if "%1"=="norun" exit /b 0
"%OUT%\wear_test.exe" "%ROOT%\RayTrophiStudio\assets\models" %*
