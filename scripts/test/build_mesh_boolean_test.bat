@echo off
rem Builds and runs tests\mesh_boolean_test.cpp outside the engine. Shares the Manifold objects of
rem build_model_gen_test.bat in %TEMP%\rt_model_gen.
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROOT=%~dp0..\..
set SRC=%ROOT%\RayTrophiStudio\source
set MAN=%ROOT%\RayTrophiStudio\external\manifold
set OUT=%TEMP%\rt_model_gen
if not exist "%OUT%\man4" mkdir "%OUT%\man4"
if not exist "%OUT%\boolean" mkdir "%OUT%\boolean"
set FLAGS=/nologo /std:c++20 /O2 /EHsc /MD /MP8 /DNOMINMAX /D_USE_MATH_DEFINES /DMANIFOLD_PAR=-1 /I"%MAN%\include"
if not exist "%OUT%\man4\impl.obj" cl %FLAGS% /w /wd4267 /c /Fo"%OUT%\man4\\" "%MAN%\src\*.cpp" || exit /b 1
cl %FLAGS% /W3 /I"%SRC%\include" /Fo"%OUT%\boolean\\" /Fe"%OUT%\mesh_boolean_test.exe" "%ROOT%\tests\mesh_boolean_test.cpp" "%SRC%\src\MeshEdit\MeshBoolean.cpp" "%OUT%\man4\*.obj" || exit /b 1
"%OUT%\mesh_boolean_test.exe"
