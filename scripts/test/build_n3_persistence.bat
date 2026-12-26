@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROOT=%~dp0..\..
set SRC=%ROOT%\RayTrophiStudio\source
set OUT=%TEMP%\rt_fauna_test
if not exist "%OUT%" mkdir "%OUT%"
set FLAGS=/nologo /std:c++20 /W4 /O2 /EHsc /MD /DNOMINMAX /I"%SRC%\include" /I"%SRC%\src\Fauna\Animals"

cl %FLAGS% /Fo"%OUT%\\" /Fe"%OUT%\fauna_n3_persistence.exe" ^
  "%ROOT%\tests\fauna_n3_persistence.cpp" ^
  "%SRC%\src\Fauna\Animals\AnimalSpecies.cpp" ^
  "%SRC%\src\Fauna\Animals\AnimalWorldImpl.cpp" ^
  "%SRC%\src\Fauna\FaunaBehaviors.cpp" ^
  "%SRC%\src\Fauna\Animals\PredatorHunt.cpp" ^
  "%SRC%\src\Fauna\Population\Population.cpp" ^
  "%SRC%\src\Math\Vec3.cpp" || exit /b 1

"%OUT%\fauna_n3_persistence.exe" "%ROOT%\RayTrophiStudio\assets\fauna\animals" || exit /b 1
