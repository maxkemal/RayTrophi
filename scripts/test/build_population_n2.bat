@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROOT=%~dp0..\..
set SRC=%ROOT%\RayTrophiStudio\source
set OUT=%TEMP%\rt_fauna_test
if not exist "%OUT%" mkdir "%OUT%"
set FLAGS=/nologo /std:c++20 /W4 /O2 /EHsc /MD /DNOMINMAX /I"%SRC%\include"

cl %FLAGS% /Fo"%OUT%\\" /Fe"%OUT%\fauna_population_n2.exe" ^
  "%ROOT%\tests\fauna_population_n2.cpp" ^
  "%SRC%\src\Fauna\Population\Population.cpp" || exit /b 1

"%OUT%\fauna_population_n2.exe" "%OUT%\n2_population.csv" || exit /b 1
