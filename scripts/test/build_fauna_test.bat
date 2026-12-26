@echo off
rem Builds and runs the offline Fauna/Insects unit tests without building the engine.
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROOT=%~dp0..\..
set SRC=%ROOT%\RayTrophiStudio\source
set OUT=%TEMP%\rt_fauna_test
if not exist "%OUT%" mkdir "%OUT%"
set FLAGS=/nologo /std:c++20 /W4 /O2 /EHsc /MD /DNOMINMAX /I"%SRC%\include" /I"%SRC%\src\Fauna\Insects"

cl %FLAGS% /Fo"%OUT%\\" /Fe"%OUT%\fauna_species_test.exe" ^
  "%ROOT%\tests\fauna_species_test.cpp" ^
  "%SRC%\src\Fauna\Insects\InsectSpecies.cpp" ^
  "%SRC%\src\Math\Vec3.cpp" || exit /b 1

"%OUT%\fauna_species_test.exe" "%ROOT%\RayTrophiStudio\assets\fauna\insects" || exit /b 1

cl %FLAGS% /Fo"%OUT%\\" /Fe"%OUT%\fauna_world_test.exe" ^
  "%ROOT%\tests\fauna_world_test.cpp" ^
  "%SRC%\src\Fauna\Insects\InsectSpecies.cpp" ^
  "%SRC%\src\Fauna\Insects\InsectWorldImpl.cpp" ^
  "%SRC%\src\Math\Vec3.cpp" || exit /b 1

"%OUT%\fauna_world_test.exe" "%ROOT%\RayTrophiStudio\assets\fauna\insects" || exit /b 1

cl %FLAGS% /Fo"%OUT%\\" /Fe"%OUT%\fauna_trace_dump.exe" ^
  "%ROOT%\tests\fauna_trace_dump.cpp" ^
  "%SRC%\src\Fauna\Insects\InsectSpecies.cpp" ^
  "%SRC%\src\Fauna\Insects\InsectWorldImpl.cpp" ^
  "%SRC%\src\Math\Vec3.cpp" || exit /b 1
