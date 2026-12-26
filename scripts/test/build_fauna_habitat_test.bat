@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
pushd "%~dp0..\.." || exit /b 1
set "OUT=%TEMP%\rt_codex_fauna_habitat_%RANDOM%_%RANDOM%"
mkdir "%OUT%" || exit /b 1
set "F=RayTrophiStudio\source\src\Fauna"
cl /nologo /std:c++20 /O2 /EHsc /MD /DNOMINMAX /IRayTrophiStudio\source\include ^
  /Fo"%OUT%\\" /Fe"%OUT%\fauna_habitat_regions_test.exe" ^
  tests\fauna_habitat_regions_test.cpp "%F%\FaunaHabitatRegions.cpp" "%F%\FaunaBehaviors.cpp" ^
  "%F%\Insects\InsectSpecies.cpp" "%F%\Insects\InsectWorldImpl.cpp" ^
  "%F%\Animals\AnimalSpecies.cpp" "%F%\Animals\AnimalWorldImpl.cpp" "%F%\Animals\PredatorHunt.cpp" ^
  "%F%\Birds\BirdWorldImpl.cpp" "%F%\Fish\FishWorldImpl.cpp" RayTrophiStudio\source\src\Math\Vec3.cpp
if not errorlevel 1 "%OUT%\fauna_habitat_regions_test.exe"
set "RC=%ERRORLEVEL%"
del /q "%OUT%\*.obj" "%OUT%\fauna_habitat_regions_test.exe" 2>nul
rmdir "%OUT%"
popd
exit /b %RC%
