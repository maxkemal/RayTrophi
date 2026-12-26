@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
pushd "%~dp0..\.." || exit /b 1
set "OUT=%TEMP%\rt_codex_fauna_f6_f7_%RANDOM%_%RANDOM%"
mkdir "%OUT%" || exit /b 1
set "F=RayTrophiStudio\source\src\Fauna"
set "FLAGS=/nologo /std:c++20 /O2 /EHsc /MD /DNOMINMAX /IRayTrophiStudio\source\include"
cl %FLAGS% /c /Fo"%OUT%\\" "%F%\FaunaBehaviors.cpp" ^
  "%F%\Insects\InsectSpecies.cpp" "%F%\Insects\InsectWorldImpl.cpp" ^
  "%F%\Animals\AnimalSpecies.cpp" "%F%\Animals\AnimalWorldImpl.cpp" "%F%\Animals\PredatorHunt.cpp" ^
  "%F%\Birds\BirdWorldImpl.cpp" RayTrophiStudio\source\src\Math\Vec3.cpp || goto failed
for %%T in (fauna_behaviors_world_test fauna_scale_test) do (
    cl %FLAGS% /Fo"%OUT%\\" /Fe"%OUT%\%%T.exe" tests\%%T.cpp ^
      "%OUT%\FaunaBehaviors.obj" "%OUT%\InsectSpecies.obj" "%OUT%\InsectWorldImpl.obj" ^
      "%OUT%\AnimalSpecies.obj" "%OUT%\AnimalWorldImpl.obj" "%OUT%\PredatorHunt.obj" ^
      "%OUT%\BirdWorldImpl.obj" "%OUT%\Vec3.obj" || goto failed
    "%OUT%\%%T.exe" || goto failed
    del /q "%OUT%\%%T.obj"
)
set "RC=0"
goto cleanup
:failed
set "RC=1"
:cleanup
del /q "%OUT%\*.obj" "%OUT%\*.exe" 2>nul
rmdir "%OUT%"
popd
exit /b %RC%
