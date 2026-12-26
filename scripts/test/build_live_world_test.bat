@echo off
rem Checks the Living World outside the engine: every header compiles alone, the namespace lives
rem beside the engine's class World, then tests\live_world_*_test.cpp run.
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROOT=%~dp0..\..
set SRC=%ROOT%\RayTrophiStudio\source
set OUT=%TEMP%\rt_live_world
if exist "%OUT%" rd /s /q "%OUT%"
mkdir "%OUT%\a" "%OUT%\b" "%OUT%\alone"
set FLAGS=/nologo /MP /std:c++20 /O2 /EHsc /MD /DNOMINMAX /I"%SRC%\include"
for %%H in (EntityKey Environment ChangeLedger Spawn SpawnRegistry SpawnChanges SceneSpawns WorldState) do >"%OUT%\alone\%%H.cpp" echo #include "LiveWorld/%%H.h"
for %%H in (FaunaTypes InsectWorld) do >"%OUT%\alone\%%H.cpp" echo #include "Fauna/%%H.h"
> "%OUT%\alone\beside.cpp" echo class World;
>>"%OUT%\alone\beside.cpp" echo #include "Fauna/InsectWorld.h"
cl %FLAGS% /W4 /Zs "%OUT%\alone\*.cpp" || (echo FAIL a header does not compile alone & exit /b 1)
echo PASS headers compile alone and beside class World
cl %FLAGS% /W4 /Fo"%OUT%\a\\" /Fe"%OUT%\contract.exe" "%ROOT%\tests\live_world_contract_test.cpp" "%SRC%\src\Math\Vec3.cpp" || exit /b 1
cl %FLAGS% /W3 /Fo"%OUT%\b\\" /Fe"%OUT%\spawn.exe" "%ROOT%\tests\live_world_spawn_test.cpp" "%SRC%\src\LiveWorld\SceneSpawns.cpp" "%SRC%\src\Math\Vec2.cpp" "%SRC%\src\Math\Vec3.cpp" "%SRC%\src\Math\Matrix4x4.cpp" || exit /b 1
"%OUT%\contract.exe" || exit /b 1
"%OUT%\spawn.exe"
