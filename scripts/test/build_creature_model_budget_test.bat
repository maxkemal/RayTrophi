@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "ROOT=%~dp0..\.."
set "OUT=%TEMP%\rt_creature_budget"
if not exist "%OUT%" mkdir "%OUT%"
cl /nologo /std:c++20 /utf-8 /O2 /EHsc /MD /DNOMINMAX ^
  /I"%ROOT%\RayTrophiStudio\source\src\Fauna\Render" /Fo"%OUT%\\" ^
  /Fe"%OUT%\budget.exe" "%ROOT%\tests\creature_model_budget.cpp" || exit /b 1
"%OUT%\budget.exe" || exit /b 1
