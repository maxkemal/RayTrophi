@echo off
rem Builds and runs tests\keyframe_json_test.cpp outside the engine, with the flags
rem Invoke-ZsCheck.ps1 reads from the Studio project (it leaves them in a .rsp file).
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROOT=%~dp0..\..
set SRC=%ROOT%\RayTrophiStudio\source
set OUT=%TEMP%\rt_keyframe_json
if not exist "%OUT%" mkdir "%OUT%"
powershell -NoProfile -File "%ROOT%\scripts\dev\Invoke-ZsCheck.ps1" -Config Studio -Files src\Math\Vec3.cpp || exit /b 1
rem Keep the flags; drop /Zs (syntax only) and the checked file on the last line.
powershell -NoProfile -Command "$l = Get-Content \"$env:TEMP\zs_Studio_Vec3.rsp\" -Encoding utf8; $l[0..($l.Count-2)] | Where-Object { $_ -ne '/Zs' } | Set-Content \"$env:OUT\flags.rsp\" -Encoding utf8" || exit /b 1
cl @"%OUT%\flags.rsp" /MD /w /Gy /Fo"%OUT%\\" /Fe"%OUT%\keyframe_json_test.exe" "%ROOT%\tests\keyframe_json_test.cpp" "%SRC%\src\Math\Vec3.cpp" /link /OPT:REF || exit /b 1
"%OUT%\keyframe_json_test.exe"
