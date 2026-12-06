@echo off
setlocal
set "HERE=%~dp0"
set "VBS=%HERE%perception\launchers\RayTrophi_Kontrol_Paneli.vbs"
if not exist "%VBS%" set "VBS=%HERE%launchers\RayTrophi_Kontrol_Paneli.vbs"
if not exist "%VBS%" set "VBS=%HERE%RayTrophi_Kontrol_Paneli.vbs"
if not exist "%VBS%" (
  echo [ERROR] RayTrophi_Kontrol_Paneli.vbs bulunamadi.
  pause
  exit /b 1
)
wscript.exe "%VBS%" %*
exit /b %ERRORLEVEL%
