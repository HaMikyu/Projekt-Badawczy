@echo off
rem Buduje DetektorAI.exe w detektor\app (obok kodu aplikacji)
powershell -ExecutionPolicy Bypass -File "%~dp0build_exe.ps1"
exit /b %ERRORLEVEL%
