@echo off
setlocal
chcp 65001 >nul
title C192 Local Predictor

if not exist "%~dp0runtime\python.exe" (
    echo The application files are incomplete. Extract the entire ZIP, then double-click Start-C192.cmd.
    pause
    exit /b 1
)

echo Starting C192. Close this window to stop the local service.
"%~dp0runtime\python.exe" -B -X utf8 -m aps360_har.local_app --port 0 --open-browser --checkpoint "%~dp0app\model\checkpoint.pt" --preprocessing "%~dp0app\model\preprocessing.json"
if errorlevel 1 (
    echo.
    echo C192 could not start. Review the error above.
    echo If the error mentions a missing Microsoft Visual C++ runtime or DLL, run support\VC_redist.x64.exe and try again.
    pause
    exit /b 1
)
