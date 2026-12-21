@echo off
title Marceline Assistant Daemon
cd /d "%~dp0"

:: Activate Python virtual environment
call venv\Scripts\activate.bat

:: If Marceline is already running, jump straight to opening the interface
curl.exe -s -f -o nul http://127.0.0.1:8000/api/status
if %ERRORLEVEL% equ 0 (
    echo Marceline Core already running. Opening app window...
    goto launch_browser
)

:: Start FastAPI server in a detached background console
echo Initializing Marceline Daemon...
start /min "MarcelineCore" python server.py

:: Poll the server until model weights are loaded and endpoint responds
echo Loading weights into VRAM...
:wait_loop
curl.exe -s -f -o nul http://127.0.0.1:8000/api/status
if %ERRORLEVEL% neq 0 (
    <nul set /p=.
    timeout /t 1 /nobreak >nul
    goto wait_loop
)

echo.
echo Marceline Core online. Launching app...

:launch_browser
:: Launch in borderless Application Mode (Chrome -> Edge -> Default Browser)
where chrome >nul 2>nul
if %ERRORLEVEL% equ 0 (
    start "" chrome --app=http://127.0.0.1:8000/?v=%RANDOM%
) else (
    where msedge >nul 2>nul
    if %ERRORLEVEL% equ 0 (
        start "" msedge --app=http://127.0.0.1:8000/?v=%RANDOM%
    ) else (
        start "" "http://127.0.0.1:8000/?v=%RANDOM%"
    )
)
