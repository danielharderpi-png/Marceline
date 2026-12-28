@echo off
setlocal
title Marceline Assistant Daemon
cd /d "%~dp0"

:: Respect MARCELINE_PORT if set (default 8000)
if "%MARCELINE_PORT%"=="" set "MARCELINE_PORT=8000"
set "MARCELINE_URL=http://127.0.0.1:%MARCELINE_PORT%"

:: Activate Python virtual environment (.venv preferred, fallback to venv)
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
) else (
    echo [ERROR] Virtual environment not found ^(.venv or venv^). Run .\install.ps1 first.
    exit /b 1
)

:: If Marceline is already running, jump straight to opening the interface
curl.exe -s -f -o nul %MARCELINE_URL%/api/status
if %ERRORLEVEL% equ 0 (
    echo Marceline Core already running. Opening app window...
    goto launch_browser
)

:: Start FastAPI server in a detached background console
echo Initializing Marceline Daemon on %MARCELINE_URL%...
start /min "MarcelineCore" python server.py

:: Poll the server until model weights are loaded and endpoint responds (timeout: 120s)
echo Loading weights into VRAM...
set /a WAIT_COUNT=0
set /a MAX_WAIT=120
:wait_loop
curl.exe -s -f -o nul %MARCELINE_URL%/api/status
if %ERRORLEVEL% equ 0 goto server_ready
set /a WAIT_COUNT+=1
if %WAIT_COUNT% geq %MAX_WAIT% goto wait_timeout
<nul set /p=.
timeout /t 1 /nobreak >nul
goto wait_loop

:wait_timeout
echo.
echo [ERROR] Timed out after %MAX_WAIT%s waiting for Marceline at %MARCELINE_URL%.
echo Check the "MarcelineCore" console window for startup errors.
exit /b 1

:server_ready
echo.
echo Marceline Core online. Launching app...

:launch_browser
:: Launch in borderless Application Mode (Chrome -> Edge -> Default Browser)
where chrome >nul 2>nul
if %ERRORLEVEL% equ 0 (
    start "" chrome --app=%MARCELINE_URL%/?v=%RANDOM%
) else (
    where msedge >nul 2>nul
    if %ERRORLEVEL% equ 0 (
        start "" msedge --app=%MARCELINE_URL%/?v=%RANDOM%
    ) else (
        start "" "%MARCELINE_URL%/?v=%RANDOM%"
    )
)
