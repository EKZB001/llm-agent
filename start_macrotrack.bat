@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment ".venv" was not found in "%~dp0".
    echo Run: python -m venv .venv ^&^& .venv\Scripts\pip install -e .
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"

echo Starting MacroTrack Web UI (http://127.0.0.1:8000)...
echo Press Ctrl+C in this window to stop the server.

REM Open the browser after a short delay while Uvicorn binds port 8000
start /min "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8000"

python src\agent_project\web_app.py
if errorlevel 1 (
    echo.
    echo [ERROR] MacroTrack Web UI exited with an error.
    pause
    exit /b 1
)
