@echo off
echo ==============================================
echo   MindVault - Offline Second Brain
echo ==============================================
echo.

REM Check if Ollama is running, start it if not
curl -s http://localhost:11434 >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo Starting Ollama background service...
    start /B ollama serve
    timeout /t 4 /nobreak >nul
)

echo Launching MindVault with Python 3.12...
py -3.12 "%~dp0main.py"
pause
