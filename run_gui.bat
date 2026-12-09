@echo off
echo ==============================================
echo   MindVault - Offline Second Brain (GUI)
echo ==============================================
echo.

REM Check if Ollama is running, start it if not
curl -s http://localhost:11434 >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo Starting Ollama background service...
    start /B ollama serve
    timeout /t 4 /nobreak >nul
)

REM Run from the project folder so .streamlit\config.toml is picked up
cd /d "%~dp0"
echo Opening MindVault in your browser at http://localhost:8501 ...
py -3.12 -m streamlit run app.py
pause
