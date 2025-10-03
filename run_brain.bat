@echo off
echo Starting Offline Second Brain...
start /B ollama serve
timeout /t 5 /nobreak >nul
python C:/Users/Aniran/Desktop/offline-second-brain/main.py
pause
