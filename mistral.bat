@echo off
REM This runs Mistral 7B using RTX GPU (ngl 60), 12 CPU threads, 4K context
cd /d "C:\Users\Aniran\llama.cpp\build\bin\Release"
llama-run.exe --ngl 60 --threads 12 --context-size 4096 ^
  "C:\Users\Aniran\Models\mistral-7b-instruct-v0.2.Q4_K_M.gguf"
pause
