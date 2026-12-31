@echo off
cd /d "%~dp0"
uv run --locked main.py train
pause
