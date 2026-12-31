@echo off
cd /d "%~dp0"
uv run --locked main.py desktop
if errorlevel 1 pause
