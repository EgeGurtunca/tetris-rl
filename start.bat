@echo off
rem Double-click to run train.py with the settings at the top of it (Windows).
cd /d "%~dp0"
".venv\Scripts\python.exe" train.py
pause
