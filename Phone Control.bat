@echo off
cd /d "%~dp0"
set "PYW=%LOCALAPPDATA%\spacebot\venv\Scripts\pythonw.exe"
if not exist "%PYW%" set "PYW=%LOCALAPPDATA%\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Local\spacebot\venv\Scripts\pythonw.exe"
if not exist "%PYW%" (
  echo Could not find the bot's Python environment.
  pause
  exit /b 1
)
start "" "%PYW%" phone_control.py
