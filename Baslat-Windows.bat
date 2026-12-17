@echo off
chcp 65001 >nul
title kai
cd /d "%~dp0"

call tools\setup-venv.bat
if errorlevel 1 (
    pause
    exit /b 1
)

echo kai baslatiliyor. Tarayici kendiliginden acilacak.
echo Kapatmak icin bu pencereyi kapatin.
".venv\Scripts\python.exe" server.py --open
pause
