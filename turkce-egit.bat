@echo off
chcp 65001 >nul
title kai - Turkce on egitim
cd /d "%~dp0"

call tools\setup-venv.bat
if errorlevel 1 (
    pause
    exit /b 1
)

if "%TOKENS%"=="" set "TOKENS=600M"
if "%PRESET%"=="" set "PRESET=25m"
echo.
echo 1) Turkce veri hazirlaniyor: %TOKENS% token (yarida kalirsa tekrar calistirin, kaldigi yerden devam eder)
".venv\Scripts\python.exe" pretrain\prepare.py --tokens %TOKENS% --out data_tr
if errorlevel 1 (
    pause
    exit /b 1
)
echo.
echo 2) Egitim basliyor: %PRESET%. Durdurmak icin Ctrl+C, devam icin bu dosyayi tekrar calistirin.
".venv\Scripts\python.exe" pretrain\train.py --preset %PRESET% --data data_tr --out runs\tr%PRESET%
if errorlevel 1 (
    pause
    exit /b 1
)
echo.
echo 3) SFT: modele soru-cevap ogretiliyor.
".venv\Scripts\python.exe" pretrain\sft.py --base runs\tr%PRESET% --out runs\tr%PRESET%-sft
echo.
echo Metin devam ettirme: .venv\Scripts\python.exe pretrain\sample.py --run runs\tr%PRESET%
echo Sohbet:              .venv\Scripts\python.exe pretrain\sample.py --run runs\tr%PRESET%-sft --chat
pause
