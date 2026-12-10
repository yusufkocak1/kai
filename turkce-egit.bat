@echo off
chcp 65001 >nul
title kai - Turkce on egitim
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo Python bulunamadi.
    echo Acilan sayfadan Python 3.11 veya ustunu kurun.
    echo Kurulumda "Add python.exe to PATH" kutusunu isaretlemeyi unutmayin.
    start "" "https://www.python.org/downloads/"
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Ilk calistirma: sanal ortam kuruluyor...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo Sanal ortam kurulamadi.
        pause
        exit /b 1
    )
)

where nvidia-smi >nul 2>nul
if not errorlevel 1 (
    ".venv\Scripts\python.exe" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
    if errorlevel 1 (
        echo NVIDIA ekran karti bulundu. GPU destekli PyTorch kuruluyor, bu yaklasik 3 GB indirir...
        ".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
    )
)

echo Gerekli paketler kontrol ediliyor...
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt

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
