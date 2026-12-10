@echo off
chcp 65001 >nul
title kai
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

echo Gerekli paketler kontrol ediliyor. Ilk seferde birkac dakika surebilir...
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
    echo Paketler kurulamadi. Internet baglantinizi kontrol edin.
    pause
    exit /b 1
)

echo kai baslatiliyor. Tarayici kendiliginden acilacak.
echo Kapatmak icin bu pencereyi kapatin.
".venv\Scripts\python.exe" server.py --open
pause
