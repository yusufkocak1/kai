@echo off
rem Prepares .venv with a supported Python and installs requirements. Run from the repository root.
call "%~dp0setup-python.bat"
if errorlevel 1 exit /b 1

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "%~dp0python_ok.py"
    if errorlevel 1 (
        echo Sanal ortam uygun olmayan bir Python ile kurulmus, yeniden kuruluyor...
        rmdir /s /q .venv
    )
)
if not exist ".venv\Scripts\python.exe" (
    echo Sanal ortam kuruluyor: %PY%
    %PY% -m venv .venv
    if errorlevel 1 (
        echo Sanal ortam kurulamadi.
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
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check --prefer-binary -r requirements.txt
if errorlevel 1 (
    echo.
    echo Paketler kurulamadi. Internet baglantisini kontrol edin. Sirket aginda iseniz
    echo pypi.org ve files.pythonhosted.org adresleri engelli olabilir.
    exit /b 1
)
exit /b 0
