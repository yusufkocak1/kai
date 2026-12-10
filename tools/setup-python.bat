@echo off
rem Sets PY to a Python 3.10+ command. If none is found, installs Python 3.12 for the current user (no admin needed).
set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "PY=py -3" && exit /b 0
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "PY=python" && exit /b 0
set "LOCALPY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if exist "%LOCALPY%" goto found

echo.
echo Python bulunamadi. Python 3.12 otomatik kuruluyor (yaklasik 25 MB, birkac dakika)...
set "PYSETUP=%TEMP%\python-3.12.10-amd64.exe"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing -Uri 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' -OutFile $env:PYSETUP"
if errorlevel 1 goto try_winget
start "" /wait "%PYSETUP%" /quiet InstallAllUsers=0 PrependPath=1 Include_launcher=0 Include_test=0
del "%PYSETUP%" >nul 2>nul
if exist "%LOCALPY%" goto found

:try_winget
where winget >nul 2>nul || goto failed
echo Ikinci yol deneniyor: winget...
winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
if exist "%LOCALPY%" goto found

:failed
echo.
echo Python otomatik kurulamadi. Acilan sayfadan Python 3.12'yi elle kurun.
echo Kurulumda "Add python.exe to PATH" kutusunu isaretleyin, sonra bu dosyayi tekrar calistirin.
start "" "https://www.python.org/downloads/"
exit /b 1

:found
echo Python hazir: %LOCALPY%
set PY="%LOCALPY%"
exit /b 0
