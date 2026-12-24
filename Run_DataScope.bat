@echo off
setlocal EnableExtensions
title DataScope - Python 3.15 Setup and Run
cd /d "%~dp0"

echo ==========================================
echo       DataScope - Setup and Run
echo ==========================================
echo.

REM This project is configured for the user's installed CPython 3.15 x64.
py -3.15 --version >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python 3.15 was not found through the Python Launcher.
  echo Run: py --list
  echo Make sure Python 3.15 x64 and the Python Launcher are installed.
  pause
  exit /b 1
)

set "VENV_OK=0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys,struct; raise SystemExit(0 if sys.version_info[:2] == (3,15) and struct.calcsize('P') == 8 else 1)" >nul 2>&1
  if not errorlevel 1 set "VENV_OK=1"
)

if "%VENV_OK%"=="0" (
  if exist ".venv" (
    echo [INFO] Recreating the existing virtual environment for Python 3.15 x64...
    rmdir /s /q ".venv"
    if exist ".venv" (
      echo [ERROR] Could not remove .venv. Close programs using it and retry.
      pause
      exit /b 1
    )
  )
  py -3.15 -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Could not create the Python 3.15 virtual environment.
    pause
    exit /b 1
  )
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
  echo [ERROR] Could not activate the virtual environment.
  pause
  exit /b 1
)

python --version
python -c "import struct; print('Python architecture:', struct.calcsize('P') * 8, 'bit')"
echo.
echo [1/3] Upgrading pip...
python -m pip install --upgrade pip
if errorlevel 1 goto :install_error

echo.
echo [2/3] Installing project dependencies...
python -m pip install --only-binary=pandas,numpy,scikit-learn -r requirements.txt
if errorlevel 1 goto :install_error

echo.
echo [3/3] Checking dependencies...
python -m pip check
if errorlevel 1 goto :install_error

echo.
echo Starting DataScope...
python -m streamlit run app.py
if errorlevel 1 (
  echo.
  echo [ERROR] Streamlit stopped with an error.
  pause
  exit /b 1
)
goto :end

:install_error
echo.
echo [ERROR] Setup failed. Review the error above.
pause
exit /b 1

:end
endlocal
