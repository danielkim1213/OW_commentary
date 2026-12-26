@echo off
set "PY=%USERPROFILE%\OW_commentary_data\envs\trainer\Scripts\python.exe"
if defined OWC_DATA_DIR set "PY=%OWC_DATA_DIR%\envs\trainer\Scripts\python.exe"
if not exist "%PY%" (
  echo Python environment not found: %PY%
  pause
  exit /b 1
)
cd /d "%~dp0"
"%PY%" -X utf8 -m owc_trainer
if errorlevel 1 pause
