@echo off
setlocal

cd /d "%~dp0"

if "%PYTORCH_CUDA_ALLOC_CONF%"=="" (
  set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128"
)

if not exist ".venv\Scripts\python.exe" (
  echo [INFO] .venv not found. Running setup_windows.bat...
  if not exist "setup_windows.bat" (
    echo [ERROR] setup_windows.bat not found in %CD%
    pause
    exit /b 1
  )
  call "setup_windows.bat"
  if errorlevel 1 (
    echo [ERROR] Setup failed.
    pause
    exit /b 1
  )
)

if not exist "gui_app.py" (
  echo [ERROR] gui_app.py not found in %CD%
  pause
  exit /b 1
)

echo Starting DeepSeek OCR 2 GUI...
echo URL: http://127.0.0.1:7860
echo Press Ctrl+C in this window to stop.
echo.

".venv\Scripts\python.exe" "gui_app.py" --host 127.0.0.1 --port 7860
set EXIT_CODE=%ERRORLEVEL%

if not "%EXIT_CODE%"=="0" (
  echo.
  echo GUI exited with error code %EXIT_CODE%.
  pause
)

exit /b %EXIT_CODE%
