@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

set "PY_CMD="

where py >nul 2>nul
if not errorlevel 1 (
  py -3.12 -c "import sys" >nul 2>nul && set "PY_CMD=py -3.12"
  if not defined PY_CMD py -3.11 -c "import sys" >nul 2>nul && set "PY_CMD=py -3.11"
  if not defined PY_CMD py -3.10 -c "import sys" >nul 2>nul && set "PY_CMD=py -3.10"
)

if not defined PY_CMD (
  where python >nul 2>nul
  if not errorlevel 1 set "PY_CMD=python"
)

if not defined PY_CMD (
  echo [ERROR] Python 3.10+ was not found. Install Python, then rerun this script.
  pause
  exit /b 1
)

echo [info] Using Python command: %PY_CMD%
%PY_CMD% -c "import sys; assert sys.version_info >= (3, 10), 'Python 3.10+ is required'; print('[info] Python', sys.version.split()[0])"
if errorlevel 1 goto :fail

if not exist ".venv\Scripts\python.exe" (
  echo [info] Creating virtual environment in .venv ...
  %PY_CMD% -m venv .venv
  if errorlevel 1 goto :fail
) else (
  echo [info] Reusing existing .venv
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 goto :fail

set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128"

echo [info] Upgrading pip tools...
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :fail

echo [info] Installing PyTorch CUDA wheels (cu124)...
python -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu124 torch torchvision torchaudio
if errorlevel 1 (
  echo [warn] cu124 installation failed. Trying default PyPI for torch packages...
  python -m pip install --upgrade torch torchvision torchaudio
  if errorlevel 1 goto :fail
)

echo [info] Installing project dependencies...
python -m pip install -r requirements.base.txt
if errorlevel 1 goto :fail

python -c "import torch, transformers, gradio; print('[ok] torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print('[ok] transformers', transformers.__version__, 'gradio', gradio.__version__)"
if errorlevel 1 goto :fail

echo.
echo [done] Environment setup completed.
echo [done] Start GUI with launch_gui.bat
exit /b 0

:fail
echo.
echo [ERROR] Setup failed.
pause
exit /b 1
