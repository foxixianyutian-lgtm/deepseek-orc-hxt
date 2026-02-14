# DeepSeek OCR 2 Workbench

Local DeepSeek OCR 2 pipeline with:
- CLI transcription (`transcribe_pdf_deepseek_ocr2.py`)
- GUI (`gui_app.py`)
- Stop/cancel support in GUI
- Markdown + plain text export
- Auto cleanup of generated page images/intermediate files

## Quick Start

### Windows (RTX 3090)
1. Double-click `setup_windows.bat` (first-time setup).
2. Double-click `launch_gui.bat` (it will auto-setup if `.venv` is missing).

### Ubuntu (2080Ti 22G)
1. Run:
```bash
chmod +x setup_ubuntu.sh launch_gui.sh
./setup_ubuntu.sh
./launch_gui.sh
```

## What Setup Scripts Do
- Create `.venv` in the project root
- Install CUDA-enabled `torch` (prefers `cu124`, Ubuntu script falls back to `cu121`)
- Install project dependencies from `requirements.base.txt`
- Run a quick import/self-check

## Runtime Notes
- Default precision is `auto`:
  - Ampere+ (e.g. 3090): prefers `bfloat16`
  - Older GPUs (e.g. 2080Ti): falls back to `float16`
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128` is applied in launch/setup scripts to reduce allocator fragmentation.
- If VRAM is still tight:
  - disable `Crop Mode`
  - lower `Max New Tokens`
  - lower `DPI`

## GUI Usage
- Launch at `http://127.0.0.1:7860`
- Select PDF and output root
- Click `Run Transcription`
- Click `Stop` to cancel (cancels at page boundary)
- Output per run:
  - `*.deepseek_ocr2.md`
  - `*.deepseek_ocr2.txt`

## CLI Example
```bash
# Windows PowerShell
.\.venv\Scripts\python.exe .\transcribe_pdf_deepseek_ocr2.py `
  --input-pdf "Classical Electrodynamics.pdf" `
  --output-dir "ocr_output" `
  --prompt-mode document `
  --precision auto `
  --cleanup-images
```

## Git Notes
`.gitignore` excludes:
- virtual environments, caches, `__pycache__`
- OCR output folders and generated page image folders
- local downloaded reference artifacts
- local large PDFs
