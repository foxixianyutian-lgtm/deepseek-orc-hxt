from __future__ import annotations

import argparse
import re
import threading
from datetime import datetime
from pathlib import Path

import gradio as gr

from transcribe_pdf_deepseek_ocr2 import DeepSeekOCR2Runner, OCRResult


APP_TITLE = "DeepSeek OCR 2 Workbench"
APP_SUBTITLE = "GPU-first PDF transcription with page-aware markdown output"

THEME_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --bg: #f5f2e8;
  --panel: #fffefb;
  --ink: #141414;
  --muted: #58534b;
  --accent: #0a7a6e;
  --accent-2: #d4633f;
}

.gradio-container {
  background:
    radial-gradient(circle at 10% 5%, #efe8d6 0%, transparent 28%),
    radial-gradient(circle at 85% 10%, #ebf3ef 0%, transparent 35%),
    var(--bg);
  font-family: 'Space Grotesk', sans-serif;
  color: var(--ink);
}

.app-shell {
  max-width: 1100px;
  margin: 0 auto;
  border: 1px solid #d8cfbe;
  border-radius: 18px;
  background: var(--panel);
  box-shadow: 0 14px 50px rgba(20, 20, 20, 0.08);
}

.hero {
  padding: 24px 28px 16px;
  border-bottom: 1px solid #e7dcc7;
}

.hero h1 {
  margin: 0;
  letter-spacing: 0.4px;
  font-size: 1.9rem;
}

.hero p {
  margin: 6px 0 0;
  color: var(--muted);
}

.content-grid {
  padding: 18px 22px 22px;
}

.mono * {
  font-family: 'IBM Plex Mono', monospace !important;
}

.status-ok {
  color: #0f766e;
  font-weight: 700;
}

.status-err {
  color: #c2410c;
  font-weight: 700;
}
"""

_RUNNER_CACHE: dict[tuple[str, str, str, str], DeepSeekOCR2Runner] = {}
_ACTIVE_CANCEL_EVENT: threading.Event | None = None
_ACTIVE_CANCEL_LOCK = threading.Lock()


def _runner_key(model_name: str, attn_impl: str, precision: str, cuda_device: str) -> tuple[str, str, str, str]:
    return (model_name.strip(), attn_impl.strip(), precision.strip(), cuda_device.strip())


def get_runner(
    model_name: str,
    attn_impl: str,
    precision: str,
    cuda_device: str,
    cache_model: bool,
) -> DeepSeekOCR2Runner:
    key = _runner_key(model_name, attn_impl, precision, cuda_device)
    if cache_model and key in _RUNNER_CACHE:
        return _RUNNER_CACHE[key]

    runner = DeepSeekOCR2Runner(
        model_name=model_name,
        attn_impl=attn_impl,
        precision=precision,
        cuda_device=cuda_device,
    )
    if cache_model:
        _RUNNER_CACHE[key] = runner
    return runner


def clear_model_cache() -> tuple[str, str]:
    count = len(_RUNNER_CACHE)
    _RUNNER_CACHE.clear()
    return (
        f"<span class='status-ok'>Cleared {count} cached model handle(s).</span>",
        "",
    )


def _set_active_cancel_event(event: threading.Event | None) -> None:
    global _ACTIVE_CANCEL_EVENT
    with _ACTIVE_CANCEL_LOCK:
        _ACTIVE_CANCEL_EVENT = event


def _clear_active_cancel_event(event: threading.Event) -> None:
    global _ACTIVE_CANCEL_EVENT
    with _ACTIVE_CANCEL_LOCK:
        if _ACTIVE_CANCEL_EVENT is event:
            _ACTIVE_CANCEL_EVENT = None


def request_cancel() -> str:
    with _ACTIVE_CANCEL_LOCK:
        active = _ACTIVE_CANCEL_EVENT
    if active is None:
        return "<span class='status-err'>No active run to stop.</span>"
    active.set()
    return (
        "<span class='status-err'>Stop requested. Current page will finish, then OCR will cancel.</span>"
    )


def parse_page_progress(message: str) -> tuple[int, int] | None:
    match = re.search(r"OCR page\s+(\d+)/(\d+)", message)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def build_output_dir(output_root: str, pdf_path: Path) -> Path:
    root = Path(output_root).expanduser().resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_stem = re.sub(r"[^\w\-]+", "_", pdf_path.stem).strip("_") or "document"
    out_dir = root / f"{safe_stem}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def run_transcription(
    pdf_file: str | None,
    output_root: str,
    model_name: str,
    prompt_mode: str,
    attn_impl: str,
    precision: str,
    cuda_device: str,
    dpi: int,
    base_size: int,
    image_size: int,
    crop_mode: bool,
    max_new_tokens: int,
    max_pages: int,
    cache_model: bool,
    progress=gr.Progress(track_tqdm=False),
) -> tuple[str, str, str | None, str | None, str, str]:
    logs: list[str] = []

    if not pdf_file:
        return (
            "<span class='status-err'>No PDF selected.</span>",
            "",
            None,
            None,
            "",
            "",
        )

    pdf_path = Path(pdf_file).resolve()
    if not pdf_path.exists():
        return (
            f"<span class='status-err'>Input PDF not found: {pdf_path}</span>",
            "",
            None,
            None,
            "",
            "",
        )

    out_dir = build_output_dir(output_root, pdf_path)
    cancel_event = threading.Event()
    _set_active_cancel_event(cancel_event)

    def on_progress(message: str) -> None:
        logs.append(message)
        parsed = parse_page_progress(message)
        if parsed:
            current, total = parsed
            progress((current - 1) / max(total, 1), desc=message)
        elif "[info]" in message:
            progress(0.0, desc=message)

    try:
        runner = get_runner(
            model_name=model_name,
            attn_impl=attn_impl,
            precision=precision,
            cuda_device=cuda_device,
            cache_model=cache_model,
        )
        runner.progress_callback = on_progress

        max_pages_value = None if max_pages <= 0 else max_pages
        result: OCRResult = runner.transcribe_pdf(
            input_pdf=pdf_path,
            output_dir=out_dir,
            prompt_mode=prompt_mode,
            dpi=int(dpi),
            base_size=int(base_size),
            image_size=int(image_size),
            crop_mode=bool(crop_mode),
            max_new_tokens=int(max_new_tokens),
            max_pages=max_pages_value,
            cancel_check=cancel_event.is_set,
        )
        progress(1.0, desc="Completed")
    except InterruptedError:
        logs.append("[warn] Canceled by user.")
        return (
            "<span class='status-err'>Transcription canceled by user.</span>",
            "\n".join(logs),
            None,
            None,
            str(out_dir),
            "",
        )
    except Exception as exc:
        logs.append(f"[error] {exc}")
        return (
            "<span class='status-err'>Transcription failed. See logs.</span>",
            "\n".join(logs),
            None,
            None,
            str(out_dir),
            "",
        )
    finally:
        _clear_active_cancel_event(cancel_event)

    summary = (
        f"<span class='status-ok'>Done: {result.page_count} pages in "
        f"{result.elapsed_seconds:.1f}s</span>"
    )
    preview = result.transcript_text[:25000]
    return (
        summary,
        "\n".join(logs),
        str(result.transcript_path),
        str(result.text_path),
        str(out_dir),
        preview,
    )


def create_demo() -> gr.Blocks:
    with gr.Blocks(title=APP_TITLE) as demo:
        with gr.Column(elem_classes=["app-shell"]):
            gr.HTML(
                f"""
                <div class="hero">
                  <h1>{APP_TITLE}</h1>
                  <p>{APP_SUBTITLE}</p>
                </div>
                """
            )
            with gr.Row(elem_classes=["content-grid"]):
                with gr.Column(scale=5):
                    pdf_file = gr.File(
                        label="Input PDF",
                        file_types=[".pdf"],
                        type="filepath",
                    )
                    output_root = gr.Textbox(
                        label="Output Root Directory",
                        value="ocr_output_gui",
                    )
                    with gr.Row():
                        prompt_mode = gr.Dropdown(
                            label="Prompt Mode",
                            choices=["document", "free"],
                            value="document",
                        )
                        attn_impl = gr.Dropdown(
                            label="Attention",
                            choices=["auto", "eager", "flash_attention_2", "sdpa"],
                            value="auto",
                        )
                        precision = gr.Dropdown(
                            label="Precision",
                            choices=["auto", "float16", "bfloat16", "float32"],
                            value="auto",
                        )
                    with gr.Row():
                        model_name = gr.Textbox(
                            label="Model",
                            value="deepseek-ai/DeepSeek-OCR-2",
                        )
                        cuda_device = gr.Textbox(label="CUDA Device", value="0")
                    with gr.Row():
                        dpi = gr.Slider(label="DPI", minimum=96, maximum=300, value=144, step=12)
                        max_pages = gr.Number(
                            label="Max Pages (0 = all)",
                            value=0,
                            precision=0,
                        )
                    with gr.Row():
                        base_size = gr.Slider(label="Base Size", minimum=512, maximum=1280, value=1024, step=128)
                        image_size = gr.Slider(label="Image Size", minimum=512, maximum=1024, value=768, step=64)
                    with gr.Row():
                        max_new_tokens = gr.Slider(
                            label="Max New Tokens",
                            minimum=1024,
                            maximum=8192,
                            value=4096,
                            step=256,
                        )
                    with gr.Row():
                        crop_mode = gr.Checkbox(label="Crop Mode", value=True)
                        cache_model = gr.Checkbox(label="Keep Model Loaded", value=True)

                    with gr.Row():
                        run_btn = gr.Button("Run Transcription", variant="primary")
                        stop_btn = gr.Button("Stop", variant="stop")
                        clear_btn = gr.Button("Clear Model Cache")

                    status = gr.HTML(label="Status")
                    logs = gr.Textbox(label="Runtime Logs", lines=14, elem_classes=["mono"])

                with gr.Column(scale=6):
                    transcript_file = gr.File(label="Markdown File (.md)")
                    text_file = gr.File(label="Plain Text File (.txt)")
                    output_dir = gr.Textbox(label="Run Output Directory")
                    preview = gr.Textbox(label="Transcript Preview", lines=22, elem_classes=["mono"])

        run_event = run_btn.click(
            fn=run_transcription,
            inputs=[
                pdf_file,
                output_root,
                model_name,
                prompt_mode,
                attn_impl,
                precision,
                cuda_device,
                dpi,
                base_size,
                image_size,
                crop_mode,
                max_new_tokens,
                max_pages,
                cache_model,
            ],
            outputs=[status, logs, transcript_file, text_file, output_dir, preview],
        )
        stop_btn.click(
            fn=request_cancel,
            inputs=[],
            outputs=[status],
            cancels=[run_event],
            queue=False,
        )
        clear_btn.click(
            fn=clear_model_cache,
            inputs=[],
            outputs=[status, logs],
        )
    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the DeepSeek OCR 2 GUI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    demo = create_demo()
    demo.queue(default_concurrency_limit=1).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=True,
        css=THEME_CSS,
    )


if __name__ == "__main__":
    main()
