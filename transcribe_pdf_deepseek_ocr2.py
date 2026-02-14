from __future__ import annotations

import argparse
import os
import re
import shutil
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import fitz
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer


DEFAULT_MODEL = "deepseek-ai/DeepSeek-OCR-2"
DEFAULT_PRECISION = "auto"
DOCUMENT_PROMPT = "<image>\n<|grounding|>Convert the document to markdown."
FREE_PROMPT = "<image>\nFree OCR."
REF_PATTERN = re.compile(r"(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)", re.DOTALL)
ProgressCallback = Callable[[str], None]
CancelCheck = Callable[[], bool]

warnings.filterwarnings(
    "ignore",
    message=r"`do_sample` is set to `False`.*`temperature` is set to `0\.0`.*",
    category=UserWarning,
)


def choose_prompt(mode: str) -> str:
    if mode == "free":
        return FREE_PROMPT
    return DOCUMENT_PROMPT


def choose_attn_impl(mode: str) -> str:
    if mode != "auto":
        return mode
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except Exception:
        return "eager"


def resolve_precision_dtype(precision: str) -> torch.dtype:
    value = precision.strip().lower()
    if value == "float16":
        return torch.float16
    if value == "bfloat16":
        return torch.bfloat16
    if value == "float32":
        return torch.float32
    if value != "auto":
        raise ValueError(f"Unsupported precision: {precision}")

    if not torch.cuda.is_available():
        return torch.float32

    major, _minor = torch.cuda.get_device_capability(0)
    if major >= 8:
        return torch.bfloat16
    return torch.float16


def _emit(progress: ProgressCallback | None, message: str) -> None:
    print(message)
    if progress is not None:
        progress(message)


def render_pdf_pages(pdf_path: Path, pages_dir: Path, dpi: int, max_pages: int | None) -> list[Path]:
    pages_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    try:
        page_count = doc.page_count if max_pages is None else min(doc.page_count, max_pages)
        matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        page_paths: list[Path] = []
        for i in range(page_count):
            page = doc[i]
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            page_path = pages_dir / f"page_{i + 1:04d}.png"
            pix.save(str(page_path))
            page_paths.append(page_path)
        return page_paths
    finally:
        doc.close()


def clean_ocr_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"<[^>\n]*end[^>\n]*sentence[^>\n]*>", "", text, flags=re.IGNORECASE)

    image_idx = 0
    for full, label, _coords in REF_PATTERN.findall(text):
        if label.strip().lower() == "image":
            replacement = f"![image](images/extracted_{image_idx:03d}.jpg)"
            image_idx += 1
        else:
            replacement = ""
        text = text.replace(full, replacement)

    text = text.replace("\\coloneqq", ":=").replace("\\eqqcolon", "=:")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def optimize_markdown(markdown_text: str) -> str:
    text = markdown_text
    text = re.sub(r"^\s*!\[[^\]]*\]\([^)]+\)\s*$", "", text, flags=re.MULTILINE)
    text = text.replace("閳?", "-")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def markdown_to_text(markdown_text: str) -> str:
    text = markdown_text
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^>\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"`{1,3}", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def cleanup_generated_images(rendered_pages_dir: Path, page_runs_dir: Path) -> None:
    for path in (rendered_pages_dir, page_runs_dir):
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _try_token_id(tokenizer, token: str) -> int | None:
    try:
        token_id = tokenizer.convert_tokens_to_ids(token)
    except Exception:
        return None
    if token_id is None:
        return None
    if isinstance(token_id, int) and token_id >= 0:
        return token_id
    return None


def _resolve_special_ids(tokenizer, model=None) -> tuple[int, int]:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)

    generation_config = getattr(model, "generation_config", None)
    if eos_id is None and generation_config is not None:
        eos_id = getattr(generation_config, "eos_token_id", None)
    if pad_id is None and generation_config is not None:
        pad_id = getattr(generation_config, "pad_token_id", None)

    if eos_id is None:
        for tok in ("</s>", "<|eos|>", "<|endoftext|>"):
            maybe = _try_token_id(tokenizer, tok)
            if maybe is not None:
                eos_id = maybe
                break

    if pad_id is None:
        for tok in ("<|pad|>", "<pad>", "</s>"):
            maybe = _try_token_id(tokenizer, tok)
            if maybe is not None:
                pad_id = maybe
                break

    if eos_id is None:
        bos_id = getattr(tokenizer, "bos_token_id", None)
        eos_id = bos_id if isinstance(bos_id, int) and bos_id >= 0 else 0

    if pad_id is None:
        pad_id = eos_id

    return int(eos_id), int(pad_id)


def _build_attempts(initial_crop: bool, initial_max_new_tokens: int) -> list[tuple[bool, int]]:
    max_tokens_values = [
        initial_max_new_tokens,
        min(initial_max_new_tokens, 6144),
        min(initial_max_new_tokens, 4096),
        min(initial_max_new_tokens, 3072),
        min(initial_max_new_tokens, 2048),
    ]
    attempts: list[tuple[bool, int]] = []
    seen: set[tuple[bool, int]] = set()
    crop_values = [initial_crop] + ([False] if initial_crop else [])
    for crop_value in crop_values:
        for max_tokens in max_tokens_values:
            item = (crop_value, max_tokens)
            if item in seen:
                continue
            seen.add(item)
            attempts.append(item)
    return attempts


def run_page_infer(
    model,
    tokenizer,
    prompt: str,
    page_image: Path,
    page_run_dir: Path,
    base_size: int,
    image_size: int,
    crop_mode: bool,
    max_new_tokens: int,
) -> str:
    page_run_dir.mkdir(parents=True, exist_ok=True)
    eos_id, pad_id = _resolve_special_ids(tokenizer, model=model)
    attempts = _build_attempts(crop_mode, max_new_tokens)

    for idx, (crop_flag, max_tokens) in enumerate(attempts):
        if idx > 0:
            torch.cuda.empty_cache()
            print(
                f"[warn] OOM fallback retry: crop_mode={str(crop_flag)} max_new_tokens={max_tokens}"
            )

        original_generate = model.generate

        def guarded_generate(*args, **kwargs):
            input_ids = kwargs.get("input_ids")
            if input_ids is None and args and torch.is_tensor(args[0]):
                input_ids = args[0]

            if input_ids is not None and "attention_mask" not in kwargs:
                kwargs["attention_mask"] = torch.ones_like(input_ids, dtype=torch.long)

            if kwargs.get("eos_token_id") is None and eos_id is not None:
                kwargs["eos_token_id"] = eos_id

            if kwargs.get("pad_token_id") is None and pad_id is not None:
                kwargs["pad_token_id"] = pad_id

            current_max_tokens = kwargs.get("max_new_tokens")
            if current_max_tokens is None or int(current_max_tokens) > int(max_tokens):
                kwargs["max_new_tokens"] = int(max_tokens)

            if kwargs.get("do_sample") is False and "temperature" in kwargs:
                kwargs.pop("temperature", None)

            return original_generate(*args, **kwargs)

        model.generate = guarded_generate
        try:
            try:
                with torch.inference_mode():
                    raw = model.infer(
                        tokenizer,
                        prompt=prompt,
                        image_file=str(page_image),
                        output_path=str(page_run_dir),
                        base_size=base_size,
                        image_size=image_size,
                        crop_mode=crop_flag,
                        save_results=False,
                        eval_mode=True,
                    )
                if isinstance(raw, str) and raw.strip():
                    return clean_ocr_text(raw)
            except RuntimeError as exc:
                if _is_oom_error(exc):
                    continue
                raise
            except Exception:
                pass

            with torch.inference_mode():
                model.infer(
                    tokenizer,
                    prompt=prompt,
                    image_file=str(page_image),
                    output_path=str(page_run_dir),
                    base_size=base_size,
                    image_size=image_size,
                    crop_mode=crop_flag,
                    save_results=True,
                    eval_mode=False,
                )
            result_file = page_run_dir / "result.mmd"
            if result_file.exists():
                return clean_ocr_text(result_file.read_text(encoding="utf-8", errors="ignore"))
        except RuntimeError as exc:
            if _is_oom_error(exc):
                continue
            raise
        finally:
            model.generate = original_generate

    return ""


@dataclass
class OCRResult:
    transcript_path: Path
    text_path: Path
    transcript_text: str
    page_count: int
    elapsed_seconds: float


class DeepSeekOCR2Runner:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        attn_impl: str = "auto",
        precision: str = DEFAULT_PRECISION,
        cuda_device: str = "0",
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        self.model_name = model_name
        self.attn_impl = choose_attn_impl(attn_impl)
        self.precision = precision
        self.cuda_device = cuda_device
        self.progress_callback = progress_callback
        self._model = None
        self._tokenizer = None
        self._dtype = None

    @property
    def model(self):
        return self._model

    @property
    def tokenizer(self):
        return self._tokenizer

    def load(self, force_reload: bool = False) -> None:
        if self._model is not None and self._tokenizer is not None and not force_reload:
            return
        os.environ["CUDA_VISIBLE_DEVICES"] = self.cuda_device
        os.environ.setdefault(
            "PYTORCH_CUDA_ALLOC_CONF",
            "expandable_segments:True,max_split_size_mb:128",
        )
        if not torch.cuda.is_available():
            raise RuntimeError("DeepSeek-OCR-2 infer() requires CUDA; no CUDA device is available.")
        self._dtype = resolve_precision_dtype(self.precision)
        _emit(self.progress_callback, f"[info] Loading model: {self.model_name}")
        _emit(self.progress_callback, f"[info] Attention implementation: {self.attn_impl}")
        _emit(self.progress_callback, f"[info] Precision: {self.precision} -> {self._dtype}")
        _emit(self.progress_callback, f"[info] CUDA device: {self.cuda_device}")

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        self._model = AutoModel.from_pretrained(
            self.model_name,
            _attn_implementation=self.attn_impl,
            trust_remote_code=True,
            use_safetensors=True,
        )
        self._model = self._model.eval().cuda().to(self._dtype)
        generation_config = getattr(self._model, "generation_config", None)
        if generation_config is not None:
            generation_config.temperature = None
            if getattr(generation_config, "eos_token_id", None) is None:
                generation_config.eos_token_id = getattr(self._tokenizer, "eos_token_id", 0)
            if getattr(generation_config, "pad_token_id", None) is None:
                generation_config.pad_token_id = getattr(generation_config, "eos_token_id", 0)

    def transcribe_pdf(
        self,
        input_pdf: str | Path,
        output_dir: str | Path,
        prompt_mode: str = "document",
        dpi: int = 144,
        base_size: int = 1024,
        image_size: int = 768,
        crop_mode: bool = True,
        max_new_tokens: int = 4096,
        max_pages: int | None = None,
        cancel_check: CancelCheck | None = None,
        cleanup_images: bool = True,
    ) -> OCRResult:
        self.load(force_reload=False)
        assert self.model is not None
        assert self.tokenizer is not None

        pdf_path = Path(input_pdf).resolve()
        out_dir = Path(output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        if not pdf_path.exists():
            raise FileNotFoundError(f"Input PDF not found: {pdf_path}")

        prompt = choose_prompt(prompt_mode)
        pages_dir = out_dir / "rendered_pages"
        page_run_root = out_dir / "page_runs"

        _emit(self.progress_callback, "[info] Rendering PDF pages...")
        page_images = render_pdf_pages(pdf_path, pages_dir, dpi, max_pages)
        _emit(self.progress_callback, f"[info] Rendered {len(page_images)} pages")

        combined_pages: list[str] = []
        start = time.time()
        for idx, page_image in enumerate(page_images, start=1):
            if cancel_check is not None and cancel_check():
                _emit(self.progress_callback, "[warn] Cancel requested. Stopping before next page.")
                raise InterruptedError("Transcription canceled by user.")
            _emit(self.progress_callback, f"[info] OCR page {idx}/{len(page_images)}: {page_image.name}")
            page_run_dir = page_run_root / f"page_{idx:04d}"
            page_text = run_page_infer(
                model=self.model,
                tokenizer=self.tokenizer,
                prompt=prompt,
                page_image=page_image,
                page_run_dir=page_run_dir,
                base_size=base_size,
                image_size=image_size,
                crop_mode=crop_mode,
                max_new_tokens=max_new_tokens,
            )
            combined_pages.append(f"\n<--- Page {idx:04d} --->\n\n{page_text}\n")
            if cancel_check is not None and cancel_check():
                _emit(self.progress_callback, "[warn] Cancel requested. Stopping after current page.")
                raise InterruptedError("Transcription canceled by user.")

        raw_markdown = "".join(combined_pages)
        transcript_text = optimize_markdown(raw_markdown)
        transcript_path = out_dir / f"{pdf_path.stem}.deepseek_ocr2.md"
        text_path = out_dir / f"{pdf_path.stem}.deepseek_ocr2.txt"
        transcript_path.write_text(transcript_text, encoding="utf-8")
        text_path.write_text(markdown_to_text(transcript_text), encoding="utf-8")

        if cleanup_images:
            cleanup_generated_images(pages_dir, page_run_root)

        elapsed = time.time() - start
        _emit(self.progress_callback, f"[done] Wrote transcript: {transcript_path}")
        _emit(self.progress_callback, f"[done] Wrote plain text: {text_path}")
        if cleanup_images:
            _emit(self.progress_callback, "[done] Deleted generated image/intermediate files.")
        _emit(self.progress_callback, f"[done] Total OCR time: {elapsed:.1f}s")
        return OCRResult(
            transcript_path=transcript_path,
            text_path=text_path,
            transcript_text=transcript_text,
            page_count=len(page_images),
            elapsed_seconds=elapsed,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe a PDF with DeepSeek OCR 2.")
    parser.add_argument("--input-pdf", required=True, help="Input PDF path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--model-name", default=DEFAULT_MODEL, help="HF model name")
    parser.add_argument("--prompt-mode", choices=["document", "free"], default="document")
    parser.add_argument("--attn-impl", choices=["auto", "sdpa", "eager", "flash_attention_2"], default="auto")
    parser.add_argument("--precision", choices=["auto", "bfloat16", "float16", "float32"], default=DEFAULT_PRECISION)
    parser.add_argument("--cuda-device", default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--dpi", type=int, default=144, help="PDF rasterization DPI")
    parser.add_argument("--base-size", type=int, default=1024)
    parser.add_argument("--image-size", type=int, default=768)
    parser.add_argument("--crop-mode", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--max-pages", type=int, default=None, help="Optional page limit for testing")
    parser.add_argument("--cleanup-images", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runner = DeepSeekOCR2Runner(
        model_name=args.model_name,
        attn_impl=args.attn_impl,
        precision=args.precision,
        cuda_device=args.cuda_device,
    )
    runner.transcribe_pdf(
        input_pdf=args.input_pdf,
        output_dir=args.output_dir,
        prompt_mode=args.prompt_mode,
        dpi=args.dpi,
        base_size=args.base_size,
        image_size=args.image_size,
        crop_mode=args.crop_mode,
        max_new_tokens=args.max_new_tokens,
        max_pages=args.max_pages,
        cleanup_images=args.cleanup_images,
    )


if __name__ == "__main__":
    Image.MAX_IMAGE_PIXELS = None
    main()

