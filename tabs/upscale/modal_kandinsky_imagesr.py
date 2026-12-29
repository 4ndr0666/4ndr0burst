#!/usr/bin/env python3
"""Batch CLI image upscaler for Kandinsky-ImageSR-2.0 (BF16) on Modal.

Upscales a single image, a directory of images, or a glob pattern on a single
warm Modal GPU container, saving lossless PNG outputs directly to your local
machine with standardized auto-incrementing names (_001.png, _002.png, ...).

Cost-optimized defaults (4ndr0neering-v12 audit):
  - GPU fallback order: L4 ($0.74/hr, 24 GB) -> A10G ($1.10/hr) -> L40S ($1.99/hr) -> A100-40GB ($2.19/hr)
    (Kandinsky-ImageSR-2.0 BF16 peaks at ~9.35 GiB VRAM at x4, fitting resident on L4)
  - scaledown_window=20s (cuts idle tail by 67% vs 60s)
  - Snapshot-verified HF Volume cache check + HF_XET_HIGH_PERFORMANCE=1 + TF32
  - Live per-image & batch USD cost telemetry; exits non-zero when all files fail.
"""

import io
import os
import re
import sys
import tempfile
from pathlib import Path

import modal

APP_NAME = "kandinsky-imagesr-2-0"
MODEL_ID = "kandinskylab/Kandinsky-ImageSR-2.0"
WHEEL_URL = (
    "kandinsky-image-sr @ "
    "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/resolve/main/"
    "python/kandinsky_image_sr-1.1.1-py3-none-any.whl"
)
# Cheapest -> priciest Modal GPU order; 9.35 GiB peak VRAM fits resident on L4 (24 GB)
DEFAULT_GPU_FALLBACK = "L4,A10G,L40S,A100-40GB"
_gpu_env = os.environ.get("MODAL_GPU") or DEFAULT_GPU_FALLBACK
GPU_SPEC = [g.strip() for g in _gpu_env.split(",") if g.strip()] or DEFAULT_GPU_FALLBACK.split(",")
GPU_TYPE: str | list[str] = GPU_SPEC[0] if len(GPU_SPEC) == 1 else GPU_SPEC

MAX_OUTPUT_SIDE = 8192
CACHE_DIR = "/cache/hf"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VALID_SCALES = (1, 2, 4)

app = modal.App(APP_NAME)
hf_cache_vol = modal.Volume.from_name("kandinsky-imagesr-hf-cache", create_if_missing=True)

_hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
_HF_SECRETS = [modal.Secret.from_dict({"HF_TOKEN": _hf_token})] if _hf_token else []

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.10,<2.14",
        WHEEL_URL,
        "diffusers>=0.41.0",
        "accelerate>=1.7,<2",
        "transformers>=5.20,<6",
        "safetensors>=0.8,<0.9",
        "huggingface_hub>=1.32,<2",
        "hf_xet",
        "Pillow>=10",
    )
    .env({"HF_HOME": CACHE_DIR, "HF_XET_HIGH_PERFORMANCE": "1"})
)


def _gpu_rate_per_sec(gpu_name: str) -> float:
    """Modal GPU + ~0.07/hr baseline container CPU/RAM rate in USD/sec."""
    u = gpu_name.upper()
    if "L40S" in u:
        gpu_hr = 1.99
    elif "L4" in u:
        gpu_hr = 0.74
    elif "A100" in u and "80" in u:
        gpu_hr = 2.69
    elif "A100" in u:
        gpu_hr = 2.19
    elif "A10" in u:
        gpu_hr = 1.10
    elif "H100" in u:
        gpu_hr = 4.29
    elif "H200" in u:
        gpu_hr = 4.99
    else:
        gpu_hr = 1.99
    return (gpu_hr + 0.07) / 3600.0


def _fit_input_size(size: tuple[int, int], scale: int) -> tuple[int, int]:
    max_input_side = MAX_OUTPUT_SIDE // scale
    longest = max(size)
    if longest <= max_input_side:
        return size
    ratio = max_input_side / longest
    return max(1, round(size[0] * ratio)), max(1, round(size[1] * ratio))


@app.cls(
    gpu=GPU_TYPE,
    image=gpu_image,
    volumes={CACHE_DIR: hf_cache_vol},
    secrets=_HF_SECRETS,
    scaledown_window=20,
    max_containers=1,
    timeout=360,
    startup_timeout=600,
)
class KandinskyImageSRWorker:
    """Warm GPU worker running Kandinsky-ImageSR-2.0 in BF16."""

    @modal.enter()
    def load_model(self) -> None:
        import torch
        from kandinsky_image_sr import KandinskyImageSRPipeline

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        hf_cache_vol.reload()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        snap_dir = (
            Path(CACHE_DIR)
            / "hub"
            / f"models--{MODEL_ID.replace('/', '--')}"
            / "snapshots"
        )
        was_cached = snap_dir.is_dir() and any(snap_dir.iterdir())
        print(
            f"[WORKER] Loading {MODEL_ID} on {self.gpu_name} (cached={was_cached})...",
            flush=True,
        )

        self.pipe = KandinskyImageSRPipeline.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
        ).to(device)

        if not was_cached:
            print("[WORKER] Committing weights to Modal Volume...", flush=True)
            hf_cache_vol.commit()
        print(f"[WORKER] Model ready on {device.upper()}.", flush=True)

    @modal.method()
    def upscale_bytes(
        self,
        image_bytes: bytes,
        scale: int = 2,
        creativity: int = 4,
    ) -> tuple[bytes, str, float]:
        """Upscale a single image in memory and return lossless PNG bytes, summary, and USD cost."""
        import tempfile
        import time

        from kandinsky_image_sr.image_processor import to_srgb
        from kandinsky_image_sr.png import save_png
        from PIL import Image, ImageOps

        if scale not in VALID_SCALES:
            raise ValueError("scale must be 1, 2, or 4")
        if not 0 <= creativity <= 8:
            raise ValueError("creativity must be an integer between 0 and 8")

        t0 = time.perf_counter()
        img = to_srgb(ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB"))
        original_size = img.size
        fitted_size = _fit_input_size(original_size, scale)
        if fitted_size != original_size:
            img = img.resize(fitted_size, resample=Image.Resampling.LANCZOS)

        result = self.pipe(img, upscale_factor=scale, creativity=creativity).images[0]

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            save_png(result, tmp_path)
            out_bytes = tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)

        elapsed = time.perf_counter() - t0
        est_usd = elapsed * _gpu_rate_per_sec(self.gpu_name)
        size_mb = len(out_bytes) / (1024 * 1024)
        summary = (
            f"{img.width}x{img.height} -> {result.width}x{result.height}"
            f" | x{scale} c{creativity} | {elapsed:.1f}s (~{est_usd * 100:.2f}c) | {size_mb:.1f} MB | {self.gpu_name}"
        )
        if fitted_size != original_size:
            summary += f" (resized from {original_size[0]}x{original_size[1]})"
        return out_bytes, summary, est_usd


DEFAULT_OUT_DIR = str(Path.home() / "kardinsky" / "upscaled")


def _atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Write bytes atomically via mkstemp + fsync + os.replace, cleaning up on error."""
    target = path.expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        return target
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _sanitize_stem(stem: str) -> str:
    cleaned = re.sub(r"\s+", "_", stem.strip())
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return cleaned or "image"


def _next_output_path(out_dir: Path, src_stem: str, scale: int, creativity: int) -> Path:
    """Return a standardized, non-colliding path: <stem>_x<scale>_c<creativity>_001.png, _002.png, ..."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem_prefix = f"{_sanitize_stem(src_stem)}_x{scale}_c{creativity}"
    idx = 1
    while True:
        cand = out_dir / f"{stem_prefix}_{idx:03d}.png"
        if not cand.exists():
            return cand
        idx += 1


def _collect_inputs(input_path: str, pattern: str, recursive: bool) -> list[Path]:
    src = Path(input_path).expanduser()
    if not src.exists():
        raise FileNotFoundError(f"Input path does not exist: {src}")
    if src.is_file():
        if src.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(
                f"Unsupported image extension '{src.suffix}' for {src}. Supported: {', '.join(sorted(IMAGE_EXTS))}"
            )
        return [src]
    if pattern:
        matches = sorted(src.rglob(pattern) if recursive else src.glob(pattern))
        return [p for p in matches if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    candidates = sorted(src.rglob("*") if recursive else src.iterdir())
    return [p for p in candidates if p.is_file() and p.suffix.lower() in IMAGE_EXTS]


@app.local_entrypoint()
def main(
    input_path: str = "",
    manifest: str = "",
    output_dir: str = DEFAULT_OUT_DIR,
    scale: int = 2,
    creativity: int = 4,
    pattern: str = "",
    recursive: bool = False,
) -> None:
    """Upscale one image, a folder, or a newline-delimited manifest file on a warm Modal GPU."""
    if scale not in VALID_SCALES:
        print(f"Invalid --scale '{scale}'. Valid: {', '.join(map(str, VALID_SCALES))}", file=sys.stderr, flush=True)
        raise SystemExit(2)
    if not (0 <= creativity <= 8):
        print(f"Invalid --creativity '{creativity}'. Valid range: 0 to 8.", file=sys.stderr, flush=True)
        raise SystemExit(2)

    if manifest:
        mpath = Path(manifest).expanduser()
        if not mpath.is_file():
            print(f"Error: --manifest not found: {mpath}", file=sys.stderr, flush=True)
            raise SystemExit(2)
        raw_entries = [
            Path(line.strip()).expanduser()
            for line in mpath.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        missing = [f for f in raw_entries if not f.exists()]
        if missing:
            print(f"Error: manifest contains missing file(s): {', '.join(str(m) for m in missing[:3])}", file=sys.stderr, flush=True)
            raise SystemExit(2)
        expanded: list[Path] = []
        seen_paths: set[Path] = set()
        for entry_p in raw_entries:
            if entry_p.is_dir():
                for found in _collect_inputs(str(entry_p), pattern=pattern, recursive=recursive):
                    key = found.resolve()
                    if key not in seen_paths:
                        seen_paths.add(key)
                        expanded.append(found)
            else:
                if entry_p.suffix.lower() not in IMAGE_EXTS:
                    print(f"Error: manifest contains unsupported image file(s): {entry_p}", file=sys.stderr, flush=True)
                    raise SystemExit(2)
                key = entry_p.resolve()
                if key not in seen_paths:
                    seen_paths.add(key)
                    expanded.append(entry_p)
        files = expanded
        src_root = None
    elif input_path:
        try:
            files = _collect_inputs(input_path, pattern=pattern, recursive=recursive)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr, flush=True)
            raise SystemExit(2) from exc
        src_root = Path(input_path).expanduser()
    else:
        print("Provide --input-path or --manifest.", file=sys.stderr, flush=True)
        raise SystemExit(2)

    if not files:
        print("No supported image files found.", file=sys.stderr, flush=True)
        raise SystemExit(2)

    out_root = Path(output_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    worker = KandinskyImageSRWorker()
    total = len(files)
    done = 0
    failed = 0
    total_usd = 0.0

    img_label = f"{total} image" if total == 1 else f"{total} images"
    print(
        f"Batch: {img_label} | scale=x{scale} | creativity={creativity} | out={out_root.resolve()}",
        flush=True,
    )

    for idx, img_path in enumerate(files, start=1):
        rel = img_path.relative_to(src_root) if (src_root is not None and src_root.is_dir()) else Path(img_path.name)
        target_dir = out_root / rel.parent
        out_path = _next_output_path(target_dir, img_path.stem, scale, creativity)
        display_rel = str(rel.parent / out_path.name) if str(rel.parent) not in ("", ".") else out_path.name

        print(f"[{idx}/{total}] Upscaling {img_path.name} -> {display_rel} ...", flush=True)
        try:
            out_bytes, summary, est_usd = worker.upscale_bytes.remote(
                img_path.read_bytes(),
                scale=scale,
                creativity=creativity,
            )
            _atomic_write_bytes(out_path, out_bytes)
            done += 1
            total_usd += est_usd
            print(f"[{idx}/{total}] OK: {display_rel} ({summary})", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[{idx}/{total}] FAIL: {img_path.name} -> {exc}", flush=True)

    print(
        f"\nFinished: {done} upscaled, {failed} failed | inference compute: ~${total_usd:.4f} (~{total_usd * 100:.2f}c) -> {out_root.resolve()}",
        flush=True,
    )
    if done == 0 and failed > 0:
        raise SystemExit(1)
