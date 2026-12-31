#!/usr/bin/env python3
"""Batch CLI image editor for FireRed-Experimental-Turbo on Modal (locked to 2K high_detail).

Runs FireRed-Image-Edit-1.1 + prithivMLmods/Qwen-Image-Edit-Rapid-AIO-V23 (FP8)
on a single warm Modal GPU container (L40S -> A100-40GB -> A100-80GB), saving
lossless PNG outputs directly to your local machine with zero Gradio/browser
timeouts and zero telemetry/dataset logging.

Cost-optimized defaults (4ndr0neering-v12 audit):
  - GPU fallback order: L40S ($1.99/hr) -> A100-40GB ($2.19/hr) -> A100-80GB ($2.69/hr)
  - scaledown_window=20s (cuts idle tail to ~1.1c per session)
  - Lazy-loads style LoRAs only when style != "none" (faster cold starts)
  - On <50 GiB GPUs, offloads ~14.5 GiB text_encoder immediately after step 0 (not step N-1)
    and guards finally cleanup to avoid redundant CPU transfers/GC on happy-path completion.
"""

import io
import os
import random
import re
import sys
import tempfile
from pathlib import Path

import modal

APP_NAME = "firered-experimental-turbo"
SPACE_REPO_URL = "https://huggingface.co/spaces/someone-in-the-world/FireRed-Experimental-Turbo"
TRANSFORMER_ID = "prithivMLmods/Qwen-Image-Edit-Rapid-AIO-V23"
PIPELINE_ID = "FireRedTeam/FireRed-Image-Edit-1.1"
SPACE_CODE_DIR = "/opt/firered"

DEFAULT_MODE = "high_detail"
DEFAULT_STEPS = 4
DEFAULT_STYLE = "none"
DEFAULT_PROMPT = (
    "Restore and upscale the image with improved clarity, recovered shadow detail, "
    "and reduced compression artifacts. Keep all original content intact.\n"
    "Remove noise and grain, recover fine texture in skin and fabric, and produce "
    "a clean, sharp result.\n"
    "Enhance and upscale the image with sharper detail, improved texture clarity, "
    "and natural color depth. Preserve the original composition and lighting."
)

DEFAULT_GPU_FALLBACK = "L40S,A100-40GB,A100-80GB"
_gpu_env = os.environ.get("MODAL_GPU") or DEFAULT_GPU_FALLBACK
GPU_SPEC = [g.strip() for g in _gpu_env.split(",") if g.strip()] or DEFAULT_GPU_FALLBACK.split(",")
GPU_TYPE: str | list[str] = GPU_SPEC[0] if len(GPU_SPEC) == 1 else GPU_SPEC

CACHE_DIR = "/cache/hf"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VALID_STYLES = ("none", "anything2real")
MAX_SEED = 2**31 - 1

app = modal.App(APP_NAME)
hf_cache_vol = modal.Volume.from_name("firered-edit-hf-cache", create_if_missing=True)

_hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
_HF_SECRETS = [modal.Secret.from_dict({"HF_TOKEN": _hf_token})] if _hf_token else []

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.13.0",
        "torchvision==0.28.0",
        "diffusers==0.39.0",
        "transformers==4.57.1",
        "accelerate==1.14.0",
        "peft==0.19.1",
        "bitsandbytes==0.49.2",
        "huggingface_hub",
        "sentencepiece",
        "hf_xet",
        "Pillow>=10",
        "numpy",
    )
    .run_commands(
        f"GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 {SPACE_REPO_URL} {SPACE_CODE_DIR}"
    )
    .env({"HF_HOME": CACHE_DIR, "HF_XET_HIGH_PERFORMANCE": "1", "PYTHONPATH": SPACE_CODE_DIR})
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


def _patch_fp8_modules(model) -> int:
    """JIT-upcast FP8 Linear and RMSNorm weights to activation dtype (~19 GB vs ~38 GB)."""
    import types

    import torch
    from diffusers.models.normalization import RMSNorm

    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)

    def _fp8_linear_forward(self, x):
        w = self.weight.to(x.dtype) if self.weight.dtype in fp8_dtypes else self.weight
        b = self.bias.to(x.dtype) if (self.bias is not None and self.bias.dtype in fp8_dtypes) else self.bias
        return torch.nn.functional.linear(x, w, b)

    def _fp8_rmsnorm_forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        if self.weight is not None:
            w = self.weight.to(input_dtype) if self.weight.dtype in fp8_dtypes else self.weight
            if w.dtype in (torch.float16, torch.bfloat16):
                hidden_states = hidden_states.to(w.dtype)
            hidden_states = hidden_states * w
            if self.bias is not None:
                b = self.bias.to(hidden_states.dtype) if self.bias.dtype in fp8_dtypes else self.bias
                hidden_states = hidden_states + b
        else:
            hidden_states = hidden_states.to(input_dtype)
        return hidden_states

    count = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Linear) and module.weight.dtype in fp8_dtypes:
            module.forward = types.MethodType(_fp8_linear_forward, module)
            module.compute_dtype = torch.bfloat16
            count += 1
        elif isinstance(module, RMSNorm) and module.weight is not None and module.weight.dtype in fp8_dtypes:
            module.forward = types.MethodType(_fp8_rmsnorm_forward, module)
            count += 1
    return count


@app.cls(
    gpu=GPU_TYPE,
    image=gpu_image,
    volumes={CACHE_DIR: hf_cache_vol},
    secrets=_HF_SECRETS,
    scaledown_window=20,
    max_containers=1,
    timeout=600,
    startup_timeout=900,
)
class FireRedEditWorker:
    """Warm GPU worker running FireRed-Image-Edit-1.1 + Qwen-Image-Edit-Rapid-AIO-V23."""

    @modal.enter()
    def load_model(self) -> None:
        import sys

        import torch

        if SPACE_CODE_DIR not in sys.path:
            sys.path.insert(0, SPACE_CODE_DIR)

        from qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
        from qwenimage.qwen_fa3_processor import QwenDoubleStreamAttnProcessorFA3
        from qwenimage.transformer_qwenimage import QwenImageTransformer2DModel

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        hf_cache_vol.reload()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )

        hub_dir = Path(CACHE_DIR) / "hub"
        t_snap = hub_dir / f"models--{TRANSFORMER_ID.replace('/', '--')}" / "snapshots"
        p_snap = hub_dir / f"models--{PIPELINE_ID.replace('/', '--')}" / "snapshots"
        t_cached = t_snap.is_dir() and any(t_snap.iterdir())
        p_cached = p_snap.is_dir() and any(p_snap.iterdir())
        print(
            f"[WORKER] Loading FireRed on {self.gpu_name} ({vram_gb:.1f} GB VRAM, cached={t_cached and p_cached})...",
            flush=True,
        )

        transformer = QwenImageTransformer2DModel.from_pretrained(
            TRANSFORMER_ID,
            torch_dtype=torch.float8_e4m3fn,
            device_map={"": self.device},
        )
        if not t_cached:
            print("[WORKER] Committing transformer weights to Modal Volume...", flush=True)
            hf_cache_vol.commit()
        n_patched = _patch_fp8_modules(transformer)
        transformer.set_attn_processor(QwenDoubleStreamAttnProcessorFA3())
        print(f"[WORKER] FP8 transformer ready ({n_patched} modules patched).", flush=True)

        self.pipe = QwenImageEditPlusPipeline.from_pretrained(
            PIPELINE_ID,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
        )
        if not p_cached:
            print("[WORKER] Committing pipeline weights to Modal Volume...", flush=True)
            hf_cache_vol.commit()

        # encode_prompt only reads hidden_states; dropping lm_head frees ~1 GB VRAM.
        self.pipe.text_encoder.lm_head = torch.nn.Identity()
        self.pipe.vae.to(self.device)
        self.pipe.vae.enable_tiling(
            tile_sample_min_height=1024,
            tile_sample_min_width=1024,
        )

        # On <50 GiB GPUs (L40S / A100-40GB), offload ~14.5 GiB bf16 text_encoder
        # immediately after encode_prompt (step 0) so denoising & 2K VAE decode have full headroom.
        self._offload_te = vram_gb < 50.0
        if not self._offload_te:
            self.pipe.text_encoder.to(self.device)
        else:
            print(
                f"[WORKER] {vram_gb:.1f} GiB VRAM (<50 GiB): text_encoder will offload after step 0.",
                flush=True,
            )

        self.loaded_styles: set[str] = set()
        print("[WORKER] Model ready on CUDA.", flush=True)

    def _ensure_style_lora(self, style) -> None:
        if not style.uses_lora or style.key in self.loaded_styles:
            return
        lora_snap = (
            Path(CACHE_DIR)
            / "hub"
            / f"models--{style.repo.replace('/', '--')}"
            / "snapshots"
        )
        was_cached = lora_snap.is_dir() and any(lora_snap.iterdir())
        print(f"[WORKER] Lazy-loading style LoRA: {style.key} (cached={was_cached})...", flush=True)
        self.pipe.load_lora_weights(
            style.repo,
            weight_name=style.weight_name,
            adapter_name=style.adapter_name,
        )
        self.loaded_styles.add(style.key)
        if not was_cached:
            hf_cache_vol.commit()

    @modal.method()
    def edit_bytes(
        self,
        images_bytes: list[bytes],
        prompt: str = DEFAULT_PROMPT,
        steps: int = DEFAULT_STEPS,
        seed: int = -1,
        style_key: str = DEFAULT_STYLE,
    ) -> tuple[bytes, str, float]:
        """Edit one or more reference images in 2K high_detail mode and return PNG bytes, summary, and USD cost."""
        import gc
        import sys
        import time

        import torch
        from PIL import Image, ImageOps

        if SPACE_CODE_DIR not in sys.path:
            sys.path.insert(0, SPACE_CODE_DIR)

        from dimensions import compute_output_dimensions
        from mode import Mode
        from styles import style_from_value

        if not images_bytes:
            raise ValueError("At least one input image is required.")

        mode_enum = Mode.HIGH_DETAIL
        style = style_from_value(style_key)
        raw_prompt = prompt if (prompt and prompt.strip()) else DEFAULT_PROMPT
        final_prompt = style.build_prompt(raw_prompt)

        steps = max(1, min(50, int(steps)))
        actual_seed = random.randint(0, MAX_SEED) if seed < 0 else int(seed) % (MAX_SEED + 1)

        pil_images: list[Image.Image] = []
        for raw in images_bytes:
            im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
            pil_images.append(im)

        in_w, in_h = pil_images[0].size
        out_w, out_h = compute_output_dimensions(in_w, in_h, mode_enum.max_dim)

        if style.uses_lora:
            self._ensure_style_lora(style)
            self.pipe.enable_lora()
            self.pipe.set_adapters([style.adapter_name], adapter_weights=[style.scale])
        elif self.loaded_styles:
            self.pipe.disable_lora()

        t0 = time.perf_counter()
        te_on_gpu = False

        def _step_cb(pipeline, step_idx, timestep, cb_kwargs):
            nonlocal te_on_gpu
            if self._offload_te and te_on_gpu and step_idx == 0:
                pipeline.text_encoder.to("cpu")
                te_on_gpu = False
                torch.cuda.empty_cache()
            return cb_kwargs

        try:
            if self._offload_te:
                te_on_gpu = True
                self.pipe.text_encoder.to(self.device)
            generator = torch.Generator(device=self.device).manual_seed(actual_seed)
            result = self.pipe(
                image=pil_images,
                prompt=final_prompt,
                height=out_h,
                width=out_w,
                num_inference_steps=steps,
                generator=generator,
                true_cfg_scale=1.0,
                callback_on_step_end=_step_cb,
                callback_on_step_end_tensor_inputs=["latents"],
            ).images[0]
        finally:
            if self._offload_te and te_on_gpu:
                self.pipe.text_encoder.to("cpu")
                gc.collect()
                torch.cuda.empty_cache()

        buf = io.BytesIO()
        result.save(buf, format="PNG")
        out_bytes = buf.getvalue()

        elapsed = time.perf_counter() - t0
        est_usd = elapsed * _gpu_rate_per_sec(self.gpu_name)
        size_mb = len(out_bytes) / (1024 * 1024)
        summary = (
            f"{in_w}x{in_h} -> {result.width}x{result.height}"
            f" | {mode_enum.value} s{steps} style={style.key} seed={actual_seed}"
            f" | {elapsed:.1f}s (~{est_usd * 100:.2f}c) | {size_mb:.1f} MB | {self.gpu_name}"
        )
        return out_bytes, summary, est_usd


DEFAULT_OUT_DIR = str(Path.home() / "firered" / "edited")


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


def _next_output_path(out_dir: Path, src_stem: str, steps: int, style: str) -> Path:
    """Return a standardized, non-colliding path: <stem>_2k_s<steps>[_<style>]_001.png."""
    out_dir.mkdir(parents=True, exist_ok=True)
    style_tag = f"_{style}" if style and style != "none" else ""
    stem_prefix = f"{_sanitize_stem(src_stem)}_2k_s{steps}{style_tag}"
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


def _expand_manifest_paths(
    manifest_path: Path,
    *,
    pattern: str = "",
    recursive: bool = False,
    flag_name: str = "--manifest",
) -> list[Path]:
    if not manifest_path.is_file():
        print(f"Error: {flag_name} not found: {manifest_path}", file=sys.stderr, flush=True)
        raise SystemExit(2)
    raw_entries = [
        Path(line.strip()).expanduser()
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    missing = [p for p in raw_entries if not p.exists()]
    if missing:
        print(
            f"Error: {flag_name} contains missing path(s): {', '.join(str(m) for m in missing[:3])}",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2)
    expanded: list[Path] = []
    seen: set[Path] = set()
    for entry in raw_entries:
        try:
            collected = _collect_inputs(str(entry), pattern=pattern, recursive=recursive)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr, flush=True)
            raise SystemExit(2) from exc
        for f in collected:
            key = f.resolve()
            if key not in seen:
                seen.add(key)
                expanded.append(f)
    return expanded


@app.local_entrypoint()
def main(
    input_path: str = "",
    manifest: str = "",
    ref_image: str = "",
    ref_image_manifest: str = "",
    output_dir: str = DEFAULT_OUT_DIR,
    prompt: str = DEFAULT_PROMPT,
    steps: int = DEFAULT_STEPS,
    seed: int = -1,
    style: str = DEFAULT_STYLE,
    combine: bool = False,
    pattern: str = "",
    recursive: bool = False,
) -> None:
    """Edit one image, a folder, a manifest, or multi-reference inputs on a warm Modal GPU in 2K high_detail mode."""
    if style not in VALID_STYLES:
        print(f"Invalid --style '{style}'. Choose from: {', '.join(VALID_STYLES)}", file=sys.stderr, flush=True)
        raise SystemExit(2)
    if not (1 <= steps <= 50):
        print(f"Invalid --steps '{steps}'. Valid range: 1 to 50.", file=sys.stderr, flush=True)
        raise SystemExit(2)
    if seed < -1 or seed > MAX_SEED:
        print(f"Invalid --seed '{seed}'. Valid range: -1 to {MAX_SEED}.", file=sys.stderr, flush=True)
        raise SystemExit(2)
    effective_prompt = prompt if prompt.strip() else DEFAULT_PROMPT

    if manifest:
        files = _expand_manifest_paths(
            Path(manifest).expanduser(),
            pattern=pattern,
            recursive=recursive,
            flag_name="--manifest",
        )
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

    ref_files: list[Path] = []
    if ref_image_manifest:
        ref_files = _expand_manifest_paths(
            Path(ref_image_manifest).expanduser(),
            pattern="",
            recursive=False,
            flag_name="--ref-image-manifest",
        )
    elif ref_image:
        try:
            ref_files = _collect_inputs(ref_image, pattern="", recursive=False)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr, flush=True)
            raise SystemExit(2) from exc

    out_root = Path(output_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    worker = FireRedEditWorker()
    total_inputs = len(files) + len(ref_files) if combine else len(files)
    file_label = f"{total_inputs} file" if total_inputs == 1 else f"{total_inputs} files"
    if combine:
        mode_desc = "multi-ref combined"
    elif ref_files:
        mode_desc = f"per-image + {len(ref_files)} ref"
    else:
        mode_desc = "per-image"
    print(
        f"Job: {file_label} ({mode_desc})"
        f" | mode={DEFAULT_MODE} | steps={steps} | style={style} | seed={'random' if seed < 0 else seed}"
        f" | out={out_root.resolve()}",
        flush=True,
    )

    if combine:
        all_refs = [*files, *ref_files]
        stem = f"{all_refs[0].stem}_ref{len(all_refs)}" if len(all_refs) > 1 else all_refs[0].stem
        out_path = _next_output_path(out_root, stem, steps, style)
        ref_label = f"{len(all_refs)} reference image" if len(all_refs) == 1 else f"{len(all_refs)} reference images"
        ordered_names = ", ".join(f"[#{i}] {p.name}" for i, p in enumerate(all_refs, start=1))
        print(f"[1/1] Editing {ref_label} ({ordered_names}) -> {out_path.name} ...", flush=True)
        try:
            out_bytes, summary, est_usd = worker.edit_bytes.remote(
                [p.read_bytes() for p in all_refs],
                prompt=effective_prompt,
                steps=steps,
                seed=seed,
                style_key=style,
            )
            _atomic_write_bytes(out_path, out_bytes)
            print(f"[1/1] OK: {out_path.name} ({summary})", flush=True)
            print(
                f"\nFinished: 1 edited, 0 skipped, 0 failed | inference compute: ~${est_usd:.4f} (~{est_usd * 100:.2f}c) -> {out_root.resolve()}",
                flush=True,
            )
        except Exception as exc:
            print(f"[1/1] FAIL -> {exc}", flush=True)
            raise SystemExit(1) from exc
        return

    ref_bytes = [p.read_bytes() for p in ref_files]
    total = len(files)
    done = 0
    failed = 0
    total_usd = 0.0
    for idx, img_path in enumerate(files, start=1):
        rel = img_path.relative_to(src_root) if (src_root is not None and src_root.is_dir()) else Path(img_path.name)
        target_dir = out_root / rel.parent
        out_stem = f"{img_path.stem}_ref{1 + len(ref_files)}" if ref_files else img_path.stem
        out_path = _next_output_path(target_dir, out_stem, steps, style)
        display_rel = str(rel.parent / out_path.name) if str(rel.parent) not in ("", ".") else out_path.name

        if ref_files:
            ordered_names = ", ".join(
                f"[#{i}] {p.name}" for i, p in enumerate([img_path, *ref_files], start=1)
            )
            print(f"[{idx}/{total}] Editing ({ordered_names}) -> {display_rel} ...", flush=True)
        else:
            print(f"[{idx}/{total}] Editing {img_path.name} -> {display_rel} ...", flush=True)
        try:
            out_bytes, summary, est_usd = worker.edit_bytes.remote(
                [img_path.read_bytes(), *ref_bytes],
                prompt=effective_prompt,
                steps=steps,
                seed=seed,
                style_key=style,
            )
            _atomic_write_bytes(out_path, out_bytes)
            done += 1
            total_usd += est_usd
            print(f"[{idx}/{total}] OK: {display_rel} ({summary})", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[{idx}/{total}] FAIL: {img_path.name} -> {exc}", flush=True)

    print(
        f"\nFinished: {done} edited, {failed} failed | inference compute: ~${total_usd:.4f} (~{total_usd * 100:.2f}c) -> {out_root.resolve()}",
        flush=True,
    )
    if done == 0 and failed > 0:
        raise SystemExit(1)