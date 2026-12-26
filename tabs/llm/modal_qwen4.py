#!/usr/bin/env python3
"""Streaming CLI & TUI runner for Qwen4-35B-A3B abliterated (Cloudroom GGUF) on Modal.

Matches ~/kardinsky and ~/firered standalone Modal + curses TUI pattern:
  - Single-file GGUF cached once in Modal Volume `qwen4-cloudroom-hf-cache` (SHA-256 verified)
  - Cost-optimized defaults: L4 ($0.74/hr GPU, ~$1.18/hr container) -> L40S ($1.99/hr) -> A100-40GB -> A100-80GB
  - Automatic PLE (20B n-gram table) CPU offload on tight-VRAM GPUs (2bit/3bit/4bit fit on L4)
  - scaledown_window=20s, max_containers=1, live token streaming, per-turn USD cost telemetry
  - Supports one-shot (`--prompt`), rolling multi-turn chat (`--session-file`), and batch (`--manifest`)
  - Never overwrites or deletes files: saves atomic _001.md, _002.md to ~/qwen4/outputs/

Source repo (David Ondrej xvBzC-o7LcA @ 15:53, Apache-2.0):
  https://huggingface.co/davidondrej/Qwen4-35B-A3B-Cloudroom-GGUF
"""

import hashlib
import json
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, cast

import modal

APP_NAME = "qwen4-35b-a3b-cloudroom"
MODEL_REPO = "davidondrej/Qwen4-35B-A3B-Cloudroom-GGUF"
MODEL_ALIAS = "Qwen4-35B-A3B-Cloudroom"
VOLUME_NAME = "qwen4-cloudroom-hf-cache"
CACHE_DIR = "/cache/hf"
GGUF_DIR = f"{CACHE_DIR}/gguf"
DEFAULT_OUT_DIR = str(Path.home() / "qwen4" / "outputs")
LOCAL_WORKER_PORT = 8089
VALID_REASONING = ("off", "on")
ASSISTANT_STREAM_PREFIX = "\x1e"
PREFILL_HEARTBEAT_S = 3.0

L4_BASE_HOURLY_USD = 0.74
WORKER_CPU = 4.0
WORKER_MEMORY_MIB = 32768
MODAL_CPU_USD_PER_CORE_SEC = 0.0000131
MODAL_MEM_USD_PER_GIB_SEC = 0.00000222

# Verified against davidondrej/Qwen4-35B-A3B-Cloudroom-GGUF SHA256SUMS.txt
QUANT_SPECS: dict[str, dict[str, str]] = {
    "2bit": {
        "file": "Qwen4-35B-A3B-Cloudroom-2bit.gguf",
        "sha256": "449ec8a484c5573258aa71ec69fca20014fba5a476280ae67444d3ec4860f8db",
    },
    "3bit": {
        "file": "Qwen4-35B-A3B-Cloudroom-3bit.gguf",
        "sha256": "ce0b67c35e53e2fae8b58d94ba362043ffc08502e2dd58718aaff5c9ae9ada22",
    },
    "4bit": {
        "file": "Qwen4-35B-A3B-Cloudroom-4bit.gguf",
        "sha256": "2c198bb2af032a8a4522c1e907b338c327d6f0eb63ab03d3d776f8a869e45859",
    },
    "8bit": {
        "file": "Qwen4-35B-A3B-Cloudroom-8bit.gguf",
        "sha256": "4a3a30787a355930cc289d65b2ed6ce15a646c4f2b930aa772fc5ee204b54c74",
    },
}

# Cheapest -> priciest Modal GPU order; L4 (24 GB, $0.74/hr GPU / ~$1.18/hr container) runs 2bit/3bit/4bit via PLE host offload
DEFAULT_GPU_FALLBACK = "L4,L40S,A100-40GB,A100-80GB"
_gpu_env = os.environ.get("MODAL_GPU") or DEFAULT_GPU_FALLBACK
GPU_SPEC = [g.strip() for g in _gpu_env.split(",") if g.strip()] or DEFAULT_GPU_FALLBACK.split(",")
GPU_TYPE: str | list[str] = GPU_SPEC[0] if len(GPU_SPEC) == 1 else GPU_SPEC

app = modal.App(APP_NAME)
hf_cache_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

gpu_image = (
    modal.Image.from_registry(
        "ghcr.io/ggml-org/llama.cpp:server-cuda",
        add_python="3.12",
    )
    .entrypoint([])
    .pip_install("huggingface_hub>=0.26", "hf_xet")
    .env(
        {
            "HF_HOME": CACHE_DIR,
            "HF_XET_HIGH_PERFORMANCE": "1",
            "LLAMA_SERVER": "/app/llama-server",
        }
    )
)


def _gpu_base_hourly(gpu_name: str) -> float:
    """Modal GPU-only hourly rate in USD/hr."""
    u = gpu_name.upper()
    if "L40S" in u:
        return 1.99
    if "L4" in u:
        return L4_BASE_HOURLY_USD
    if "A100" in u and "80" in u:
        return 2.69
    if "A100" in u:
        return 2.19
    if "A10" in u:
        return 1.10
    if "H100" in u:
        return 4.29
    if "H200" in u:
        return 4.99
    return 1.99


def _container_overhead_hourly(
    cpu: float = WORKER_CPU,
    memory_mib: int = WORKER_MEMORY_MIB,
) -> float:
    """Modal container CPU + RAM hourly overhead in USD/hr."""
    cpu_hr = max(0.0, float(cpu)) * MODAL_CPU_USD_PER_CORE_SEC * 3600.0
    mem_hr = (max(0, int(memory_mib)) / 1024.0) * MODAL_MEM_USD_PER_GIB_SEC * 3600.0
    return cpu_hr + mem_hr


def _gpu_rate_per_sec(
    gpu_name: str,
    cpu: float = WORKER_CPU,
    memory_mib: int = WORKER_MEMORY_MIB,
) -> float:
    """Effective total Modal container rate (GPU + CPU + RAM) in USD/sec."""
    gpu_hr = _gpu_base_hourly(gpu_name)
    overhead_hr = _container_overhead_hourly(cpu=cpu, memory_mib=memory_mib)
    return (gpu_hr + overhead_hr) / 3600.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_gpu_info() -> tuple[str, float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        name_s, mem_s = [p.strip() for p in out.splitlines()[0].split(",", 1)]
        return name_s, float(mem_s) / 1024.0
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return "GPU", 0.0


def _should_offload_ple(quant: str, vram_gb: float) -> bool:
    """Keep the 10.7–13.1 GiB PLE table in host RAM when VRAM is tight."""
    if vram_gb <= 0.0:
        return False
    if vram_gb < 36.0:  # L4 / A10G (24 GB)
        return True
    if quant == "4bit" and vram_gb < 42.0:  # A100-40GB
        return True
    return quant == "8bit" and vram_gb < 70.0  # L40S (48 GB) / A100-40GB


def _build_llama_cmd(
    model_path: Path,
    quant: str,
    host: str,
    port: int,
    ctx_size: int,
    vram_gb: float,
) -> list[str]:
    llama_bin = os.environ.get("LLAMA_SERVER", "/app/llama-server")
    cmd = [
        llama_bin,
        "-m",
        str(model_path),
        "--alias",
        MODEL_ALIAS,
        "--host",
        host,
        "--port",
        str(port),
        "-c",
        str(ctx_size),
        "-ngl",
        "99",
        "-fa",
        "on",
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--jinja",
    ]
    if _should_offload_ple(quant, vram_gb):
        cmd.extend(["-ot", "per_layer_token_embd=CPU"])
    return cmd


def _ensure_gguf(quant: str, verify_hash: bool = True) -> Path:
    from huggingface_hub import hf_hub_download

    spec = QUANT_SPECS.get(quant)
    if not spec:
        raise ValueError(f"Unknown quant '{quant}'. Choose from: {list(QUANT_SPECS)}")

    filename = spec["file"]
    expected_sha = spec["sha256"]

    hf_cache_vol.reload()
    Path(GGUF_DIR).mkdir(parents=True, exist_ok=True)
    model_path = Path(GGUF_DIR) / filename

    is_cached = model_path.is_file() and model_path.stat().st_size > 0
    if not is_cached:
        if model_path.is_file():
            model_path.unlink(missing_ok=True)
        print(f"[WORKER] Downloading {MODEL_REPO}/{filename} ...", flush=True)
        hf_hub_download(repo_id=MODEL_REPO, filename=filename, local_dir=GGUF_DIR)
        if verify_hash:
            actual = _sha256_file(model_path)
            if actual != expected_sha:
                model_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual}"
                )
            print(f"[WORKER] Verified SHA-256 ({actual[:12]}...)", flush=True)
        print("[WORKER] Committing GGUF to Modal Volume...", flush=True)
        hf_cache_vol.commit()
    else:
        print(f"[WORKER] Using cached {filename}", flush=True)

    return model_path


def _tail_log(log_path: Path, lines: int = 40) -> str:
    if not log_path.is_file():
        return ""
    content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def _wait_for_server(
    url: str, proc: subprocess.Popen, log_path: Path, timeout_s: int = 240
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = _tail_log(log_path)
            raise RuntimeError(
                f"llama-server exited early (rc={proc.returncode}):\n{tail}"
            )
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError, TimeoutError):
            time.sleep(1.0)
    tail = _tail_log(log_path)
    raise TimeoutError(f"llama-server not ready after {timeout_s}s:\n{tail}")


def _atomic_write_text(path: Path, text: str) -> Path:
    """Write UTF-8 text atomically via mkstemp + fsync + os.replace, cleaning up on error."""
    target = path.expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        return target
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _sanitize_stem(text: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"\s+", "_", text.strip())
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    if not cleaned:
        return "prompt"
    if len(cleaned) <= max_len:
        return cleaned
    if cleaned[max_len] == "_":
        return cleaned[:max_len].rstrip("._-") or "prompt"
    clipped = cleaned[:max_len]
    last_sep = clipped.rfind("_")
    if last_sep > 0:
        snapped = clipped[:last_sep].rstrip("._-")
        if snapped:
            return snapped
    return clipped.rstrip("._-") or "prompt"


def _slug_from_prompt(prompt: str, max_len: int = 32) -> str:
    """Build a word-boundary-aligned filename slug from prompt text."""
    window = prompt.lstrip()[: max(4096, max_len * 4)]
    return _sanitize_stem(window, max_len=max_len)


def _next_output_path(out_dir: Path, stem: str, quant: str, ext: str = ".md") -> Path:
    """Return a non-colliding path: <stem>_qwen4_<quant>_001.md, _002.md, ..."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{_sanitize_stem(stem)}_qwen4_{quant}"
    idx = 1
    while True:
        cand = out_dir / f"{prefix}_{idx:03d}{ext}"
        if not cand.exists():
            return cand
        idx += 1


def _build_messages(
    user_prompt: str, system: str, history: list[dict[str, str]]
) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    if system.strip():
        msgs.append({"role": "system", "content": system.strip()})
    for item in history:
        role = item.get("role", "")
        content = item.get("content", "")
        if role in ("user", "assistant") and content:
            msgs.append({"role": role, "content": content})
    msgs.append({"role": "user", "content": user_prompt})
    return msgs


_hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
_HF_SECRETS = [modal.Secret.from_dict({"HF_TOKEN": _hf_token})] if _hf_token else []

@app.cls(
    gpu=GPU_TYPE,
    cpu=WORKER_CPU,
    memory=WORKER_MEMORY_MIB,
    image=gpu_image,
    volumes={CACHE_DIR: hf_cache_vol},
    secrets=_HF_SECRETS,
    scaledown_window=20,
    max_containers=1,
    timeout=600,
    startup_timeout=900,
)
class Qwen4Worker:
    """Warm GPU worker running Qwen4-35B-A3B-Cloudroom-GGUF via local llama-server."""

    quant: str = modal.parameter(default="3bit")
    ctx_size: int = modal.parameter(default=65536)

    @modal.enter()
    def start_server(self) -> None:
        self.gpu_name, self.vram_gb = _detect_gpu_info()
        model_path = _ensure_gguf(self.quant)
        self.base_url = f"http://127.0.0.1:{LOCAL_WORKER_PORT}"
        self.log_path = Path("/tmp/llama-server-worker.log")
        self._log_fh: Any = self.log_path.open("w", encoding="utf-8")

        ple_offload = _should_offload_ple(self.quant, self.vram_gb)
        cmd = _build_llama_cmd(
            model_path=model_path,
            quant=self.quant,
            host="127.0.0.1",
            port=LOCAL_WORKER_PORT,
            ctx_size=self.ctx_size,
            vram_gb=self.vram_gb,
        )
        print(
            f"[WORKER] Starting llama-server on {self.gpu_name} ({self.vram_gb:.1f} GiB"
            f", quant={self.quant}, ctx={self.ctx_size}, ple_cpu={ple_offload})...",
            flush=True,
        )
        try:
            self.server_proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
            )
            _wait_for_server(f"{self.base_url}/health", self.server_proc, self.log_path)
        except Exception:
            self.stop_server()
            raise
        print("[WORKER] llama-server ready.", flush=True)

    @modal.exit()
    def stop_server(self) -> None:
        proc = getattr(self, "server_proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        fh = getattr(self, "_log_fh", None)
        if fh is not None:
            fh.close()
            self._log_fh = None

    @modal.method()
    def stream_chat(
        self,
        messages: list[dict[str, str]],
        stream_q: modal.Queue,
        temperature: float = 0.6,
        max_tokens: int = 8192,
        reasoning: str = "off",
    ) -> tuple[str, float]:
        """Stream token deltas over modal.Queue; final event is ('__DONE__', summary, est_usd)."""
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": MODEL_ALIAS,
            "messages": messages,
            "temperature": temperature,
            "top_p": 0.95,
            "top_k": 20,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if reasoning == "off":
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        comp_tokens = 0
        pending: list[str] = []
        last_flush = time.perf_counter()
        in_thinking = False
        first_token_ev = threading.Event()

        def _prefill_heartbeat() -> None:
            while not first_token_ev.wait(PREFILL_HEARTBEAT_S):
                elapsed_pre = time.perf_counter() - t0
                print(
                    f"[WORKER] Prefilling prompt... ({elapsed_pre:.1f}s elapsed)",
                    flush=True,
                )

        def _flush_pending() -> None:
            nonlocal last_flush
            if pending:
                stream_q.put(("tok", "".join(pending), 0.0))
                pending.clear()
                last_flush = time.perf_counter()

        def _emit_piece(piece: str) -> None:
            nonlocal comp_tokens
            if not first_token_ev.is_set():
                first_token_ev.set()
            comp_tokens = max(comp_tokens, 1)
            pending.append(piece)
            if (
                "\n" in piece
                or sum(len(x) for x in pending) >= 24
                or (time.perf_counter() - last_flush) >= 0.05
            ):
                _flush_pending()

        hb_thread = threading.Thread(target=_prefill_heartbeat, daemon=True)
        hb_thread.start()
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    chunk_str = line[5:].strip()
                    if chunk_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(chunk_str)
                    except json.JSONDecodeError:
                        continue
                    usage = chunk.get("usage")
                    if isinstance(usage, dict) and usage.get("completion_tokens"):
                        comp_tokens = int(usage["completion_tokens"])
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        reason_piece = delta.get("reasoning_content") or ""
                        if reason_piece:
                            if not in_thinking:
                                pending.append("<think>\n")
                                in_thinking = True
                            _emit_piece(reason_piece)
                        content_piece = delta.get("content") or ""
                        if content_piece:
                            if in_thinking:
                                pending.append("\n</think>\n\n")
                                in_thinking = False
                            _emit_piece(content_piece)
            if in_thinking:
                pending.append("\n</think>\n")
                in_thinking = False
            _flush_pending()
        except urllib.error.HTTPError as exc:
            if in_thinking:
                pending.append("\n</think>\n")
                in_thinking = False
            _flush_pending()
            err_text = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server HTTP {exc.code}: {err_text}") from exc
        finally:
            first_token_ev.set()
            hb_thread.join(timeout=1.0)

        elapsed = time.perf_counter() - t0
        gpu_hr = _gpu_base_hourly(self.gpu_name)
        total_hr = gpu_hr + _container_overhead_hourly(WORKER_CPU, WORKER_MEMORY_MIB)
        gpu_usd = elapsed * (gpu_hr / 3600.0)
        est_usd = elapsed * _gpu_rate_per_sec(self.gpu_name)
        tps = (comp_tokens / elapsed) if elapsed > 0 and comp_tokens else 0.0
        summary = (
            f"{self.quant} | {comp_tokens} tok | {elapsed:.1f}s ({tps:.1f} tok/s)"
            f" | est ~${est_usd:.4f} total (~${gpu_usd:.4f} GPU; ${gpu_hr:.2f}/hr GPU, ${total_hr:.2f}/hr container)"
            f" | {self.gpu_name}"
        )
        stream_q.put(("__DONE__", summary, est_usd))
        return summary, est_usd


@app.local_entrypoint()
def main(
    prompt: str = "",
    prompt_file: str = "",
    manifest: str = "",
    system: str = "",
    system_file: str = "",
    session_file: str = "",
    output_dir: str = DEFAULT_OUT_DIR,
    quant: str = "3bit",
    temperature: float = 0.6,
    max_tokens: int = 8192,
    reasoning: str = "off",
    ctx_size: int = 65536,
) -> None:
    """Stream one prompt, a rolling chat session, or a batch manifest on a warm Modal GPU."""
    if quant not in QUANT_SPECS:
        print(f"Invalid --quant '{quant}'. Valid: {', '.join(QUANT_SPECS)}", file=sys.stderr, flush=True)
        raise SystemExit(2)
    if reasoning not in VALID_REASONING:
        print(f"Invalid --reasoning '{reasoning}'. Valid: {', '.join(VALID_REASONING)}", file=sys.stderr, flush=True)
        raise SystemExit(2)
    if not math.isfinite(temperature) or not (0.0 <= temperature <= 2.0):
        print(f"Invalid --temperature '{temperature}'. Valid range: 0.0 to 2.0.", file=sys.stderr, flush=True)
        raise SystemExit(2)
    if not (1 <= max_tokens <= 131072):
        print(f"Invalid --max-tokens '{max_tokens}'. Valid range: 1 to 131072.", file=sys.stderr, flush=True)
        raise SystemExit(2)
    if not (1024 <= ctx_size <= 1048576):
        print(f"Invalid --ctx-size '{ctx_size}'. Valid range: 1024 to 1048576.", file=sys.stderr, flush=True)
        raise SystemExit(2)

    eff_system = system
    if system_file:
        spath = Path(system_file).expanduser()
        if not spath.is_file():
            print(f"Error: --system-file not found: {spath}", file=sys.stderr, flush=True)
            raise SystemExit(2)
        eff_system = spath.read_text(encoding="utf-8").strip()

    prompts: list[tuple[str, str]] = []
    if manifest:
        mpath = Path(manifest).expanduser()
        if not mpath.is_file():
            print(f"Error: --manifest not found: {mpath}", file=sys.stderr, flush=True)
            raise SystemExit(2)
        raw = mpath.read_text(encoding="utf-8")
        chunks = [c.strip() for c in re.split(r"\n-{3,}\n", raw) if c.strip()]
        for i, chunk in enumerate(chunks, start=1):
            prompts.append((f"{mpath.stem}_{i:02d}", chunk))
        if not prompts:
            print(f"Error: --manifest '{mpath}' contains no prompts.", file=sys.stderr, flush=True)
            raise SystemExit(2)
    elif prompt_file:
        pf = Path(prompt_file).expanduser()
        if not pf.is_file():
            print(f"Error: --prompt-file not found: {pf}", file=sys.stderr, flush=True)
            raise SystemExit(2)
        text = pf.read_text(encoding="utf-8").strip()
        if not text:
            print(f"Error: --prompt-file '{pf}' is empty.", file=sys.stderr, flush=True)
            raise SystemExit(2)
        prompts.append((_slug_from_prompt(text), text))
    elif prompt.strip():
        clean_prompt = prompt.strip()
        prompts.append((_slug_from_prompt(clean_prompt), clean_prompt))
    else:
        print("Provide --prompt, --prompt-file, or --manifest.", file=sys.stderr, flush=True)
        raise SystemExit(2)

    history: list[dict[str, str]] = []
    sess_path: Path | None = None
    if session_file:
        sess_path = Path(session_file).expanduser()
        if sess_path.is_file():
            try:
                loaded = json.loads(sess_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                print(
                    f"Error: corrupt or unreadable --session-file '{sess_path}': {exc}. "
                    "Refusing to overwrite; fix or rotate to a new session.",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(2) from exc
            if not isinstance(loaded, list):
                print(
                    f"Error: invalid --session-file '{sess_path}': expected a JSON list. "
                    "Refusing to overwrite; fix or rotate to a new session.",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(2)
            history = loaded

    out_root = Path(output_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    worker = cast(Any, Qwen4Worker)(quant=quant, ctx_size=ctx_size)

    total = len(prompts)
    done = 0
    failed = 0
    total_usd = 0.0
    mode_tag = f"chat(turns={len(history) // 2})" if sess_path else "one-shot"
    prompt_label = f"{total} prompt" if total == 1 else f"{total} prompts"
    print(
        f"Job: {prompt_label} | mode={mode_tag} | quant={quant} | temp={temperature}"
        f" | reasoning={reasoning} | sys={'yes' if eff_system else 'none'}",
        flush=True,
    )

    for idx, (stem, text) in enumerate(prompts, start=1):
        out_path = _next_output_path(out_root, stem, quant, ext=".md")
        print(f"[{idx}/{total}] Target → {out_path.name}", flush=True)
        messages = _build_messages(text, eff_system, history if sess_path else [])
        pieces: list[str] = []
        line_buf = ""
        summary = ""
        est_usd = 0.0
        saw_first_token = False

        def _consume_event(
            kind: str,
            payload_str: str,
            cost: float,
            out_pieces: list[str] = pieces,
            cur_idx: int = idx,
        ) -> bool:
            nonlocal line_buf, summary, est_usd, saw_first_token
            if kind == "tok":
                if not saw_first_token:
                    saw_first_token = True
                    print(f"[{cur_idx}/{total}] Streaming...", flush=True)
                out_pieces.append(payload_str)
                line_buf += payload_str
                while "\n" in line_buf:
                    out_line, line_buf = line_buf.split("\n", 1)
                    print(f"{ASSISTANT_STREAM_PREFIX}> {out_line}", flush=True)
                return False
            if kind == "__DONE__":
                summary = payload_str
                est_usd = cost
                return True
            return False

        try:
            with modal.Queue.ephemeral() as stream_q:
                call = worker.stream_chat.spawn(
                    messages,
                    stream_q=stream_q,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    reasoning=reasoning,
                )
                while True:
                    try:
                        kind, payload_str, cost = stream_q.get(timeout=1.0)
                    except queue.Empty:
                        try:
                            summary, est_usd = call.get(timeout=0)
                        except TimeoutError:
                            continue
                        while True:
                            try:
                                dkind, dpayload, dcost = stream_q.get(timeout=0)
                            except queue.Empty:
                                break
                            _consume_event(dkind, dpayload, dcost)
                        break
                    if _consume_event(kind, payload_str, cost):
                        break
                call.get()
            if line_buf.strip():
                print(f"{ASSISTANT_STREAM_PREFIX}> {line_buf}", flush=True)

            reply = "".join(pieces).strip()
            doc = f"# Prompt\n\n{text}\n\n## Response ({summary})\n\n{reply}\n"
            _atomic_write_text(out_path, doc)

            if sess_path is not None:
                history.append({"role": "user", "content": text})
                history.append({"role": "assistant", "content": reply})
                _atomic_write_text(sess_path, json.dumps(history, indent=2))

            done += 1
            total_usd += est_usd
            print(f"[{idx}/{total}] OK: {out_path.name} ({summary})", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[{idx}/{total}] FAIL: {exc}", flush=True)

    print(
        f"\nFinished: {done} saved, {failed} failed | inference compute: ~${total_usd:.4f} (~{total_usd * 100:.2f}c container total) -> {out_root.resolve()}",
        flush=True,
    )
    if done == 0 and failed > 0:
        raise SystemExit(1)
