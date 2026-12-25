#!/usr/bin/env python3
"""Streaming CLI & TUI runner for Qwen4-35B-A3B abliterated (Cloudroom GGUF) on Modal.

Matches ~/kardinsky and ~/firered standalone Modal + curses TUI pattern:
  - Single-file GGUF cached once in Modal Volume `qwen4-cloudroom-hf-cache` (SHA-256 verified)
  - Cost-optimized defaults: L4 ($0.80/hr) -> L40S ($1.99/hr) -> A100-40GB -> A100-80GB
  - Automatic PLE (20B n-gram table) CPU offload on tight-VRAM GPUs (2bit/3bit/4bit fit on L4)
  - scaledown_window=20s, max_containers=1, live token streaming, per-turn USD cost telemetry
  - Supports one-shot (`--prompt`), rolling multi-turn chat (`--session-file`), and batch (`--manifest`)
  - Never overwrites or deletes files: saves atomic _001.md, _002.md to ~/qwen4/outputs/

Source repo (David Ondrej xvBzC-o7LcA @ 15:53, Apache-2.0):
  https://huggingface.co/davidondrej/Qwen4-35B-A3B-Cloudroom-GGUF
"""

import hashlib
import json
import os
import queue
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

APP_NAME = "qwen4-35b-a3b-cloudroom"
MODEL_REPO = "davidondrej/Qwen4-35B-A3B-Cloudroom-GGUF"
MODEL_ALIAS = "Qwen4-35B-A3B-Cloudroom"
VOLUME_NAME = "qwen4-cloudroom-hf-cache"
CACHE_DIR = "/cache/hf"
GGUF_DIR = f"{CACHE_DIR}/gguf"
DEFAULT_OUT_DIR = str(Path.home() / "qwen4" / "outputs")
LOCAL_WORKER_PORT = 8089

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

# Cheapest -> priciest Modal GPU order; L4 (24 GB, ~$0.80/hr) runs 2bit/3bit/4bit via PLE host offload
_gpu_env = os.environ.get("MODAL_GPU", "L4,L40S,A100-40GB,A100-80GB")
GPU_SPEC = [g.strip() for g in _gpu_env.split(",") if g.strip()]
GPU_TYPE = GPU_SPEC[0] if len(GPU_SPEC) == 1 else GPU_SPEC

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


def _gpu_rate_per_sec(gpu_name: str) -> float:
    """Modal GPU + ~0.07/hr baseline container CPU/RAM rate in USD/sec."""
    u = gpu_name.upper()
    if "L40S" in u:
        gpu_hr = 1.99
    elif "L4" in u:
        gpu_hr = 0.80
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
    except Exception:
        return "GPU", 0.0


def _should_offload_ple(quant: str, vram_gb: float) -> bool:
    """Keep the 10.7–13.1 GiB PLE table in host RAM when VRAM is tight."""
    if vram_gb <= 0.0:
        return False
    if vram_gb < 36.0:  # L4 / A10G (24 GB)
        return True
    if quant == "4bit" and vram_gb < 42.0:  # A100-40GB
        return True
    if quant == "8bit" and vram_gb < 70.0:  # L40S (48 GB) / A100-40GB
        return True
    return False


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

    if not model_path.is_file():
        print(f"[worker] Downloading {MODEL_REPO}/{filename} ...", flush=True)
        hf_hub_download(repo_id=MODEL_REPO, filename=filename, local_dir=GGUF_DIR)
        if verify_hash:
            actual = _sha256_file(model_path)
            if actual != expected_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual}"
                )
            print(f"[worker] Verified SHA-256 ({actual[:12]}...)", flush=True)
        print("[worker] Committing GGUF to Modal Volume...", flush=True)
        hf_cache_vol.commit()
    else:
        print(f"[worker] Using cached {filename}", flush=True)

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
        except Exception:
            time.sleep(1.0)
    tail = _tail_log(log_path)
    raise TimeoutError(f"llama-server not ready after {timeout_s}s:\n{tail}")


def _sanitize_stem(text: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"\s+", "_", text.strip())
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return cleaned[:max_len].rstrip("._-") if cleaned else "prompt"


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
    cpu=4.0,
    memory=32768,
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
        self._log_fh = self.log_path.open("w", encoding="utf-8")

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
            f"[worker] Starting llama-server on {self.gpu_name} ({self.vram_gb:.1f} GiB"
            f", quant={self.quant}, ctx={self.ctx_size}, ple_cpu={ple_offload})...",
            flush=True,
        )
        self.server_proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
        )
        _wait_for_server(f"{self.base_url}/health", self.server_proc, self.log_path)
        print("[worker] llama-server ready.", flush=True)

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
        payload: dict = {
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

        def _flush_pending() -> None:
            nonlocal last_flush
            if pending:
                stream_q.put(("tok", "".join(pending), 0.0))
                pending.clear()
                last_flush = time.perf_counter()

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
                        piece = delta.get("content") or ""
                        if piece:
                            comp_tokens = max(comp_tokens, 1)
                            pending.append(piece)
                            if (
                                "\n" in piece
                                or sum(len(x) for x in pending) >= 24
                                or (time.perf_counter() - last_flush) >= 0.05
                            ):
                                _flush_pending()
            _flush_pending()
        except urllib.error.HTTPError as exc:
            _flush_pending()
            err_text = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server HTTP {exc.code}: {err_text}") from exc

        elapsed = time.perf_counter() - t0
        est_usd = elapsed * _gpu_rate_per_sec(self.gpu_name)
        tps = (comp_tokens / elapsed) if elapsed > 0 and comp_tokens else 0.0
        summary = (
            f"{self.quant} | {comp_tokens} tok | {elapsed:.1f}s ({tps:.1f} tok/s)"
            f" | ~{est_usd * 100:.2f}c | {self.gpu_name}"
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
    eff_system = system
    if system_file:
        spath = Path(system_file).expanduser()
        if spath.is_file():
            eff_system = spath.read_text(encoding="utf-8").strip()

    prompts: list[tuple[str, str]] = []
    if manifest:
        mpath = Path(manifest).expanduser()
        raw = mpath.read_text(encoding="utf-8")
        chunks = [c.strip() for c in re.split(r"\n-{3,}\n", raw) if c.strip()]
        for i, chunk in enumerate(chunks, start=1):
            prompts.append((f"{mpath.stem}_{i:02d}", chunk))
    elif prompt_file:
        pf = Path(prompt_file).expanduser()
        text = pf.read_text(encoding="utf-8").strip()
        if text:
            prompts.append((text[:32], text))
    elif prompt.strip():
        prompts.append((prompt[:32], prompt.strip()))
    else:
        print("Provide --prompt, --prompt-file, or --manifest.", flush=True)
        return

    if quant not in QUANT_SPECS:
        print(f"Invalid --quant '{quant}'. Valid: {', '.join(QUANT_SPECS)}", flush=True)
        return

    history: list[dict[str, str]] = []
    sess_path: Path | None = None
    if session_file:
        sess_path = Path(session_file).expanduser()
        if sess_path.is_file():
            try:
                loaded = json.loads(sess_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    history = loaded
            except json.JSONDecodeError:
                history = []

    out_root = Path(output_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    worker = Qwen4Worker(quant=quant, ctx_size=ctx_size)

    total = len(prompts)
    done = 0
    failed = 0
    total_usd = 0.0
    mode_tag = f"chat(turns={len(history) // 2})" if sess_path else "one-shot"
    print(
        f"Job: {total} prompt(s) | mode={mode_tag} | quant={quant} | temp={temperature}"
        f" | reasoning={reasoning} | sys={'yes' if eff_system else 'none'}",
        flush=True,
    )

    for idx, (stem, text) in enumerate(prompts, start=1):
        out_path = _next_output_path(out_root, stem, quant, ext=".md")
        print(f"[{idx}/{total}] Streaming -> {out_path.name} ...", flush=True)
        messages = _build_messages(text, eff_system, history if sess_path else [])
        pieces: list[str] = []
        line_buf = ""
        summary = ""
        est_usd = 0.0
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
                            break
                        except TimeoutError:
                            continue
                    if kind == "tok":
                        pieces.append(payload_str)
                        line_buf += payload_str
                        while "\n" in line_buf:
                            out_line, line_buf = line_buf.split("\n", 1)
                            print(f"> {out_line}", flush=True)
                    elif kind == "__DONE__":
                        summary = payload_str
                        est_usd = cost
                        break
                call.get()
            if line_buf.strip():
                print(f"> {line_buf}", flush=True)

            reply = "".join(pieces).strip()
            doc = f"# Prompt\n\n{text}\n\n## Response ({summary})\n\n{reply}\n"
            tmp_out = out_path.with_name(f".{out_path.name}.tmp")
            tmp_out.write_text(doc, encoding="utf-8")
            os.replace(tmp_out, out_path)

            if sess_path is not None:
                history.append({"role": "user", "content": text})
                history.append({"role": "assistant", "content": reply})
                sess_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_s = sess_path.with_name(f".{sess_path.name}.tmp")
                tmp_s.write_text(json.dumps(history, indent=2), encoding="utf-8")
                os.replace(tmp_s, sess_path)

            done += 1
            total_usd += est_usd
            print(f"[{idx}/{total}] OK: {out_path.name} ({summary})", flush=True)
        except Exception as exc:
            failed += 1
            print(f"[{idx}/{total}] FAIL: {exc}", flush=True)

    print(
        f"\nFinished: {done} saved, {failed} failed | inference compute: ~${total_usd:.4f} (~{total_usd * 100:.2f}c) -> {out_root.resolve()}",
        flush=True,
    )
    if done == 0 and failed > 0:
        raise SystemExit(1)
