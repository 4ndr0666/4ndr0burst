"""Pure-stdlib LLM workbench helpers: presets, context packing, token budget, auto-mitigation, diff extraction, and patch verification."""

from __future__ import annotations

import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence
from typing import Any

from core.io_helpers import atomic_write_text

_DIFF_FENCE_RE = re.compile(r"(?m)^```(?:diff|patch)\s*\n(.*?)^```\s*$", re.DOTALL | re.IGNORECASE)
_RAW_DIFF_RE = re.compile(r'(?m)^(?:diff --git |--- (?:"?a/|"?[a-zA-Z0-9_./~-]))')
CTX_TIERS: tuple[int, ...] = (65536, 131072, 262144, 524288, 1048576)
L4_SAFE_CTX_MAX: int = 262144
_LOW_VRAM_GPUS: tuple[str, ...] = ("L4", "A10G")
_CACHE_MAX_ENTRIES: int = 64

_FILE_READ_CACHE: dict[tuple[str, int, int, int], tuple[str, bool]] = {}
_SESSION_STATS_CACHE: dict[tuple[str, int, int], tuple[int, int]] = {}


@dataclass(frozen=True)
class PromptPreset:
    preset_id: str
    label: str
    summary: str
    expects_diff: bool
    system_prompt: str
    prompt_prefix: str


@dataclass(frozen=True)
class TokenEstimate:
    input_tokens: int
    prompt_tokens: int
    file_tokens: int
    session_tokens: int
    max_tokens: int
    ctx_size: int
    pct: float
    file_count: int
    status: str  # "OK" | "WARN" | "OVER"
    recommended_ctx: int
    recommended_ctx_without_session: int
    recommended_gpu: str | None
    session_bloat_warn: bool
    mitigation_summary: str


@dataclass(frozen=True)
class PatchCheckResult:
    ok: bool
    patch_path: Path | None
    repo_root: Path | None
    apply_cmd: str
    detail: str


def _fmt_k(n: int) -> str:
    return f"{n / 1000:.1f}K" if n >= 1000 else str(n)


def next_ctx_tier(needed_tokens: int) -> int:
    """Return the smallest valid Qwen4 context tier >= needed_tokens (capped at 1M)."""
    for tier in CTX_TIERS:
        if tier >= needed_tokens:
            return tier
    return CTX_TIERS[-1]


def load_presets(presets_path: Path) -> dict[str, PromptPreset]:
    """Load declarative LLM prompt presets from tabs/llm/presets.toml."""
    if not presets_path.is_file():
        return {
            "general": PromptPreset(
                preset_id="general",
                label="General (Raw)",
                summary="Raw abliterated Qwen4 chat/completion with zero extra framing.",
                expects_diff=False,
                system_prompt="",
                prompt_prefix="",
            )
        }
    data = tomllib.loads(presets_path.read_text(encoding="utf-8"))
    out: dict[str, PromptPreset] = {}
    for row in data.get("presets", []):
        pid = str(row["id"]).strip()
        if not pid:
            continue
        out[pid] = PromptPreset(
            preset_id=pid,
            label=str(row.get("label", pid)).strip(),
            summary=str(row.get("summary", "")).strip(),
            expects_diff=bool(row.get("expects_diff", False)),
            system_prompt=str(row.get("system_prompt", "")).strip(),
            prompt_prefix=str(row.get("prompt_prefix", "")).strip(),
        )
    return out


def parse_context_paths(raw: str) -> list[Path]:
    """Split a comma/semicolon/newline-separated list of file paths (quote-aware) into expanded Paths."""
    if not raw or not raw.strip():
        return []
    tokens: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        while i < n and raw[i] in " \t\r\n,;":
            i += 1
        if i >= n:
            break
        if raw[i] in ('"', "'"):
            quote = raw[i]
            i += 1
            buf: list[str] = []
            while i < n:
                ch = raw[i]
                if ch == "\\" and quote == '"' and i + 1 < n and raw[i + 1] in ('"', "\\"):
                    buf.append(raw[i + 1])
                    i += 2
                    continue
                if ch == quote:
                    i += 1
                    break
                buf.append(ch)
                i += 1
            token = "".join(buf).strip()
            while i < n and raw[i] not in ",;\n":
                i += 1
        else:
            start = i
            while i < n and raw[i] not in ",;\n":
                i += 1
            token = raw[start:i].strip()
        if token:
            tokens.append(token)

    paths: list[Path] = []
    seen: set[str] = set()
    for cleaned in tokens:
        p = Path(cleaned).expanduser()
        key = str(p)
        if key not in seen:
            seen.add(key)
            paths.append(p)
    return paths


def find_git_root(path: Path) -> Path | None:
    """Walk upward from path to locate the nearest .git root directory."""
    cur = path.expanduser().resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _read_bounded_utf8_cached(resolved: Path, max_bytes: int) -> tuple[str, bool] | None:
    """Read at most max_bytes from resolved with (path, mtime_ns, size) caching; returns (text, truncated) or None."""
    try:
        st = resolved.stat()
    except OSError:
        return None
    key = (str(resolved), st.st_mtime_ns, st.st_size, max_bytes)
    cached = _FILE_READ_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        with resolved.open("rb") as fh:
            raw_bytes = fh.read(max_bytes + 1)
    except OSError:
        return None
    truncated = len(raw_bytes) > max_bytes
    if truncated:
        raw_bytes = raw_bytes[:max_bytes]
    content = raw_bytes.decode("utf-8", errors="replace")
    if len(_FILE_READ_CACHE) >= _CACHE_MAX_ENTRIES:
        _FILE_READ_CACHE.clear()
    result = (content, truncated)
    _FILE_READ_CACHE[key] = result
    return result


def _read_session_stats_cached(sess_path: Path) -> tuple[int, int]:
    """Return (session_chars, session_msgs) for a session JSON file with (path, mtime_ns, size) caching."""
    try:
        st = sess_path.stat()
    except OSError:
        return 0, 0
    key = (str(sess_path), st.st_mtime_ns, st.st_size)
    cached = _SESSION_STATS_CACHE.get(key)
    if cached is not None:
        return cached
    session_chars = 0
    session_msgs = 0
    try:
        loaded = json.loads(sess_path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(loaded, list):
            for msg in loaded:
                if isinstance(msg, dict):
                    session_chars += len(str(msg.get("content", "")))
                    session_msgs += 1
    except (OSError, json.JSONDecodeError):
        return 0, 0
    if len(_SESSION_STATS_CACHE) >= _CACHE_MAX_ENTRIES:
        _SESSION_STATS_CACHE.clear()
    result = (session_chars, session_msgs)
    _SESSION_STATS_CACHE[key] = result
    return result


def pack_context_files(raw_paths: str, *, max_bytes_per_file: int = 2_097_152) -> tuple[str, int, int, Path | None]:
    """Read attached files into a structured context block.

    Returns (context_block, file_count, total_chars, detected_repo_root).
    """
    paths = parse_context_paths(raw_paths)
    if not paths:
        return "", 0, 0, None

    sections: list[str] = []
    repo_root: Path | None = None
    fallback_dir: Path | None = None
    loaded = 0
    total_chars = 0

    for p in paths:
        if not p.is_file():
            continue
        try:
            resolved = p.resolve()
        except OSError:
            continue
        read_res = _read_bounded_utf8_cached(resolved, max_bytes_per_file)
        if read_res is None:
            continue
        content, truncated = read_res
        if fallback_dir is None:
            fallback_dir = resolved.parent
        if repo_root is None:
            repo_root = find_git_root(resolved)
        base_dir = repo_root if repo_root is not None else fallback_dir
        rel_label = resolved.name
        if base_dir is not None:
            try:
                rel_label = str(resolved.relative_to(base_dir))
            except ValueError:
                rel_label = resolved.name
        truncated_note = f" (truncated at {max_bytes_per_file} bytes)" if truncated else ""
        sec = f"=== FILE: {rel_label}{truncated_note} ===\n{content.rstrip()}\n=== END FILE: {rel_label} ==="
        sections.append(sec)
        loaded += 1
        total_chars += len(sec)

    return "\n\n".join(sections), loaded, total_chars, (repo_root if repo_root is not None else fallback_dir)


def _compose_llm_payload_detailed(
    state: dict[str, Any],
    presets: dict[str, PromptPreset],
) -> tuple[str, str, int, int, Path | None]:
    """Compose (prompt_text, system_text, attached_file_count, file_chars, repo_root) in a single pass."""
    preset_id = str(state.get("preset", "general")).strip() or "general"
    preset = presets.get(preset_id)

    user_sys = str(state.get("system", "") or "").strip()
    preset_sys = preset.system_prompt if preset else ""
    if preset_sys and user_sys:
        eff_system = f"{preset_sys}\n\n{user_sys}"
    else:
        eff_system = preset_sys or user_sys

    ctx_block, file_count, file_chars, repo_root = pack_context_files(str(state.get("context_files", "") or ""))
    user_prompt = str(state.get("prompt", "") or "").strip()
    prefix = preset.prompt_prefix if preset else ""

    parts: list[str] = []
    if prefix and not user_prompt:
        parts.append(prefix)
    elif prefix and user_prompt and file_count > 0:
        parts.append(prefix)
        parts.append(f"Additional operator instructions:\n{user_prompt}")
    elif user_prompt:
        parts.append(user_prompt)

    if ctx_block:
        parts.append(ctx_block)

    eff_prompt = "\n\n".join(parts).strip()
    return eff_prompt, eff_system, file_count, file_chars, repo_root


def compose_llm_payload(
    state: dict[str, Any],
    presets: dict[str, PromptPreset],
) -> tuple[str, str, int, Path | None]:
    """Compose effective (prompt_text, system_text, attached_file_count, repo_root) for an LLM run."""
    eff_prompt, eff_system, file_count, _, repo_root = _compose_llm_payload_detailed(state, presets)
    return eff_prompt, eff_system, file_count, repo_root


def validate_llm_dispatch_inputs(
    state: dict[str, Any],
    presets: dict[str, PromptPreset],
) -> tuple[bool, str]:
    """Fail-closed pre-flight check blocking empty or broken-file LLM dispatches before Modal cold starts."""
    preset_id = str(state.get("preset", "general")).strip() or "general"
    if presets and preset_id not in presets:
        return False, f"[WARN] Unknown preset '{preset_id}'. Available: {', '.join(presets)}."

    user_prompt = str(state.get("prompt", "") or "").strip()
    raw_paths = str(state.get("context_files", "") or "").strip()
    parsed_paths = parse_context_paths(raw_paths)

    if parsed_paths:
        missing = [str(p) for p in parsed_paths if not p.is_file()]
        if missing:
            preview = ", ".join(Path(m).name for m in missing[:3])
            suffix = f" (+{len(missing) - 3} more)" if len(missing) > 3 else ""
            return False, f"[WARN] Context file(s) not found: {preview}{suffix}. Re-pick with Space/Enter."
        unreadable = [str(p) for p in parsed_paths if not os.access(p, os.R_OK)]
        if unreadable:
            preview = ", ".join(Path(m).name for m in unreadable[:3])
            suffix = f" (+{len(unreadable) - 3} more)" if len(unreadable) > 3 else ""
            return False, f"[WARN] Context file(s) not readable: {preview}{suffix}."

    has_files = bool(parsed_paths)
    if not user_prompt and not has_files:
        if preset_id != "general":
            return (
                False,
                f"[WARN] Preset '{preset_id}' needs input: attach Context Files (Space/Enter) or compose a User Prompt ([e]) first.",
            )
        return False, "[WARN] Compose a User Prompt ([e]) or attach Context Files (Space/Enter) before running."

    return True, ""


def infer_verify_command(raw_paths: str) -> str:
    """Deterministically infer a local syntax-check command for attached context files."""
    paths = [p.expanduser().resolve() for p in parse_context_paths(raw_paths) if p.expanduser().is_file()]
    if not paths:
        return ""
    checks: list[str] = []
    py_files: list[str] = []
    for p in paths:
        q = shlex.quote(str(p))
        suf = p.suffix.lower()
        name_low = p.name.lower()
        if suf in (".js", ".mjs", ".cjs") or name_low.endswith(".user.js"):
            checks.append(f"node --check {q}")
        elif suf == ".py":
            py_files.append(q)
        elif suf in (".sh", ".bash"):
            checks.append(f"bash -n {q}")
        elif suf == ".zsh":
            checks.append(f"zsh -n {q}")
        elif suf == ".json":
            checks.append(f"python3 -m json.tool {q} >/dev/null")
        elif suf == ".toml":
            checks.append(
                f"python3 -c 'import pathlib, sys, tomllib; tomllib.loads(pathlib.Path(sys.argv[1]).read_text(encoding=\"utf-8\"))' {q}"
            )
    if py_files:
        checks.insert(0, f"python3 -m py_compile {' '.join(py_files)}")
    return " && ".join(checks)


def estimate_preflight_tokens(
    state: dict[str, Any],
    presets: dict[str, PromptPreset],
    *,
    is_live_chat_reply: bool = False,
) -> TokenEstimate:
    """Estimate input tokens with per-source breakdown and compute dynamic pre-flight mitigation."""
    eff_prompt, eff_system, file_count, file_chars, _ = _compose_llm_payload_detailed(state, presets)
    prompt_chars = max(0, (len(eff_prompt) + len(eff_system)) - file_chars)

    session_chars = 0
    session_msgs = 0
    chat_mode = str(state.get("chat_mode", "chat"))
    if chat_mode == "chat":
        sess_raw = str(state.get("session_file", "") or "").strip()
        if sess_raw:
            sess_path = Path(sess_raw).expanduser()
            if sess_path.is_file():
                session_chars, session_msgs = _read_session_stats_cached(sess_path)

    try:
        ctx_size = max(1, int(state.get("ctx_size", 65536)))
    except (TypeError, ValueError):
        ctx_size = 65536
    try:
        max_tokens = max(0, int(state.get("max_tokens", 8192)))
    except (TypeError, ValueError):
        max_tokens = 8192

    # Code/JSON/Unicode averages ~3.0 chars/token on BPE tokenizers (4.0 under-counts code and causes HTTP 400).
    prompt_tokens = max(0, (prompt_chars + 2) // 3)
    file_tokens = max(0, (file_chars + 2) // 3)
    session_tokens = max(0, (session_chars + 2) // 3 + session_msgs * 24)
    input_tokens = prompt_tokens + file_tokens + session_tokens
    needed_total = input_tokens + max_tokens + 2048
    pct = (input_tokens / ctx_size) * 100.0

    if needed_total > ctx_size or pct >= 95.0:
        status = "OVER"
    elif pct >= 75.0:
        status = "WARN"
    else:
        status = "OK"

    rec_ctx = next_ctx_tier(needed_total) if status == "OVER" else ctx_size
    needed_without_sess = (prompt_tokens + file_tokens) + max_tokens + 2048
    rec_ctx_no_sess = next_ctx_tier(needed_without_sess) if needed_without_sess > ctx_size else ctx_size
    cur_gpu = str(state.get("gpu", "L4")).split(",")[0].strip()
    quant = str(state.get("quant", "") or "").strip().lower()
    needs_vram_bump = (rec_ctx > L4_SAFE_CTX_MAX) or (quant == "8bit")
    rec_gpu = "L40S" if (needs_vram_bump and cur_gpu in _LOW_VRAM_GPUS) else None

    preset_id = str(state.get("preset", "general")).strip() or "general"
    session_bloat_warn = (not is_live_chat_reply) and preset_id != "general" and chat_mode == "chat" and session_tokens > 0

    notes: list[str] = []
    if session_bloat_warn:
        ctx_delta = f" ({rec_ctx // 1024}K vs {rec_ctx_no_sess // 1024}K)" if rec_ctx > rec_ctx_no_sess else ""
        notes.append(
            f"WASTE: +{_fmt_k(session_tokens)} stale session tok{ctx_delta} — press [o] one-shot or [n] new chat"
        )
    if status == "OVER":
        src_parts = []
        if file_tokens:
            src_parts.append(f"files={_fmt_k(file_tokens)}")
        if session_tokens:
            src_parts.append(f"sess={_fmt_k(session_tokens)}")
        if prompt_tokens:
            src_parts.append(f"prompt={_fmt_k(prompt_tokens)}")
        if needed_total > CTX_TIERS[-1]:
            fix_parts = ["exceeds 1M max ctx (trim files or [n] new chat)"]
        else:
            fix_parts = [f"auto-fit ctx->{rec_ctx // 1024}K"]
        if rec_gpu:
            fix_parts.append(f"gpu->{rec_gpu}")
        if session_tokens > 0 and not session_bloat_warn:
            fix_parts.append("[o] one-shot")
            fix_parts.append("[n] new chat")
        notes.append(f"OVER ({'+'.join(src_parts)}): {' · '.join(fix_parts)}")
    elif quant == "8bit" and rec_gpu:
        notes.append(f"VRAM: 8bit exceeds 24GB {cur_gpu} · auto-fit gpu->{rec_gpu}")

    return TokenEstimate(
        input_tokens=input_tokens,
        prompt_tokens=prompt_tokens,
        file_tokens=file_tokens,
        session_tokens=session_tokens,
        max_tokens=max_tokens,
        ctx_size=ctx_size,
        pct=pct,
        file_count=file_count,
        status=status,
        recommended_ctx=rec_ctx,
        recommended_ctx_without_session=rec_ctx_no_sess,
        recommended_gpu=rec_gpu,
        session_bloat_warn=session_bloat_warn,
        mitigation_summary=" | ".join(notes),
    )


def auto_mitigate_llm_state(
    state: dict[str, Any],
    presets: dict[str, PromptPreset],
    *,
    is_live_chat_reply: bool = False,
) -> list[str]:
    """Dynamically mitigate token/context/VRAM overages before dispatch.

    Mutates state in-place only when required to fit the outgoing prompt and returns
    human-readable log lines describing every adjustment or credit-saving warning.
    """
    est = estimate_preflight_tokens(state, presets, is_live_chat_reply=is_live_chat_reply)
    actions: list[str] = []
    needed_total = est.input_tokens + est.max_tokens + 2048
    exceeds_max_ctx = needed_total > CTX_TIERS[-1]

    if est.status == "OVER":
        old_ctx = est.ctx_size
        if est.recommended_ctx > old_ctx:
            state["ctx_size"] = est.recommended_ctx
            if exceeds_max_ctx:
                actions.append(
                    f"[AUTO-FIX] Context Size {old_ctx} -> {est.recommended_ctx} "
                    f"(capped at 1M; {_fmt_k(est.input_tokens)} in + {_fmt_k(est.max_tokens)} out still exceeds ceiling)"
                )
            else:
                actions.append(
                    f"[AUTO-FIX] Context Size {old_ctx} -> {est.recommended_ctx} "
                    f"(fits {_fmt_k(est.input_tokens)} in + {_fmt_k(est.max_tokens)} out)"
                )
        elif exceeds_max_ctx:
            actions.append(
                f"[WARN] Estimated payload ({_fmt_k(est.input_tokens)} in + {_fmt_k(est.max_tokens)} out) "
                "exceeds 1M maximum context window; trim files or start a fresh session."
            )

    if est.recommended_gpu:
        old_gpu = str(state.get("gpu", "L4"))
        quant = str(state.get("quant", "") or "").strip().lower()
        state["gpu"] = est.recommended_gpu
        if quant == "8bit" and est.recommended_ctx <= L4_SAFE_CTX_MAX:
            reason = f"8bit quant exceeds 24GB {old_gpu} VRAM"
        else:
            reason = f"ctx {est.recommended_ctx} exceeds safe 24GB {old_gpu} KV budget"
        actions.append(f"[AUTO-FIX] GPU Tier {old_gpu} -> {est.recommended_gpu} ({reason})")

    if est.session_bloat_warn:
        preset_id = str(state.get("preset", "general"))
        actions.append(
            f"[CREDIT-TIP] Preset '{preset_id}' included {_fmt_k(est.session_tokens)} prior session tokens; "
            "press [o] for one-shot or [n] for a fresh session next run to save credits."
        )

    return actions


def format_compact_cmd_preview(cmd: list[str], extra_env: dict[str, str]) -> str:
    """Format a compact single-line execution preview showing only the executed script filename."""
    compact_parts: list[str] = []
    for k, v in extra_env.items():
        compact_parts.append(f"{k}={shlex.quote(v)}")
    for idx, arg in enumerate(cmd):
        if (idx >= 1 and cmd[idx - 1] == "run" and arg.endswith(".py")) or (
            arg.startswith("/") and arg.endswith((".json", ".txt"))
        ):
            compact_parts.append(shlex.quote(Path(arg).name))
        else:
            compact_parts.append(shlex.quote(arg))
    return " ".join(compact_parts).strip()


def _trim_raw_diff(raw_text: str) -> str:
    """Strip trailing non-diff commentary from an unfenced unified diff."""
    lines = raw_text.splitlines()
    kept: list[str] = []
    in_hunk = False
    _META_PREFIXES = (
        "diff --git ",
        "index ",
        "old mode ",
        "new mode ",
        "new file mode ",
        "deleted file mode ",
        "similarity index ",
        "dissimilarity index ",
        "rename from ",
        "rename to ",
        "copy from ",
        "copy to ",
        "Binary files ",
        "--- ",
        "+++ ",
    )
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith("```"):
            break
        if ln.startswith("@@ "):
            in_hunk = True
            kept.append(ln)
            i += 1
            continue
        if ln.startswith("diff --git ") or (
            ln.startswith("--- ") and i + 1 < n and lines[i + 1].startswith("+++ ")
        ):
            in_hunk = False
            kept.append(ln)
            i += 1
            continue
        if in_hunk:
            if ln == "" or ln[0] in (" ", "-", "+") or ln.startswith(r"\ No newline at end of file"):
                kept.append(ln)
                i += 1
                continue
            break
        if ln.startswith(_META_PREFIXES) or ln == "":
            kept.append(ln)
            i += 1
            continue
        break
    while kept and kept[-1] == "":
        kept.pop()
    return "\n".join(kept)


def extract_unified_diff(text: str) -> str:
    """Extract unified git diff block(s) from a markdown model response."""
    if not text:
        return ""
    matches = [m.strip() for m in _DIFF_FENCE_RE.findall(text) if m.strip()]
    if matches:
        valid = [m for m in matches if ("--- " in m and "+++ " in m) or "diff --git " in m]
        combined = "\n".join(valid) if valid else max(matches, key=len)
        return combined + ("\n" if combined else "")
    m = _RAW_DIFF_RE.search(text)
    if m:
        raw = _trim_raw_diff(text[m.start() :]).strip()
        return raw + ("\n" if raw else "")
    return ""


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def _clean_diff_path(raw: str) -> str:
    """Normalize a unified-diff --- / +++ path header into a clean relative path."""
    s = raw.split("\t", 1)[0].strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        inner = s[1:-1]
        try:
            s = bytes(inner, "utf-8").decode("unicode_escape").encode("latin1").decode("utf-8")
        except (UnicodeDecodeError, UnicodeEncodeError):
            s = inner
    if s.startswith(("a/", "b/")):
        s = s[2:]
    return s


_SKIP_WALK_DIRS: frozenset[str] = frozenset({
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
})


def _format_rel_label(target: Path, cwd_resolved: Path) -> str:
    """Return path relative to cwd_resolved when inside it, otherwise target.name."""
    try:
        return str(target.relative_to(cwd_resolved))
    except ValueError:
        return target.name


def _find_unique_basename_under(
    cwd_resolved: Path,
    basename: str,
    *,
    max_dirs: int = 2000,
) -> Path | None:
    """Return the unique file named basename under cwd_resolved, or None if missing/ambiguous."""
    if not basename or "/" in basename or "\\" in basename:
        return None
    matches: list[Path] = []
    dirs_seen = 0
    for root, dirs, files in os.walk(cwd_resolved):
        dirs[:] = [d for d in dirs if d not in _SKIP_WALK_DIRS and not d.startswith(".")]
        dirs_seen += 1
        if dirs_seen > max_dirs:
            return None
        if basename in files:
            candidate = (Path(root) / basename).resolve()
            try:
                candidate.relative_to(cwd_resolved)
            except ValueError:
                continue
            if candidate.is_file():
                matches.append(candidate)
                if len(matches) > 1:
                    return None
    return matches[0] if len(matches) == 1 else None


def _resolve_diff_target(
    rel_path: str,
    cwd: Path,
    *,
    context_files: Sequence[Path] | None = None,
    single_file_diff: bool = False,
) -> tuple[Path | None, str]:
    """Resolve a diff path deterministically with fail-closed security and attached-file awareness.

    Resolution order:
    1. Direct path strictly inside cwd.
    2. Exact suffix or unique basename match among explicitly attached context_files.
    3. Single-file fallback: when the diff targets 1 file and exactly 1 context_file was attached
       (handles LLMs hallucinating a filename from internal metadata like @name).
    4. Flat basename match directly inside cwd.
    5. Bounded recursive unique-basename search under cwd (fails closed on >1 match).
    """
    if not rel_path:
        return None, rel_path
    rel_obj = Path(rel_path)
    if rel_obj.is_absolute() or ".." in rel_obj.parts:
        return None, rel_path

    cwd_resolved = cwd.resolve()
    direct = (cwd_resolved / rel_obj).resolve()
    if direct.is_file():
        try:
            return direct, str(direct.relative_to(cwd_resolved))
        except ValueError:
            return None, rel_path

    attached: list[Path] = []
    if context_files:
        seen_cf: set[Path] = set()
        for raw_cf in context_files:
            try:
                cf_res = raw_cf.expanduser().resolve()
            except OSError:
                continue
            if cf_res.is_file() and cf_res not in seen_cf:
                seen_cf.add(cf_res)
                attached.append(cf_res)

    if attached:
        rel_parts = rel_obj.parts
        suffix_hits = [
            cf for cf in attached if len(cf.parts) >= len(rel_parts) and cf.parts[-len(rel_parts) :] == rel_parts
        ]
        if len(suffix_hits) == 1:
            return suffix_hits[0], _format_rel_label(suffix_hits[0], cwd_resolved)

        base = rel_obj.name
        if base:
            base_hits = [cf for cf in attached if cf.name == base]
            if len(base_hits) == 1:
                return base_hits[0], _format_rel_label(base_hits[0], cwd_resolved)

        if single_file_diff and len(attached) == 1:
            return attached[0], _format_rel_label(attached[0], cwd_resolved)

    base = rel_obj.name
    if base:
        flat = (cwd_resolved / base).resolve()
        if flat.is_file():
            try:
                return flat, str(flat.relative_to(cwd_resolved))
            except ValueError:
                return None, rel_path
        unique_sub = _find_unique_basename_under(cwd_resolved, base)
        if unique_sub is not None:
            return unique_sub, _format_rel_label(unique_sub, cwd_resolved)
    return None, rel_path


def _pick_match_index(candidates: list[int], claimed_idx: int) -> int | None:
    """Return a unique or unambiguously nearest match index; return None if ambiguous."""
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    ranked = sorted(candidates, key=lambda idx: abs(idx - claimed_idx))
    d0 = abs(ranked[0] - claimed_idx)
    d1 = abs(ranked[1] - claimed_idx)
    if d0 <= 50 and (d1 - d0) >= 15:
        return ranked[0]
    return None


def _find_hunk_anchor(
    file_lines: list[str],
    body: list[tuple[str, str]],
    claimed_start: int,
) -> tuple[int, int, int, int, list[tuple[str, str]]] | None:
    """Locate a hunk in file_lines using exact, whitespace-normalized, or outer-context-trimmed matching.

    Returns (start_idx, old_len, pad_top, pad_bot, rehydrated_body) or None if not found or ambiguous.
    Never drops '-' or '+' lines; only outer unchanged context lines may be trimmed on fuzz.
    """
    claimed_idx = max(0, claimed_start - 1)
    file_norm = [ln.strip() for ln in file_lines]
    n_file = len(file_lines)

    def _search_body(
        sub_body: list[tuple[str, str]],
        *,
        require_unique: bool = False,
    ) -> tuple[int, list[tuple[str, str]]] | None:
        old_seq = [txt for tag, txt in sub_body if tag in (" ", "-")]
        m = len(old_seq)
        if m == 0 or m > n_file:
            return None

        # Tier 1: Exact match
        exact_hits = [i for i in range(n_file - m + 1) if file_lines[i : i + m] == old_seq]
        pos = exact_hits[0] if (require_unique and len(exact_hits) == 1) else (
            None if require_unique else _pick_match_index(exact_hits, claimed_idx)
        )
        if pos is not None:
            return pos, sub_body

        # Tier 2: Whitespace-normalized match (re-hydrate ' ' and '-' from real file_lines)
        old_norm = [ln.strip() for ln in old_seq]
        norm_hits = [i for i in range(n_file - m + 1) if file_norm[i : i + m] == old_norm]
        pos = norm_hits[0] if (require_unique and len(norm_hits) == 1) else (
            None if require_unique else _pick_match_index(norm_hits, claimed_idx)
        )
        if pos is not None:
            rehydrated: list[tuple[str, str]] = []
            cursor = pos
            for tag, txt in sub_body:
                if tag in (" ", "-"):
                    rehydrated.append((tag, file_lines[cursor]))
                    cursor += 1
                else:
                    rehydrated.append((tag, txt))
            return pos, rehydrated
        return None

    # Direct match without trimming
    direct = _search_body(body)
    if direct is not None:
        pos, rehydrated = direct
        old_len = sum(1 for tag, _ in rehydrated if tag in (" ", "-"))
        return pos, old_len, 0, 0, rehydrated

    # Tier 3: Trim up to 3 outer leading/trailing unchanged context lines (never '-' or '+')
    max_lead = 0
    for tag, _ in body:
        if tag == " ":
            max_lead += 1
        else:
            break
    max_trail = 0
    for tag, _ in reversed(body):
        if tag == " ":
            max_trail += 1
        else:
            break

    max_lead = min(max_lead, 3)
    max_trail = min(max_trail, 3)
    trim_pairs = sorted(
        ((lead_n, trail_n) for lead_n in range(max_lead + 1) for trail_n in range(max_trail + 1) if (lead_n + trail_n) > 0),
        key=lambda pair: (pair[0] + pair[1], pair[0], pair[1]),
    )
    for lead, trail in trim_pairs:
        end = len(body) - trail if trail else len(body)
        trimmed = body[lead:end]
        if not any(tag in (" ", "-") for tag, _ in trimmed):
            continue
        has_ctx = any(tag == " " for tag, _ in trimmed)
        hit = _search_body(trimmed, require_unique=not has_ctx)
        if hit is not None:
            pos, core_body = hit
            core_old_len = sum(1 for tag, _ in core_body if tag in (" ", "-"))
            # Re-pad with up to 3 real context lines above and below from disk
            pad_top = min(3, pos)
            pad_bot = min(3, n_file - (pos + core_old_len))
            padded: list[tuple[str, str]] = [(" ", file_lines[i]) for i in range(pos - pad_top, pos)]
            padded.extend(core_body)
            padded.extend((" ", file_lines[i]) for i in range(pos + core_old_len, pos + core_old_len + pad_bot))
            new_start = pos - pad_top
            new_old_len = pad_top + core_old_len + pad_bot
            return new_start, new_old_len, pad_top, pad_bot, padded

    return None


def _is_file_header_boundary(lines: list[str], idx: int) -> bool:
    """Return True if lines[idx] begins a new unified-diff file header."""
    line = lines[idx]
    if line.startswith("diff --git "):
        return True
    return line.startswith("--- ") and idx + 1 < len(lines) and lines[idx + 1].startswith("+++ ")


def reanchor_unified_diff(
    diff_text: str,
    cwd: Path,
    *,
    context_files: Sequence[Path] | None = None,
) -> tuple[str | None, int, str]:
    """Deterministically re-anchor drifted LLM unified-diff hunks against real files on disk.

    Returns (canonical_diff_or_None, reanchored_hunk_count, detail_message).
    Fails closed (returns None) if any hunk cannot be matched unambiguously or overlaps.
    """
    lines = diff_text.splitlines()
    out_blocks: list[str] = []
    reanchored_total = 0
    idx = 0
    n = len(lines)
    parsed_any_file = False

    file_header_count = 0
    scan_i = 0
    while scan_i < n:
        if lines[scan_i].startswith("--- ") and scan_i + 1 < n and lines[scan_i + 1].startswith("+++ "):
            file_header_count += 1
            scan_i += 2
        else:
            scan_i += 1
    single_file_diff = file_header_count == 1

    while idx < n:
        line = lines[idx]
        if line.startswith("diff --git "):
            idx += 1
            continue
        if not line.startswith("--- "):
            idx += 1
            continue
        if idx + 1 >= n or not lines[idx + 1].startswith("+++ "):
            idx += 1
            continue

        old_raw = line[4:]
        new_raw = lines[idx + 1][4:]
        idx += 2
        parsed_any_file = True

        # Collect raw hunks for this file
        hunks: list[tuple[int, str, list[tuple[str, str]], bool]] = []
        while idx < n and not _is_file_header_boundary(lines, idx):
            hm = _HUNK_HEADER_RE.match(lines[idx])
            if not hm:
                idx += 1
                continue
            claimed_old_start = int(hm.group(1))
            header_tail = hm.group(5) or ""
            idx += 1
            body: list[tuple[str, str]] = []
            new_no_nl = False
            last_tag = ""
            while idx < n and not lines[idx].startswith("@@ ") and not _is_file_header_boundary(lines, idx):
                hline = lines[idx]
                if hline.startswith(r"\ No newline at end of file"):
                    if last_tag in ("+", " "):
                        new_no_nl = True
                    idx += 1
                    continue
                if hline == "":
                    body.append((" ", ""))
                    last_tag = " "
                elif hline[0] in (" ", "-", "+"):
                    body.append((hline[0], hline[1:]))
                    last_tag = hline[0]
                else:
                    # Non-diff commentary line after hunk; stop this hunk
                    break
                idx += 1
            if body:
                hunks.append((claimed_old_start, header_tail, body, new_no_nl))

        old_clean = _clean_diff_path(old_raw)
        new_clean = _clean_diff_path(new_raw)
        if old_clean == "/dev/null" or new_clean == "/dev/null":
            return None, 0, "New/deleted file diff cannot be auto-reanchored."

        target_path, rel_label = _resolve_diff_target(
            new_clean or old_clean,
            cwd,
            context_files=context_files,
            single_file_diff=single_file_diff,
        )
        if target_path is None:
            return None, 0, f"Target file not found under {cwd}: {new_clean or old_clean}"

        try:
            raw_file_text = target_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None, 0, f"Target file not readable under {cwd}: {rel_label}"
        file_has_trailing_nl = raw_file_text.endswith("\n")
        file_lines = raw_file_text.splitlines()

        anchored: list[list[Any]] = []
        for h_num, (claimed_start, header_tail, body, new_no_nl) in enumerate(hunks, start=1):
            anchor = _find_hunk_anchor(file_lines, body, claimed_start)
            if anchor is None:
                return (
                    None,
                    0,
                    f"Hunk #{h_num} (claimed L{claimed_start}) in {rel_label}: target lines not found or ambiguous",
                )
            start_idx, old_len, pad_top, pad_bot, rehydrated_body = anchor
            anchored.append([start_idx, old_len, pad_top, pad_bot, header_tail, rehydrated_body, new_no_nl])
            reanchored_total += 1

        if not anchored:
            return None, 0, f"No valid hunks parsed for {rel_label}"

        anchored.sort(key=lambda item: item[0])
        for prev, nxt in itertools.pairwise(anchored):
            overlap = (prev[0] + prev[1]) - nxt[0]
            if overlap > 0 and prev[3] > 0:
                trim_prev = min(overlap, prev[3])
                prev[5] = prev[5][:-trim_prev]
                prev[1] -= trim_prev
                prev[3] -= trim_prev
                overlap -= trim_prev
            if overlap > 0 and nxt[2] > 0:
                trim_nxt = min(overlap, nxt[2])
                nxt[5] = nxt[5][trim_nxt:]
                nxt[0] += trim_nxt
                nxt[1] -= trim_nxt
                nxt[2] -= trim_nxt
                overlap -= trim_nxt
            if overlap > 0:
                return None, 0, f"Overlapping re-anchored hunks in {rel_label} near L{nxt[0] + 1}"

        block_lines = [f"--- a/{rel_label}", f"+++ b/{rel_label}"]
        running_delta = 0
        for start_idx, old_len, _, _, header_tail, rehydrated_body, new_no_nl in anchored:
            new_len = sum(1 for tag, _ in rehydrated_body if tag in (" ", "+"))
            old_start_1 = start_idx + 1
            new_start_1 = old_start_1 + running_delta
            block_lines.append(f"@@ -{old_start_1},{old_len} +{new_start_1},{new_len} @@{header_tail}")

            touches_eof_no_nl = (not file_has_trailing_nl) and (start_idx + old_len == len(file_lines))
            last_old_pos = max((i for i, (t, _) in enumerate(rehydrated_body) if t in (" ", "-")), default=-1)
            last_new_pos = max((i for i, (t, _) in enumerate(rehydrated_body) if t in (" ", "+")), default=-1)

            for i_line, (tag, txt) in enumerate(rehydrated_body):
                block_lines.append(f"{tag}{txt}")
                if touches_eof_no_nl and i_line == last_old_pos and (tag == "-" or (tag == " " and i_line == last_new_pos)):
                    block_lines.append(r"\ No newline at end of file")
                if new_no_nl and i_line == last_new_pos and tag == "+":
                    block_lines.append(r"\ No newline at end of file")
            running_delta += new_len - old_len
        out_blocks.append("\n".join(block_lines))

    if not parsed_any_file or not out_blocks:
        return None, 0, "No unified diff file headers found."
    return "\n".join(out_blocks) + "\n", reanchored_total, f"re-anchored {reanchored_total} hunk(s)"


def _first_error_line(proc: subprocess.CompletedProcess[str]) -> str:
    raw = (proc.stderr or "").strip() or (proc.stdout or "").strip() or f"rc={proc.returncode}"
    return raw.splitlines()[0]


def verify_and_save_patch(
    saved_md_path: Path,
    *,
    repo_root: Path | None = None,
    context_files: Sequence[Path] | None = None,
) -> PatchCheckResult:
    """Extract unified diff from saved_md_path, save sibling .patch, and dry-run git apply --check --recount."""
    md_file = saved_md_path.expanduser()
    if not md_file.is_file():
        return PatchCheckResult(False, None, repo_root, "", f"Output file not found: {md_file}")

    diff_text = extract_unified_diff(md_file.read_text(encoding="utf-8", errors="replace"))
    if not diff_text:
        return PatchCheckResult(False, None, repo_root, "", "No ```diff block found in model response.")

    patch_path = md_file.with_suffix(".patch")
    atomic_write_text(patch_path, diff_text)

    ctx_list = list(context_files) if context_files else []
    if repo_root is not None and repo_root.is_dir():
        cwd = repo_root
    else:
        cwd = Path.cwd()
        for cf in ctx_list:
            try:
                cf_res = cf.expanduser().resolve()
            except OSError:
                continue
            if cf_res.is_file():
                cwd = find_git_root(cf_res) or cf_res.parent
                break
    apply_cmd = f"git -C {shlex.quote(str(cwd))} apply --recount --ignore-whitespace {shlex.quote(str(patch_path))}"

    git_bin = shutil.which("git")
    if not git_bin:
        return PatchCheckResult(False, patch_path, cwd, apply_cmd, "git not found on PATH; patch saved unverified.")

    try:
        proc = subprocess.run(
            [git_bin, "-C", str(cwd), "apply", "--check", "--recount", "--ignore-whitespace", str(patch_path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return PatchCheckResult(False, patch_path, cwd, apply_cmd, "git apply --check timed out after 30s.")
    if proc.returncode == 0:
        return PatchCheckResult(True, patch_path, cwd, apply_cmd, "git apply --check --recount PASS")

    err = _first_error_line(proc)
    reanchored_diff, hunk_count, reanchor_note = reanchor_unified_diff(
        diff_text, cwd, context_files=ctx_list
    )
    if reanchored_diff is not None:
        raw_backup = md_file.with_suffix(".raw.patch")
        atomic_write_text(raw_backup, diff_text)
        atomic_write_text(patch_path, reanchored_diff)
        try:
            proc2 = subprocess.run(
                [git_bin, "-C", str(cwd), "apply", "--check", "--recount", "--ignore-whitespace", str(patch_path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return PatchCheckResult(False, patch_path, cwd, apply_cmd, "git apply --check timed out after 30s.")
        if proc2.returncode == 0:
            return PatchCheckResult(
                True,
                patch_path,
                cwd,
                apply_cmd,
                f"git apply --check PASS (auto-reanchored {hunk_count} hunk(s))",
            )
        # Restore original raw patch if re-anchored version still failed git apply
        atomic_write_text(patch_path, diff_text)
        err2 = _first_error_line(proc2)
        return PatchCheckResult(False, patch_path, cwd, apply_cmd, f"git apply --check failed: {err2}")

    return PatchCheckResult(
        False,
        patch_path,
        cwd,
        apply_cmd,
        f"git apply --check failed: {err} ({reanchor_note})",
    )


def apply_verified_patch(patch_result: PatchCheckResult) -> tuple[bool, str]:
    """Apply a verified .patch file cleanly using git apply --recount --ignore-whitespace."""
    if not patch_result.ok:
        return False, f"Refusing to apply unverified patch: {patch_result.detail}"
    if patch_result.patch_path is None or not patch_result.patch_path.is_file():
        return False, "No patch file available to apply."
    git_bin = shutil.which("git")
    if not git_bin:
        return False, "git binary not found on PATH."
    cwd = patch_result.repo_root or Path.cwd()
    try:
        proc = subprocess.run(
            [git_bin, "-C", str(cwd), "apply", "--recount", "--ignore-whitespace", str(patch_result.patch_path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "git apply timed out after 30s."
    if proc.returncode == 0:
        return True, f"Applied {patch_result.patch_path.name} in {cwd}"
    err = (proc.stderr or "").strip() or (proc.stdout or "").strip() or f"rc={proc.returncode}"
    return False, f"git apply failed: {err}"


def build_continuation_prompt(
    saved_md_path: Path | None,
    *,
    console_text: str = "",
    session_path: Path | None = None,
) -> str:
    """Build an anchored continuation prompt from the last 3 non-empty lines of the prior response."""
    tail_lines: list[str] = []
    if saved_md_path is not None and saved_md_path.expanduser().is_file():
        raw = saved_md_path.expanduser().read_text(encoding="utf-8", errors="replace")
        if "\n## Response (" in raw:
            body_part = raw.rsplit("\n## Response (", 1)[1]
            lines = body_part.splitlines()[1:]
        elif raw.startswith("## Response ("):
            lines = raw.splitlines()[1:]
        elif "## Response" in raw:
            body_part = raw.rsplit("## Response", 1)[1]
            lines = body_part.splitlines()[1:]
        else:
            lines = raw.splitlines()
        tail_lines = [ln for ln in lines if ln.strip()][-3:]
    if not tail_lines and session_path is not None and session_path.expanduser().is_file():
        try:
            loaded = json.loads(session_path.expanduser().read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                for msg in reversed(loaded):
                    if isinstance(msg, dict) and msg.get("role") == "assistant":
                        content = str(msg.get("content", ""))
                        tail_lines = [ln for ln in content.splitlines() if ln.strip()][-3:]
                        if tail_lines:
                            break
        except (OSError, json.JSONDecodeError):
            pass
    if not tail_lines and console_text:
        model_lines = [ln[2:] for ln in console_text.splitlines() if ln.startswith("> ") and ln[2:].strip()]
        tail_lines = model_lines[-3:]

    if not tail_lines:
        return (
            "Continue verbatim from exactly where your previous response stopped. "
            "Do not repeat any prior code, do not summarize, and output only the remaining content to the end."
        )

    anchor = "\n".join(tail_lines)
    return (
        "Continue verbatim starting on the exact next line after:\n"
        f"{anchor}\n\n"
        "Do not repeat any prior code, do not summarize, and output only the remaining code to the end of the file."
    )


def parse_warm_containers(output: str) -> tuple[int, list[str]]:
    """Parse `modal container list` output into (active_count, app_names)."""
    apps: list[str] = []
    for line in output.splitlines():
        if "ta-" not in line:
            continue
        cols = [c.strip() for c in re.split(r"[│|]", line) if c.strip()]
        if len(cols) >= 3 and cols[0].startswith("ta-"):
            apps.append(cols[2])
        else:
            parts = line.split()
            if parts and parts[0].startswith("ta-"):
                apps.append(parts[2] if len(parts) >= 3 else parts[0])
    return len(apps), apps


_CTX_PROMPT_TOKENS_RE = re.compile(r'"n_prompt_tokens"\s*:\s*(\d+)')
_CTX_N_CTX_RE = re.compile(r'"n_ctx"\s*:\s*(\d+)')


def parse_context_overflow(text: str) -> tuple[int, int] | None:
    """Extract (n_prompt_tokens, n_ctx) from a llama-server exceed_context_size_error message."""
    if not text or "exceed_context_size_error" not in text:
        return None
    m_tok = _CTX_PROMPT_TOKENS_RE.search(text)
    m_ctx = _CTX_N_CTX_RE.search(text)
    if not m_tok or not m_ctx:
        return None
    return int(m_tok.group(1)), int(m_ctx.group(1))


_EMBEDDED_FILE_BLOCK_RE = re.compile(
    r"=== FILE: ([^\n]+?) ===\n(.*?)\n=== END FILE: [^\n]+? ===",
    re.DOTALL,
)


def find_latest_session(session_dir: Path) -> Path | None:
    """Return the most recently modified non-empty session JSON file in session_dir, if any."""
    d = session_dir.expanduser()
    if not d.is_dir():
        return None
    candidates: list[tuple[float, Path]] = []
    for p in d.glob("*.json"):
        if not p.is_file():
            continue
        try:
            st = p.stat()
            if st.st_size > 2:
                candidates.append((st.st_mtime, p))
        except OSError:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def render_session_transcript(session_path: Path) -> tuple[str, int]:
    """Render a session JSON file into a clean, scannable console transcript (collapsing huge embedded files).

    Returns (formatted_text, message_count). Assistant lines are prefixed with '> ' for cyan styling.
    """
    p = session_path.expanduser()
    if not p.is_file():
        return "", 0
    try:
        loaded = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "", 0
    if not isinstance(loaded, list) or not loaded:
        return "", 0

    total_chars = sum(len(str(m.get("content", ""))) for m in loaded if isinstance(m, dict))
    est_tok = (total_chars + 2) // 3 + len(loaded) * 24
    lines: list[str] = [
        f"--- SESSION TRANSCRIPT: {p.name} ({len(loaded)} msgs | ~{_fmt_k(est_tok)} tok) ---"
    ]

    def _collapse_file(match: re.Match[str]) -> str:
        fname = match.group(1).strip()
        body = match.group(2)
        kb = max(1, len(body.encode("utf-8", errors="replace")) // 1024)
        return f"[attached file: {fname} (~{kb} KB, collapsed)]"

    turn_idx = 0
    for msg in loaded:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "unknown")).lower()
        content = str(msg.get("content", "")).strip()
        if role == "user":
            turn_idx += 1
            cleaned = _EMBEDDED_FILE_BLOCK_RE.sub(_collapse_file, content)
            lines.append(f"[USER #{turn_idx}]")
            for ln in cleaned.splitlines():
                lines.append(f"  {ln}")
        elif role == "assistant":
            lines.append(f"[ASSISTANT #{max(1, turn_idx)}]")
            for ln in content.splitlines():
                lines.append(f"> {ln}")
        else:
            lines.append(f"[{role.upper()}] {content[:200]}")
        lines.append("")

    lines.append(f"[CHAT] Loaded {p.name} — press [e] to reply, [C] to continue, [r] to send, or [n] for new chat.")
    return "\n".join(lines), len(loaded)
