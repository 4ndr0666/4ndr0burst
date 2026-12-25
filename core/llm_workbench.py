"""Pure-stdlib LLM workbench helpers: presets, context packing, token budget, auto-mitigation, diff extraction, and patch verification."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.io_helpers import atomic_write_text

_DIFF_FENCE_RE = re.compile(r"```(?:diff|patch)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_RAW_DIFF_RE = re.compile(r'(?m)^(?:diff --git |--- (?:"?a/|"?[a-zA-Z0-9_./~-]))')
CTX_TIERS: tuple[int, ...] = (65536, 131072, 262144, 524288, 1048576)
L4_SAFE_CTX_MAX: int = 262144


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
    """Split a comma/semicolon/newline-separated list of file paths into expanded Paths."""
    if not raw or not raw.strip():
        return []
    parts = re.split(r"[\n,;]+", raw)
    paths: list[Path] = []
    seen: set[str] = set()
    for part in parts:
        cleaned = part.strip().strip('"').strip("'")
        if not cleaned:
            continue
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
        resolved = p.resolve()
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
        raw_bytes = p.read_bytes()
        truncated_note = ""
        if len(raw_bytes) > max_bytes_per_file:
            raw_bytes = raw_bytes[:max_bytes_per_file]
            truncated_note = f" (truncated at {max_bytes_per_file} bytes)"
        content = raw_bytes.decode("utf-8", errors="replace")
        sec = f"=== FILE: {rel_label}{truncated_note} ===\n{content.rstrip()}\n=== END FILE: {rel_label} ==="
        sections.append(sec)
        loaded += 1
        total_chars += len(sec)

    return "\n\n".join(sections), loaded, total_chars, (repo_root if repo_root is not None else fallback_dir)


def compose_llm_payload(
    state: dict[str, Any],
    presets: dict[str, PromptPreset],
) -> tuple[str, str, int, Path | None]:
    """Compose effective (prompt_text, system_text, attached_file_count, repo_root) for an LLM run."""
    preset_id = str(state.get("preset", "general")).strip() or "general"
    preset = presets.get(preset_id)

    user_sys = str(state.get("system", "") or "").strip()
    preset_sys = preset.system_prompt if preset else ""
    if preset_sys and user_sys:
        eff_system = f"{preset_sys}\n\n{user_sys}"
    else:
        eff_system = preset_sys or user_sys

    ctx_block, file_count, _, repo_root = pack_context_files(str(state.get("context_files", "") or ""))
    user_prompt = str(state.get("prompt", "") or "").strip()
    prefix = preset.prompt_prefix if preset else ""

    parts: list[str] = []
    if prefix and not user_prompt:
        parts.append(prefix)
    elif prefix and user_prompt and preset and preset.expects_diff and file_count > 0:
        parts.append(prefix)
        parts.append(f"Additional operator instructions:\n{user_prompt}")
    elif user_prompt:
        parts.append(user_prompt)

    if ctx_block:
        parts.append(ctx_block)

    eff_prompt = "\n\n".join(parts).strip()
    return eff_prompt, eff_system, file_count, repo_root

def validate_llm_dispatch_inputs(
    state: dict[str, Any],
    presets: dict[str, PromptPreset],
) -> tuple[bool, str]:
    """Fail-closed pre-flight check blocking empty or broken-file LLM dispatches before Modal cold starts."""
    preset_id = str(state.get("preset", "general")).strip() or "general"
    user_prompt = str(state.get("prompt", "") or "").strip()
    raw_paths = str(state.get("context_files", "") or "").strip()
    parsed_paths = parse_context_paths(raw_paths)

    if parsed_paths:
        missing = [str(p) for p in parsed_paths if not p.is_file()]
        if missing:
            preview = ", ".join(Path(m).name for m in missing[:3])
            suffix = f" (+{len(missing) - 3} more)" if len(missing) > 3 else ""
            return False, f"[WARN] Context file(s) not found: {preview}{suffix}. Re-pick with Space/Enter."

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
    paths = [p.expanduser() for p in parse_context_paths(raw_paths) if p.expanduser().is_file()]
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
            checks.append(f"python3 -c 'import pathlib, sys, tomllib; tomllib.loads(pathlib.Path(sys.argv[1]).read_text())' {q}")
    if py_files:
        checks.insert(0, f"python3 -m py_compile {' '.join(py_files)}")
    return " && ".join(checks)


def estimate_preflight_tokens(
    state: dict[str, Any],
    presets: dict[str, PromptPreset],
) -> TokenEstimate:
    """Estimate input tokens with per-source breakdown and compute dynamic pre-flight mitigation."""
    eff_prompt, eff_system, file_count, _ = compose_llm_payload(state, presets)
    _, _, file_chars, _ = pack_context_files(str(state.get("context_files", "") or ""))
    prompt_chars = max(0, (len(eff_prompt) + len(eff_system)) - file_chars)

    session_chars = 0
    session_msgs = 0
    chat_mode = str(state.get("chat_mode", "chat"))
    if chat_mode == "chat":
        sess_raw = str(state.get("session_file", "") or "").strip()
        if sess_raw:
            sess_path = Path(sess_raw).expanduser()
            if sess_path.is_file():
                try:
                    loaded = json.loads(sess_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, list):
                        for msg in loaded:
                            if isinstance(msg, dict):
                                session_chars += len(str(msg.get("content", "")))
                                session_msgs += 1
                except (OSError, json.JSONDecodeError):
                    pass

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
    rec_gpu = "L40S" if (rec_ctx > L4_SAFE_CTX_MAX and cur_gpu == "L4") else None

    preset_id = str(state.get("preset", "general")).strip() or "general"
    session_bloat_warn = preset_id != "general" and chat_mode == "chat" and session_tokens > 0

    notes: list[str] = []
    if session_bloat_warn:
        ctx_delta = f" ({rec_ctx // 1024}K vs {rec_ctx_no_sess // 1024}K)" if rec_ctx > rec_ctx_no_sess else ""
        notes.append(
            f"WASTE: +{_fmt_k(session_tokens)} stale session tok{ctx_delta} — press [o] one-shot or [n] new chat"
        )
    elif status == "OVER":
        src_parts = []
        if file_tokens:
            src_parts.append(f"files={_fmt_k(file_tokens)}")
        if session_tokens:
            src_parts.append(f"sess={_fmt_k(session_tokens)}")
        if prompt_tokens:
            src_parts.append(f"prompt={_fmt_k(prompt_tokens)}")
        fix_parts = [f"auto-fit ctx->{rec_ctx // 1024}K"]
        if rec_gpu:
            fix_parts.append(f"gpu->{rec_gpu}")
        if session_tokens > 0:
            fix_parts.append("[o] one-shot")
            fix_parts.append("[n] new chat")
        notes.append(f"OVER ({'+'.join(src_parts)}): {' · '.join(fix_parts)}")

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
) -> list[str]:
    """Dynamically mitigate token/context overages before dispatch (Option 1).

    Mutates state in-place only when required to fit the outgoing prompt and returns
    human-readable log lines describing every adjustment or credit-saving warning.
    """
    est = estimate_preflight_tokens(state, presets)
    actions: list[str] = []

    if est.status == "OVER":
        old_ctx = est.ctx_size
        if est.recommended_ctx > old_ctx:
            state["ctx_size"] = est.recommended_ctx
            actions.append(
                f"[AUTO-FIX] Context Size {old_ctx} -> {est.recommended_ctx} "
                f"(fits {_fmt_k(est.input_tokens)} in + {_fmt_k(est.max_tokens)} out)"
            )
        if est.recommended_gpu:
            old_gpu = str(state.get("gpu", "L4"))
            state["gpu"] = est.recommended_gpu
            actions.append(
                f"[AUTO-FIX] GPU Tier {old_gpu} -> {est.recommended_gpu} "
                f"(ctx {est.recommended_ctx} exceeds safe 24GB L4 KV budget)"
            )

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
        if idx >= 1 and cmd[idx - 1] == "run" and arg.endswith(".py"):
            compact_parts.append(Path(arg).name)
        elif arg.startswith("/") and (arg.endswith(".json") or arg.endswith(".txt")):
            compact_parts.append(Path(arg).name)
        else:
            compact_parts.append(shlex.quote(arg))
    return " ".join(compact_parts).strip()


def extract_unified_diff(text: str) -> str:
    """Extract a unified git diff block from a markdown model response."""
    if not text:
        return ""
    matches = _DIFF_FENCE_RE.findall(text)
    if matches:
        best = max(matches, key=len).strip()
        return best + ("\n" if best else "")
    m = _RAW_DIFF_RE.search(text)
    if m:
        raw = text[m.start() :].strip()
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


def _resolve_diff_target(rel_path: str, cwd: Path) -> tuple[Path | None, str]:
    """Resolve a diff path against cwd, falling back to a unique basename match in cwd."""
    direct = (cwd / rel_path).resolve()
    if direct.is_file():
        try:
            return direct, str(direct.relative_to(cwd.resolve()))
        except ValueError:
            return direct, rel_path
    base = Path(rel_path).name
    if base:
        flat = (cwd / base).resolve()
        if flat.is_file():
            return flat, base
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
) -> tuple[int, int, list[tuple[str, str]]] | None:
    """Locate a hunk in file_lines using exact, whitespace-normalized, or outer-context-trimmed matching.

    Returns (start_idx, old_len, rehydrated_body) or None if not found or ambiguous.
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
        return pos, old_len, rehydrated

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
        ((l, t) for l in range(max_lead + 1) for t in range(max_trail + 1) if (l + t) > 0),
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
            return new_start, new_old_len, padded

    return None


def reanchor_unified_diff(diff_text: str, cwd: Path) -> tuple[str | None, int, str]:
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
        hunks: list[tuple[int, str, list[tuple[str, str]]]] = []
        while idx < n and not lines[idx].startswith(("diff --git ", "--- ")):
            hm = _HUNK_HEADER_RE.match(lines[idx])
            if not hm:
                idx += 1
                continue
            claimed_old_start = int(hm.group(1))
            header_tail = hm.group(5) or ""
            idx += 1
            body: list[tuple[str, str]] = []
            while idx < n and not lines[idx].startswith(("diff --git ", "--- ", "@@ ")):
                hline = lines[idx]
                if hline.startswith("\ No newline at end of file"):
                    idx += 1
                    continue
                if hline == "":
                    body.append((" ", ""))
                elif hline[0] in (" ", "-", "+"):
                    body.append((hline[0], hline[1:]))
                else:
                    # Non-diff commentary line after hunk; stop this hunk
                    break
                idx += 1
            if body:
                hunks.append((claimed_old_start, header_tail, body))

        old_clean = _clean_diff_path(old_raw)
        new_clean = _clean_diff_path(new_raw)
        if old_clean == "/dev/null" or new_clean == "/dev/null":
            return None, 0, "New/deleted file diff cannot be auto-reanchored."

        target_path, rel_label = _resolve_diff_target(new_clean or old_clean, cwd)
        if target_path is None:
            return None, 0, f"Target file not found under {cwd}: {new_clean or old_clean}"

        file_lines = target_path.read_text(encoding="utf-8", errors="replace").splitlines()
        anchored: list[tuple[int, int, str, list[tuple[str, str]]]] = []
        for h_num, (claimed_start, header_tail, body) in enumerate(hunks, start=1):
            anchor = _find_hunk_anchor(file_lines, body, claimed_start)
            if anchor is None:
                return (
                    None,
                    0,
                    f"Hunk #{h_num} (claimed L{claimed_start}) in {rel_label}: target lines not found or ambiguous",
                )
            start_idx, old_len, rehydrated_body = anchor
            anchored.append((start_idx, old_len, header_tail, rehydrated_body))
            reanchored_total += 1

        if not anchored:
            return None, 0, f"No valid hunks parsed for {rel_label}"

        anchored.sort(key=lambda item: item[0])
        for prev, nxt in zip(anchored, anchored[1:]):
            if prev[0] + prev[1] > nxt[0]:
                return None, 0, f"Overlapping re-anchored hunks in {rel_label} near L{nxt[0] + 1}"

        block_lines = [f"--- a/{rel_label}", f"+++ b/{rel_label}"]
        running_delta = 0
        for start_idx, old_len, header_tail, rehydrated_body in anchored:
            new_len = sum(1 for tag, _ in rehydrated_body if tag in (" ", "+"))
            old_start_1 = start_idx + 1
            new_start_1 = old_start_1 + running_delta
            block_lines.append(f"@@ -{old_start_1},{old_len} +{new_start_1},{new_len} @@{header_tail}")
            for tag, txt in rehydrated_body:
                block_lines.append(f"{tag}{txt}")
            running_delta += new_len - old_len
        out_blocks.append("\n".join(block_lines))

    if not parsed_any_file or not out_blocks:
        return None, 0, "No unified diff file headers found."
    return "\n".join(out_blocks) + "\n", reanchored_total, f"re-anchored {reanchored_total} hunk(s)"


def verify_and_save_patch(
    saved_md_path: Path,
    *,
    repo_root: Path | None = None,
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

    cwd = repo_root if (repo_root is not None and repo_root.is_dir()) else Path.cwd()
    apply_cmd = f"git -C {shlex.quote(str(cwd))} apply --recount --ignore-whitespace {shlex.quote(str(patch_path))}"

    git_bin = shutil.which("git")
    if not git_bin:
        return PatchCheckResult(False, patch_path, cwd, apply_cmd, "git not found on PATH; patch saved unverified.")

    try:
        proc = subprocess.run(
            [git_bin, "-C", str(cwd), "apply", "--check", "--recount", "--ignore-whitespace", str(patch_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return PatchCheckResult(False, patch_path, cwd, apply_cmd, "git apply --check timed out after 30s.")
    if proc.returncode == 0:
        return PatchCheckResult(True, patch_path, cwd, apply_cmd, "git apply --check --recount PASS")

    err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip().splitlines()[0]
    reanchored_diff, hunk_count, reanchor_note = reanchor_unified_diff(diff_text, cwd)
    if reanchored_diff is not None:
        raw_backup = md_file.with_suffix(".raw.patch")
        atomic_write_text(raw_backup, diff_text)
        atomic_write_text(patch_path, reanchored_diff)
        try:
            proc2 = subprocess.run(
                [git_bin, "-C", str(cwd), "apply", "--check", "--recount", "--ignore-whitespace", str(patch_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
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
        err2 = (proc2.stderr or proc2.stdout or f"rc={proc2.returncode}").strip().splitlines()[0]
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
    if patch_result.patch_path is None or not patch_result.patch_path.is_file():
        return False, "No patch file available to apply."
    git_bin = shutil.which("git")
    if not git_bin:
        return False, "git binary not found on PATH."
    cwd = patch_result.repo_root or Path.cwd()
    try:
        proc = subprocess.run(
            [git_bin, "-C", str(cwd), "apply", "--recount", "--ignore-whitespace", str(patch_result.patch_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "git apply timed out after 30s."
    if proc.returncode == 0:
        return True, f"Applied {patch_result.patch_path.name} in {cwd}"
    err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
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
        if "## Response" in raw:
            raw = raw.split("## Response", 1)[1]
            lines = raw.splitlines()[1:]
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
        cols = [c.strip() for c in line.split("│") if c.strip()]
        if len(cols) >= 3 and cols[0].startswith("ta-"):
            apps.append(cols[2])
        else:
            parts = line.split()
            if parts and parts[0].startswith("ta-"):
                apps.append(parts[2] if len(parts) >= 3 else parts[0])
    return len(apps), apps


_CTX_OVERFLOW_RE = re.compile(r'"n_prompt_tokens"\s*:\s*(\d+)\s*,\s*"n_ctx"\s*:\s*(\d+)')


def parse_context_overflow(text: str) -> tuple[int, int] | None:
    """Extract (n_prompt_tokens, n_ctx) from a llama-server exceed_context_size_error message."""
    if not text or "exceed_context_size_error" not in text:
        return None
    m = _CTX_OVERFLOW_RE.search(text)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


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
