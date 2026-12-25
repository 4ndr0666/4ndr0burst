"""Pure-stdlib LLM workbench helpers: presets, context packing, token budget, diff extraction, and patch verification."""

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
_RAW_DIFF_RE = re.compile(r"(?m)^(?:diff --git |--- [a-zA-Z0-9_./~-]+)")


@dataclass(frozen=True)
class PromptPreset:
    preset_id: str
    label: str
    expects_diff: bool
    system_prompt: str
    prompt_prefix: str


@dataclass(frozen=True)
class TokenEstimate:
    input_tokens: int
    ctx_size: int
    pct: float
    file_count: int
    status: str  # "OK" | "WARN" | "OVER"


@dataclass(frozen=True)
class PatchCheckResult:
    ok: bool
    patch_path: Path | None
    repo_root: Path | None
    apply_cmd: str
    detail: str


def load_presets(presets_path: Path) -> dict[str, PromptPreset]:
    """Load declarative LLM prompt presets from tabs/llm/presets.toml."""
    if not presets_path.is_file():
        return {
            "general": PromptPreset(
                preset_id="general",
                label="General (Raw)",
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


def pack_context_files(raw_paths: str, *, max_bytes_per_file: int = 512_000) -> tuple[str, int, int, Path | None]:
    """Read attached files into a structured context block.

    Returns (context_block, file_count, total_chars, detected_repo_root).
    """
    paths = parse_context_paths(raw_paths)
    if not paths:
        return "", 0, 0, None

    sections: list[str] = []
    repo_root: Path | None = None
    loaded = 0
    total_chars = 0

    for p in paths:
        if not p.is_file():
            continue
        if repo_root is None:
            repo_root = find_git_root(p)
        rel_label = str(p)
        if repo_root is not None:
            try:
                rel_label = str(p.resolve().relative_to(repo_root))
            except ValueError:
                rel_label = str(p)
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

    return "\n\n".join(sections), loaded, total_chars, repo_root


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
    elif prefix and user_prompt and preset and preset.expects_diff:
        parts.append(prefix)
        parts.append(f"Additional operator instructions:\n{user_prompt}")
    elif user_prompt:
        parts.append(user_prompt)

    if ctx_block:
        parts.append(ctx_block)

    eff_prompt = "\n\n".join(parts).strip()
    return eff_prompt, eff_system, file_count, repo_root


def estimate_preflight_tokens(
    state: dict[str, Any],
    presets: dict[str, PromptPreset],
) -> TokenEstimate:
    """Estimate total input tokens (chars / 4) across prompt, preset, context files, and session history."""
    eff_prompt, eff_system, file_count, _ = compose_llm_payload(state, presets)
    total_chars = len(eff_prompt) + len(eff_system)

    if str(state.get("chat_mode", "chat")) == "chat":
        sess_raw = str(state.get("session_file", "") or "").strip()
        if sess_raw:
            sess_path = Path(sess_raw).expanduser()
            if sess_path.is_file():
                try:
                    loaded = json.loads(sess_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, list):
                        for msg in loaded:
                            if isinstance(msg, dict):
                                total_chars += len(str(msg.get("content", "")))
                except (OSError, json.JSONDecodeError):
                    pass

    try:
        ctx_size = max(1, int(state.get("ctx_size", 65536)))
    except (TypeError, ValueError):
        ctx_size = 65536

    est_tokens = max(0, (total_chars + 3) // 4)
    pct = (est_tokens / ctx_size) * 100.0
    if pct >= 95.0:
        status = "OVER"
    elif pct >= 75.0:
        status = "WARN"
    else:
        status = "OK"
    return TokenEstimate(
        input_tokens=est_tokens,
        ctx_size=ctx_size,
        pct=pct,
        file_count=file_count,
        status=status,
    )


def extract_unified_diff(text: str) -> str:
    """Extract a unified git diff block from a markdown model response."""
    if not text:
        return ""
    matches = _DIFF_FENCE_RE.findall(text)
    if matches:
        # Prefer the longest fenced diff block if multiple appear
        best = max(matches, key=len).strip()
        return best + ("\n" if best else "")
    m = _RAW_DIFF_RE.search(text)
    if m:
        raw = text[m.start() :].strip()
        return raw + ("\n" if raw else "")
    return ""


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

    proc = subprocess.run(
        [git_bin, "-C", str(cwd), "apply", "--check", "--recount", "--ignore-whitespace", str(patch_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return PatchCheckResult(True, patch_path, cwd, apply_cmd, "git apply --check --recount PASS")

    err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip().splitlines()[0]
    return PatchCheckResult(False, patch_path, cwd, apply_cmd, f"git apply --check failed: {err}")


def apply_verified_patch(patch_result: PatchCheckResult) -> tuple[bool, str]:
    """Apply a verified .patch file cleanly using git apply --recount --ignore-whitespace."""
    if patch_result.patch_path is None or not patch_result.patch_path.is_file():
        return False, "No patch file available to apply."
    git_bin = shutil.which("git")
    if not git_bin:
        return False, "git binary not found on PATH."
    cwd = patch_result.repo_root or Path.cwd()
    proc = subprocess.run(
        [git_bin, "-C", str(cwd), "apply", "--recount", "--ignore-whitespace", str(patch_result.patch_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return True, f"Applied {patch_result.patch_path.name} in {cwd}"
    err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
    return False, f"git apply failed: {err}"


def build_continuation_prompt(saved_md_path: Path | None, *, console_text: str = "") -> str:
    """Build an anchored continuation prompt from the last 3 non-empty lines of the prior response."""
    tail_lines: list[str] = []
    if saved_md_path is not None and saved_md_path.expanduser().is_file():
        raw = saved_md_path.expanduser().read_text(encoding="utf-8", errors="replace")
        # Extract the ## Response section if present
        if "## Response" in raw:
            raw = raw.split("## Response", 1)[1]
            lines = raw.splitlines()[1:]
        else:
            lines = raw.splitlines()
        tail_lines = [ln for ln in lines if ln.strip()][-3:]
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
        # Rich table columns separated by │
        cols = [c.strip() for c in line.split("│") if c.strip()]
        if len(cols) >= 3 and cols[0].startswith("ta-"):
            apps.append(cols[2])
        else:
            parts = line.split()
            if parts and parts[0].startswith("ta-"):
                apps.append(parts[2] if len(parts) >= 3 else parts[0])
    return len(apps), apps
