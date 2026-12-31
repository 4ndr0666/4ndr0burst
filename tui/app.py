"""Unified tabbed Modal GPU TUI using prompt_toolkit + 3lectric6lass v1.2 tokens.

Architecture:
- Thin presentation layer over pure-stdlib core/{catalog,io_helpers,llm_workbench,runner,theme_3lg}.py.
- TrueColor 24-bit hex parity with 3lectric6lass_Spec_v1.2 (Kitty/Wayland native).
- Custom ConsoleLexer renders model responses (> ...) in #15FFFF cyan vs. neutral/dim Modal logs.
- Modular HUD auto-expands the recessed console on run/stream ([z] toggles anytime).
- Scrollable console via mouse wheel, click-to-focus, PgUp/PgDn anywhere, or [f] + j/k/Up/Down/g/G.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shlex
import shutil
import signal
import textwrap
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from core.catalog import (
    ParamSpec,
    PreconditionResult,
    RunnerEntry,
    TabSpec,
    build_command,
    check_preconditions,
    container_hourly_usd,
    initial_state_for_entry,
)
from core.io_helpers import (
    atomic_write_text,
    copy_to_clipboard,
    edit_text_in_editor,
    has_fzf,
    next_numbered_path,
    open_file_in_editor,
    open_text_in_editor_scratch,
    pick_path_with_fzf,
    pick_paths_with_fzf,
)
from core.llm_workbench import (
    L4_SAFE_CTX_MAX,
    PatchCheckResult,
    TokenEstimate,
    apply_verified_patch,
    auto_mitigate_llm_state,
    build_continuation_prompt,
    compose_llm_payload,
    estimate_preflight_tokens,
    find_latest_session,
    format_compact_cmd_preview,
    infer_verify_command,
    load_presets,
    next_ctx_tier,
    parse_context_overflow,
    parse_context_paths,
    parse_warm_containers,
    render_session_transcript,
    validate_llm_dispatch_inputs,
    verify_and_save_patch,
)
from core.runner import (
    ASSISTANT_STREAM_PREFIX,
    AsyncProcessRunner,
    StreamLine,
    build_clean_env,
    strip_ansi,
)
from core.theme_3lg import (
    BRAND_GLYPH,
    WORDMARK,
    build_prompt_toolkit_style_dict,
)

APP_VERSION: str = "0.2.0"
AUTO_COLLAPSE_COLS: int = 120

_OK_FILE_RE = re.compile(r"^\[\d+/\d+\]\s+OK:\s+(.+?)(?:\s+\(|$)")
_OK_TOK_RE = re.compile(r"\|\s*(\d+)\s+tok\b")
_FAIL_LINE_RE = re.compile(r"^\[\d+/\d+\]\s+FAIL(?::|\s+->)")
_OUT_DIR_KV_RE = re.compile(r"(?:^|\|\s*)out=([^\s|][^|]*?)(?:\s*\||$)")
_URL_RE = re.compile(r"https?://\S+")
_LOWER_WORKER_TAG_RE = re.compile(r"^(\s*)\[worker\](\s|$)", re.IGNORECASE)
_FINISHED_OK_WORDS = ("saved", "edited", "upscaled")
_LIVE_WARM_STAGES: frozenset[str] = frozenset(
    {
        "LOADING MODEL",
        "MODEL READY",
        "PREFILLING",
        "STREAMING",
        "EDITING",
        "UPSCALING",
        "SAVED",
        "FINISHING",
    }
)
_SESSION_TURNS_CACHE: dict[tuple[str, int, int], int] = {}
_ABBREV_OMIT_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--prompt-file",
        "--system-file",
        "--out-dir",
        "--output-dir",
        "--save-dir",
    }
)
_ABBREV_BASENAME_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--session-file",
        "--input",
        "--input-path",
        "--image",
        "--file",
    }
)


def should_show_navigation(
    cols: int,
    *,
    console_focused: bool,
    console_expanded: bool = False,
) -> bool:
    """Return whether the left NAVIGATION rail should be visible at the given terminal width.

    Auto-collapses NAVIGATION below AUTO_COLLAPSE_COLS (~120 cols) whenever the console
    is focused or HUD-zoomed so wrapped output has full horizontal reading room.
    """
    return not (cols < AUTO_COLLAPSE_COLS and (console_focused or console_expanded))


def truncate_with_ellipsis(text: str, max_len: int) -> str:
    """Truncate text to at most max_len characters with an explicit '…' whenever clipped or multiline."""
    if max_len <= 0:
        return ""
    stripped = text.strip()
    if not stripped:
        return ""
    lines = stripped.splitlines()
    first = lines[0].strip()
    is_multiline = len(lines) > 1
    if not is_multiline and len(first) <= max_len:
        return first
    if max_len == 1:
        return "…"
    if len(first) >= max_len:
        cut = first[: max_len - 1].rstrip()
        if not cut:
            cut = first[: max_len - 1]
        return cut + "…"
    return first.rstrip() + "…"


def normalize_console_tag(line: str, *, is_assistant: bool | None = None) -> str:
    """Normalize legacy lowercase [worker] tags to uppercase [WORKER] on non-assistant lines."""
    if is_assistant is True:
        return line
    if is_assistant is None and line.lstrip().startswith(">"):
        return line
    m = _LOWER_WORKER_TAG_RE.match(line)
    if m is not None and not line[m.start() :].startswith(f"{m.group(1)}[WORKER]"):
        return f"{m.group(1)}[WORKER]{m.group(2)}{line[m.end() :]}"
    return line


def _is_url_token(tok: str) -> bool:
    return bool(_URL_RE.search(tok))


def _wrap_tokens_url_safe(text: str, width: int, *, cont_indent: str = "") -> list[str]:
    """Word-boundary wrap text to width while keeping URL tokens unbroken and copy-safe."""
    if len(text) <= width:
        return [text]
    lead_len = len(text) - len(text.lstrip(" "))
    lead_ws = text[:lead_len]
    tokens = re.findall(r"\S+", text)
    if not tokens:
        return [text]

    out: list[str] = []
    cur = lead_ws
    cont_limit = max(1, width - len(cont_indent))

    for tok in tokens:
        is_url = _is_url_token(tok)
        if not cur.strip():
            cand = cur + tok
        else:
            cand = cur + " " + tok

        if len(cand) <= width:
            cur = cand
            continue

        if cur.strip():
            out.append(cur)
            cur = cont_indent

        if is_url or len(cur + tok) <= width:
            cur = cur + tok
        else:
            # Hard-split only non-URL mega-tokens that exceed a full line on their own
            pos = 0
            while pos < len(tok):
                chunk = tok[pos : pos + cont_limit]
                pos += cont_limit
                if pos < len(tok):
                    out.append(cur + chunk)
                    cur = cont_indent
                else:
                    cur = cur + chunk

    if cur.strip() or not out:
        out.append(cur)
    return out


def wrap_console_line(
    line: str,
    width: int,
    *,
    is_assistant: bool | None = None,
) -> list[tuple[str, bool]]:
    """Wrap one logical console line at word boundaries with hanging '>' gutter and copy-safe URLs.

    Returns list of (display_line, is_continuation) pairs:
    - Assistant lines starting with '> ' keep '> ' on line 0 and prepend a hanging '> '
      gutter on wrapped continuation lines (is_continuation=True) so ConsoleLexer can
      style continuation gutters with 'class:console.gutter'.
    - URLs (http://... / https://...) are kept intact on a single display row so
      terminals never split them mid-URL.
    """
    eff_w = max(12, int(width))
    if not line:
        return [("", False)]

    is_asst = (is_assistant is True) or (
        is_assistant is None and (line.startswith("> ") or line == ">")
    )
    if is_asst and line == ">":
        return [(">", False)]

    if len(line) <= eff_w:
        return [(line, False)]

    if is_asst and line.startswith("> "):
        body = line[2:]
        body_w = max(8, eff_w - 2)
        lead_spaces = len(body) - len(body.lstrip(" "))
        stripped_body = body.lstrip(" ")
        extra_bullet = 2 if stripped_body.startswith(("- ", "* ")) else 0
        hang_n = min(lead_spaces + extra_bullet, max(0, body_w // 3))
        segs = _wrap_tokens_url_safe(body, body_w, cont_indent=" " * hang_n)
        return [(f"> {seg}", idx > 0) for idx, seg in enumerate(segs)]

    lead_spaces = len(line) - len(line.lstrip(" "))
    hang_n = min(lead_spaces, max(0, eff_w // 3))
    segs = _wrap_tokens_url_safe(line, eff_w, cont_indent=" " * hang_n)
    return [(seg, idx > 0) for idx, seg in enumerate(segs)]


def extract_logical_yank_text(
    logical_lines: list[tuple[str, bool | None]],
    display_to_logical: list[int],
    *,
    start_row: int,
    end_row: int,
    strip_assistant_prefix: bool = True,
) -> str:
    """Resolve a display row range back to unique unwrapped logical console lines for yanking."""
    if not logical_lines or not display_to_logical:
        return ""
    lo = max(0, min(start_row, end_row))
    hi = min(len(display_to_logical) - 1, max(start_row, end_row))
    if lo > hi:
        return ""
    seen: set[int] = set()
    picked: list[str] = []
    for row in range(lo, hi + 1):
        lidx = display_to_logical[row]
        if lidx in seen or not (0 <= lidx < len(logical_lines)):
            continue
        seen.add(lidx)
        raw_line, role = logical_lines[lidx]
        clean_raw = raw_line.replace(ASSISTANT_STREAM_PREFIX, "")
        if strip_assistant_prefix and (role is True or (role is None and clean_raw.startswith("> "))):
            picked.append(clean_raw.removeprefix("> "))
        else:
            picked.append(clean_raw)
    return "\n".join(picked)


def unwrap_selected_display_text(
    raw_sel: str,
    display_meta: list[tuple[int, bool | None, bool]],
    start_row: int,
) -> str:
    """Cleanly unwrap a character-wise selection across synthetic console wrap boundaries."""
    if not raw_sel:
        return ""
    raw_sel = raw_sel.replace(ASSISTANT_STREAM_PREFIX, "")
    trailing_nl = "\n" if raw_sel.endswith("\n") else ""
    sel_lines = raw_sel.splitlines()
    if not sel_lines:
        return raw_sel
    out_lines: list[str] = []
    prev_lidx: int | None = None
    for offset, seg in enumerate(sel_lines):
        row = start_row + offset
        if 0 <= row < len(display_meta):
            lidx, role, is_cont = display_meta[row]
        else:
            lidx, role, is_cont = -1 - offset, None, False
        clean_seg = seg.removeprefix("> ") if (role is True or (role is None and seg.startswith("> "))) else seg
        if offset > 0 and is_cont and prev_lidx is not None and lidx == prev_lidx and out_lines:
            join_piece = clean_seg.lstrip()
            if join_piece:
                out_lines[-1] = (out_lines[-1].rstrip() + " " + join_piece) if out_lines[-1].rstrip() else join_piece
        else:
            out_lines.append(clean_seg)
        prev_lidx = lidx
    return "\n".join(out_lines) + trailing_nl


def format_abbreviated_exec_line(
    argv: list[str],
    extra_env: dict[str, str] | None = None,
) -> str:
    """Abbreviate echoed '$ modal run ...' console line to basename + key flags.

    Omits noisy transport/temp paths (--prompt-file, --system-file, --out-dir) and
    shortens script/session paths to basenames; the full untruncated command is kept
    separately in the debug/session log.
    """
    parts: list[str] = []
    if extra_env:
        gpu_env = extra_env.get("MODAL_GPU")
        if gpu_env:
            parts.append(f"MODAL_GPU={shlex.quote(gpu_env)}")
    is_modal_run = len(argv) >= 3 and Path(argv[0]).name == "modal" and argv[1] == "run"
    if not is_modal_run:
        for arg in argv:
            if arg.startswith("/") and arg.endswith((".py", ".json", ".txt")):
                parts.append(shlex.quote(Path(arg).name))
            else:
                parts.append(shlex.quote(arg))
        return "$ " + " ".join(parts)

    parts.extend(["modal", "run", shlex.quote(Path(argv[2]).name)])
    idx = 3
    while idx < len(argv):
        tok = argv[idx]
        if tok in _ABBREV_OMIT_VALUE_FLAGS:
            idx += 2 if (idx + 1 < len(argv) and not argv[idx + 1].startswith("-")) else 1
            continue
        if any(tok.startswith(f"{flag}=") for flag in _ABBREV_OMIT_VALUE_FLAGS):
            idx += 1
            continue
        if tok in _ABBREV_BASENAME_VALUE_FLAGS and idx + 1 < len(argv):
            parts.append(tok)
            parts.append(shlex.quote(Path(argv[idx + 1]).name))
            idx += 2
            continue
        matched_eq = next((f for f in _ABBREV_BASENAME_VALUE_FLAGS if tok.startswith(f"{f}=")), None)
        if matched_eq is not None:
            val = tok.split("=", 1)[1]
            parts.append(f"{matched_eq}={shlex.quote(Path(val).name)}")
            idx += 1
            continue
        if tok.startswith("/") and tok.endswith((".py", ".json", ".txt")):
            parts.append(shlex.quote(Path(tok).name))
        else:
            parts.append(shlex.quote(tok))
        idx += 1
    return "$ " + " ".join(parts)


def record_exec_debug_log(
    full_cmd: str,
    *,
    log_path: Path | None = None,
) -> Path | None:
    """Append the full untruncated command to the debug/session log (best-effort, non-fatal)."""
    target = log_path if log_path is not None else (Path.home() / ".cache" / "4ndr0burst" / "exec_debug.log")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(target.parent, 0o700)
        except OSError:
            pass
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        clean_cmd = full_cmd.replace(ASSISTANT_STREAM_PREFIX, "")
        with target.open("a", encoding="utf-8") as fh:
            fh.write(f"[{stamp}] {clean_cmd}\n")
        return target
    except OSError:
        return None


def scrollbar_arrow_visibility(
    *,
    scroll_offset: int,
    visible_height: int,
    total_lines: int,
) -> tuple[bool, bool]:
    """Return (show_up_arrow, show_down_arrow) for the recessed console scrollbar.

    Hides the bottom 'v' arrow whenever all lines fit or the console is tail-locked at
    the bottom (scroll_offset + visible_height >= total_lines).
    """
    if total_lines <= 0 or visible_height <= 0 or total_lines <= visible_height:
        return False, False
    show_up = scroll_offset > 0
    show_down = (scroll_offset + visible_height) < total_lines
    return show_up, show_down


def _count_session_turns_cached(sess_path: Path) -> int:
    """Count completed/recorded user turns in a rolling chat session JSON with stat caching."""
    try:
        st = sess_path.stat()
    except OSError:
        return 0
    key = (str(sess_path), st.st_mtime_ns, st.st_size)
    cached = _SESSION_TURNS_CACHE.get(key)
    if cached is not None:
        return cached
    turns = 0
    try:
        loaded = json.loads(sess_path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(loaded, list):
            user_msgs = sum(1 for m in loaded if isinstance(m, dict) and m.get("role") == "user")
            turns = user_msgs if user_msgs > 0 else len(loaded) // 2
    except (OSError, json.JSONDecodeError):
        return 0
    if len(_SESSION_TURNS_CACHE) >= 64:
        _SESSION_TURNS_CACHE.clear()
    _SESSION_TURNS_CACHE[key] = turns
    return turns


def resolve_warm_status(
    polled_count: int | None,
    polled_apps: list[str],
    *,
    is_running: bool,
    op_stage: str,
    active_app_hint: str = "",
) -> tuple[bool, str]:
    """Unify polled Modal container count with active worker lifecycle stage.

    Guarantees a warm/active indicator is shown whenever a job has reached an active
    worker stage (never '○ COLD' alongside 'MODEL READY' or streaming).
    Returns (is_warm, label).
    """
    cnt = max(0, int(polled_count)) if polled_count is not None else 0
    effective_cnt = max(cnt, len(polled_apps))
    stage_upper = op_stage.strip().upper()
    live_warm = is_running and stage_upper in _LIVE_WARM_STAGES
    if effective_cnt > 0:
        if active_app_hint and any(active_app_hint.lower() in a.lower() for a in polled_apps):
            return True, f"● HOT({effective_cnt})"
        return True, f"● HOT({effective_cnt})"
    if live_warm:
        return True, "● WARM"
    if is_running and stage_upper in ("DISPATCHING", "BOOTING WORKER", "DOWNLOADING"):
        return False, "◌ BOOTING"
    if polled_count is None:
        return False, ""
    return False, "○ COLD"


def format_stopwatch_phases(
    *,
    job_started_at: float | None,
    model_ready_at: float | None = None,
    first_token_at: float | None = None,
    job_ended_at: float | None = None,
    now: float | None = None,
    is_running: bool = False,
    op_stage: str = "",
) -> str:
    """Format distinct monotonic phase timestamps into boot / prefill / generation text."""
    if job_started_at is None:
        return "IDLE"
    end_t = job_ended_at if (job_ended_at is not None and not is_running) else (
        now if now is not None else time.monotonic()
    )
    if first_token_at is not None:
        boot_end = model_ready_at if model_ready_at is not None else first_token_at
        boot_s = max(0.0, boot_end - job_started_at)
        gen_s = max(0.0, end_t - first_token_at)
        return f"BOOT {boot_s:.1f}s · GEN {gen_s:04.1f}s"
    if model_ready_at is not None:
        boot_s = max(0.0, model_ready_at - job_started_at)
        run_s = max(0.0, end_t - model_ready_at)
        phase_lbl = "PREFILL" if op_stage.strip().upper() == "PREFILLING" else "GEN"
        return f"BOOT {boot_s:.1f}s · {phase_lbl} {run_s:04.1f}s"
    boot_s = max(0.0, end_t - job_started_at)
    return f"BOOT {boot_s:.1f}s"


def estimate_live_cost_usd(
    elapsed_s: float,
    hourly_usd: float,
    *,
    final_cost_usd: float | None = None,
    is_running: bool = False,
    is_local: bool = False,
) -> float | None:
    """Compute live estimated USD cost while running or return final parsed cost when done."""
    if is_local:
        return None
    if not is_running and final_cost_usd is not None:
        return final_cost_usd
    if elapsed_s > 0.0 and hourly_usd > 0.0:
        return (elapsed_s / 3600.0) * hourly_usd
    return final_cost_usd


def resolve_frame_styles(is_focused: bool) -> tuple[str, str]:
    """Return (border_style, label_style) for focused vs unfocused ChamferedFrame panes."""
    if is_focused:
        return "class:frame.border.active", "class:frame.label.active"
    return "class:frame.border", "class:frame.label"


def classify_console_line(line: str, *, is_assistant: bool | None = None) -> str:
    """Map a console line to a 3lectric6lass v1.2 style class.

    When is_assistant is explicitly provided:
    - True  -> always 'class:console.model'
    - False -> never classified as 'class:console.model' even if starting with '>'
    - None  -> legacy heuristic (lines starting with '> ' or '>' map to 'class:console.model')
    """
    if is_assistant is True:
        return "class:console.model"
    stripped = line.lstrip()
    low = stripped.lower()
    if is_assistant is None and (stripped.startswith("> ") or stripped == ">"):
        return "class:console.model"
    if (
        stripped.startswith(
            ("[ERROR]", "[VERIFY FAIL]", "--- DONE [ERR", "Traceback", "ERR ", "RuntimeError", "TimeoutError")
        )
        or _FAIL_LINE_RE.match(stripped)
    ):
        return "class:console.err"
    if stripped.startswith(
        ("[WARN]", "[PATCH WARN]", "[CREDIT-TIP]", "[CANCEL]", "[TIMEOUT]", "--- DONE [CANCELLED]")
    ):
        return "class:console.warn"
    if (
        stripped.startswith(
            (
                "[SAVED]",
                "[AUTO-FIX]",
                "[PATCH OK]",
                "[PATCH APPLIED]",
                "[VERIFY PASS]",
                "[CONTINUE]",
                "[CHAT]",
                "[REPLY]",
                "[SESSION]",
                "[SYS]",
                "[PATH]",
                "[EDITOR]",
                "[VERIFY]",
                "--- DONE [OK]",
                "--- SESSION TRANSCRIPT:",
            )
        )
        or _OK_FILE_RE.match(stripped)
        or (low.startswith("finished:") and any(w in low for w in _FINISHED_OK_WORDS))
    ):
        return "class:console.ok"
    if (
        low.startswith("[worker]")
        or "] target →" in low
        or "] target ->" in low
        or stripped.startswith(
            (
                "Stopping app",
                "Runner terminated",
                "✓ App completed",
                "https://modal.com/",
                "Initialized.",
                "Created objects.",
                "├──",
                "└──",
                "│",
                "[INFO]",
                "[USER #",
                "[ASSISTANT #",
                "$ ",
                "--- RUN",
                "Job: ",
                "Batch: ",
                "Target →",
                "Target ->",
            )
        )
    ):
        return "class:console.dim"
    return "class:console.stream"


def detect_stage(
    line: str,
    current_stage: str,
    *,
    is_assistant: bool | None = None,
) -> str:
    """Infer live operational HUD stage from streamed Modal/worker output."""
    if is_assistant is True:
        return "STREAMING"
    stripped = line.lstrip()
    low = stripped.lower()
    if is_assistant is None and stripped.startswith("> "):
        return "STREAMING"
    if "] streaming ->" in low or "streaming..." in low:
        return "STREAMING"
    if "prefilling" in low:
        return "PREFILLING"
    if "] editing " in low:
        return "EDITING"
    if "] upscaling " in low:
        return "UPSCALING"
    if _OK_FILE_RE.match(stripped) or (low.startswith("finished:") and any(w in low for w in _FINISHED_OK_WORDS)):
        return "SAVED"
    if "downloading" in low:
        return "DOWNLOADING"
    if "starting llama-server" in low or "loading" in low or "lazy-loading" in low:
        return "LOADING MODEL"
    if "llama-server ready" in low or "model ready" in low:
        return "MODEL READY"
    if "stopping app" in low or "runner terminated" in low:
        return "FINISHING"
    if "initialized" in low or "created objects" in low:
        return "BOOTING WORKER"
    return current_stage


def extract_saved_artifact(line: str, current_file: str, current_dir: str) -> tuple[str, str]:
    """Extract saved filename and output directory from runner stdout lines."""
    stripped = line.strip()
    m = _OK_FILE_RE.match(stripped)
    if m:
        current_file = m.group(1).strip()
    low = stripped.lower()
    if "->" in stripped and any(w in low for w in ("saved", "edited", "upscaled", "outputs")):
        tail = stripped.split("->")[-1].strip()
        if tail.startswith(("/", "~")):
            current_dir = tail
    elif not current_dir:
        m_out = _OUT_DIR_KV_RE.search(stripped)
        if m_out:
            cand = m_out.group(1).strip()
            if cand.startswith(("/", "~")):
                current_dir = cand
    return current_file, current_dir


def format_saved_path(saved_file: str, saved_dir: str) -> str:
    """Combine extracted output directory and filename into a clean display path."""
    if saved_dir and saved_file:
        return str(Path(saved_dir) / saved_file)
    return saved_dir or saved_file


def active_nav_category(
    tab_id: str,
    has_params: bool,
    selected_param_name: str | None,
    *,
    entry_count: int = 1,
) -> str:
    """Return which NAVIGATION section header ('tabs' | 'models' | 'presets') is contextually active."""
    if tab_id == "llm" and selected_param_name == "preset":
        return "presets"
    if has_params or entry_count > 1:
        return "models"
    return "tabs"


def build_active_state_tokens(
    tab_id: str,
    state: dict[str, Any],
    *,
    session_turns: int = 0,
    tok_summary: str = "",
    est_usd: float | None = None,
    auto_bumps: list[str] | None = None,
    gpu_label: str = "",
) -> list[tuple[str, str]]:
    """Build the // ACTIVE STATE sidebar summary tokens for the lower left navigation rail."""
    out: list[tuple[str, str]] = [("class:sidebar.header", "\n // ACTIVE STATE\n")]
    if tab_id == "llm":
        raw_mode = str(state.get("chat_mode", "chat")).strip().lower()
        mode_lbl = "ONE-SHOT" if raw_mode == "one-shot" else "CHAT"
        sess_raw = str(state.get("session_file", "") or "").strip()
        sess_name = Path(sess_raw).name if (sess_raw and mode_lbl == "CHAT") else "none"
        sess_name = truncate_with_ellipsis(sess_name, 17)
        quant = str(state.get("quant", "3bit"))
        try:
            ctx_val = int(state.get("ctx_size", 65536))
        except (TypeError, ValueError):
            ctx_val = 65536
        ctx_lbl = f"{ctx_val // 1024}K" if ctx_val >= 1024 else str(ctx_val)
        temp_val = state.get("temperature", 0.6)
        reasoning = str(state.get("reasoning", "off"))
        raw_files = str(state.get("context_files", "") or "").strip()
        file_count = len([x for x in raw_files.split(",") if x.strip()]) if raw_files else 0
        draft_len = len(str(state.get("prompt", "") or "").strip())

        out.extend([
            ("class:param.key", " session "), ("class:param.val", f"{sess_name}\n"),
            ("class:param.key", " turn "), ("class:param.val", f"{session_turns}"),
            ("class:param.key", " · mode "), ("class:badge.ok" if mode_lbl == "CHAT" else "class:param.val", f"{mode_lbl}\n"),
            ("class:param.key", " quant "), ("class:param.val", f"{quant}"),
            ("class:param.key", " · ctx "), ("class:param.val", f"{ctx_lbl}\n"),
            ("class:param.key", " temp "), ("class:param.val", f"{temp_val}"),
            ("class:param.key", " · reason "), ("class:param.val", f"{reasoning}\n"),
            ("class:param.key", " files "), ("class:param.val", f"{file_count}"),
        ])
        if draft_len > 0:
            out.extend([
                ("class:param.key", " · draft "), ("class:param.val.active", f"{draft_len}c\n"),
            ])
        else:
            out.append(("class:param.val", "\n"))
        if tok_summary:
            out.extend([("class:param.key", " TOK: "), ("class:param.val", f"{tok_summary}\n")])
        est_txt = f"${est_usd:.4f}" if est_usd is not None else "--"
        out.extend([("class:param.key", " EST: "), ("class:badge.ok" if est_usd is not None else "class:param.val", f"{est_txt}\n")])
        if auto_bumps:
            out.append(("class:badge.warn", f" {' · '.join(auto_bumps)}\n"))
        return out

    if gpu_label:
        out.extend([("class:param.key", " gpu "), ("class:param.val", f"{gpu_label}\n")])
    inp_raw = str(state.get("input_path", "") or "").strip()
    if inp_raw:
        inp_paths = parse_context_paths(inp_raw)
        if len(inp_paths) > 1:
            inp_name = f"{len(inp_paths)} files"
        else:
            single_p = inp_paths[0] if inp_paths else Path(inp_raw)
            inp_name = truncate_with_ellipsis(single_p.name or inp_raw, 18)
        ref_raw = str(state.get("ref_images", "") or "").strip()
        ref_paths = parse_context_paths(ref_raw) if ref_raw else []
        ref_suffix = f" +{len(ref_paths)} ref" if ref_paths else ""
        comb_suffix = " · combine" if state.get("combine") else ""
        out.extend([("class:param.key", " input "), ("class:param.val", f"{inp_name}{ref_suffix}{comb_suffix}\n")])
    if "scale" in state:
        out.extend([
            ("class:param.key", " scale "), ("class:param.val", f"{state['scale']}x"),
            ("class:param.key", " · creat "), ("class:param.val", f"{state.get('creativity', '')}\n"),
        ])
    elif "steps" in state:
        out.extend([
            ("class:param.key", " steps "), ("class:param.val", f"{state['steps']}"),
            ("class:param.key", " · style "), ("class:param.val", f"{state.get('style', 'none')}\n"),
        ])
    draft_len = len(str(state.get("prompt", "") or "").strip())
    if draft_len > 0:
        out.extend([("class:param.key", " draft "), ("class:param.val.active", f"{draft_len}c\n")])
    if est_usd is not None:
        out.extend([("class:param.key", " EST: "), ("class:badge.ok", f"${est_usd:.4f}\n")])
    return out


def build_llm_actions_tokens(
    *,
    has_verified_patch: bool = False,
    session_bloat_tokens: int = 0,
) -> list[tuple[str, str]]:
    """Build the // LLM ACTIONS sidebar section with debossed keycaps and explicit [t] vs [O]."""
    out: list[tuple[str, str]] = [("class:sidebar.header", "\n // LLM ACTIONS\n")]
    if session_bloat_tokens > 0:
        out.append(("class:badge.warn", f" ! +{session_bloat_tokens / 1000:.1f}K prior sess tok\n"))
    actions: tuple[tuple[str, str, bool], ...] = (
        ("[n]", " new chat session", False),
        ("[t]", " transcript (TUI)", False),
        ("[O]", " open .md (nvim)", False),
        ("[o]", " one-shot (saves $)", False),
        ("[a]", " apply .patch + check", has_verified_patch),
        ("[C]", " continue output", False),
    )
    for k_tok, k_desc, is_hot in actions:
        out.append(("class:param.val", " "))
        out.append(("class:param.hint.active" if is_hot else "class:keycap", k_tok))
        out.append(("class:param.val", f"{k_desc}\n"))
    return out


def build_hud_strip_tokens(
    entry_name: str,
    tab_id: str,
    state: dict[str, Any],
    *,
    cols: int = 120,
    tok_summary: str = "",
    est_usd: float | None = None,
    yank_note: str = "",
    has_verified_patch: bool = False,
    saved_path: str = "",
) -> list[tuple[str, str]]:
    """Build compact 1-line sub-header shown when console is expanded (zero duplicate keybinds)."""
    parts: list[tuple[str, str]] = [
        ("class:frame.label.active", f" // {entry_name} "),
    ]
    used_cols = len(entry_name) + 5

    if tab_id == "llm":
        mode_lbl = "ONE-SHOT" if str(state.get("chat_mode", "chat")) == "one-shot" else "CHAT"
        parts.append(("class:param.key", "│ "))
        parts.append(("class:badge.active", f" {mode_lbl} "))
        used_cols += len(mode_lbl) + 4
        if tok_summary:
            parts.append(("class:param.key", " · "))
            parts.append(("class:param.val", f"TOK: {tok_summary}"))
            used_cols += len(tok_summary) + 8
        parts.append(("class:panel", " "))
        used_cols += 1

    prompt_val = str(state.get("prompt", "") or "").strip()
    if prompt_val:
        draft_txt = f"DRAFT: {len(prompt_val)}c"
        parts.append(("class:param.key", "│ "))
        parts.append(("class:param.val.active", draft_txt))
        parts.append(("class:panel", " "))
        used_cols += len(draft_txt) + 3

    if est_usd is not None:
        est_txt = f"EST: ${est_usd:.4f}"
        parts.append(("class:param.key", "│ "))
        parts.append(("class:badge.ok", f" {est_txt} "))
        used_cols += len(est_txt) + 4

    if yank_note:
        parts.append(("class:param.key", "│ "))
        parts.append(("class:badge.ok", f" {yank_note} "))
        used_cols += len(yank_note) + 4

    if tab_id == "llm" and has_verified_patch:
        patch_txt = "PATCH OK [a] apply"
        parts.append(("class:param.key", "│ "))
        parts.append(("class:badge.ok", f" {patch_txt} "))
        used_cols += len(patch_txt) + 4

    if saved_path:
        saved_budget = max(14, cols - used_cols - 12)
        saved_snip = truncate_with_ellipsis(saved_path, saved_budget)
        parts.append(("class:param.key", "│ "))
        parts.append(("class:badge.ok", f" SAVED: {saved_snip} "))
        used_cols += len(saved_snip) + 12

    if prompt_val:
        avail = cols - used_cols - 11
        if avail >= 4:
            prompt_budget = min(40, avail)
            prompt_snip = truncate_with_ellipsis(prompt_val, prompt_budget)
            parts.append(("class:param.key", f"│ prompt: {prompt_snip} "))
    return parts


def _format_footer_groups(
    groups: list[list[tuple[str, str, str]]],
) -> list[tuple[str, str]]:
    """Render grouped keybinds with '│' between logical groups and '·' inside groups."""
    tokens: list[tuple[str, str]] = []
    first_group = True
    for group in groups:
        if not group:
            continue
        if first_group:
            tokens.append(("class:footer", " "))
            first_group = False
        else:
            tokens.append(("class:footer.sep", " │ "))
        for idx, (key_cls, key_lbl, desc) in enumerate(group):
            if idx > 0:
                tokens.append(("class:footer.sep", " · "))
            tokens.append((key_cls, key_lbl))
            tokens.append(("class:footer", f" {desc}"))
    if tokens:
        tokens.append(("class:footer", " "))
    return tokens


def build_workbench_footer_tokens(
    tab_id: str,
    has_params: bool,
    *,
    has_llm_output: bool = False,
    has_verified_patch: bool = False,
    tab_count: int = 4,
    is_running: bool = False,
    is_zoomed: bool = False,
) -> list[tuple[str, str]]:
    """Build a clean, tab- and state-aware flat-etched footer bar ('│' groups, '·' within)."""
    zoom_lbl = "unzoom" if is_zoomed else "zoom"
    if is_running:
        return _format_footer_groups(
            [
                [
                    ("class:footer.key.danger", "c", "cancel"),
                    ("class:footer.key.danger", "x", "stop"),
                ],
                [
                    ("class:footer.key", "PgUp/PgDn", "scroll"),
                    ("class:footer.key", "z", zoom_lbl),
                ],
                [
                    ("class:footer.key", "q", "quit"),
                ],
            ]
        )

    tab_range = f"1-{min(9, max(1, tab_count))}" if tab_count > 1 else "1"
    nav_group: list[tuple[str, str, str]] = [("class:footer.key", f"{tab_range}/Tab", "tabs")]
    groups: list[list[tuple[str, str, str]]] = [nav_group]

    if tab_id == "llm":
        nav_group.extend(
            [
                ("class:footer.key", "Space/Enter", "edit/fzf"),
                ("class:footer.key", "e", "$EDITOR"),
            ]
        )
        llm_group: list[tuple[str, str, str]] = [
            ("class:footer.key", "n", "new chat"),
            ("class:footer.key", "o", "one-shot"),
            ("class:footer.key", "t", "transcript (TUI)"),
            ("class:footer.key", "O", "open .md (nvim)"),
        ]
        if has_llm_output:
            llm_group.append(("class:footer.key", "C", "continue"))
        if has_verified_patch:
            llm_group.append(("class:footer.key.primary", "a", "apply patch"))
        groups.append(llm_group)
    elif has_params:
        nav_group.append(("class:footer.key", "Space/Enter", "edit/fzf"))
    else:
        nav_group.append(("class:footer.key", "↑/↓", "select op"))

    groups.append(
        [
            ("class:footer.key", "z", zoom_lbl),
            ("class:footer.key.run", "r", "run"),
            ("class:footer.key.danger", "x", "stop"),
            ("class:footer.key", "q", "quit"),
        ]
    )
    return _format_footer_groups(groups)


def build_console_footer_tokens(
    tab_id: str,
    *,
    is_running: bool = False,
    is_zoomed: bool = False,
) -> list[tuple[str, str]]:
    """Build the console-focused flat-etched footer bar ('│' groups, '·' within)."""
    zoom_lbl = "unzoom" if is_zoomed else "zoom"
    if is_running:
        return _format_footer_groups(
            [
                [
                    ("class:footer.key.danger", "c", "cancel"),
                    ("class:footer.key.danger", "x", "stop"),
                ],
                [
                    ("class:footer.key", "↑/↓/gg/G", "scroll"),
                    ("class:footer.key", "v/V", "visual"),
                    ("class:footer.key", "y", "yank"),
                ],
                [
                    ("class:footer.key", "Esc", "back"),
                    ("class:footer.key", "z", zoom_lbl),
                ],
            ]
        )
    if tab_id == "llm":
        return _format_footer_groups(
            [
                [
                    ("class:footer.key", "↑/↓/gg/G", "scroll"),
                    ("class:footer.key", "v/V", "visual"),
                    ("class:footer.key", "y", "yank"),
                ],
                [
                    ("class:footer.key", "e", "reply"),
                    ("class:footer.key.primary", "r", "send"),
                    ("class:footer.key", "t", "transcript (TUI)"),
                    ("class:footer.key", "O", "open .md (nvim)"),
                ],
                [
                    ("class:footer.key", "Esc", "back"),
                    ("class:footer.key", "z", zoom_lbl),
                ],
            ]
        )
    return _format_footer_groups(
        [
            [
                ("class:footer.key", "↑/↓/gg/G", "scroll"),
                ("class:footer.key", "v/V", "visual"),
                ("class:footer.key", "y", "yank"),
            ],
            [
                ("class:footer.key", "O", "open .md (nvim)"),
            ],
            [
                ("class:footer.key", "Esc", "back"),
                ("class:footer.key", "z", zoom_lbl),
            ],
        ]
    )


_NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "creativity": (0, 8),
    "steps": (1, 50),
    "temperature": (0.0, 2.0),
    "max_tokens": (1, 131072),
    "ctx_size": (1024, 1048576),
    "seed": (-1, 2**31 - 1),
}


def validate_numeric_param(name: str, value: float) -> tuple[bool, str]:
    """Validate numeric parameter against its worker contract bounds."""
    if not math.isfinite(value):
        return False, f"[WARN] {name} must be a finite number (got {value})."
    bounds = _NUMERIC_BOUNDS.get(name)
    if bounds is None:
        return True, ""
    lo, hi = bounds
    if value < lo or value > hi:
        return False, f"[WARN] {name} must be between {lo} and {hi} (got {value})."
    return True, ""


def validate_entry_dispatch_inputs(
    entry: RunnerEntry,
    state: dict[str, Any],
    llm_presets: dict[str, Any],
) -> tuple[bool, str]:
    """Fail-closed pre-flight input check across all Modal tabs before dispatching."""
    if entry.tab_id == "llm":
        return validate_llm_dispatch_inputs(state, llm_presets)
    inp_param = next((p for p in entry.params if p.name == "input_path"), None)
    if inp_param is not None:
        raw = str(state.get("input_path", "") or "").strip()
        if not raw:
            return False, f"[WARN] Select {inp_param.label} (Space/Enter) before running."
        if inp_param.kind == "files":
            paths = parse_context_paths(raw)
            if not paths:
                return False, f"[WARN] Select {inp_param.label} (Space/Enter) before running."
            missing = [str(p) for p in paths if not p.exists()]
            if missing:
                preview = ", ".join(Path(m).name for m in missing[:3])
                suffix = f" (+{len(missing) - 3} more)" if len(missing) > 3 else ""
                return False, f"[WARN] {inp_param.label} not found: {preview}{suffix}"
        else:
            p = Path(raw).expanduser()
            if not p.exists():
                return False, f"[WARN] Input File/Dir not found: {p}"
    ref_param = next((p for p in entry.params if p.name == "ref_images"), None)
    if ref_param is not None:
        ref_raw = str(state.get("ref_images", "") or "").strip()
        if ref_raw:
            ref_paths = parse_context_paths(ref_raw)
            missing_refs = [str(p) for p in ref_paths if not p.exists()]
            if missing_refs:
                preview = ", ".join(Path(m).name for m in missing_refs[:3])
                suffix = f" (+{len(missing_refs) - 3} more)" if len(missing_refs) > 3 else ""
                return False, f"[WARN] {ref_param.label} not found: {preview}{suffix}"
    return True, ""


def run_tui(tabs: list[TabSpec]) -> int:
    """Launch the full-screen 3lectric6lass v1.2 prompt_toolkit application."""
    try:
        from prompt_toolkit.application import Application, run_in_terminal
        from prompt_toolkit.buffer import Buffer
        from prompt_toolkit.completion import Completer, PathCompleter
        from prompt_toolkit.data_structures import Point
        from prompt_toolkit.document import Document
        from prompt_toolkit.filters import Condition
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import (
            ConditionalContainer,
            Dimension,
            Float,
            FloatContainer,
            HSplit,
            VSplit,
            Window,
        )
        from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
        from prompt_toolkit.layout.layout import Layout
        from prompt_toolkit.layout.margins import Margin
        from prompt_toolkit.layout.menus import CompletionsMenu
        from prompt_toolkit.lexers import Lexer
        from prompt_toolkit.output import ColorDepth
        from prompt_toolkit.selection import SelectionType
        from prompt_toolkit.styles import Style
        from prompt_toolkit.widgets import Frame, TextArea
    except ImportError as exc:
        raise RuntimeError(
            "prompt_toolkit is required for the interactive TUI. "
            "Install on Arch Linux: sudo pacman -S python-prompt_toolkit "
            "(or pip install prompt_toolkit). Headless modes (--list/--check/--preview) require no deps."
        ) from exc

    console_logical_lines: list[tuple[str, bool | None]] = []
    console_display_meta: list[tuple[int, bool | None, bool]] = []
    console_line_roles: list[bool | None] = []
    last_console_wrap_width: int = 80
    exec_debug_history: list[str] = []

    class TailAwareScrollbarMargin(Margin):
        """Recessed console scrollbar that hides the bottom 'v' arrow when tail-locked."""

        def get_width(self, get_ui_content: Any) -> int:
            return 1

        def create_margin(
            self,
            window_render_info: Any,
            width: int,
            height: int,
        ) -> list[tuple[str, str]]:
            if height <= 0:
                return []
            total_lines = max(0, int(getattr(window_render_info, "content_height", 0)))
            visible_height = max(0, int(getattr(window_render_info, "window_height", height)))
            scroll_offset = max(0, int(getattr(window_render_info, "vertical_scroll", 0)))
            show_up, show_down = scrollbar_arrow_visibility(
                scroll_offset=scroll_offset,
                visible_height=visible_height,
                total_lines=total_lines,
            )
            if total_lines <= visible_height or total_lines <= 0:
                rows: list[tuple[str, str]] = [("class:scrollbar.background", " ") for _ in range(height)]
            else:
                track_h = max(1, height - (1 if show_up else 0) - (1 if show_down else 0))
                thumb_h = max(1, min(track_h, round(track_h * (visible_height / total_lines))))
                max_scroll = max(1, total_lines - visible_height)
                ratio = min(1.0, max(0.0, scroll_offset / max_scroll))
                thumb_start = round((track_h - thumb_h) * ratio)
                rows = []
                if show_up:
                    rows.append(("class:scrollbar.button", "^"))
                for r_idx in range(track_h):
                    if thumb_start <= r_idx < thumb_start + thumb_h:
                        rows.append(("class:scrollbar.button", " "))
                    else:
                        rows.append(("class:scrollbar.background", " "))
                if show_down:
                    rows.append(("class:scrollbar.button", "v"))
                while len(rows) < height:
                    rows.append(("class:scrollbar.background", " "))
                rows = rows[:height]

            result: list[tuple[str, str]] = []
            for idx, (cls, ch) in enumerate(rows):
                result.append((cls, ch if idx == len(rows) - 1 else f"{ch}\n"))
            return result

    class ConsoleLexer(Lexer):
        """Colorize structured assistant responses in #15FFFF cyan and hanging '>' gutters."""

        def lex_document(self, document: Any) -> Any:
            lines = document.lines

            def _get_line(lineno: int) -> list[tuple[str, str]]:
                if 0 <= lineno < len(lines):
                    text = lines[lineno]
                    role: bool | None = None
                    is_cont = False
                    if lineno < len(console_display_meta):
                        _, role, is_cont = console_display_meta[lineno]
                    elif lineno < len(console_line_roles):
                        role = console_line_roles[lineno]
                    cls = classify_console_line(text, is_assistant=role)
                    if is_cont and cls == "class:console.model" and text.startswith("> "):
                        return [("class:console.gutter", "> "), (cls, text[2:])]
                    return [(cls, text)]
                return []

            return _get_line

    def ChamferedFrame(
        body_container: Any,
        title: Any = "",
        style: str = "class:frame.border",
        *,
        is_active: Callable[[], bool] | None = None,
    ) -> Any:
        """Low-profile chamfered-corner container (╱ ╲ diagonal cuts, 1px hairline border, flush with metal)."""
        title_fn = title if callable(title) else (lambda: str(title))

        def _border_style() -> str:
            return resolve_frame_styles(bool(is_active()))[0] if is_active is not None else style

        def _title_tokens() -> list[tuple[str, str]]:
            t = title_fn()
            if not t:
                return []
            b_cls, l_cls = resolve_frame_styles(bool(is_active())) if is_active is not None else (style, "class:frame.label")
            return [(b_cls, "─ "), (l_cls, t), (b_cls, " ")]

        top_row = VSplit(
            [
                Window(char="╱", width=1, height=1, style=_border_style),
                Window(char="─", width=1, height=1, style=_border_style),
                Window(content=FormattedTextControl(_title_tokens), height=1, dont_extend_width=True),
                Window(char="─", height=1, style=_border_style),
                Window(char="╲", width=1, height=1, style=_border_style),
            ],
            height=1,
        )
        mid_row = VSplit(
            [
                Window(char="│", width=1, style=_border_style),
                body_container,
                Window(char="│", width=1, style=_border_style),
            ]
        )
        bot_row = VSplit(
            [
                Window(char="╲", width=1, height=1, style=_border_style),
                Window(char="─", height=1, style=_border_style),
                Window(char="╱", width=1, height=1, style=_border_style),
            ],
            height=1,
        )
        frame_style: Any = _border_style if is_active is not None else style
        return HSplit([top_row, mid_row, bot_row], style=frame_style)

    runner = AsyncProcessRunner()
    tab_idx = 0
    entry_idx_by_tab: dict[str, int] = {t.tab_id: 0 for t in tabs}
    param_idx = 0
    state_by_entry: dict[str, dict[str, Any]] = {}
    resumed_startup_transcript = ""
    resumed_startup_session = ""
    for t in tabs:
        for e in t.entries:
            st_init = initial_state_for_entry(e)
            if t.tab_id == "llm" and not resumed_startup_session:
                for _p in e.params:
                    if _p.kind == "session" and _p.persist_path:
                        _latest = find_latest_session(Path(_p.persist_path))
                        if _latest is not None:
                            _rendered, _msg_count = render_session_transcript(_latest)
                            if _rendered and _msg_count > 0:
                                st_init[_p.name] = str(_latest)
                                resumed_startup_session = str(_latest.expanduser())
                                resumed_startup_transcript = _rendered
                        break
            state_by_entry[f"{t.tab_id}/{e.entry_id}"] = st_init

    # Inline edit & modular HUD state
    editing_param: ParamSpec | None = None

    class _DynamicPathCompleter(Completer):
        """Activate live filesystem PathCompleter whenever editing a path/session/files param."""

        def __init__(self) -> None:
            self._all_paths = PathCompleter(expanduser=True, only_directories=False)
            self._dirs_only = PathCompleter(expanduser=True, only_directories=True)

        def get_completions(self, document: Any, complete_event: Any) -> Any:
            if editing_param is None or editing_param.kind not in ("path", "session", "files"):
                return
            if editing_param.kind == "files" and "," in document.text_before_cursor:
                tail = document.text_before_cursor.rsplit(",", 1)[1].lstrip()
                sub_doc = Document(text=tail, cursor_position=len(tail))
                yield from self._all_paths.get_completions(sub_doc, complete_event)
                return
            comp = self._dirs_only if editing_param.name.endswith("_dir") else self._all_paths
            yield from comp.get_completions(document, complete_event)

    edit_buffer = Buffer(
        multiline=False,
        completer=_DynamicPathCompleter(),
        complete_while_typing=True,
    )
    console_expanded: bool = False
    app_ref: list[Any] = [None]

    # Live run telemetry & async lifecycle state
    job_started_at: float | None = None
    model_ready_at: float | None = None
    first_token_at: float | None = None
    job_ended_at: float | None = None
    last_cost_usd: float | None = None
    last_rc: int | None = None
    last_cancelled: bool = False
    op_stage: str = "IDLE"
    streamed_chars: int = 0
    streamed_tokens_reported: int | None = None
    applied_auto_bumps: list[str] = []
    last_saved_file: str = ""
    last_saved_dir: str = ""
    last_saved_tab_id: str = ""
    last_yank_note: str = ""
    last_yank_at: float | None = None
    last_patch_result: PatchCheckResult | None = None
    last_patch_verify_cmd: str = ""
    bloat_confirmed_sig: tuple[str, str, str, int] | None = None
    active_chat_session: str = resumed_startup_session
    session_context_files: list[Path] = []
    session_repo_root: Path | None = None
    session_verify_cmd: str = ""
    auto_verify_cmd_val: str = ""
    warm_containers_count: int | None = None
    warm_containers_apps: list[str] = []
    active_task: asyncio.Task[None] | None = None
    timer_task: asyncio.Task[None] | None = None
    warm_poll_task: asyncio.Task[None] | None = None
    apply_task: asyncio.Task[None] | None = None
    apply_in_flight: bool = False
    shutting_down: bool = False

    # Lightweight render-frame caches to avoid repeated disk I/O during rapid redraws/streaming
    _token_est_cache: dict[str, Any] = {"key": None, "ts": 0.0, "val": None}
    _precond_cache: dict[str, tuple[float, list[PreconditionResult]]] = {}
    _cmd_preview_cache: dict[str, Any] = {"key": None, "ts": 0.0, "val": ""}

    llm_presets: dict[str, Any] = {}
    for t in tabs:
        if t.tab_id == "llm" and t.entries and t.entries[0].script is not None:
            llm_presets = load_presets(t.entries[0].script.parent / "presets.toml")
            break

    _initial_console_text = (
        (resumed_startup_transcript + "\n")
        if resumed_startup_transcript
        else "4NDR0BURST console ready. Select a tab/model, tune parameters, press [r] to run.\n"
    )
    console_area = TextArea(
        text="",
        read_only=True,
        scrollbar=False,
        wrap_lines=False,
        focusable=True,
        lexer=ConsoleLexer(),
        style="class:console",
    )
    console_area.window.right_margins = [TailAwareScrollbarMargin()]

    def _norm_path_str(raw: Any) -> str:
        s = str(raw or "").strip()
        return str(Path(s).expanduser()) if s else ""

    def _is_job_running() -> bool:
        return (
            runner.is_running
            or (active_task is not None and not active_task.done())
            or (apply_in_flight and apply_task is not None and not apply_task.done())
        )

    def _is_live_chat_reply(st: dict[str, Any]) -> bool:
        if str(st.get("chat_mode", "chat")) != "chat":
            return False
        if str(st.get("context_files", "") or "").strip():
            return False
        if not active_chat_session:
            return False
        return _norm_path_str(st.get("session_file", "")) == _norm_path_str(active_chat_session)

    def _cached_estimate_tokens(st: dict[str, Any]) -> TokenEstimate:
        live_reply = _is_live_chat_reply(st)
        now = time.monotonic()
        state_key = (
            str(st.get("preset", "general")),
            str(st.get("chat_mode", "chat")),
            str(st.get("session_file", "")),
            str(st.get("context_files", "")),
            str(st.get("prompt", "")),
            str(st.get("system", "")),
            str(st.get("ctx_size", 65536)),
            str(st.get("max_tokens", 8192)),
            str(st.get("gpu", "L4")),
            str(st.get("quant", "3bit")),
            live_reply,
        )
        if _token_est_cache["key"] == state_key and _token_est_cache["val"] is not None and (now - _token_est_cache["ts"]) < 0.5:
            return cast(TokenEstimate, _token_est_cache["val"])
        est = estimate_preflight_tokens(st, llm_presets, is_live_chat_reply=live_reply)
        _token_est_cache["key"] = state_key
        _token_est_cache["ts"] = now
        _token_est_cache["val"] = est
        return est

    def _cached_preconditions(entry: RunnerEntry) -> list[PreconditionResult]:
        ekey = f"{entry.tab_id}/{entry.entry_id}"
        now = time.monotonic()
        cached = _precond_cache.get(ekey)
        if cached is not None and (now - cached[0]) < 2.0:
            return cached[1]
        res = check_preconditions(entry)
        _precond_cache[ekey] = (now, res)
        return res

    def _cached_cmd_preview(entry: RunnerEntry, st: dict[str, Any]) -> str:
        now = time.monotonic()
        state_key = (
            f"{entry.tab_id}/{entry.entry_id}",
            tuple(sorted((k, repr(v)) for k, v in st.items())),
        )
        if _cmd_preview_cache["key"] == state_key and (now - _cmd_preview_cache["ts"]) < 0.5:
            return str(_cmd_preview_cache["val"])
        cmd, extra_env = build_command(
            entry,
            st,
            materialize_files=False,
            presets=llm_presets if entry.tab_id == "llm" else None,
        )
        preview = format_compact_cmd_preview(cmd, extra_env)
        _cmd_preview_cache["key"] = state_key
        _cmd_preview_cache["ts"] = now
        _cmd_preview_cache["val"] = preview
        return preview

    def _invalidate_render_caches() -> None:
        _token_est_cache["key"] = None
        _cmd_preview_cache["key"] = None

    def is_console_active_now() -> bool:
        app_obj = app_ref[0]
        return app_obj is not None and bool(app_obj.layout.has_focus(console_area))

    def _terminal_cols() -> int:
        app_obj = app_ref[0]
        if app_obj is not None:
            try:
                cols = int(app_obj.output.get_size().columns)
                if cols > 0:
                    return cols
            except (AttributeError, OSError, TypeError, ValueError):
                return shutil.get_terminal_size((120, 40)).columns
        return shutil.get_terminal_size((120, 40)).columns

    def _show_nav_now() -> bool:
        return should_show_navigation(
            _terminal_cols(),
            console_focused=is_console_active_now(),
            console_expanded=console_expanded,
        )

    def _console_inner_width() -> int:
        cols = _terminal_cols()
        nav_cols = 31 if _show_nav_now() else 0
        # Subtract frame left/right borders (2) and right scrollbar margin (1)
        return max(24, cols - nav_cols - 3)

    def _logical_console_text() -> str:
        if not console_logical_lines:
            return ""
        return "\n".join(raw for raw, _ in console_logical_lines) + "\n"

    def current_tab() -> TabSpec:
        return tabs[tab_idx]

    def current_entry() -> RunnerEntry:
        t = current_tab()
        idx = entry_idx_by_tab.get(t.tab_id, 0)
        return t.entries[max(0, min(idx, len(t.entries) - 1))]

    def current_state() -> dict[str, Any]:
        e = current_entry()
        return state_by_entry[f"{e.tab_id}/{e.entry_id}"]

    def current_param() -> ParamSpec | None:
        e = current_entry()
        if not e.params:
            return None
        return e.params[max(0, min(param_idx, len(e.params) - 1))]

    def _rebuild_console_display(
        *,
        follow: bool = True,
        cursor_position: int | None = None,
    ) -> None:
        nonlocal last_console_wrap_width
        buf = console_area.buffer
        doc = buf.document
        was_at_bottom = doc.cursor_position_row >= max(0, doc.line_count - 2)
        w = _console_inner_width()
        last_console_wrap_width = w

        disp_lines: list[str] = []
        new_meta: list[tuple[int, bool | None, bool]] = []
        new_roles: list[bool | None] = []
        for lidx, (raw_ln, role) in enumerate(console_logical_lines):
            for seg, is_cont in wrap_console_line(raw_ln, w, is_assistant=role):
                disp_lines.append(seg)
                new_meta.append((lidx, role, is_cont))
                new_roles.append(role)

        disp_text = ("\n".join(disp_lines) + "\n") if disp_lines else ""
        console_display_meta[:] = new_meta
        console_line_roles[:] = new_roles
        if cursor_position is not None:
            pos = max(0, min(cursor_position, len(disp_text)))
        elif follow and was_at_bottom:
            pos = len(disp_text)
        else:
            pos = min(doc.cursor_position, len(disp_text))
        buf.set_document(
            Document(text=disp_text, cursor_position=pos),
            bypass_readonly=True,
        )

    def _reflow_console_if_needed() -> None:
        if console_area.buffer.selection_state is not None:
            return
        w = _console_inner_width()
        if w != last_console_wrap_width:
            _rebuild_console_display(follow=True)

    def _set_console_text(
        text: str,
        *,
        cursor_position: int | None = None,
        roles: list[bool | None] | None = None,
    ) -> None:
        buf = console_area.buffer
        if buf.selection_state is not None:
            buf.exit_selection()
        raw_lines = text.splitlines() if text else []
        if roles is not None and len(roles) == len(raw_lines):
            console_logical_lines[:] = list(zip(raw_lines, roles, strict=True))
        else:
            console_logical_lines[:] = [(ln, None) for ln in raw_lines]
        _rebuild_console_display(
            follow=(cursor_position is None),
            cursor_position=cursor_position,
        )

    def append_console(
        line: str,
        *,
        follow: bool = True,
        is_assistant: bool | None = None,
    ) -> None:
        doc = console_area.buffer.document
        was_at_bottom = doc.cursor_position_row >= max(0, doc.line_count - 2)
        norm_line = normalize_console_tag(line, is_assistant=is_assistant)
        sub_lines = norm_line.splitlines() if norm_line else [""]
        w = _console_inner_width()

        needs_rebuild = (w != last_console_wrap_width) or (len(console_logical_lines) + len(sub_lines) > 4000)
        base_lidx = len(console_logical_lines)
        for sub in sub_lines:
            console_logical_lines.append((sub, is_assistant))

        if len(console_logical_lines) > 4000:
            console_logical_lines[:] = console_logical_lines[-4000:]
            needs_rebuild = True

        if needs_rebuild:
            _rebuild_console_display(follow=(follow and was_at_bottom))
            return

        added_disp: list[str] = []
        for offset, sub in enumerate(sub_lines):
            lidx = base_lidx + offset
            for seg, is_cont in wrap_console_line(sub, w, is_assistant=is_assistant):
                added_disp.append(seg)
                console_display_meta.append((lidx, is_assistant, is_cont))
                console_line_roles.append(is_assistant)

        new_text = doc.text + "\n".join(added_disp) + "\n"
        if follow and was_at_bottom:
            cursor_pos = len(new_text)
        else:
            cursor_pos = min(doc.cursor_position, len(new_text))
        console_area.buffer.set_document(
            type(doc)(text=new_text, cursor_position=cursor_pos),
            bypass_readonly=True,
        )

    _set_console_text(_initial_console_text)

    def scroll_console(delta_lines: int) -> None:
        buf = console_area.buffer
        if delta_lines < 0:
            buf.cursor_up(count=-delta_lines)
        elif delta_lines > 0:
            buf.cursor_down(count=delta_lines)

    def active_gpu_label(entry: RunnerEntry, st: dict[str, Any]) -> tuple[str, str, float]:
        if entry.kind == "local":
            return "LOCAL", "$0.00/hr", 0.0
        gpu = str(st.get("gpu") or entry.default_gpu or "L4").split(",")[0].strip()
        gpu_hr, total_hr = container_hourly_usd(gpu, cpu=entry.cpu, memory_mib=entry.memory_mib)
        if gpu_hr <= 0.0:
            return gpu, "var/hr", 0.0
        if total_hr > gpu_hr + 0.005:
            return gpu, f"${gpu_hr:.2f}/hr (${total_hr:.2f}/hr total)", total_hr
        return gpu, f"${gpu_hr:.2f}/hr", total_hr

    def _current_est_cost_usd(entry: RunnerEntry, total_hr: float, *, is_job_active: bool) -> float | None:
        if entry.kind == "local":
            return None
        elapsed = 0.0
        if job_started_at is not None:
            end_t = job_ended_at if (job_ended_at is not None and not is_job_active) else time.monotonic()
            elapsed = max(0.0, end_t - job_started_at)
        return estimate_live_cost_usd(
            elapsed,
            total_hr,
            final_cost_usd=last_cost_usd,
            is_running=is_job_active,
            is_local=(entry.kind == "local"),
        )

    def _live_tok_summary(st: dict[str, Any], est: TokenEstimate | None, *, is_job_active: bool) -> str:
        ctx_val = est.ctx_size if est is not None else int(st.get("ctx_size", 65536) or 65536)
        tok_ctx = f"{ctx_val // 1024}K" if ctx_val >= 1024 else str(ctx_val)
        if is_job_active and streamed_chars > 0:
            approx_out = max(1, streamed_chars // 4)
            return f"~{approx_out} out/{tok_ctx}"
        if not is_job_active and streamed_tokens_reported is not None:
            return f"{streamed_tokens_reported} out/{tok_ctx}"
        if est is not None:
            tok_in = f"{est.input_tokens / 1000:.1f}K" if est.input_tokens >= 1000 else str(est.input_tokens)
            tok_out = f"{est.max_tokens // 1024}K" if est.max_tokens >= 1024 else str(est.max_tokens)
            return f"~{tok_in}+{tok_out}/{tok_ctx}"
        return ""

    def _collect_auto_bumps(st: dict[str, Any], est: TokenEstimate | None) -> list[str]:
        bumps: list[str] = list(applied_auto_bumps)
        if est is not None:
            if est.recommended_ctx > est.ctx_size:
                tag = f"AUTO: {est.recommended_ctx // 1024}K"
                if tag not in bumps:
                    bumps.append(tag)
            if est.recommended_gpu:
                tag = f"AUTO: {est.recommended_gpu}"
                if tag not in bumps:
                    bumps.append(tag)
        return bumps

    def _active_yank_note() -> str:
        nonlocal last_yank_note, last_yank_at
        if last_yank_note and last_yank_at is not None and (time.monotonic() - last_yank_at) > 6.0:
            last_yank_note = ""
            last_yank_at = None
        return last_yank_note

    def _has_llm_output() -> bool:
        if last_saved_tab_id == "llm" and bool(last_saved_file):
            return True
        if active_chat_session:
            return True
        for raw_ln, role in console_logical_lines[-200:]:
            if role is True:
                return True
            if role is None and raw_ln.startswith("> ") and raw_ln[2:].strip():
                return True
        return False

    # --- Renderers (3lectric6lass v1.2) ---

    def render_header() -> list[tuple[str, str]]:
        _reflow_console_if_needed()
        e = current_entry()
        st = current_state()
        gpu, rate_disp, total_hr = active_gpu_label(e, st)
        is_job_active = _is_job_running()
        phase_str = format_stopwatch_phases(
            job_started_at=job_started_at,
            model_ready_at=model_ready_at,
            first_token_at=first_token_at,
            job_ended_at=job_ended_at,
            is_running=is_job_active,
            op_stage=op_stage,
        )
        est_usd = _current_est_cost_usd(e, total_hr, is_job_active=is_job_active)
        is_warm, warm_label = resolve_warm_status(
            warm_containers_count,
            warm_containers_apps,
            is_running=is_job_active,
            op_stage=op_stage,
            active_app_hint=e.entry_id if e.kind == "modal" else "",
        )
        parts: list[tuple[str, str]] = [
            ("class:header.glyph", f" {BRAND_GLYPH} "),
            ("class:header.wordmark", f"{WORDMARK} v{APP_VERSION}"),
            ("class:header.meta", " │ "),
            ("class:header.stage", f"TAB: {current_tab().name}"),
            ("class:header.meta", f" │ {gpu} {rate_disp} │ "),
        ]
        if warm_label:
            if is_warm:
                parts.append(("class:badge.warm", warm_label))
            elif warm_label.startswith("◌"):
                parts.append(("class:header.warn", warm_label))
            else:
                parts.append(("class:header.meta", warm_label))
            parts.append(("class:header.meta", " │ "))

        if is_job_active:
            parts.append(("class:header.stage", f"STAGE: {op_stage}"))
            parts.append(("class:header.meta", f" · {phase_str}"))
            if est_usd is not None:
                parts.append(("class:header.ok", f" · EST: ${est_usd:.4f}"))
        elif last_cancelled:
            parts.append(("class:header.warn", "STAGE: CANCELLED"))
            if phase_str != "IDLE":
                parts.append(("class:header.meta", f" · {phase_str}"))
        elif last_rc is None:
            parts.append(("class:header.ok", f"STAGE: {op_stage}"))
        elif last_rc == 0:
            parts.append(("class:header.ok", "STAGE: OK"))
            if phase_str != "IDLE":
                parts.append(("class:header.meta", f" · {phase_str}"))
            if est_usd is not None:
                parts.append(("class:header.ok", f" · EST: ${est_usd:.4f}"))
        else:
            parts.append(("class:header.err", f"STAGE: ERR rc={last_rc}"))
            if phase_str != "IDLE":
                parts.append(("class:header.meta", f" · {phase_str}"))
        parts.append(("class:header", " "))
        return parts

    def render_hud_strip() -> list[tuple[str, str]]:
        """Compact 1-line sub-header shown when console is expanded (no duplicate STAGE or keybinds)."""
        e = current_entry()
        st = current_state()
        is_job_active = _is_job_running()
        _, _, total_hr = active_gpu_label(e, st)
        est_usd = _current_est_cost_usd(e, total_hr, is_job_active=is_job_active)
        tok_txt = ""
        if e.tab_id == "llm":
            est_tok = _cached_estimate_tokens(st)
            tok_txt = _live_tok_summary(st, est_tok, is_job_active=is_job_active)
        saved_path = format_saved_path(last_saved_file, last_saved_dir) if last_saved_tab_id == e.tab_id else ""
        avail_cols = max(40, _terminal_cols() - (31 if _show_nav_now() else 0))
        return build_hud_strip_tokens(
            e.name,
            e.tab_id,
            st,
            cols=avail_cols,
            tok_summary=tok_txt,
            est_usd=est_usd,
            yank_note=_active_yank_note(),
            has_verified_patch=(e.tab_id == "llm" and last_patch_result is not None and last_patch_result.ok),
            saved_path=saved_path,
        )

    def render_tab_rail() -> list[tuple[str, str]]:
        t = current_tab()
        cur_e = current_entry()
        st = current_state()
        sel_p = current_param()
        focused_console = is_console_active_now()
        is_job_active = _is_job_running()
        act_cat = "" if focused_console else active_nav_category(
            t.tab_id,
            bool(cur_e.params),
            sel_p.name if sel_p is not None else None,
            entry_count=len(t.entries),
        )

        out: list[tuple[str, str]] = []
        if act_cat == "tabs":
            out.append(("class:trace.rail", " ┌─ "))
            out.append(("class:nav.header.active", "// TABS\n"))
        else:
            out.append(("class:param.key", " // TABS\n"))

        for idx, tab_item in enumerate(tabs):
            if idx == tab_idx:
                out.append(("class:tab.filament", " ┃ "))
                out.append(("class:tab.active", f"[{idx + 1}] {tab_item.name:<19}\n"))
            else:
                edge_cls = "class:trace.rail" if (act_cat == "tabs" and idx < tab_idx) else "class:tab.cold-edge"
                out.append((edge_cls, " │ "))
                out.append(("class:tab.inactive", f"[{idx + 1}] {tab_item.name:<19}\n"))

        entries_title = "OPS" if t.tab_id == "ops" else "MODELS"
        if act_cat == "models":
            out.append(("class:trace.rail", "\n ┌─ "))
            out.append(("class:nav.header.active", f"// {entries_title}\n"))
        else:
            out.append(("class:param.key", f"\n // {entries_title}\n"))

        cur_eidx = entry_idx_by_tab.get(t.tab_id, 0)
        for idx, e in enumerate(t.entries):
            label = e.name[:24]
            if idx == cur_eidx:
                out.append(("class:tab.filament", " ▸ "))
                out.append(("class:tab.active", f"{label:<24}\n"))
            else:
                edge_cls = "class:trace.rail" if (act_cat == "models" and idx < cur_eidx) else "class:tab.cold-edge"
                edge_glyph = " │ " if len(t.entries) > 1 else "   "
                out.append((edge_cls, edge_glyph))
                out.append(("class:tab.inactive", f"{label:<24}\n"))

        est: TokenEstimate | None = None
        if t.tab_id == "llm" and llm_presets:
            active_pid = str(st.get("preset", "general"))
            if act_cat == "presets":
                out.append(("class:trace.rail", "\n ┌─ "))
                out.append(("class:nav.header.active", "// PRESETS\n"))
            else:
                out.append(("class:param.key", "\n // PRESETS\n"))
            preset_keys = list(llm_presets.keys())
            active_pidx = preset_keys.index(active_pid) if active_pid in preset_keys else -1
            for pidx, (pid, pobj) in enumerate(llm_presets.items()):
                if pid == active_pid:
                    out.append(("class:tab.filament", " ▸ "))
                    out.append(("class:tab.active", f"{pid:<24}\n"))
                    if pobj.summary:
                        wrapped = textwrap.wrap(pobj.summary, width=21)
                        last_i = len(wrapped) - 1
                        for wi, wline in enumerate(wrapped):
                            glyph = "└" if wi == last_i else "│"
                            out.append(("class:preset.desc.rail", f"   {glyph} "))
                            out.append(("class:preset.desc", f"{wline}\n"))
                else:
                    edge_cls = "class:trace.rail" if (act_cat == "presets" and pidx < active_pidx) else "class:tab.cold-edge"
                    out.append((edge_cls, " │ "))
                    out.append(("class:tab.inactive", f"{pid:<24}\n"))

            est = _cached_estimate_tokens(st)
            bloat_toks = est.session_tokens if (est.session_bloat_warn and not _is_live_chat_reply(st)) else 0
            out.extend(
                build_llm_actions_tokens(
                    has_verified_patch=(last_patch_result is not None and last_patch_result.ok),
                    session_bloat_tokens=bloat_toks,
                )
            )

        gpu, _, total_hr = active_gpu_label(cur_e, st)
        est_usd = _current_est_cost_usd(cur_e, total_hr, is_job_active=is_job_active)
        sess_turns = 0
        if t.tab_id == "llm":
            if est is None:
                est = _cached_estimate_tokens(st)
            sess_raw = str(st.get("session_file", "") or "").strip()
            if sess_raw and str(st.get("chat_mode", "chat")) == "chat":
                sess_turns = _count_session_turns_cached(Path(sess_raw).expanduser())
        out.extend(
            build_active_state_tokens(
                t.tab_id,
                st,
                session_turns=sess_turns,
                tok_summary=_live_tok_summary(st, est, is_job_active=is_job_active) if t.tab_id == "llm" else "",
                est_usd=est_usd,
                auto_bumps=_collect_auto_bumps(st, est) if t.tab_id == "llm" else None,
                gpu_label=gpu,
            )
        )
        return out

    def format_param_value(p: ParamSpec, val: Any) -> str:
        if p.kind == "bool":
            return "ON" if bool(val) else "OFF"
        if p.kind in ("editor", "system_editor"):
            s = str(val or "").strip()
            if not s:
                return "<empty — press Space/Enter for $EDITOR>"
            avail = max(16, min(44, _console_inner_width() - 32))
            preview = truncate_with_ellipsis(s, avail)
            return f'"{preview}" ({len(s)}c)'
        if p.kind == "files":
            s = str(val or "").strip()
            if not s:
                return "<none — press Space/Enter for fzf>"
            parsed = parse_context_paths(s)
            if len(parsed) == 1:
                return str(parsed[0])
            if len(parsed) == 2:
                return f"2 files ({parsed[0].name}, {parsed[1].name})"
            if len(parsed) > 2:
                return f"{len(parsed)} files ({parsed[0].name}, {parsed[1].name}, …)"
            return s
        s = str(val)
        return s if s else "<unset>"

    def render_workbench() -> list[tuple[str, str]]:
        e = current_entry()
        st = current_state()
        focused_console = is_console_active_now()
        out: list[tuple[str, str]] = [
            ("class:frame.label.active", f" // {e.name}\n"),
            ("class:param.key", f" {e.description}\n\n"),
        ]
        if not e.params:
            out.append(("class:param.key", " No configurable parameters. Press [r] to execute.\n"))
            return out

        for idx, p in enumerate(e.params):
            val_str = format_param_value(p, st.get(p.name, p.default))
            is_sel = idx == param_idx and not focused_console
            if is_sel:
                out.append(("class:item.cursor", " ▸ "))
                if len(p.label) <= 16:
                    leader = "─" * (17 - len(p.label))
                    out.append(("class:item.selected", f"{p.label} "))
                    out.append(("class:trace.leader", f"{leader} "))
                else:
                    out.append(("class:item.selected", f"{p.label:<18} "))
                out.append(("class:param.val.active", f"{val_str} \n"))
                if p.help_text:
                    out.append(("class:trace.rail", "   └ "))
                    out.append(("class:param.desc", f"{p.help_text}\n"))
            else:
                out.append(("class:item.inactive", f"   {p.label:<18} "))
                out.append(("class:param.val", f"{val_str}\n"))
        return out

    def _workbench_cursor_position() -> Point:
        e = current_entry()
        if not e.params:
            return Point(0, 0)
        sel_idx = max(0, min(param_idx, len(e.params) - 1))
        extra = 1 if (sel_idx == len(e.params) - 1 and e.params[sel_idx].help_text) else 0
        return Point(0, 3 + sel_idx + extra)

    def _etched_tag(out: list[tuple[str, str]], cls: str, label: str) -> None:
        out.append(("class:badge.edge", "╱"))
        out.append((cls, f" {label} "))
        out.append(("class:badge.edge", "╲ "))

    def render_inspector() -> list[tuple[str, str]]:
        e = current_entry()
        st = current_state()
        gpu, rate_disp, _ = active_gpu_label(e, st)
        out: list[tuple[str, str]] = [("class:param.key", " FLAGS:  ")]
        _etched_tag(out, "class:param.val", f"GPU: {gpu} {rate_disp}")
        if e.scaledown_s > 0:
            _etched_tag(out, "class:badge.cold", f"SCALE0: {e.scaledown_s}s")
        if e.offload_note:
            _etched_tag(out, "class:badge.cold", e.offload_note)
        for flag in e.flags:
            _etched_tag(out, "class:badge.cold", flag)

        est = _cached_estimate_tokens(st) if e.tab_id == "llm" else None
        if est is not None:
            tok_in = f"{est.input_tokens / 1000:.1f}K" if est.input_tokens >= 1000 else str(est.input_tokens)
            tok_out = f"{est.max_tokens // 1024}K" if est.max_tokens >= 1024 else str(est.max_tokens)
            tok_ctx = f"{est.ctx_size // 1024}K" if est.ctx_size >= 1024 else str(est.ctx_size)
            tok_cls = "class:badge.ok" if est.status == "OK" else ("class:badge.warn" if est.status == "WARN" else "class:badge.err")
            files_tag = f" +{est.file_count}F" if est.file_count else ""
            _etched_tag(out, tok_cls, f"TOK: ~{tok_in}+{tok_out}/{tok_ctx} ({est.pct:.0f}%){files_tag}")

        out.append(("class:param.key", "\n CHECKS: "))
        for res in _cached_preconditions(e):
            _etched_tag(out, "class:badge.ok" if res.ok else "class:badge.warn", f"{'OK' if res.ok else 'WARN'} {res.label}")

        if est is not None and est.mitigation_summary:
            hide_bloat_only = _is_live_chat_reply(st) and est.status != "OVER" and est.session_bloat_warn
            if not hide_bloat_only:
                m_cls = "class:badge.err" if est.status == "OVER" else "class:badge.warn"
                out.append(("class:param.key", "\n GUARD:  "))
                out.append((m_cls, est.mitigation_summary))

        compact_preview = _cached_cmd_preview(e, st)
        out.append(("class:param.key", "\n EXEC:   "))
        out.append(("class:cmd.preview", compact_preview))
        return out

    def render_footer() -> list[tuple[str, str]]:
        if editing_param is not None:
            if editing_param.kind in ("path", "session", "files"):
                comp_group: list[tuple[str, str, str]] = [("class:footer.key", "Tab", "complete")]
                if has_fzf():
                    comp_group.append(("class:footer.key", "Ctrl-F", "fzf"))
                return _format_footer_groups(
                    [
                        comp_group,
                        [
                            ("class:footer.key.primary", "Enter", "save"),
                            ("class:footer.key", "Esc", "cancel"),
                        ],
                    ]
                )
            return _format_footer_groups(
                [
                    [
                        ("class:footer.key.primary", "Enter", "save"),
                        ("class:footer.key", "Esc", "cancel"),
                    ]
                ]
            )
        is_job_active = _is_job_running()
        is_zoomed_now = console_expanded or not _show_nav_now()
        if is_console_active_now():
            return build_console_footer_tokens(
                current_entry().tab_id,
                is_running=is_job_active,
                is_zoomed=is_zoomed_now,
            )
        e = current_entry()
        return build_workbench_footer_tokens(
            e.tab_id,
            bool(e.params),
            has_llm_output=(e.tab_id == "llm" and _has_llm_output()),
            has_verified_patch=(e.tab_id == "llm" and last_patch_result is not None and last_patch_result.ok),
            tab_count=len(tabs),
            is_running=is_job_active,
            is_zoomed=is_zoomed_now,
        )

    def console_title() -> str:
        sel_state = console_area.buffer.selection_state
        if sel_state is not None:
            mode_tag = "VISUAL-LINE" if sel_state.type == SelectionType.LINES else "VISUAL"
        else:
            mode_tag = "VIM-NAV" if is_console_active_now() else "RECESSED"
        if console_expanded:
            hud_tag = "HUD-ZOOM"
        elif not _show_nav_now():
            hud_tag = "AUTO-WIDE"
        else:
            hud_tag = "SPLIT"
        return f"LIVE CONSOLE ({mode_tag} · {hud_tag})"

    # --- Layout ---
    is_editing = Condition(lambda: editing_param is not None)
    is_console_expanded = Condition(lambda: console_expanded)
    is_console_focused = Condition(is_console_active_now)
    is_nav_visible = Condition(_show_nav_now)

    header_win = Window(content=FormattedTextControl(render_header), height=1, style="class:header")
    hud_strip_win = Window(content=FormattedTextControl(render_hud_strip), height=1, style="class:panel")
    tab_rail_win = Window(
        content=FormattedTextControl(render_tab_rail),
        width=Dimension(min=27, preferred=29, max=31),
        style="class:panel",
    )
    workbench_win = Window(
        content=FormattedTextControl(
            render_workbench,
            get_cursor_position=_workbench_cursor_position,
            focusable=True,
            show_cursor=False,
        ),
        height=Dimension(min=10, weight=2),
        style="class:panel",
    )
    inspector_win = Window(
        content=FormattedTextControl(render_inspector),
        height=Dimension(min=4, preferred=5, max=7),
        wrap_lines=True,
        style="class:panel",
    )
    footer_win = Window(content=FormattedTextControl(render_footer), height=1, style="class:footer")

    edit_dialog = ConditionalContainer(
        content=Frame(
            body=HSplit(
                [
                    Window(
                        content=FormattedTextControl(
                            lambda: (
                                f" Edit {editing_param.label} (Tab=complete"
                                + (", Ctrl-F=fzf" if has_fzf() else "")
                                + ", Enter=save, Esc=cancel):"
                                if editing_param and editing_param.kind in ("path", "session", "files")
                                else f" Edit {editing_param.label if editing_param else ''} (Enter=save, Esc=cancel):"
                            )
                        ),
                        height=1,
                        style="class:dialog",
                    ),
                    Window(
                        content=BufferControl(buffer=edit_buffer),
                        height=1,
                        style="class:input.field",
                    ),
                ]
            ),
            title="INLINE EDIT",
            style="class:dialog",
        ),
        filter=is_editing,
    )

    body = HSplit(
        [
            header_win,
            VSplit(
                [
                    ConditionalContainer(
                        content=ChamferedFrame(tab_rail_win, title="NAVIGATION", is_active=lambda: False),
                        filter=is_nav_visible,
                    ),
                    HSplit(
                        [
                            ConditionalContainer(
                                content=ChamferedFrame(
                                    workbench_win,
                                    title="WORKBENCH",
                                    is_active=lambda: not is_console_active_now() and editing_param is None,
                                ),
                                filter=~is_console_expanded,
                            ),
                            ConditionalContainer(
                                content=ChamferedFrame(
                                    inspector_win,
                                    title="PRE-FLIGHT INSPECTOR",
                                    is_active=lambda: False,
                                ),
                                filter=~is_console_expanded,
                            ),
                            ConditionalContainer(
                                content=hud_strip_win,
                                filter=is_console_expanded,
                            ),
                            ChamferedFrame(
                                console_area,
                                title=console_title,
                                is_active=is_console_active_now,
                            ),
                        ],
                        width=Dimension(weight=1),
                    ),
                ]
            ),
            footer_win,
        ]
    )

    root_container = FloatContainer(
        content=body,
        floats=[
            Float(content=edit_dialog, width=78, height=4),
            Float(
                xcursor=True,
                ycursor=True,
                content=CompletionsMenu(max_height=10, scroll_offset=1),
            ),
        ],
    )

    kb = KeyBindings()
    not_editing = ~is_editing
    workbench_active = not_editing & ~is_console_focused
    console_active = not_editing & is_console_focused

    def _set_console_focus(app: Any, enabled: bool) -> None:
        nonlocal console_expanded
        if enabled:
            app.layout.focus(console_area)
        else:
            console_expanded = False
            app.layout.focus(workbench_win)
        _reflow_console_if_needed()

    def _switch_tab(app: Any, new_idx: int) -> None:
        nonlocal tab_idx, param_idx, last_yank_note, last_yank_at
        tab_idx = new_idx % len(tabs)
        param_idx = 0
        last_yank_note = ""
        last_yank_at = None
        _set_console_focus(app, False)

    async def _terminate_proc_group(proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            try:
                proc.terminate()
            except ProcessLookupError:
                return
        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                try:
                    proc.kill()
                except ProcessLookupError:
                    return
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                pass

    def _run_terminal_action(app: Any, fn: Any, *, restore_workbench: bool = False) -> None:
        async def _runner() -> None:
            try:
                await run_in_terminal(fn)
            except Exception as exc:  # noqa: BLE001
                append_console(f"[ERROR] Terminal action failed: {exc}")
            finally:
                _invalidate_render_caches()
                if restore_workbench:
                    _set_console_focus(app, False)
                app.invalidate()

        asyncio.create_task(_runner())

    @kb.add("tab", filter=not_editing)
    def _next_tab(event: Any) -> None:
        _switch_tab(event.app, tab_idx + 1)

    @kb.add("s-tab", filter=not_editing)
    def _prev_tab(event: Any) -> None:
        _switch_tab(event.app, tab_idx - 1)

    for num_idx in range(min(9, len(tabs))):

        @kb.add(str(num_idx + 1), filter=not_editing)
        def _jump_tab(event: Any, _i: int = num_idx) -> None:
            _switch_tab(event.app, _i)

    @kb.add("z", filter=not_editing)
    def _toggle_hud_zoom(event: Any) -> None:
        nonlocal console_expanded
        if console_expanded or not _show_nav_now():
            console_expanded = False
            _set_console_focus(event.app, False)
        else:
            console_expanded = True
            _set_console_focus(event.app, True)

    @kb.add("f", filter=not_editing)
    def _toggle_console_focus(event: Any) -> None:
        _set_console_focus(event.app, not is_console_active_now())

    @kb.add("escape", filter=console_active)
    def _unfocus_console(event: Any) -> None:
        if console_area.buffer.selection_state is not None:
            console_area.buffer.exit_selection()
            return
        _set_console_focus(event.app, False)

    # Always-available console paging (works even while Workbench is focused)
    @kb.add("pageup", filter=not_editing)
    def _console_pgup(event: Any) -> None:
        scroll_console(-12)

    @kb.add("pagedown", filter=not_editing)
    def _console_pgdn(event: Any) -> None:
        scroll_console(12)

    # Console-focused bindings: j/k/arrows, g/gg/G, v/V, i, y (plus e reply / O nvim)
    @kb.add("j", filter=console_active)
    @kb.add("down", filter=console_active)
    def _console_down(event: Any) -> None:
        scroll_console(1)

    @kb.add("k", filter=console_active)
    @kb.add("up", filter=console_active)
    def _console_up(event: Any) -> None:
        scroll_console(-1)

    @kb.add("left", filter=console_active)
    def _console_left(event: Any) -> None:
        console_area.buffer.cursor_left()

    @kb.add("right", filter=console_active)
    def _console_right(event: Any) -> None:
        console_area.buffer.cursor_right()

    @kb.add("g", filter=console_active)
    @kb.add("g", "g", filter=console_active)
    def _console_top(event: Any) -> None:
        console_area.buffer.cursor_position = 0

    @kb.add("G", filter=console_active)
    def _console_bottom(event: Any) -> None:
        console_area.buffer.cursor_position = len(console_area.buffer.text)

    @kb.add("v", filter=console_active)
    def _console_visual_char(event: Any) -> None:
        buf = console_area.buffer
        if buf.selection_state is not None and buf.selection_state.type == SelectionType.CHARACTERS:
            buf.exit_selection()
        else:
            buf.start_selection(selection_type=SelectionType.CHARACTERS)

    @kb.add("V", filter=console_active)
    def _console_visual_line(event: Any) -> None:
        buf = console_area.buffer
        if buf.selection_state is not None and buf.selection_state.type == SelectionType.LINES:
            buf.exit_selection()
        else:
            buf.start_selection(selection_type=SelectionType.LINES)

    @kb.add("i", filter=console_active)
    def _console_insert_workbench(event: Any) -> None:
        if console_area.buffer.selection_state is not None:
            console_area.buffer.exit_selection()
        _set_console_focus(event.app, False)

    @kb.add("y", filter=console_active)
    def _console_yank(event: Any) -> None:
        nonlocal last_yank_note, last_yank_at
        buf = console_area.buffer
        doc = buf.document
        disp_to_log = [m[0] for m in console_display_meta]
        if buf.selection_state is not None:
            sel_type = buf.selection_state.type
            sel_from, sel_to = doc.selection_range()
            start_row = doc.translate_index_to_position(sel_from)[0]
            end_row = doc.translate_index_to_position(sel_to)[0]
            if sel_type == SelectionType.LINES and disp_to_log:
                buf.exit_selection()
                text = extract_logical_yank_text(
                    console_logical_lines,
                    disp_to_log,
                    start_row=start_row,
                    end_row=end_row,
                    strip_assistant_prefix=True,
                )
                if text and not text.endswith("\n"):
                    text += "\n"
            else:
                raw_sel = buf.copy_selection().text
                text = unwrap_selected_display_text(raw_sel, console_display_meta, start_row)
            label = "selection"
        else:
            cur_row = doc.cursor_position_row
            if disp_to_log and 0 <= cur_row < len(disp_to_log):
                text = extract_logical_yank_text(
                    console_logical_lines,
                    disp_to_log,
                    start_row=cur_row,
                    end_row=cur_row,
                    strip_assistant_prefix=True,
                )
            else:
                text = doc.current_line.replace(ASSISTANT_STREAM_PREFIX, "").removeprefix("> ")
            label = "line"
        if not text:
            last_yank_note = "YANK: empty"
            last_yank_at = time.monotonic()
            return
        event.app.clipboard.set_text(text)
        last_yank_note = f"YANKED {label} ({len(text)}c)"
        last_yank_at = time.monotonic()
        app_obj = event.app

        async def _copy_sys() -> None:
            nonlocal last_yank_note, last_yank_at
            ok, backend = await asyncio.to_thread(copy_to_clipboard, text)
            if ok:
                last_yank_note = f"YANKED {label} ({len(text)}c via {backend})"
                last_yank_at = time.monotonic()
                app_obj.invalidate()

        asyncio.create_task(_copy_sys())

    @kb.add("m", filter=not_editing)
    def _cycle_model(event: Any) -> None:
        nonlocal param_idx
        t = current_tab()
        entry_idx_by_tab[t.tab_id] = (entry_idx_by_tab.get(t.tab_id, 0) + 1) % len(t.entries)
        param_idx = 0

    @kb.add("j", filter=workbench_active)
    @kb.add("down", filter=workbench_active)
    def _param_down(event: Any) -> None:
        nonlocal param_idx
        e = current_entry()
        if e.params:
            param_idx = (param_idx + 1) % len(e.params)
        else:
            t = current_tab()
            if len(t.entries) > 1:
                entry_idx_by_tab[t.tab_id] = (entry_idx_by_tab.get(t.tab_id, 0) + 1) % len(t.entries)

    @kb.add("k", filter=workbench_active)
    @kb.add("up", filter=workbench_active)
    def _param_up(event: Any) -> None:
        nonlocal param_idx
        e = current_entry()
        if e.params:
            param_idx = (param_idx - 1) % len(e.params)
        else:
            t = current_tab()
            if len(t.entries) > 1:
                entry_idx_by_tab[t.tab_id] = (entry_idx_by_tab.get(t.tab_id, 0) - 1) % len(t.entries)

    def _sync_verify_cmd_for_context_files(st: dict[str, Any], raw_files: str) -> None:
        nonlocal auto_verify_cmd_val
        cur_vc = str(st.get("verify_cmd", "") or "").strip()
        if not cur_vc or cur_vc == auto_verify_cmd_val:
            inferred = infer_verify_command(raw_files)
            st["verify_cmd"] = inferred
            auto_verify_cmd_val = inferred
            if inferred:
                append_console(f"[VERIFY] Auto-set Verify Cmd -> {inferred}")
            elif cur_vc:
                append_console("[VERIFY] Cleared auto-inferred Verify Cmd.")

    def _sync_session_selection(raw_session: str) -> None:
        nonlocal bloat_confirmed_sig, active_chat_session
        nonlocal session_context_files, session_repo_root, session_verify_cmd
        bloat_confirmed_sig = None
        cleaned = raw_session.strip()
        if not cleaned:
            active_chat_session = ""
            session_context_files = []
            session_repo_root = None
            session_verify_cmd = ""
            return
        prev_sess = _norm_path_str(active_chat_session)
        loaded = _load_session_transcript(Path(cleaned), expand=False)
        if not loaded:
            active_chat_session = ""
            session_context_files = []
            session_repo_root = None
            session_verify_cmd = ""
        elif _norm_path_str(active_chat_session) != prev_sess:
            session_context_files = []
            session_repo_root = None
            session_verify_cmd = ""

    def _open_editor_for(app: Any, param: ParamSpec) -> None:
        st = current_state()
        entry = current_entry()
        current_text = str(st.get(param.name, ""))

        def _do_edit() -> None:
            changed, updated = edit_text_in_editor(current_text, suffix=".md")
            if changed:
                st[param.name] = updated.strip()
                if param.kind == "system_editor" and param.persist_path:
                    try:
                        atomic_write_text(Path(param.persist_path), st[param.name] + ("\n" if st[param.name] else ""))
                        append_console(f"[SYS] Saved system prompt -> {param.persist_path} ({len(st[param.name])} chars)")
                    except OSError as exc:
                        append_console(f"[ERROR] Failed to persist system prompt: {exc}")
                else:
                    if entry.tab_id == "llm" and param.name == "prompt" and st[param.name]:
                        append_console(f"[REPLY] Draft ready ({len(st[param.name])} chars) — press [r] to send.")
                    else:
                        append_console(f"[EDITOR] Updated {param.label} ({len(st[param.name])} chars)")

        _run_terminal_action(app, _do_edit)

    @kb.add("enter", filter=workbench_active)
    @kb.add(" ", filter=workbench_active)
    def _activate_param(event: Any) -> None:
        nonlocal bloat_confirmed_sig
        p = current_param()
        if p is None:
            return
        st = current_state()
        if p.kind == "bool":
            st[p.name] = not bool(st.get(p.name, False))
            _invalidate_render_caches()
        elif p.kind == "choice" and p.choices:
            cur = str(st.get(p.name, p.default))
            idx = p.choices.index(cur) if cur in p.choices else -1
            new_val = p.choices[(idx + 1) % len(p.choices)]
            st[p.name] = new_val
            if p.name in ("preset", "chat_mode"):
                bloat_confirmed_sig = None
            if p.name == "gpu":
                applied_auto_bumps[:] = [b for b in applied_auto_bumps if not b.startswith(("AUTO: L", "AUTO: A"))]
            _invalidate_render_caches()
        elif p.kind in ("editor", "system_editor"):
            _open_editor_for(event.app, p)
        elif p.kind in ("files", "path") and has_fzf():
            _open_path_picker(event.app, p)
        else:
            _start_inline_edit(event.app, p)

    def _start_inline_edit(app: Any, param: ParamSpec) -> None:
        nonlocal editing_param
        st = current_state()
        editing_param = param
        edit_buffer.text = str(st.get(param.name, ""))
        edit_buffer.cursor_position = len(edit_buffer.text)
        app.layout.focus(edit_buffer)
        if param.kind in ("path", "session", "files"):
            edit_buffer.start_completion(select_first=False)

    def _open_path_picker(app: Any, param: ParamSpec) -> None:
        if not has_fzf():
            append_console("[INFO] fzf not found on PATH — using inline PathCompleter (press Tab).")
            _start_inline_edit(app, param)
            return
        st = current_state()
        cur_val = str(st.get(param.name, ""))
        dirs_only = param.name.endswith("_dir")

        def _do_pick() -> None:
            nonlocal editing_param
            try:
                if param.kind == "files":
                    picked, selected = pick_paths_with_fzf(
                        cur_val,
                        prompt_label=param.label.upper(),
                        files_only=(param.name != "input_path"),
                    )
                else:
                    picked, selected = pick_path_with_fzf(
                        cur_val,
                        dirs_only=dirs_only,
                        prompt_label=param.label.upper(),
                    )
                if picked:
                    st[param.name] = selected
                    append_console(f"[PATH] {param.label} -> {selected}")
                    if param.kind == "session":
                        _sync_session_selection(selected)
                    if param.name == "context_files":
                        _sync_verify_cmd_for_context_files(st, selected)
                    if current_entry().tab_id == "image-edit" and param.name == "input_path":
                        picked_paths = parse_context_paths(selected)
                        if len(picked_paths) > 1 and not st.get("combine", False):
                            st["combine"] = True
                            append_console(
                                f"[AUTO] {len(picked_paths)} input images selected -> Combine Inputs ON (#1=base, #2+=ref). Toggle off for per-image batch."
                            )
            finally:
                editing_param = None

        _run_terminal_action(app, _do_pick, restore_workbench=True)

    @kb.add("tab", filter=is_editing)
    def _inline_complete_next(event: Any) -> None:
        b = edit_buffer
        if b.complete_state:
            b.complete_next()
        else:
            b.start_completion(select_first=True)

    @kb.add("s-tab", filter=is_editing)
    def _inline_complete_prev(event: Any) -> None:
        b = edit_buffer
        if b.complete_state:
            b.complete_previous()

    @kb.add("c-f", filter=is_editing)
    def _inline_open_fzf(event: Any) -> None:
        if editing_param is not None and editing_param.kind in ("path", "session", "files"):
            _open_path_picker(event.app, editing_param)

    @kb.add("p", filter=not_editing)
    def _quick_path_picker(event: Any) -> None:
        sel = current_param()
        if sel is not None and sel.kind in ("path", "session", "files"):
            _open_path_picker(event.app, sel)
            return
        for param in current_entry().params:
            if param.kind in ("path", "session", "files"):
                _open_path_picker(event.app, param)
                return
        append_console("[INFO] Active model has no file/directory path field.")

    @kb.add("enter", filter=is_editing)
    def _commit_inline_edit(event: Any) -> None:
        nonlocal editing_param
        if editing_param is not None:
            raw = edit_buffer.text.strip()
            st = current_state()
            if editing_param.kind == "int":
                try:
                    ival = int(raw)
                    ok_b, msg_b = validate_numeric_param(editing_param.name, ival)
                    if ok_b:
                        st[editing_param.name] = ival
                        if editing_param.name == "ctx_size":
                            applied_auto_bumps[:] = [b for b in applied_auto_bumps if not b.endswith("K")]
                    else:
                        append_console(msg_b)
                except ValueError:
                    append_console(f"[WARN] Invalid integer for {editing_param.label}: {raw!r}")
            elif editing_param.kind == "float":
                try:
                    fval = float(raw)
                    ok_b, msg_b = validate_numeric_param(editing_param.name, fval)
                    if ok_b:
                        st[editing_param.name] = fval
                    else:
                        append_console(msg_b)
                except ValueError:
                    append_console(f"[WARN] Invalid float for {editing_param.label}: {raw!r}")
            else:
                st[editing_param.name] = raw
                if editing_param.kind == "session":
                    _sync_session_selection(raw)
                if editing_param.name == "context_files":
                    _sync_verify_cmd_for_context_files(st, raw)
                if current_entry().tab_id == "image-edit" and editing_param.name == "input_path":
                    entered_paths = parse_context_paths(raw)
                    if len(entered_paths) > 1 and not st.get("combine", False):
                        st["combine"] = True
                        append_console(
                            f"[AUTO] {len(entered_paths)} input images entered -> Combine Inputs ON (#1=base, #2+=ref). Toggle off for per-image batch."
                        )
            editing_param = None
            _invalidate_render_caches()
        _set_console_focus(event.app, False)

    @kb.add("escape", filter=is_editing)
    def _cancel_inline_edit(event: Any) -> None:
        nonlocal editing_param
        editing_param = None
        _set_console_focus(event.app, False)

    _TEXT_SUFFIXES = {".md", ".txt", ".json", ".log", ".toml", ".py", ".yaml", ".yml", ".sh", ".csv"}

    def _open_console_in_nvim(app: Any) -> None:
        saved = format_saved_path(last_saved_file, last_saved_dir) if last_saved_tab_id == current_entry().tab_id else ""
        saved_p = Path(saved).expanduser() if saved else None
        if saved_p is not None and saved_p.is_file() and saved_p.suffix.lower() in _TEXT_SUFFIXES:
            _run_terminal_action(app, lambda: open_file_in_editor(saved_p))
        else:
            snapshot = _logical_console_text() or console_area.buffer.text
            _run_terminal_action(app, lambda: open_text_in_editor_scratch(snapshot, suffix=".md"))

    @kb.add("O", filter=not_editing)
    def _open_transcript_in_nvim(event: Any) -> None:
        _open_console_in_nvim(event.app)

    @kb.add("e", filter=not_editing)
    def _quick_editor(event: Any) -> None:
        if is_console_active_now():
            if current_entry().tab_id == "llm":
                for p in current_entry().params:
                    if p.kind == "editor":
                        _open_editor_for(event.app, p)
                        return
            _open_console_in_nvim(event.app)
            return
        sel = current_param()
        st = current_state()
        if sel is not None:
            if sel.kind in ("editor", "system_editor"):
                _open_editor_for(event.app, sel)
                return
            if sel.kind in ("path", "session"):
                cand = str(st.get(sel.name, "")).strip()
                if cand:
                    cp = Path(cand).expanduser()
                    if cp.is_file() and cp.suffix.lower() in _TEXT_SUFFIXES:
                        _run_terminal_action(event.app, lambda: open_file_in_editor(cp))
                        return
        for p in current_entry().params:
            if p.kind == "editor":
                _open_editor_for(event.app, p)
                return
        _open_console_in_nvim(event.app)

    @kb.add("s", filter=not_editing)
    def _quick_sys_editor(event: Any) -> None:
        for p in current_entry().params:
            if p.kind == "system_editor":
                _open_editor_for(event.app, p)
                return
        append_console("[INFO] Active model has no persisted system prompt field.")

    @kb.add("u", filter=not_editing)
    def _clear_sys_prompt(event: Any) -> None:
        st = current_state()
        for p in current_entry().params:
            if p.kind == "system_editor":
                st[p.name] = ""
                if p.persist_path:
                    try:
                        atomic_write_text(Path(p.persist_path), "")
                    except OSError as exc:
                        append_console(f"[ERROR] Failed to clear system prompt file: {exc}")
                        return
                _invalidate_render_caches()
                append_console("[SYS] Cleared system prompt (default empty).")
                return
        append_console("[INFO] Active model has no persisted system prompt field.")

    @kb.add("o", filter=not_editing)
    def _toggle_oneshot(event: Any) -> None:
        nonlocal bloat_confirmed_sig
        bloat_confirmed_sig = None
        st = current_state()
        if "chat_mode" not in st:
            append_console("[INFO] Active model has no chat/one-shot mode toggle.")
            return
        st["chat_mode"] = "one-shot" if st.get("chat_mode") == "chat" else "chat"
        _invalidate_render_caches()
        append_console(f"[SESSION] Session Mode -> {st['chat_mode']}")

    def _load_session_transcript(sess_path: Path, *, expand: bool = True, app: Any = None) -> bool:
        nonlocal console_expanded, active_chat_session
        rendered, count = render_session_transcript(sess_path)
        if not rendered or count == 0:
            append_console(f"[INFO] Session {sess_path.name} is empty (no prior turns yet).")
            return False
        active_chat_session = str(sess_path.expanduser())
        _set_console_text(rendered + "\n")
        if expand and app is not None:
            console_expanded = True
            _set_console_focus(app, True)
        return True

    @kb.add("t", filter=not_editing)
    def _view_session_transcript(event: Any) -> None:
        e = current_entry()
        if e.tab_id != "llm":
            append_console("[INFO] [t] Transcript view is available on the LLM tab.")
            return
        st = current_state()
        sess_raw = str(st.get("session_file", "") or "").strip()
        if not sess_raw:
            append_console("[INFO] No Session File configured.")
            return
        _load_session_transcript(Path(sess_raw), expand=True, app=event.app)

    @kb.add("n", filter=not_editing)
    def _new_session(event: Any) -> None:
        nonlocal bloat_confirmed_sig, active_chat_session
        nonlocal session_context_files, session_repo_root, session_verify_cmd
        nonlocal last_saved_file, last_saved_dir, last_saved_tab_id, last_patch_result, last_patch_verify_cmd
        st = current_state()
        for p in current_entry().params:
            if p.kind == "session" and p.persist_path:
                bloat_confirmed_sig = None
                active_chat_session = ""
                session_context_files = []
                session_repo_root = None
                session_verify_cmd = ""
                applied_auto_bumps.clear()
                if last_saved_tab_id == "llm":
                    last_saved_file = ""
                    last_saved_dir = ""
                    last_saved_tab_id = ""
                last_patch_result = None
                last_patch_verify_cmd = ""
                nxt = next_numbered_path(Path(p.persist_path), "session", ".json")
                st[p.name] = str(nxt)
                _invalidate_render_caches()
                msg = f"[SESSION] Switched to fresh session -> {nxt}\n"
                _set_console_text(msg)
                return
        append_console("[INFO] Active model does not use rolling chat sessions.")

    @kb.add("c", filter=not_editing)
    def _clear_or_cancel_console(event: Any) -> None:
        nonlocal last_yank_note, last_yank_at
        if _is_job_running():
            _cancel_active(event)
            return
        last_yank_note = ""
        last_yank_at = None
        _set_console_text("", cursor_position=0)

    @kb.add("C", filter=not_editing)
    def _continue_llm_output(event: Any) -> None:
        e = current_entry()
        if e.tab_id != "llm":
            append_console("[INFO] [C] Continue is available on the LLM tab.")
            return
        st = current_state()
        saved_p: Path | None = None
        if last_saved_tab_id == "llm":
            saved = format_saved_path(last_saved_file, last_saved_dir)
            if saved:
                cand = Path(saved).expanduser()
                if cand.is_file() and cand.suffix.lower() in _TEXT_SUFFIXES:
                    saved_p = cand
        is_chat = str(st.get("chat_mode", "chat")) == "chat"
        sess_raw = str(st.get("session_file", "") or "").strip() if is_chat else ""
        sess_p = Path(sess_raw).expanduser() if sess_raw else None
        cont_prompt = build_continuation_prompt(saved_p, console_text=_logical_console_text(), session_path=sess_p)
        st["prompt"] = cont_prompt
        _invalidate_render_caches()
        _set_console_focus(event.app, False)
        scope = "active session" if is_chat else "one-shot mode"
        append_console(f"[CONTINUE] Anchored continuation prompt loaded ({scope}) — press [r] to run or [e] to edit.")

    @kb.add("a", filter=not_editing)
    def _apply_verified_patch(event: Any) -> None:
        nonlocal apply_task, apply_in_flight, last_patch_result, last_patch_verify_cmd
        if current_entry().tab_id != "llm":
            append_console("[INFO] [a] Apply patch is available on the LLM tab.")
            return
        if apply_in_flight:
            append_console("[WARN] Patch apply/verify already in progress. Press [c] or [x] to cancel first.")
            return
        patch_res = last_patch_result
        if patch_res is None or not patch_res.patch_path:
            append_console("[INFO] No extracted .patch available to apply yet.")
            return
        if not patch_res.ok:
            append_console(f"[PATCH WARN] Last patch failed dry-run ({patch_res.detail}). Saved at {patch_res.patch_path}")
            return
        st = current_state()
        verify_cmd = (
            str(st.get("verify_cmd", "") or "").strip()
            or last_patch_verify_cmd
            or infer_verify_command(str(st.get("context_files", "") or ""))
        )
        app_obj = event.app
        apply_in_flight = True

        async def _do_apply() -> None:
            nonlocal apply_task, apply_in_flight, last_patch_result, last_patch_verify_cmd
            try:
                ok, msg = await asyncio.to_thread(apply_verified_patch, patch_res)
                if ok:
                    if last_patch_result is patch_res:
                        last_patch_result = None
                        last_patch_verify_cmd = ""
                    append_console(f"[PATCH APPLIED] {msg}")
                    if verify_cmd:
                        append_console(f"$ {verify_cmd}")
                        cwd = str(patch_res.repo_root or Path.cwd())
                        proc = await asyncio.create_subprocess_shell(
                            verify_cmd,
                            cwd=cwd,
                            stdin=asyncio.subprocess.DEVNULL,
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.STDOUT,
                            env=build_clean_env(),
                            start_new_session=True,
                        )
                        try:
                            out_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=120.0)
                            for raw_ln in out_bytes.decode("utf-8", errors="replace").splitlines():
                                ln = strip_ansi(raw_ln)
                                if ln.strip():
                                    append_console(ln, is_assistant=False)
                            if proc.returncode == 0:
                                append_console(f"[VERIFY PASS] {verify_cmd}")
                            else:
                                append_console(f"[VERIFY FAIL] rc={proc.returncode}: {verify_cmd}")
                        except TimeoutError:
                            await _terminate_proc_group(proc)
                            append_console(f"[VERIFY FAIL] Timed out after 120s: {verify_cmd}")
                        except asyncio.CancelledError:
                            await _terminate_proc_group(proc)
                            append_console(f"[CANCEL] Cancelled verification command: {verify_cmd}")
                            raise
                else:
                    append_console(f"[ERROR] {msg}")
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                append_console(f"[ERROR] Patch apply/verify failed: {exc}")
            finally:
                apply_in_flight = False
                apply_task = None
                app_obj.invalidate()

        apply_task = asyncio.create_task(_do_apply())

    @kb.add("r", filter=not_editing)
    def _run_active(event: Any) -> None:
        nonlocal active_task, timer_task, job_started_at, model_ready_at, first_token_at, job_ended_at
        nonlocal last_cost_usd, last_rc, last_cancelled, streamed_chars, streamed_tokens_reported
        nonlocal op_stage, last_saved_file, last_saved_dir, last_saved_tab_id
        nonlocal console_expanded, last_patch_result, last_patch_verify_cmd
        nonlocal last_yank_note, last_yank_at, bloat_confirmed_sig
        nonlocal session_context_files, session_repo_root, session_verify_cmd
        if runner.is_running or (active_task is not None and not active_task.done()):
            append_console("[WARN] Job already running. Press [c] or [x] to cancel first.")
            return
        entry = current_entry()
        st = current_state()
        ok_inputs, guard_msg = validate_entry_dispatch_inputs(entry, st, llm_presets)
        if not ok_inputs:
            append_console(guard_msg)
            event.app.invalidate()
            return

        dispatched_preset_id = str(st.get("preset", "general"))
        dispatched_chat_mode = str(st.get("chat_mode", "chat"))
        dispatched_session_file = str(st.get("session_file", "") or "")
        dispatched_prompt = str(st.get("prompt", "") or "")
        dispatched_context_files = str(st.get("context_files", "") or "")
        dispatched_ctx_paths: list[Path] = parse_context_paths(dispatched_context_files)
        dispatched_verify_cmd = str(st.get("verify_cmd", "") or "").strip()
        dispatched_repo_root: Path | None = None

        if entry.tab_id == "llm":
            live_reply = _is_live_chat_reply(st)
            est = estimate_preflight_tokens(st, llm_presets, is_live_chat_reply=live_reply)
            if est.session_bloat_warn and not live_reply:
                sig = (
                    dispatched_preset_id,
                    dispatched_chat_mode,
                    dispatched_session_file,
                    est.session_tokens,
                )
                if bloat_confirmed_sig != sig:
                    bloat_confirmed_sig = sig
                    ctx_note = (
                        f" (forces {est.recommended_ctx // 1024}K ctx instead of {est.recommended_ctx_without_session // 1024}K)"
                        if est.recommended_ctx > est.recommended_ctx_without_session
                        else ""
                    )
                    append_console(
                        f"[WARN] Stale session wastes +{est.session_tokens / 1000:.1f}K prefill tokens{ctx_note}. "
                        "Press [o] for one-shot or [n] for new chat to save credits — or press [r] again to run with prior history."
                    )
                    event.app.invalidate()
                    return
            bloat_confirmed_sig = None
            prev_ctx = st.get("ctx_size")
            prev_gpu = str(st.get("gpu", "L4"))
            for note in auto_mitigate_llm_state(st, llm_presets, is_live_chat_reply=live_reply):
                append_console(note)
            if st.get("ctx_size") != prev_ctx:
                try:
                    new_ctx_int = int(st.get("ctx_size", 65536))
                    tag_ctx = f"AUTO: {new_ctx_int // 1024}K"
                    applied_auto_bumps[:] = [b for b in applied_auto_bumps if not b.endswith("K")]
                    applied_auto_bumps.append(tag_ctx)
                except (TypeError, ValueError):
                    pass
            if str(st.get("gpu", "L4")) != prev_gpu:
                tag_gpu = f"AUTO: {st['gpu']}"
                applied_auto_bumps[:] = [b for b in applied_auto_bumps if not b.startswith(("AUTO: L", "AUTO: A"))]
                applied_auto_bumps.append(tag_gpu)
            preset_obj = llm_presets.get(dispatched_preset_id)
            if dispatched_ctx_paths:
                _, _, _, dispatched_repo_root = compose_llm_payload(st, llm_presets)
                if not dispatched_verify_cmd:
                    dispatched_verify_cmd = infer_verify_command(dispatched_context_files)
                if dispatched_chat_mode == "chat":
                    session_context_files = list(dispatched_ctx_paths)
                    session_repo_root = dispatched_repo_root
                    session_verify_cmd = dispatched_verify_cmd
            elif live_reply and dispatched_chat_mode == "chat":
                if session_context_files:
                    dispatched_ctx_paths = list(session_context_files)
                if session_repo_root is not None:
                    dispatched_repo_root = session_repo_root
                if not dispatched_verify_cmd and session_verify_cmd:
                    dispatched_verify_cmd = session_verify_cmd

        argv, extra_env = build_command(
            entry,
            st,
            materialize_files=True,
            presets=llm_presets if entry.tab_id == "llm" else None,
        )
        job_started_at = time.monotonic()
        model_ready_at = None
        first_token_at = None
        job_ended_at = None
        streamed_chars = 0
        streamed_tokens_reported = None
        last_cost_usd = None
        last_rc = None
        last_cancelled = False
        last_saved_file = ""
        last_saved_dir = ""
        last_saved_tab_id = entry.tab_id
        last_patch_result = None
        last_patch_verify_cmd = ""
        last_yank_note = ""
        last_yank_at = None
        op_stage = "DISPATCHING"
        # Auto-expand HUD console and focus it for immediate scroll/read visibility
        console_expanded = True
        _set_console_focus(event.app, True)

        full_cmd_parts = [f"{k}={shlex.quote(v)}" for k, v in extra_env.items()]
        full_cmd_parts.extend(shlex.quote(a) for a in argv)
        full_exec_cmd = " ".join(full_cmd_parts)
        exec_debug_history.append(full_exec_cmd)
        record_exec_debug_log(full_exec_cmd)

        append_console(f"--- RUN [{entry.name}] ---", is_assistant=False)
        if dispatched_prompt.strip():
            append_console(f"[REPLY] Sent ({len(dispatched_prompt)}c)", is_assistant=False)
        append_console(format_abbreviated_exec_line(argv, extra_env), is_assistant=False)

        app_obj = event.app

        async def _tick() -> None:
            while job_ended_at is None and job_started_at is not None:
                app_obj.invalidate()
                await asyncio.sleep(0.5)

        overflow_hit: tuple[int, int] | None = None

        def _handle_event(ev: StreamLine) -> None:
            nonlocal op_stage, model_ready_at, first_token_at, streamed_chars, streamed_tokens_reported
            nonlocal last_saved_file, last_saved_dir, overflow_hit
            line = ev.text
            is_assistant = ev.is_assistant
            ov = parse_context_overflow(line)
            if ov is not None:
                overflow_hit = ov
            new_stage = detect_stage(line, op_stage, is_assistant=is_assistant)
            now_t = time.monotonic()
            if new_stage == "MODEL READY" and model_ready_at is None:
                model_ready_at = now_t
            if (is_assistant or new_stage == "STREAMING") and first_token_at is None:
                first_token_at = now_t
            if is_assistant:
                streamed_chars += len(line.lstrip().removeprefix("> "))
            m_tok = _OK_TOK_RE.search(line)
            if m_tok is not None and _OK_FILE_RE.match(line.strip()):
                try:
                    streamed_tokens_reported = int(m_tok.group(1))
                except ValueError:
                    pass
            op_stage = new_stage
            last_saved_file, last_saved_dir = extract_saved_artifact(line, last_saved_file, last_saved_dir)
            append_console(line, follow=True, is_assistant=is_assistant)
            app_obj.invalidate()

        async def _exec() -> None:
            nonlocal job_ended_at, last_cost_usd, last_rc, last_cancelled, op_stage
            nonlocal timer_task, active_task, last_patch_result, last_patch_verify_cmd, active_chat_session
            try:
                res = await runner.run(
                    argv,
                    extra_env=extra_env,
                    on_event=_handle_event,
                )
                last_rc = res.returncode
                last_cancelled = res.cancelled
                effective_cost = res.last_cost_usd if entry.kind != "local" else None
                if effective_cost is not None:
                    last_cost_usd = effective_cost
                tag = "CANCELLED" if res.cancelled else ("OK" if res.returncode == 0 else f"ERR rc={res.returncode}")
                cost_note = f" | est ${effective_cost:.4f}" if effective_cost is not None else ""
                saved_path = format_saved_path(last_saved_file, last_saved_dir)
                if saved_path:
                    append_console(f"[SAVED] Output written to: {saved_path}")
                if res.returncode == 0 and entry.tab_id == "llm" and saved_path:
                    preset_obj = llm_presets.get(dispatched_preset_id)
                    if preset_obj is not None and preset_obj.expects_diff:
                        pcheck = await asyncio.to_thread(
                            verify_and_save_patch,
                            Path(saved_path),
                            repo_root=dispatched_repo_root,
                            context_files=dispatched_ctx_paths,
                        )
                        last_patch_result = pcheck
                        last_patch_verify_cmd = dispatched_verify_cmd
                        if pcheck.ok:
                            append_console(f"[PATCH OK] {pcheck.detail} -> {pcheck.patch_path}")
                            append_console(f"[PATCH OK] Press [a] to apply, or run: {pcheck.apply_cmd}")
                        else:
                            append_console(f"[PATCH WARN] {pcheck.detail}")
                            if pcheck.patch_path:
                                append_console(f"[PATCH WARN] Saved raw patch -> {pcheck.patch_path}")
                if res.returncode != 0 and entry.tab_id == "llm" and overflow_hit is not None:
                    real_tok, old_ctx = overflow_hit
                    try:
                        max_out = max(0, int(st.get("max_tokens", 8192)))
                    except (TypeError, ValueError):
                        max_out = 8192
                    new_ctx = next_ctx_tier(real_tok + max_out + 4096)
                    if new_ctx > old_ctx:
                        st["ctx_size"] = new_ctx
                        applied_auto_bumps[:] = [b for b in applied_auto_bumps if not b.endswith("K")]
                        applied_auto_bumps.append(f"AUTO: {new_ctx // 1024}K")
                        gpu_note = ""
                        cur_gpu = str(st.get("gpu", "L4")).split(",")[0].strip()
                        if new_ctx > L4_SAFE_CTX_MAX and cur_gpu in ("L4", "A10G"):
                            st["gpu"] = "L40S"
                            applied_auto_bumps[:] = [b for b in applied_auto_bumps if not b.startswith(("AUTO: L", "AUTO: A"))]
                            applied_auto_bumps.append("AUTO: L40S")
                            gpu_note = " & GPU -> L40S"
                        append_console(
                            f"[AUTO-FIX] Context overflow ({real_tok} > {old_ctx}) — bumped Context Size -> {new_ctx}{gpu_note}. Press [r] to retry."
                        )
                if res.returncode == 0 and entry.tab_id == "llm" and dispatched_chat_mode == "chat":
                    active_chat_session = _norm_path_str(dispatched_session_file)
                    had_ctx_files = bool(dispatched_context_files.strip())
                    if str(st.get("prompt", "") or "") == dispatched_prompt:
                        st["prompt"] = ""
                    if str(st.get("context_files", "") or "") == dispatched_context_files:
                        st["context_files"] = ""
                    sess_label = Path(active_chat_session).name if active_chat_session else "session"
                    ctx_note = " (context file ingested; cleared to avoid duplicate prefill)" if had_ctx_files else ""
                    append_console(f"[CHAT] Turn saved to {sess_label}{ctx_note}. Press [e] to reply, then [r] to send.")
                append_console(f"--- DONE [{tag}] {res.elapsed_s:.1f}s{cost_note} ---")
                op_stage = tag
            except asyncio.CancelledError:
                last_cancelled = True
                op_stage = "CANCELLED"
                raise
            except Exception as exc:  # noqa: BLE001
                last_rc = 1
                op_stage = "ERROR"
                append_console(f"[ERROR] {exc}")
            finally:
                job_ended_at = time.monotonic()
                active_task = None
                _invalidate_render_caches()
                if timer_task is not None:
                    timer_task.cancel()
                    timer_task = None
                app_obj.invalidate()

        active_task = asyncio.create_task(_exec())
        timer_task = asyncio.create_task(_tick())

    @kb.add("x", filter=not_editing)
    def _cancel_active(event: Any) -> None:
        if runner.is_running:
            append_console("[CANCEL] Sending SIGTERM to active job...")
            asyncio.create_task(runner.cancel())
            return
        if apply_in_flight and apply_task is not None and not apply_task.done():
            append_console("[CANCEL] Cancelling active patch verification...")
            apply_task.cancel()
            return
        append_console("[INFO] No running job to cancel.")

    @kb.add("q", filter=not_editing)
    @kb.add("c-c")
    def _quit(event: Any) -> None:
        nonlocal shutting_down
        if shutting_down:
            return
        shutting_down = True

        async def _shutdown() -> None:
            tasks_to_await: list[asyncio.Task[Any]] = []
            if warm_poll_task is not None and not warm_poll_task.done():
                warm_poll_task.cancel()
                tasks_to_await.append(warm_poll_task)
            if timer_task is not None and not timer_task.done():
                timer_task.cancel()
                tasks_to_await.append(timer_task)
            if apply_task is not None and not apply_task.done():
                apply_task.cancel()
                tasks_to_await.append(apply_task)
            if runner.is_running:
                await runner.cancel()
            if active_task is not None and not active_task.done():
                active_task.cancel()
                tasks_to_await.append(active_task)
            if tasks_to_await:
                await asyncio.gather(*tasks_to_await, return_exceptions=True)
            event.app.exit(result=0)

        asyncio.create_task(_shutdown())

    style = Style.from_dict(build_prompt_toolkit_style_dict())
    app: Application[int] = Application(
        layout=Layout(root_container, focused_element=workbench_win),
        key_bindings=kb,
        style=style,
        color_depth=ColorDepth.TRUE_COLOR,
        full_screen=True,
        mouse_support=True,
    )

    async def _poll_warm_containers() -> None:
        nonlocal warm_containers_count, warm_containers_apps
        modal_bin = shutil.which("modal")
        if not modal_bin:
            return
        while True:
            proc: asyncio.subprocess.Process | None = None
            try:
                proc = await asyncio.create_subprocess_exec(
                    modal_bin,
                    "container",
                    "list",
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    env=build_clean_env(),
                    start_new_session=True,
                )
                out_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=6.0)
                if proc.returncode == 0:
                    cleaned = "\n".join(
                        strip_ansi(ln) for ln in out_bytes.decode("utf-8", errors="replace").splitlines()
                    )
                    cnt, apps = parse_warm_containers(cleaned)
                    if cnt != warm_containers_count or apps != warm_containers_apps:
                        warm_containers_count = cnt
                        warm_containers_apps = apps
                        app.invalidate()
            except asyncio.CancelledError:
                if proc is not None and proc.returncode is None:
                    await _terminate_proc_group(proc)
                raise
            except (TimeoutError, OSError, ValueError):
                if proc is not None and proc.returncode is None:
                    await _terminate_proc_group(proc)
            await asyncio.sleep(30.0)

    def _on_pre_run() -> None:
        nonlocal warm_poll_task
        try:
            loop = asyncio.get_running_loop()
            warm_poll_task = loop.create_task(_poll_warm_containers())
        except RuntimeError:
            pass

    app_ref[0] = app
    try:
        return int(app.run(pre_run=_on_pre_run) or 0)
    finally:
        if warm_poll_task is not None and not warm_poll_task.done():
            warm_poll_task.cancel()
