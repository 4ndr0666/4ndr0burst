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
import math
import os
import re
import shlex
import shutil
import signal
import textwrap
import time
from pathlib import Path
from typing import Any, cast

from core.catalog import (
    GPU_HOURLY_USD,
    ParamSpec,
    PreconditionResult,
    RunnerEntry,
    TabSpec,
    build_command,
    check_preconditions,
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
    parse_warm_containers,
    render_session_transcript,
    validate_llm_dispatch_inputs,
    verify_and_save_patch,
)
from core.runner import AsyncProcessRunner, build_clean_env, strip_ansi
from core.theme_3lg import (
    BRAND_GLYPH,
    SPEC_VERSION,
    WORDMARK,
    build_prompt_toolkit_style_dict,
)

_OK_FILE_RE = re.compile(r"^\[\d+/\d+\]\s+OK:\s+(.+?)(?:\s+\(|$)")
_FAIL_LINE_RE = re.compile(r"^\[\d+/\d+\]\s+FAIL(?::|\s+->)")
_OUT_DIR_KV_RE = re.compile(r"(?:^|\|\s*)out=([^\s|][^|]*?)(?:\s*\||$)")
_FINISHED_OK_WORDS = ("saved", "edited", "upscaled")


def classify_console_line(line: str) -> str:
    """Map a console line to a 3lectric6lass v1.2 style class."""
    stripped = line.lstrip()
    low = stripped.lower()
    if stripped.startswith("> ") or stripped == ">":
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
    if stripped.startswith(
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
            "[worker]",
            "[INFO]",
            "[USER #",
            "[ASSISTANT #",
            "$ ",
            "--- RUN",
            "Job: ",
            "Batch: ",
        )
    ):
        return "class:console.dim"
    return "class:console.stream"


def detect_stage(line: str, current_stage: str) -> str:
    """Infer live operational HUD stage from streamed Modal/worker output."""
    stripped = line.lstrip()
    low = stripped.lower()
    if stripped.startswith("> "):
        return "STREAMING"
    if "] streaming ->" in low:
        return "STREAMING"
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


def build_workbench_footer_tokens(
    tab_id: str,
    has_params: bool,
    *,
    has_llm_output: bool = False,
    has_verified_patch: bool = False,
    tab_count: int = 4,
) -> list[tuple[str, str]]:
    """Build a clean, tab- and state-aware flat-etched footer bar."""
    tab_range = f"1-{min(9, max(1, tab_count))}" if tab_count > 1 else "1"
    tokens: list[tuple[str, str]] = [
        ("class:footer.key", f" {tab_range}/Tab"), ("class:footer", " tabs "), ("class:footer.sep", "│"),
    ]
    if tab_id == "llm":
        tokens.extend([
            ("class:footer.key", " Space/Enter"), ("class:footer", " edit/fzf "), ("class:footer.sep", "│"),
            ("class:footer.key", " e"), ("class:footer", " $EDITOR "), ("class:footer.sep", "│"),
            ("class:footer.key", " n"), ("class:footer", " new chat "), ("class:footer.sep", "│"),
            ("class:footer.key", " o"), ("class:footer", " one-shot "), ("class:footer.sep", "│"),
        ])
        if has_llm_output:
            tokens.extend([
                ("class:footer.key", " C"), ("class:footer", " continue "), ("class:footer.sep", "│"),
            ])
        if has_verified_patch:
            tokens.extend([
                ("class:footer.key.primary", " a"), ("class:footer", " apply patch "), ("class:footer.sep", "│"),
            ])
    elif has_params:
        tokens.extend([
            ("class:footer.key", " Space/Enter"), ("class:footer", " edit/fzf "), ("class:footer.sep", "│"),
        ])
    else:
        tokens.extend([
            ("class:footer.key", " ↑/↓"), ("class:footer", " select op "), ("class:footer.sep", "│"),
        ])
    tokens.extend([
        ("class:footer.key", " z"), ("class:footer", " zoom "), ("class:footer.sep", "│"),
        ("class:footer.key.run", " r"), ("class:footer", " RUN "), ("class:footer.sep", "│"),
        ("class:footer.key.danger", " x"), ("class:footer", " stop "), ("class:footer.sep", "│"),
        ("class:footer.key", " q"), ("class:footer", " quit "),
    ])
    return tokens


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
    if any(p.name == "input_path" for p in entry.params):
        raw = str(state.get("input_path", "") or "").strip()
        if not raw:
            return False, "[WARN] Select an Input File/Dir (Space/Enter) before running."
        p = Path(raw).expanduser()
        if not p.exists():
            return False, f"[WARN] Input File/Dir not found: {p}"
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

    class ConsoleLexer(Lexer):
        """Colorize model responses in #15FFFF cyan and neutral/dim Modal lifecycle logs."""

        def lex_document(self, document: Any) -> Any:
            lines = document.lines

            def _get_line(lineno: int) -> list[tuple[str, str]]:
                if 0 <= lineno < len(lines):
                    text = lines[lineno]
                    return [(classify_console_line(text), text)]
                return []

            return _get_line

    def ChamferedFrame(body_container: Any, title: Any = "", style: str = "class:frame.border") -> Any:
        """Low-profile chamfered-corner container (╱ ╲ diagonal cuts, 1px hairline border, flush with metal)."""
        title_fn = title if callable(title) else (lambda: str(title))

        def _title_tokens() -> list[tuple[str, str]]:
            t = title_fn()
            if not t:
                return []
            return [("class:frame.border", "─ "), ("class:frame.label", t), ("class:frame.border", " ")]

        top_row = VSplit(
            [
                Window(char="╱", width=1, height=1, style="class:frame.border"),
                Window(char="─", width=1, height=1, style="class:frame.border"),
                Window(content=FormattedTextControl(_title_tokens), height=1, dont_extend_width=True),
                Window(char="─", height=1, style="class:frame.border"),
                Window(char="╲", width=1, height=1, style="class:frame.border"),
            ],
            height=1,
        )
        mid_row = VSplit(
            [
                Window(char="│", width=1, style="class:frame.border"),
                body_container,
                Window(char="│", width=1, style="class:frame.border"),
            ]
        )
        bot_row = VSplit(
            [
                Window(char="╲", width=1, height=1, style="class:frame.border"),
                Window(char="─", height=1, style="class:frame.border"),
                Window(char="╱", width=1, height=1, style="class:frame.border"),
            ],
            height=1,
        )
        return HSplit([top_row, mid_row, bot_row], style=style)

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
    run_started_at: float | None = None
    last_cost_usd: float | None = None
    last_rc: int | None = None
    last_cancelled: bool = False
    op_stage: str = "IDLE"
    last_saved_file: str = ""
    last_saved_dir: str = ""
    last_saved_tab_id: str = ""
    last_yank_note: str = ""
    last_yank_at: float | None = None
    last_patch_result: PatchCheckResult | None = None
    last_patch_verify_cmd: str = ""
    bloat_confirmed_sig: tuple[str, str, str, int] | None = None
    active_chat_session: str = resumed_startup_session
    auto_verify_cmd_val: str = ""
    warm_containers_count: int | None = None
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

    console_area = TextArea(
        text=(resumed_startup_transcript + "\n") if resumed_startup_transcript else "4NDR0BURST console ready. Select a tab/model, tune parameters, press [r] to run.\n",
        read_only=True,
        scrollbar=True,
        wrap_lines=True,
        focusable=True,
        lexer=ConsoleLexer(),
        style="class:console",
    )

    def _norm_path_str(raw: Any) -> str:
        s = str(raw or "").strip()
        return str(Path(s).expanduser()) if s else ""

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

    def _set_console_text(text: str, *, cursor_position: int | None = None) -> None:
        buf = console_area.buffer
        if buf.selection_state is not None:
            buf.exit_selection()
        pos = len(text) if cursor_position is None else max(0, min(cursor_position, len(text)))
        buf.set_document(
            Document(text=text, cursor_position=pos),
            bypass_readonly=True,
        )

    def append_console(line: str, *, follow: bool = True) -> None:
        doc = console_area.buffer.document
        was_at_bottom = doc.cursor_position_row >= max(0, doc.line_count - 2)
        new_text = doc.text + line + "\n"
        lines = new_text.splitlines()
        if len(lines) > 4000:
            new_text = "\n".join(lines[-4000:]) + "\n"
        if follow and was_at_bottom:
            cursor_pos = len(new_text)
        else:
            cursor_pos = min(doc.cursor_position, len(new_text))
        console_area.buffer.set_document(
            type(doc)(text=new_text, cursor_position=cursor_pos),
            bypass_readonly=True,
        )

    def scroll_console(delta_lines: int) -> None:
        buf = console_area.buffer
        if delta_lines < 0:
            buf.cursor_up(count=-delta_lines)
        elif delta_lines > 0:
            buf.cursor_down(count=delta_lines)

    def active_gpu_label(entry: RunnerEntry, st: dict[str, Any]) -> tuple[str, str]:
        if entry.kind == "local":
            return "LOCAL", "$0.00/hr"
        gpu = str(st.get("gpu") or entry.default_gpu or "L4").split(",")[0].strip()
        rate = GPU_HOURLY_USD.get(gpu)
        return gpu, (f"${rate:.2f}/hr" if rate is not None else "var/hr")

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
        tail_lines = console_area.buffer.text.splitlines()[-200:]
        return any(ln.startswith("> ") and ln[2:].strip() for ln in tail_lines)

    # --- Renderers (3lectric6lass v1.2) ---

    def render_header() -> list[tuple[str, str]]:
        e = current_entry()
        st = current_state()
        gpu, rate = active_gpu_label(e, st)
        elapsed_str = f"{time.monotonic() - run_started_at:05.1f}s" if run_started_at is not None else "000.0s"
        is_job_active = runner.is_running or (active_task is not None and not active_task.done())
        if is_job_active:
            state_badge = ("class:header.stage", f" [{op_stage} {elapsed_str}] ")
        elif last_cancelled:
            state_badge = ("class:header.warn", " [CANCELLED] ")
        elif last_rc is None:
            state_badge = ("class:header.ok", f" [{op_stage}] ")
        elif last_rc == 0:
            if last_cost_usd is not None:
                state_badge = ("class:header.ok", f" [OK rc=0 | ${last_cost_usd:.4f}] ")
            else:
                state_badge = ("class:header.ok", " [OK rc=0] ")
        else:
            state_badge = ("class:header.err", f" [ERR rc={last_rc}] ")
        warm_badge: tuple[str, str] | None = None
        if warm_containers_count is not None:
            if warm_containers_count > 0:
                warm_badge = ("class:header.stage", f"● HOT({warm_containers_count}) ")
            else:
                warm_badge = ("class:header.meta", "○ COLD ")
        parts: list[tuple[str, str]] = [
            ("class:header.glyph", f" {BRAND_GLYPH} "),
            ("class:header.wordmark", f"{WORDMARK} "),
            ("class:header.meta", f"// 3LECTRIC6LASS v{SPEC_VERSION}  │  "),
            ("class:header.stage", f"TAB: {current_tab().name}"),
            ("class:header.meta", f"  │  GPU: {gpu} ({rate})  │  "),
        ]
        if warm_badge is not None:
            parts.append(warm_badge)
            parts.append(("class:header.meta", " │ "))
        parts.append(state_badge)
        return parts

    def render_hud_strip() -> list[tuple[str, str]]:
        """Compact 1-line HUD shown when console is expanded so model + saved path stay visible."""
        e = current_entry()
        st = current_state()
        prompt_val = str(st.get("prompt", "")).strip()
        if prompt_val:
            first_line = prompt_val.splitlines()[0]
            prompt_snip = (first_line[:36] + "...") if (len(first_line) > 36 or "\n" in prompt_val) else first_line
        else:
            prompt_snip = ""
        saved_path = format_saved_path(last_saved_file, last_saved_dir) if last_saved_tab_id == e.tab_id else ""
        yank_note = _active_yank_note()
        parts: list[tuple[str, str]] = [
            ("class:frame.label.active", f" // {e.name} "),
            ("class:param.key", "│ "),
            ("class:badge.active", f" STAGE:{op_stage} "),
            ("class:panel", " "),
        ]
        if prompt_snip:
            parts.append(("class:param.key", f"prompt: {prompt_snip}  "))
        if yank_note:
            parts.append(("class:badge.ok", f" {yank_note} "))
            parts.append(("class:panel", " "))
        if e.tab_id == "llm" and last_patch_result is not None and last_patch_result.ok:
            parts.append(("class:badge.ok", " PATCH OK [a]=apply "))
            parts.append(("class:panel", " "))
        if saved_path:
            parts.append(("class:badge.ok", f" SAVED: {saved_path} "))
        elif not yank_note:
            if e.tab_id == "llm":
                parts.append(("class:param.key", "[gg/G] top/end · [v/V] visual · [y] yank · [e] reply · [O] transcript · [r] send · [C] cont · [Esc] back"))
            else:
                parts.append(("class:param.key", "[gg/G] top/end · [v/V] visual · [y] yank · [O] nvim · [Esc] back"))
        return parts

    def render_tab_rail() -> list[tuple[str, str]]:
        t = current_tab()
        cur_e = current_entry()
        sel_p = current_param()
        focused_console = is_console_active_now()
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

        if t.tab_id == "llm" and llm_presets:
            st = current_state()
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

            out.append(("class:param.key", "\n // PRESET USAGE\n"))
            est = _cached_estimate_tokens(st)
            if est.session_bloat_warn and not _is_live_chat_reply(st):
                out.append(("class:badge.warn", f" ! +{est.session_tokens / 1000:.1f}K prior sess tok\n"))
            for k_tok, k_desc in (
                ("[n]", " new chat session"),
                ("[t]", " view transcript"),
                ("[o]", " one-shot (saves $)"),
                ("[a]", " apply .patch+check"),
                ("[C]", " continue output"),
            ):
                out.append(("class:param.hint.active", f" {k_tok}"))
                out.append(("class:param.val", f"{k_desc}\n"))
        return out

    def format_param_value(p: ParamSpec, val: Any) -> str:
        if p.kind == "bool":
            return "ON" if bool(val) else "OFF"
        if p.kind in ("editor", "system_editor"):
            s = str(val or "").strip()
            if not s:
                return "<empty — press Space/Enter for $EDITOR>"
            first = s.splitlines()[0]
            preview = first[:44] + ("..." if len(first) > 44 or "\n" in s else "")
            return f'"{preview}" ({len(s)}c)'
        if p.kind == "files":
            s = str(val or "").strip()
            if not s:
                return "<none — press Space/Enter for fzf>"
            items = [x.strip() for x in s.split(",") if x.strip()]
            if len(items) == 1:
                return items[0]
            return f"{len(items)} files ({Path(items[0]).name}, ...)"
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
        gpu, rate = active_gpu_label(e, st)
        out: list[tuple[str, str]] = [("class:param.key", " FLAGS:  ")]
        _etched_tag(out, "class:param.val", f"GPU:{gpu}({rate})")
        if e.scaledown_s > 0:
            _etched_tag(out, "class:badge.cold", f"SCALE0:{e.scaledown_s}s")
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
            _etched_tag(out, tok_cls, f"TOK:~{tok_in}+{tok_out}/{tok_ctx} ({est.pct:.0f}%){files_tag}")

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
                parts = [
                    ("class:footer.key", " Tab"), ("class:footer", " complete "), ("class:footer.sep", "│"),
                ]
                if has_fzf():
                    parts.extend([("class:footer.key", " Ctrl-F"), ("class:footer", " fzf "), ("class:footer.sep", "│")])
                parts.extend([
                    ("class:footer.key.primary", " Enter"), ("class:footer", " save "), ("class:footer.sep", "│"),
                    ("class:footer.key", " Esc"), ("class:footer", " cancel "),
                ])
                return parts
            return [
                ("class:footer.key.primary", " Enter"), ("class:footer", " save "), ("class:footer.sep", "│"),
                ("class:footer.key", " Esc"), ("class:footer", " cancel "),
            ]
        if is_console_active_now():
            if current_entry().tab_id == "llm":
                return [
                    ("class:footer.key", " ↑/↓/gg/G"), ("class:footer", " scroll "), ("class:footer.sep", "│"),
                    ("class:footer.key", " v/V"), ("class:footer", " visual "), ("class:footer.sep", "│"),
                    ("class:footer.key", " y"), ("class:footer", " yank "), ("class:footer.sep", "│"),
                    ("class:footer.key", " e"), ("class:footer", " reply "), ("class:footer.sep", "│"),
                    ("class:footer.key", " O"), ("class:footer", " transcript "), ("class:footer.sep", "│"),
                    ("class:footer.key.primary", " r"), ("class:footer", " SEND "), ("class:footer.sep", "│"),
                    ("class:footer.key", " Esc"), ("class:footer", " back "), ("class:footer.sep", "│"),
                    ("class:footer.key", " z"), ("class:footer", " zoom "),
                ]
            return [
                ("class:footer.key", " ↑/↓/gg/G"), ("class:footer", " scroll "), ("class:footer.sep", "│"),
                ("class:footer.key", " v/V"), ("class:footer", " visual "), ("class:footer.sep", "│"),
                ("class:footer.key", " y"), ("class:footer", " yank "), ("class:footer.sep", "│"),
                ("class:footer.key", " O"), ("class:footer", " nvim "), ("class:footer.sep", "│"),
                ("class:footer.key", " Esc"), ("class:footer", " back "), ("class:footer.sep", "│"),
                ("class:footer.key", " z"), ("class:footer", " zoom "),
            ]
        e = current_entry()
        return build_workbench_footer_tokens(
            e.tab_id,
            bool(e.params),
            has_llm_output=(e.tab_id == "llm" and _has_llm_output()),
            has_verified_patch=(e.tab_id == "llm" and last_patch_result is not None and last_patch_result.ok),
            tab_count=len(tabs),
        )

    def console_title() -> str:
        sel_state = console_area.buffer.selection_state
        if sel_state is not None:
            mode_tag = "VISUAL-LINE" if sel_state.type == SelectionType.LINES else "VISUAL"
        else:
            mode_tag = "VIM-NAV" if is_console_active_now() else "RECESSED"
        hud_tag = "HUD-ZOOM" if console_expanded else "SPLIT"
        return f"LIVE CONSOLE ({mode_tag} · {hud_tag} · {op_stage})"

    # --- Layout ---
    is_editing = Condition(lambda: editing_param is not None)
    is_console_expanded = Condition(lambda: console_expanded)
    is_console_focused = Condition(is_console_active_now)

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
                    ChamferedFrame(tab_rail_win, title="NAVIGATION"),
                    HSplit(
                        [
                            ConditionalContainer(
                                content=ChamferedFrame(workbench_win, title="WORKBENCH"),
                                filter=~is_console_expanded,
                            ),
                            ConditionalContainer(
                                content=ChamferedFrame(inspector_win, title="PRE-FLIGHT INSPECTOR"),
                                filter=~is_console_expanded,
                            ),
                            ConditionalContainer(
                                content=hud_strip_win,
                                filter=is_console_expanded,
                            ),
                            ChamferedFrame(console_area, title=console_title),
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
        console_expanded = not console_expanded
        _set_console_focus(event.app, console_expanded)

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
        if buf.selection_state is not None:
            raw_sel = buf.copy_selection().text
            trailing_nl = "\n" if raw_sel.endswith("\n") else ""
            stripped_lines = [ln.removeprefix("> ") for ln in raw_sel.splitlines()]
            text = "\n".join(stripped_lines) + trailing_nl
            label = "selection"
        else:
            line = buf.document.current_line
            text = line.removeprefix("> ")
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
        bloat_confirmed_sig = None
        cleaned = raw_session.strip()
        if not cleaned:
            active_chat_session = ""
            return
        loaded = _load_session_transcript(Path(cleaned), expand=False)
        if not loaded:
            active_chat_session = ""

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
            snapshot = console_area.buffer.text
            _run_terminal_action(app, lambda: open_text_in_editor_scratch(snapshot, suffix=".md"))

    @kb.add("O", filter=not_editing & is_console_focused)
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
        nonlocal last_saved_file, last_saved_dir, last_saved_tab_id, last_patch_result, last_patch_verify_cmd
        st = current_state()
        for p in current_entry().params:
            if p.kind == "session" and p.persist_path:
                bloat_confirmed_sig = None
                active_chat_session = ""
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
    def _clear_console(event: Any) -> None:
        nonlocal last_yank_note, last_yank_at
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
        cont_prompt = build_continuation_prompt(saved_p, console_text=console_area.buffer.text, session_path=sess_p)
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
            append_console("[WARN] Patch apply/verify already in progress. Press [x] to cancel first.")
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
                                    append_console(ln)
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
        nonlocal active_task, timer_task, run_started_at, last_cost_usd, last_rc, last_cancelled
        nonlocal op_stage, last_saved_file, last_saved_dir, last_saved_tab_id
        nonlocal console_expanded, last_patch_result, last_patch_verify_cmd
        nonlocal last_yank_note, last_yank_at, bloat_confirmed_sig
        if runner.is_running or (active_task is not None and not active_task.done()):
            append_console("[WARN] Job already running. Press [x] to cancel first.")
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
            for note in auto_mitigate_llm_state(st, llm_presets, is_live_chat_reply=live_reply):
                append_console(note)
            preset_obj = llm_presets.get(dispatched_preset_id)
            if preset_obj is not None and preset_obj.expects_diff:
                _, _, _, dispatched_repo_root = compose_llm_payload(st, llm_presets)
                if not dispatched_verify_cmd and dispatched_context_files:
                    dispatched_verify_cmd = infer_verify_command(dispatched_context_files)

        argv, extra_env = build_command(
            entry,
            st,
            materialize_files=True,
            presets=llm_presets if entry.tab_id == "llm" else None,
        )
        run_started_at = time.monotonic()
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

        append_console(f"--- RUN [{entry.name}] ---")
        append_console("$ " + " ".join(shlex.quote(a) for a in argv))

        app_obj = event.app

        async def _tick() -> None:
            while run_started_at is not None:
                app_obj.invalidate()
                await asyncio.sleep(0.5)

        overflow_hit: tuple[int, int] | None = None

        def _handle_line(line: str) -> None:
            nonlocal op_stage, last_saved_file, last_saved_dir, overflow_hit
            ov = parse_context_overflow(line)
            if ov is not None:
                overflow_hit = ov
            op_stage = detect_stage(line, op_stage)
            last_saved_file, last_saved_dir = extract_saved_artifact(line, last_saved_file, last_saved_dir)
            append_console(line, follow=True)
            app_obj.invalidate()

        async def _exec() -> None:
            nonlocal run_started_at, last_cost_usd, last_rc, last_cancelled, op_stage
            nonlocal timer_task, active_task, last_patch_result, last_patch_verify_cmd, active_chat_session
            try:
                res = await runner.run(
                    argv,
                    extra_env=extra_env,
                    on_line=_handle_line,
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
                            verify_and_save_patch, Path(saved_path), repo_root=dispatched_repo_root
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
                        gpu_note = ""
                        cur_gpu = str(st.get("gpu", "L4")).split(",")[0].strip()
                        if new_ctx > L4_SAFE_CTX_MAX and cur_gpu in ("L4", "A10G"):
                            st["gpu"] = "L40S"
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
                run_started_at = None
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
        nonlocal warm_containers_count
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
                    cnt, _ = parse_warm_containers(cleaned)
                    if cnt != warm_containers_count:
                        warm_containers_count = cnt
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
