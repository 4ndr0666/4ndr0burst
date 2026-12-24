"""Unified linutil-style Modal GPU TUI using prompt_toolkit + 3lectric6lass v1.2 tokens.

Architecture:
- Thin presentation layer over pure-stdlib core/{catalog,runner,io_helpers,theme_3lg}.py.
- TrueColor 24-bit hex parity with 3lectric6lass_Spec_v1.2 (Kitty/Wayland native).
- Async subprocess streaming into a selectable, scrollable recessed console (#080D11).
- Seamless $EDITOR handoff via prompt_toolkit.application.run_in_terminal().
"""

from __future__ import annotations

import asyncio
import shlex
import time
from pathlib import Path
from typing import Any

from core.catalog import (
    GPU_HOURLY_USD,
    ParamSpec,
    RunnerEntry,
    TabSpec,
    build_command,
    check_preconditions,
    initial_state_for_entry,
)
from core.io_helpers import atomic_write_text, edit_text_in_editor, next_numbered_path
from core.runner import AsyncProcessRunner
from core.theme_3lg import BRAND_GLYPH, SPEC_VERSION, WORDMARK, build_prompt_toolkit_style_dict


def run_tui(tabs: list[TabSpec]) -> int:
    """Launch the full-screen 3lectric6lass v1.2 prompt_toolkit application."""
    try:
        from prompt_toolkit.application import Application, run_in_terminal
        from prompt_toolkit.buffer import Buffer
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
        from prompt_toolkit.output import ColorDepth
        from prompt_toolkit.styles import Style
        from prompt_toolkit.widgets import Frame, TextArea
    except ImportError as exc:
        raise RuntimeError(
            "prompt_toolkit is required for the interactive TUI. "
            "Install on Arch Linux: sudo pacman -S python-prompt_toolkit "
            "(or pip install prompt_toolkit). Headless modes (--list/--check/--preview) require no deps."
        ) from exc

    runner = AsyncProcessRunner()
    tab_idx = 0
    entry_idx_by_tab: dict[str, int] = {t.tab_id: 0 for t in tabs}
    param_idx = 0
    state_by_entry: dict[str, dict[str, Any]] = {}
    for t in tabs:
        for e in t.entries:
            state_by_entry[f"{t.tab_id}/{e.entry_id}"] = initial_state_for_entry(e)

    # Inline edit modal state
    editing_param: ParamSpec | None = None
    edit_buffer = Buffer(multiline=False)

    # Live run telemetry
    run_started_at: float | None = None
    last_cost_usd: float | None = None
    last_rc: int | None = None
    status_note: str = "READY"
    active_task: asyncio.Task[None] | None = None
    timer_task: asyncio.Task[None] | None = None

    console_area = TextArea(
        text="4NDR0BURST console ready. Select a tab/model, tune parameters, press [r] to run.\n",
        read_only=True,
        scrollbar=True,
        wrap_lines=True,
        style="class:console",
    )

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

    def append_console(line: str) -> None:
        doc = console_area.buffer.document
        new_text = doc.text + line + "\n"
        # Cap scrollback at 4000 lines to keep TUI responsive
        lines = new_text.splitlines()
        if len(lines) > 4000:
            new_text = "\n".join(lines[-4000:]) + "\n"
        console_area.buffer.set_document(
            type(doc)(text=new_text, cursor_position=len(new_text)),
            bypass_readonly=True,
        )

    def active_gpu_label(entry: RunnerEntry, st: dict[str, Any]) -> tuple[str, str]:
        if entry.kind == "local":
            return "LOCAL", "$0.00/hr"
        gpu = str(st.get("gpu") or entry.default_gpu or "L4").split(",")[0].strip()
        rate = GPU_HOURLY_USD.get(gpu)
        return gpu, (f"${rate:.2f}/hr" if rate is not None else "var/hr")

    # --- Renderers (3lectric6lass v1.2) ---

    def render_header() -> list[tuple[str, str]]:
        e = current_entry()
        st = current_state()
        gpu, rate = active_gpu_label(e, st)
        elapsed_str = f"{time.monotonic() - run_started_at:05.1f}s" if run_started_at is not None else "000.0s"
        cost_str = f"${last_cost_usd:.4f}" if last_cost_usd is not None else "$0.0000"
        if runner.is_running:
            state_badge = ("class:header.warn", f" [RUNNING {elapsed_str}] ")
        elif last_rc is None:
            state_badge = ("class:header.ok", f" [{status_note}] ")
        elif last_rc == 0:
            state_badge = ("class:header.ok", f" [OK rc=0 | {cost_str}] ")
        else:
            state_badge = ("class:header.err", f" [ERR rc={last_rc}] ")
        return [
            ("class:header.glyph", f" {BRAND_GLYPH} "),
            ("class:header.wordmark", f"{WORDMARK} "),
            ("class:header.meta", f"// 3LECTRIC6LASS v{SPEC_VERSION}  │  "),
            ("class:header.meta", f"TAB: {current_tab().name}  │  "),
            ("class:header.meta", f"GPU: {gpu} ({rate})  │  "),
            state_badge,
        ]

    def render_tab_rail() -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = [("class:param.key", " // TABS\n")]
        for idx, t in enumerate(tabs):
            if idx == tab_idx:
                out.append(("class:tab.filament", " ┃ "))
                out.append(("class:tab.active", f"[{idx + 1}] {t.name:<13}\n"))
            else:
                out.append(("class:tab.cold-edge", " │ "))
                out.append(("class:tab.inactive", f"[{idx + 1}] {t.name:<13}\n"))
        out.append(("class:param.key", "\n // MODELS\n"))
        t = current_tab()
        cur_eidx = entry_idx_by_tab.get(t.tab_id, 0)
        for idx, e in enumerate(t.entries):
            if idx == cur_eidx:
                out.append(("class:tab.filament", " ▸ "))
                out.append(("class:tab.active", f"{e.name[:16]:<16}\n"))
            else:
                out.append(("class:tab.cold-edge", "   "))
                out.append(("class:tab.inactive", f"{e.name[:16]:<16}\n"))
        return out

    def format_param_value(p: ParamSpec, val: Any) -> str:
        if p.kind == "bool":
            return "ON" if bool(val) else "OFF"
        if p.kind in ("editor", "system_editor"):
            s = str(val or "").strip()
            if not s:
                return "<empty — press [e]/[s] for $EDITOR>"
            first = s.splitlines()[0]
            preview = first[:44] + ("..." if len(first) > 44 or "\n" in s else "")
            return f'"{preview}" ({len(s)}c)'
        s = str(val)
        return s if s else "<unset>"

    def render_workbench() -> list[tuple[str, str]]:
        e = current_entry()
        st = current_state()
        out: list[tuple[str, str]] = [
            ("class:frame.label.active", f" // {e.name}\n"),
            ("class:param.key", f" {e.description}\n\n"),
        ]
        if not e.params:
            out.append(("class:param.key", " No configurable parameters. Press [r] to execute.\n"))
            return out

        for idx, p in enumerate(e.params):
            val_str = format_param_value(p, st.get(p.name, p.default))
            is_sel = idx == param_idx
            if is_sel:
                out.append(("class:item.cursor", " ▸ "))
                out.append(("class:item.selected", f"{p.label:<18} "))
                out.append(("class:param.val.active", f"{val_str}\n"))
            else:
                out.append(("class:item.inactive", f"   {p.label:<18} "))
                out.append(("class:param.val", f"{val_str}\n"))
        sel = current_param()
        if sel and sel.help_text:
            out.append(("class:param.key", f"\n   hint: {sel.help_text}\n"))
        return out

    def render_inspector() -> list[tuple[str, str]]:
        e = current_entry()
        st = current_state()
        gpu, rate = active_gpu_label(e, st)
        out: list[tuple[str, str]] = [("class:param.key", " FLAGS: ")]
        out.append(("class:badge.active", f" GPU:{gpu}({rate}) "))
        out.append(("class:panel", " "))
        if e.scaledown_s > 0:
            out.append(("class:badge.ok", f" SCALE0:{e.scaledown_s}s "))
            out.append(("class:panel", " "))
        if e.offload_note:
            out.append(("class:badge.cold", f" {e.offload_note} "))
            out.append(("class:panel", " "))
        for flag in e.flags:
            out.append(("class:badge.cold", f" {flag} "))
            out.append(("class:panel", " "))
        out.append(("class:panel", "\n CHECKS: "))
        for res in check_preconditions(e):
            if res.ok:
                out.append(("class:badge.ok", f" [OK] {res.label} "))
            else:
                out.append(("class:badge.warn", f" [WARN] {res.label} "))
            out.append(("class:panel", " "))

        cmd, extra_env = build_command(e, st, materialize_files=False)
        env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in extra_env.items())
        cmd_str = " ".join(shlex.quote(x) for x in cmd)
        full_preview = f"{env_prefix} {cmd_str}".strip()
        out.append(("class:panel", "\n CMD: "))
        out.append(("class:cmd.preview", f"{full_preview}"))
        return out

    def render_footer() -> list[tuple[str, str]]:
        if editing_param is not None:
            return [
                ("class:footer.key.primary", " Enter "),
                ("class:footer", " save  "),
                ("class:footer.key", " Esc "),
                ("class:footer", " cancel inline edit "),
            ]
        return [
            ("class:footer.key", " 1-4/Tab "),
            ("class:footer", " tabs  "),
            ("class:footer.key", " j/k "),
            ("class:footer", " params  "),
            ("class:footer.key", " Space/Enter "),
            ("class:footer", " edit/toggle  "),
            ("class:footer.key", " e/s/u "),
            ("class:footer", " $EDITOR/sys/clr  "),
            ("class:footer.key", " n "),
            ("class:footer", " new-sess  "),
            ("class:footer.key.primary", " r "),
            ("class:footer", " RUN  "),
            ("class:footer.key.danger", " x "),
            ("class:footer", " cancel  "),
            ("class:footer.key", " c "),
            ("class:footer", " clr  "),
            ("class:footer.key", " q "),
            ("class:footer", " quit "),
        ]

    # --- Layout ---
    is_editing = Condition(lambda: editing_param is not None)

    header_win = Window(content=FormattedTextControl(render_header), height=1, style="class:header")
    tab_rail_win = Window(
        content=FormattedTextControl(render_tab_rail),
        width=Dimension(min=20, preferred=22, max=26),
        style="class:panel",
    )
    workbench_win = Window(
        content=FormattedTextControl(render_workbench),
        height=Dimension(min=10, weight=2),
        style="class:panel",
    )
    inspector_win = Window(
        content=FormattedTextControl(render_inspector),
        height=4,
        style="class:panel",
    )
    footer_win = Window(content=FormattedTextControl(render_footer), height=1, style="class:footer")

    edit_dialog = ConditionalContainer(
        content=Frame(
            body=HSplit(
                [
                    Window(
                        content=FormattedTextControl(
                            lambda: f" Edit {editing_param.label if editing_param else ''} (Enter=save, Esc=cancel):"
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
                    Frame(tab_rail_win, title="NAVIGATION"),
                    HSplit(
                        [
                            Frame(workbench_win, title="WORKBENCH"),
                            Frame(inspector_win, title="PRE-FLIGHT INSPECTOR"),
                            Frame(console_area, title="LIVE CONSOLE (RECESSED)"),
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
        floats=[Float(content=edit_dialog, width=72, height=4)],
    )

    kb = KeyBindings()
    not_editing = ~is_editing

    def _switch_tab(new_idx: int) -> None:
        nonlocal tab_idx, param_idx
        tab_idx = new_idx % len(tabs)
        param_idx = 0

    @kb.add("tab", filter=not_editing)
    def _next_tab(event: Any) -> None:
        _switch_tab(tab_idx + 1)

    @kb.add("s-tab", filter=not_editing)
    def _prev_tab(event: Any) -> None:
        _switch_tab(tab_idx - 1)

    for num_idx in range(min(9, len(tabs))):

        @kb.add(str(num_idx + 1), filter=not_editing)
        def _jump_tab(event: Any, _i: int = num_idx) -> None:
            _switch_tab(_i)

    @kb.add("m", filter=not_editing)
    def _cycle_model(event: Any) -> None:
        nonlocal param_idx
        t = current_tab()
        entry_idx_by_tab[t.tab_id] = (entry_idx_by_tab.get(t.tab_id, 0) + 1) % len(t.entries)
        param_idx = 0

    @kb.add("j", filter=not_editing)
    @kb.add("down", filter=not_editing)
    def _param_down(event: Any) -> None:
        nonlocal param_idx
        e = current_entry()
        if e.params:
            param_idx = (param_idx + 1) % len(e.params)

    @kb.add("k", filter=not_editing)
    @kb.add("up", filter=not_editing)
    def _param_up(event: Any) -> None:
        nonlocal param_idx
        e = current_entry()
        if e.params:
            param_idx = (param_idx - 1) % len(e.params)

    def _open_editor_for(param: ParamSpec) -> None:
        st = current_state()
        current_text = str(st.get(param.name, ""))

        def _do_edit() -> None:
            changed, updated = edit_text_in_editor(current_text, suffix=".md")
            if changed:
                st[param.name] = updated.strip()
                if param.kind == "system_editor" and param.persist_path:
                    atomic_write_text(Path(param.persist_path), st[param.name] + ("\n" if st[param.name] else ""))
                    append_console(f"[SYS] Saved system prompt -> {param.persist_path} ({len(st[param.name])} chars)")
                else:
                    append_console(f"[EDITOR] Updated {param.label} ({len(st[param.name])} chars)")

        run_in_terminal(_do_edit)

    @kb.add("enter", filter=not_editing)
    @kb.add(" ", filter=not_editing)
    def _activate_param(event: Any) -> None:
        nonlocal editing_param
        p = current_param()
        if p is None:
            return
        st = current_state()
        if p.kind == "bool":
            st[p.name] = not bool(st.get(p.name, False))
        elif p.kind == "choice" and p.choices:
            cur = str(st.get(p.name, p.default))
            idx = p.choices.index(cur) if cur in p.choices else -1
            st[p.name] = p.choices[(idx + 1) % len(p.choices)]
        elif p.kind in ("editor", "system_editor"):
            _open_editor_for(p)
        else:
            editing_param = p
            edit_buffer.text = str(st.get(p.name, ""))
            edit_buffer.cursor_position = len(edit_buffer.text)
            event.app.layout.focus(edit_buffer)

    @kb.add("enter", filter=is_editing)
    def _commit_inline_edit(event: Any) -> None:
        nonlocal editing_param
        if editing_param is not None:
            raw = edit_buffer.text.strip()
            st = current_state()
            if editing_param.kind == "int":
                try:
                    st[editing_param.name] = int(raw)
                except ValueError:
                    append_console(f"[WARN] Invalid integer for {editing_param.label}: {raw!r}")
            elif editing_param.kind == "float":
                try:
                    st[editing_param.name] = float(raw)
                except ValueError:
                    append_console(f"[WARN] Invalid float for {editing_param.label}: {raw!r}")
            else:
                st[editing_param.name] = raw
            editing_param = None
        event.app.layout.focus(workbench_win)

    @kb.add("escape", filter=is_editing)
    def _cancel_inline_edit(event: Any) -> None:
        nonlocal editing_param
        editing_param = None
        event.app.layout.focus(workbench_win)

    @kb.add("e", filter=not_editing)
    def _quick_editor(event: Any) -> None:
        for p in current_entry().params:
            if p.kind == "editor":
                _open_editor_for(p)
                return
        append_console("[INFO] Active model has no $EDITOR prompt field.")

    @kb.add("s", filter=not_editing)
    def _quick_sys_editor(event: Any) -> None:
        for p in current_entry().params:
            if p.kind == "system_editor":
                _open_editor_for(p)
                return
        append_console("[INFO] Active model has no persisted system prompt field.")

    @kb.add("u", filter=not_editing)
    def _clear_sys_prompt(event: Any) -> None:
        st = current_state()
        for p in current_entry().params:
            if p.kind == "system_editor":
                st[p.name] = ""
                if p.persist_path:
                    atomic_write_text(Path(p.persist_path), "")
                append_console("[SYS] Cleared system prompt (default empty).")
                return

    @kb.add("n", filter=not_editing)
    def _new_session(event: Any) -> None:
        st = current_state()
        for p in current_entry().params:
            if p.kind == "session" and p.persist_path:
                nxt = next_numbered_path(Path(p.persist_path), "session", ".json")
                st[p.name] = str(nxt)
                append_console(f"[SESSION] Switched to fresh session -> {nxt}")
                return
        append_console("[INFO] Active model does not use rolling chat sessions.")

    @kb.add("c", filter=not_editing)
    def _clear_console(event: Any) -> None:
        doc = console_area.buffer.document
        console_area.buffer.set_document(type(doc)(text="", cursor_position=0), bypass_readonly=True)

    @kb.add("r", filter=not_editing)
    def _run_active(event: Any) -> None:
        nonlocal active_task, timer_task, run_started_at, last_cost_usd, last_rc, status_note
        if runner.is_running:
            append_console("[WARN] Job already running. Press [x] to cancel first.")
            return
        entry = current_entry()
        st = current_state()
        argv, extra_env = build_command(entry, st, materialize_files=True)
        run_started_at = time.monotonic()
        last_rc = None
        status_note = "RUNNING"
        append_console(f"--- RUN [{entry.name}] ---")
        append_console("$ " + " ".join(shlex.quote(a) for a in argv))

        app = event.app

        async def _tick() -> None:
            while runner.is_running:
                app.invalidate()
                await asyncio.sleep(0.5)

        async def _exec() -> None:
            nonlocal run_started_at, last_cost_usd, last_rc, status_note, timer_task
            try:
                res = await runner.run(
                    argv,
                    extra_env=extra_env,
                    on_line=lambda line: (append_console(line), app.invalidate()),
                )
                last_rc = res.returncode
                if res.last_cost_usd is not None:
                    last_cost_usd = res.last_cost_usd
                tag = "CANCELLED" if res.cancelled else ("OK" if res.returncode == 0 else f"ERR rc={res.returncode}")
                cost_note = f" | est ${res.last_cost_usd:.4f}" if res.last_cost_usd is not None else ""
                append_console(f"--- DONE [{tag}] {res.elapsed_s:.1f}s{cost_note} ---")
                status_note = tag
            except Exception as exc:
                last_rc = 1
                status_note = "ERROR"
                append_console(f"[ERROR] {exc}")
            finally:
                run_started_at = None
                if timer_task is not None:
                    timer_task.cancel()
                    timer_task = None
                app.invalidate()

        active_task = asyncio.create_task(_exec())
        timer_task = asyncio.create_task(_tick())

    @kb.add("x", filter=not_editing)
    def _cancel_active(event: Any) -> None:
        if not runner.is_running:
            append_console("[INFO] No running job to cancel.")
            return
        append_console("[CANCEL] Sending SIGTERM to active job...")
        asyncio.create_task(runner.cancel())

    @kb.add("q", filter=not_editing)
    @kb.add("c-c")
    def _quit(event: Any) -> None:
        async def _shutdown() -> None:
            if runner.is_running:
                await runner.cancel()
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
    return int(app.run() or 0)
