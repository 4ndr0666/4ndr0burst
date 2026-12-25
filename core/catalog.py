"""Declarative TOML tab/runner catalog loader (linutil-inspired, Python stdlib tomllib).

Layout:
  tabs/tabs.toml               -> ordered top-level tabs
  tabs/<tab>/tab_data.toml     -> runner entries, preconditions, GPU/cost metadata, param schema
"""

from __future__ import annotations

import os
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.io_helpers import latest_or_new_session, write_transport_file
from core.llm_workbench import compose_llm_payload, load_presets

GPU_HOURLY_USD: dict[str, float] = {
    "L4": 0.80,
    "A10G": 1.10,
    "L40S": 1.99,
    "A100-40GB": 2.19,
    "A100-80GB": 2.69,
}


@dataclass(frozen=True)
class ParamSpec:
    name: str
    label: str
    kind: str  # "choice" | "bool" | "int" | "float" | "str" | "path" | "editor" | "system_editor" | "session"
    flag: str = ""
    default: Any = ""
    choices: tuple[str, ...] = ()
    env_var: str = ""
    persist_path: str = ""
    help_text: str = ""


@dataclass(frozen=True)
class PreconditionResult:
    ok: bool
    label: str
    detail: str


@dataclass(frozen=True)
class RunnerEntry:
    tab_id: str
    entry_id: str
    name: str
    description: str
    kind: str  # "modal" | "local"
    script: Path | None
    command: tuple[str, ...]
    default_gpu: str
    gpu_choices: tuple[str, ...]
    scaledown_s: int
    offload_note: str
    flags: tuple[str, ...]
    preconditions: tuple[str, ...]
    params: tuple[ParamSpec, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class TabSpec:
    tab_id: str
    name: str
    description: str
    entries: tuple[RunnerEntry, ...]


def load_catalog(tabs_root: Path) -> list[TabSpec]:
    """Load and validate tabs.toml and every referenced tab_data.toml."""
    tabs_file = tabs_root / "tabs.toml"
    if not tabs_file.is_file():
        raise FileNotFoundError(f"Missing catalog manifest: {tabs_file}")
    root_data = tomllib.loads(tabs_file.read_text(encoding="utf-8"))
    raw_tabs = root_data.get("tabs", [])
    if not isinstance(raw_tabs, list) or not raw_tabs:
        raise ValueError("tabs.toml must define a non-empty [[tabs]] list")

    tabs: list[TabSpec] = []
    seen_tabs: set[str] = set()
    for tab_row in raw_tabs:
        tab_id = str(tab_row["id"]).strip()
        if not tab_id or tab_id in seen_tabs:
            raise ValueError(f"Invalid or duplicate tab id: {tab_id!r}")
        seen_tabs.add(tab_id)
        tab_dir = tabs_root / tab_id
        data_file = tab_dir / "tab_data.toml"
        if not data_file.is_file():
            raise FileNotFoundError(f"Missing tab_data.toml for tab '{tab_id}': {data_file}")
        tab_data = tomllib.loads(data_file.read_text(encoding="utf-8"))

        entries: list[RunnerEntry] = []
        seen_entries: set[str] = set()
        for row in tab_data.get("entries", []):
            eid = str(row["id"]).strip()
            if not eid or eid in seen_entries:
                raise ValueError(f"Invalid or duplicate entry id '{eid}' in tab '{tab_id}'")
            seen_entries.add(eid)

            kind = str(row.get("kind", "modal")).strip()
            if kind not in ("modal", "local"):
                raise ValueError(f"Unsupported entry kind {kind!r} in {tab_id}/{eid}")

            script_rel = str(row.get("script", "")).strip()
            raw_cmd = row.get("command", [])
            if kind == "modal":
                if not script_rel:
                    raise ValueError(f"Modal entry {tab_id}/{eid} requires 'script'")
                script_path: Path | None = (tab_dir / script_rel).resolve()
                if not script_path.is_file():
                    raise FileNotFoundError(f"Missing runner script for {tab_id}/{eid}: {script_path}")
                cmd_tuple: tuple[str, ...] = ()
            else:
                script_path = (tab_dir / script_rel).resolve() if script_rel else None
                if not raw_cmd and script_path is None:
                    raise ValueError(f"Local entry {tab_id}/{eid} requires 'command' or 'script'")
                cmd_tuple = tuple(str(x) for x in raw_cmd)

            params: list[ParamSpec] = []
            for prow in row.get("params", []):
                params.append(
                    ParamSpec(
                        name=str(prow["name"]),
                        label=str(prow.get("label", prow["name"])),
                        kind=str(prow.get("kind", "str")),
                        flag=str(prow.get("flag", "")),
                        default=prow.get("default", ""),
                        choices=tuple(str(c) for c in prow.get("choices", ())),
                        env_var=str(prow.get("env_var", "")),
                        persist_path=str(prow.get("persist_path", "")),
                        help_text=str(prow.get("help", "")),
                    )
                )

            entries.append(
                RunnerEntry(
                    tab_id=tab_id,
                    entry_id=eid,
                    name=str(row["name"]),
                    description=str(row.get("description", "")),
                    kind=kind,
                    script=script_path,
                    command=cmd_tuple,
                    default_gpu=str(row.get("default_gpu", "LOCAL")),
                    gpu_choices=tuple(str(g) for g in row.get("gpu_choices", ())),
                    scaledown_s=int(row.get("scaledown_s", 0)),
                    offload_note=str(row.get("offload_note", "")),
                    flags=tuple(str(f) for f in row.get("flags", ())),
                    preconditions=tuple(str(p) for p in row.get("preconditions", ())),
                    params=tuple(params),
                )
            )

        tabs.append(
            TabSpec(
                tab_id=tab_id,
                name=str(tab_row.get("name", tab_id)),
                description=str(tab_row.get("description", "")),
                entries=tuple(entries),
            )
        )
    return tabs


def check_preconditions(entry: RunnerEntry) -> list[PreconditionResult]:
    """Evaluate declared preconditions for a runner entry (read-only, fast)."""
    results: list[PreconditionResult] = []
    for cond in entry.preconditions:
        if cond.startswith("cmd:"):
            binary = cond.split(":", 1)[1].strip()
            found = shutil.which(binary)
            results.append(
                PreconditionResult(
                    ok=bool(found),
                    label=f"CMD:{binary}",
                    detail=found or f"'{binary}' not found in PATH",
                )
            )
        elif cond == "modal_auth":
            cfg = Path.home() / ".modal.toml"
            has_env = bool(os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"))
            ok = cfg.is_file() or has_env
            results.append(
                PreconditionResult(
                    ok=ok,
                    label="MODAL_AUTH",
                    detail="~/.modal.toml or env token present" if ok else "Run 'modal setup'",
                )
            )
        elif cond == "editor":
            ed = os.environ.get("VISUAL") or os.environ.get("EDITOR") or ""
            ok = bool(ed.strip())
            results.append(
                PreconditionResult(
                    ok=ok,
                    label="EDITOR",
                    detail=ed if ok else "$EDITOR unset (fallback: nvim/vi)",
                )
            )
        else:
            results.append(PreconditionResult(ok=True, label=cond, detail="custom"))
    return results


def initial_state_for_entry(entry: RunnerEntry) -> dict[str, Any]:
    """Construct initial mutable parameter state for an entry, loading persisted files if present."""
    state: dict[str, Any] = {}
    for p in entry.params:
        if p.kind == "system_editor" and p.persist_path:
            pfile = Path(p.persist_path).expanduser()
            state[p.name] = pfile.read_text(encoding="utf-8").strip() if pfile.is_file() else str(p.default)
        elif p.kind == "session" and p.persist_path:
            state[p.name] = str(latest_or_new_session(Path(p.persist_path)))
        else:
            state[p.name] = p.default
    return state


def build_command(
    entry: RunnerEntry,
    state: dict[str, Any],
    *,
    materialize_files: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """Build exact argv and extra env vars for executing or previewing an entry."""
    extra_env: dict[str, str] = {}
    if entry.kind == "local":
        cmd = list(entry.command)
        if not cmd and entry.script is not None:
            cmd = ["python3", str(entry.script)]
        return cmd, extra_env

    assert entry.script is not None
    cmd = ["modal", "run", str(entry.script)]

    # Check if chat_mode toggle disables session_file
    chat_mode = str(state.get("chat_mode", "chat"))

    # Compose LLM preset + context files into effective prompt/system payloads when applicable
    eff_prompt_override: str | None = None
    eff_system_override: str | None = None
    attached_files_count = 0
    if entry.tab_id == "llm" and ("preset" in state or "context_files" in state):
        presets = load_presets(entry.script.parent / "presets.toml")
        eff_prompt_override, eff_system_override, attached_files_count, _ = compose_llm_payload(state, presets)

    for p in entry.params:
        val = state.get(p.name, p.default)
        if p.env_var:
            if str(val).strip():
                extra_env[p.env_var] = str(val).strip()
            continue

        if not p.flag:
            continue

        if p.kind == "bool":
            if bool(val):
                cmd.append(p.flag)
        elif p.kind == "editor":
            text = eff_prompt_override if eff_prompt_override is not None else str(val or "").strip()
            if text:
                if materialize_files:
                    tf = write_transport_file(text, tag=f"{entry.entry_id}_{p.name}")
                    cmd.extend([p.flag, str(tf)])
                else:
                    suffix = f"+{attached_files_count}f" if attached_files_count else ""
                    cmd.extend([p.flag, f"<$EDITOR{suffix}:{len(text)} chars>"])
        elif p.kind == "system_editor":
            text = eff_system_override if eff_system_override is not None else str(val or "").strip()
            if text:
                if eff_system_override is not None and eff_system_override != str(val or "").strip():
                    # Preset injected system prompt: write to private transport file without clobbering user's persist_path
                    if materialize_files:
                        tf = write_transport_file(text, tag=f"{entry.entry_id}_{p.name}")
                        cmd.extend([p.flag, str(tf)])
                    else:
                        cmd.extend([p.flag, f"<preset+sys:{len(text)} chars>"])
                elif p.persist_path:
                    pfile = Path(p.persist_path).expanduser()
                    if materialize_files:
                        from core.io_helpers import atomic_write_text

                        atomic_write_text(pfile, text + "\n")
                    cmd.extend([p.flag, str(pfile)])
                elif materialize_files:
                    tf = write_transport_file(text, tag=f"{entry.entry_id}_{p.name}")
                    cmd.extend([p.flag, str(tf)])
                else:
                    cmd.extend([p.flag, f"<system:{len(text)} chars>"])
        elif p.kind == "session":
            if chat_mode == "chat" and str(val or "").strip():
                cmd.extend([p.flag, str(Path(str(val)).expanduser())])
        else:
            sval = str(val).strip() if val is not None else ""
            if sval != "":
                cmd.extend([p.flag, sval])

    return cmd, extra_env
