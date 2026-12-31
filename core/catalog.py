"""Declarative TOML tab/runner catalog loader (linutil-inspired, Python stdlib tomllib).

Layout:
  tabs/tabs.toml               -> ordered top-level tabs
  tabs/<tab>/tab_data.toml     -> runner entries, preconditions, GPU/cost metadata, param schema
"""

from __future__ import annotations

import os
import shlex
import shutil
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.io_helpers import (
    atomic_write_text,
    latest_or_new_session,
    write_transport_file,
)
from core.llm_workbench import PromptPreset, compose_llm_payload, load_presets, parse_context_paths

GPU_HOURLY_USD: dict[str, float] = {
    "L4": 0.74,
    "A10G": 1.10,
    "L40S": 1.99,
    "A100-40GB": 2.19,
    "A100-80GB": 2.69,
}

MODAL_CPU_USD_PER_CORE_HR: float = 0.04716
MODAL_MEM_USD_PER_GIB_HR: float = 0.007992
MODAL_BASELINE_OVERHEAD_HR: float = 0.07

VALID_PARAM_KINDS: frozenset[str] = frozenset(
    {"choice", "bool", "int", "float", "str", "path", "files", "editor", "system_editor", "session"}
)


def container_hourly_usd(
    gpu: str,
    *,
    cpu: float = 0.0,
    memory_mib: int = 0,
) -> tuple[float, float]:
    """Return (gpu_only_hr, total_container_hr) USD/hr including Modal CPU/RAM overhead."""
    gpu_key = gpu.strip()
    if not gpu_key or gpu_key.upper() == "LOCAL":
        return (0.0, 0.0)
    gpu_hr = GPU_HOURLY_USD.get(gpu_key)
    if gpu_hr is None:
        u = gpu_key.upper()
        if "L40S" in u:
            gpu_hr = GPU_HOURLY_USD["L40S"]
        elif "L4" in u:
            gpu_hr = GPU_HOURLY_USD["L4"]
        elif "A100" in u and "80" in u:
            gpu_hr = GPU_HOURLY_USD["A100-80GB"]
        elif "A100" in u:
            gpu_hr = GPU_HOURLY_USD["A100-40GB"]
        elif "A10" in u:
            gpu_hr = GPU_HOURLY_USD["A10G"]
        else:
            return (0.0, 0.0)
    if cpu > 0.0 or memory_mib > 0:
        overhead_hr = (
            max(0.0, float(cpu)) * MODAL_CPU_USD_PER_CORE_HR
            + (max(0, int(memory_mib)) / 1024.0) * MODAL_MEM_USD_PER_GIB_HR
        )
    else:
        overhead_hr = MODAL_BASELINE_OVERHEAD_HR
    return (gpu_hr, gpu_hr + overhead_hr)


@dataclass(frozen=True)
class ParamSpec:
    name: str
    label: str
    kind: str  # "choice" | "bool" | "int" | "float" | "str" | "path" | "files" | "editor" | "system_editor" | "session"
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
    cpu: float = 0.0
    memory_mib: int = 0


@dataclass(frozen=True)
class TabSpec:
    tab_id: str
    name: str
    description: str
    entries: tuple[RunnerEntry, ...]


def load_catalog(tabs_root: Path) -> list[TabSpec]:
    """Load and validate tabs.toml, presets.toml (when present), and every referenced tab_data.toml."""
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

        tab_presets: dict[str, PromptPreset] | None = None
        presets_file = tab_dir / "presets.toml"
        if presets_file.is_file():
            try:
                loaded_presets = load_presets(presets_file)
            except (tomllib.TOMLDecodeError, KeyError, TypeError, OSError) as exc:
                raise ValueError(f"Invalid presets.toml for tab '{tab_id}': {exc}") from exc
            if not loaded_presets:
                raise ValueError(f"presets.toml for tab '{tab_id}' must define at least one [[presets]] entry")
            tab_presets = loaded_presets

        raw_entries = tab_data.get("entries", [])
        if not isinstance(raw_entries, list) or not raw_entries:
            raise ValueError(f"tab_data.toml for tab '{tab_id}' must define a non-empty [[entries]] list")

        entries: list[RunnerEntry] = []
        seen_entries: set[str] = set()
        for row in raw_entries:
            eid = str(row["id"]).strip()
            if not eid or eid in seen_entries:
                raise ValueError(f"Invalid or duplicate entry id '{eid}' in tab '{tab_id}'")
            seen_entries.add(eid)

            kind = str(row.get("kind", "modal")).strip()
            if kind not in ("modal", "local"):
                raise ValueError(f"Unsupported entry kind {kind!r} in {tab_id}/{eid}")

            script_rel = str(row.get("script", "")).strip()
            raw_cmd = row.get("command", [])
            script_path: Path | None
            if kind == "modal":
                if not script_rel:
                    raise ValueError(f"Modal entry {tab_id}/{eid} requires 'script'")
                resolved_script = (tab_dir / script_rel).resolve()
                if not resolved_script.is_file():
                    raise FileNotFoundError(f"Missing runner script for {tab_id}/{eid}: {resolved_script}")
                script_path = resolved_script
                cmd_tuple: tuple[str, ...] = ()
            else:
                if script_rel:
                    resolved_local = (tab_dir / script_rel).resolve()
                    if not resolved_local.is_file():
                        raise FileNotFoundError(f"Missing local script for {tab_id}/{eid}: {resolved_local}")
                    script_path = resolved_local
                else:
                    script_path = None
                if not raw_cmd and script_path is None:
                    raise ValueError(f"Local entry {tab_id}/{eid} requires 'command' or 'script'")
                cmd_tuple = tuple(str(x) for x in raw_cmd)

            params: list[ParamSpec] = []
            seen_params: set[str] = set()
            for prow in row.get("params", []):
                pname = str(prow["name"]).strip()
                if not pname or pname in seen_params:
                    raise ValueError(f"Invalid or duplicate param name {pname!r} in {tab_id}/{eid}")
                seen_params.add(pname)

                pkind = str(prow.get("kind", "str")).strip()
                if pkind not in VALID_PARAM_KINDS:
                    raise ValueError(f"Unsupported param kind {pkind!r} for {tab_id}/{eid}:{pname}")

                pdefault = prow.get("default", "")
                pchoices = tuple(str(c) for c in prow.get("choices", ()))
                if pname == "preset" and pkind == "choice" and tab_presets is not None:
                    pchoices = tuple(tab_presets.keys())
                if pkind == "choice":
                    if not pchoices:
                        raise ValueError(f"Choice param {tab_id}/{eid}:{pname} must define non-empty choices")
                    if str(pdefault) not in pchoices:
                        raise ValueError(
                            f"Default {pdefault!r} for {tab_id}/{eid}:{pname} not in choices {pchoices}"
                        )

                params.append(
                    ParamSpec(
                        name=pname,
                        label=str(prow.get("label", pname)),
                        kind=pkind,
                        flag=str(prow.get("flag", "")),
                        default=pdefault,
                        choices=pchoices,
                        env_var=str(prow.get("env_var", "")),
                        persist_path=str(prow.get("persist_path", "")),
                        help_text=str(prow.get("help", "")),
                    )
                )

            cpu = float(row.get("cpu", 0.0))
            memory_mib = int(row.get("memory_mib", 0))
            if cpu < 0.0 or memory_mib < 0:
                raise ValueError(f"Negative cpu/memory_mib in {tab_id}/{eid}")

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
                    cpu=cpu,
                    memory_mib=memory_mib,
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
            cfg_env = os.environ.get("MODAL_CONFIG_PATH", "").strip()
            cfg = Path(cfg_env).expanduser() if cfg_env else (Path.home() / ".modal.toml")
            has_cfg = False
            if cfg.is_file():
                try:
                    has_cfg = cfg.stat().st_size > 0
                except OSError:
                    has_cfg = False
            has_env = bool(os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"))
            ok = has_cfg or has_env
            results.append(
                PreconditionResult(
                    ok=ok,
                    label="MODAL_AUTH",
                    detail="Modal config or env token present" if ok else "Run 'modal setup'",
                )
            )
        elif cond == "editor":
            ed = (os.environ.get("VISUAL") or os.environ.get("EDITOR") or "").strip()
            ed_bin = ""
            if ed:
                try:
                    parts = shlex.split(ed)
                except ValueError:
                    parts = []
                if parts:
                    ed_bin = shutil.which(parts[0]) or ""
            ok = bool(ed_bin)
            if ok:
                detail = ed
            elif ed:
                detail = f"Editor '{ed}' not found in PATH"
            else:
                detail = "$EDITOR unset (fallback: nvim/vim/vi/nano)"
            results.append(
                PreconditionResult(
                    ok=ok,
                    label="EDITOR",
                    detail=detail,
                )
            )
        else:
            results.append(
                PreconditionResult(
                    ok=False,
                    label=cond,
                    detail=f"Unknown precondition: {cond}",
                )
            )
    return results


def initial_state_for_entry(entry: RunnerEntry) -> dict[str, Any]:
    """Construct initial mutable parameter state for an entry (read-only), loading persisted files if present."""
    state: dict[str, Any] = {}
    for p in entry.params:
        if p.kind == "system_editor" and p.persist_path:
            pfile = Path(p.persist_path).expanduser()
            if pfile.is_file():
                try:
                    state[p.name] = pfile.read_text(encoding="utf-8", errors="replace").strip()
                except (OSError, UnicodeDecodeError):
                    state[p.name] = str(p.default)
            else:
                state[p.name] = str(p.default)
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
    presets: dict[str, PromptPreset] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build exact argv and extra env vars for executing or previewing an entry."""
    extra_env: dict[str, str] = {}
    if entry.kind == "local":
        cmd = list(entry.command)
        if not cmd and entry.script is not None:
            cmd = [sys.executable, str(entry.script)]
    else:
        if entry.script is None:
            raise ValueError(f"Modal entry {entry.tab_id}/{entry.entry_id} has no script path")
        cmd = ["modal", "run", str(entry.script)]

    # Check if chat_mode toggle disables session_file
    chat_mode = str(state.get("chat_mode", "chat"))

    # Compose LLM preset + context files into effective prompt/system payloads when applicable
    eff_prompt_override: str | None = None
    eff_system_override: str | None = None
    attached_files_count = 0
    if entry.tab_id == "llm" and ("preset" in state or "context_files" in state):
        if presets is not None:
            loaded_presets = presets
        elif entry.script is not None:
            loaded_presets = load_presets(entry.script.parent / "presets.toml")
        else:
            loaded_presets = {}
        eff_prompt_override, eff_system_override, attached_files_count, _ = compose_llm_payload(
            state, loaded_presets
        )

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
            text = eff_prompt_override if (eff_prompt_override is not None and p.name == "prompt") else str(val or "").strip()
            if text:
                if materialize_files:
                    tf = write_transport_file(text, tag=f"{entry.entry_id}_{p.name}")
                    cmd.extend([p.flag, str(tf)])
                else:
                    suffix = f"+{attached_files_count}f" if (attached_files_count and p.name == "prompt") else ""
                    cmd.extend([p.flag, f"<$EDITOR{suffix}:{len(text)} chars>"])
        elif p.kind == "system_editor":
            sys_override = eff_system_override if p.name == "system" else None
            text = sys_override if sys_override is not None else str(val or "").strip()
            if text:
                if sys_override is not None and sys_override != str(val or "").strip():
                    # Preset injected system prompt: write to private transport file without clobbering user's persist_path
                    if materialize_files:
                        tf = write_transport_file(text, tag=f"{entry.entry_id}_{p.name}")
                        cmd.extend([p.flag, str(tf)])
                    else:
                        cmd.extend([p.flag, f"<preset+sys:{len(text)} chars>"])
                elif p.persist_path:
                    pfile = Path(p.persist_path).expanduser()
                    if materialize_files:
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
        elif p.kind == "files":
            sval = str(val).strip() if val is not None else ""
            if sval != "":
                paths = parse_context_paths(sval)
                if len(paths) > 1:
                    manifest_flag = "--manifest" if p.name == "input_path" else f"{p.flag}-manifest"
                    if materialize_files:
                        manifest_text = "\n".join(str(x) for x in paths) + "\n"
                        tf = write_transport_file(manifest_text, tag=f"{entry.entry_id}_{p.name}_manifest")
                        cmd.extend([manifest_flag, str(tf)])
                    else:
                        cmd.extend([manifest_flag, f"<{len(paths)} files>"])
                elif len(paths) == 1:
                    cmd.extend([p.flag, str(paths[0])])
        elif p.kind == "path":
            sval = str(val).strip() if val is not None else ""
            if sval != "":
                cmd.extend([p.flag, str(Path(sval).expanduser())])
        else:
            sval = str(val).strip() if val is not None else ""
            if sval != "":
                cmd.extend([p.flag, sval])

    return cmd, extra_env
