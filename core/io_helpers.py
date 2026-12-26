"""Non-destructive file I/O, $EDITOR prompt transport, fzf path picker, and rolling session helpers.

Invariants:
- Zero deletion of user files (no rm/unlink of user artifacts).
- Atomic writes via sibling .tmp + os.replace().
- Auto-incrementing filenames (_001, _002, ...) never overwrite prior outputs.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Final

from core.theme_3lg import build_fzf_color_arg

DEFAULT_STATE_DIR: Final[Path] = Path.home() / ".local" / "state" / "4ndr0burst"
_EDITOR_FALLBACKS: Final[tuple[str, ...]] = ("nvim", "vim", "vi", "nano")


def atomic_write_text(path: Path, text: str) -> Path:
    """Write UTF-8 text atomically via a sibling temporary file + os.replace()."""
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
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def next_numbered_path(directory: Path, prefix: str, suffix: str) -> Path:
    """Return the next unused <prefix>_NNN<suffix> path without overwriting existing files."""
    d = directory.expanduser()
    d.mkdir(parents=True, exist_ok=True)
    idx = 1
    while True:
        candidate = d / f"{prefix}_{idx:03d}{suffix}"
        if not os.path.lexists(candidate):
            return candidate
        idx += 1


def latest_or_new_session(session_dir: Path, prefix: str = "session", suffix: str = ".json") -> Path:
    """Return the highest-numbered session file if one exists (read-only), else session_001.json."""
    d = session_dir.expanduser()
    if d.is_dir():
        pat = re.compile(rf"^{re.escape(prefix)}_(\d+){re.escape(suffix)}$")
        numbered: list[tuple[int, Path]] = []
        try:
            for item in d.iterdir():
                m = pat.match(item.name)
                if m and item.is_file():
                    numbered.append((int(m.group(1)), item))
        except OSError:
            numbered = []
        if numbered:
            numbered.sort(key=lambda pair: pair[0])
            return numbered[-1][1]
    return d / f"{prefix}_001{suffix}"


def resolve_editor_cmd() -> list[str]:
    """Resolve user editor from $VISUAL / $EDITOR with installed fallbacks."""
    raw = (os.environ.get("VISUAL") or os.environ.get("EDITOR") or "").strip()
    if raw:
        try:
            parts = shlex.split(raw)
        except ValueError:
            parts = []
        if parts:
            return parts
    for candidate in _EDITOR_FALLBACKS:
        if shutil.which(candidate):
            return [candidate]
    return ["vi"]


def edit_text_in_editor(initial_text: str, *, suffix: str = ".md") -> tuple[bool, str]:
    """Open initial_text in $EDITOR and return (changed, updated_text).

    Intended to be invoked inside prompt_toolkit.application.run_in_terminal().
    """
    fd, tmp_name = tempfile.mkstemp(prefix="4ndr0burst_edit_", suffix=suffix)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(initial_text)
        cmd = [*resolve_editor_cmd(), str(tmp_path)]
        try:
            rc = subprocess.call(cmd)
        except OSError:
            return False, initial_text
        if rc != 0 or not tmp_path.is_file():
            return False, initial_text
        updated = tmp_path.read_text(encoding="utf-8", errors="replace")
        return (updated != initial_text), updated
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def has_fzf() -> bool:
    """Return True if the fzf fuzzy finder binary is available on PATH."""
    return shutil.which("fzf") is not None


def resolve_picker_root(current_value: str) -> Path:
    """Resolve the best starting directory for interactive file/directory picking."""
    raw = current_value.strip()
    if raw:
        p = Path(raw).expanduser()
        if p.is_dir():
            return p
        if p.parent.is_dir():
            return p.parent
    return Path.home()


def build_path_candidates_cmd(
    search_root: Path,
    *,
    dirs_only: bool = False,
    files_only: bool = False,
) -> list[str]:
    """Build a fast read-only candidate-listing command (prefers fd/fdfind, falls back to find)."""
    fd_bin = shutil.which("fd") or shutil.which("fdfind")
    root_str = str(search_root)
    if fd_bin:
        cmd = [fd_bin, "--max-depth", "5", "--exclude", ".git", "--exclude", "node_modules", "--exclude", "__pycache__"]
        if dirs_only:
            cmd.extend(["--type", "d"])
        elif files_only:
            cmd.extend(["--type", "f"])
        cmd.extend(["--", ".", root_str])
        return cmd
    cmd = [
        "find",
        root_str,
        "-maxdepth",
        "5",
        "-not",
        "-path",
        "*/.git*",
        "-not",
        "-path",
        "*/node_modules*",
        "-not",
        "-path",
        "*/__pycache__*",
    ]
    if dirs_only:
        cmd.extend(["-type", "d"])
    elif files_only:
        cmd.extend(["-type", "f"])
    return cmd


def _run_fzf_picker(
    list_cmd: list[str],
    fzf_cmd: list[str],
) -> tuple[int, str]:
    """Pipe list_cmd into fzf_cmd with guaranteed pipe/process cleanup."""
    try:
        lister = subprocess.Popen(list_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:
        return 1, ""

    stdout_pipe = lister.stdout
    try:
        try:
            picker = subprocess.Popen(fzf_cmd, stdin=stdout_pipe, stdout=subprocess.PIPE, text=True)
        except OSError:
            return 1, ""
        if stdout_pipe is not None:
            stdout_pipe.close()
            stdout_pipe = None
        out, _ = picker.communicate()
        return picker.returncode, out or ""
    finally:
        if stdout_pipe is not None:
            try:
                stdout_pipe.close()
            except OSError:
                pass
        if lister.poll() is None:
            lister.terminate()
            try:
                lister.wait(timeout=2)
            except subprocess.TimeoutExpired:
                lister.kill()
                lister.wait(timeout=1)


def _format_selected_paths(paths: list[str]) -> str:
    """Serialize selected paths as a comma-separated list, quoting paths that contain delimiters."""
    formatted: list[str] = []
    for p in paths:
        if any(ch in p for ch in (",", ";", "\n", '"')):
            escaped = p.replace("\\", "\\\\").replace('"', '\\"')
            formatted.append(f'"{escaped}"')
        else:
            formatted.append(p)
    return ", ".join(formatted)


def _first_selected_path(current_value: str) -> str:
    """Extract the first path from a possibly quoted comma/semicolon-separated context_files string."""
    raw = current_value.strip()
    if not raw:
        return ""
    if raw[0] in ('"', "'"):
        quote = raw[0]
        buf: list[str] = []
        i = 1
        while i < len(raw):
            ch = raw[i]
            if ch == "\\" and quote == '"' and i + 1 < len(raw):
                buf.append(raw[i + 1])
                i += 2
                continue
            if ch == quote:
                break
            buf.append(ch)
            i += 1
        return "".join(buf).strip()
    return re.split(r"[\n,;]+", raw, maxsplit=1)[0].strip()


def pick_path_with_fzf(
    current_value: str = "",
    *,
    dirs_only: bool = False,
    prompt_label: str = "PATH",
) -> tuple[bool, str]:
    """Launch fzf styled with 3lectric6lass v1.2 tokens to pick a file or directory.

    Intended to be invoked inside prompt_toolkit.application.run_in_terminal().
    Returns (selected, path_str).
    """
    fzf_bin = shutil.which("fzf")
    if not fzf_bin:
        return False, current_value

    root = resolve_picker_root(current_value)
    list_cmd = build_path_candidates_cmd(root, dirs_only=dirs_only)
    fzf_cmd = [
        fzf_bin,
        "--height=100%",
        "--layout=reverse",
        "--border",
        f"--prompt=Ψ {prompt_label} > ",
        f"--header=Root: {root}  (Enter=select, Esc=cancel)",
        build_fzf_color_arg(include_marker=False),
    ]

    rc, out = _run_fzf_picker(list_cmd, fzf_cmd)
    selected = out.strip()
    if rc == 0 and selected:
        return True, selected
    return False, current_value


def pick_paths_with_fzf(
    current_value: str = "",
    *,
    prompt_label: str = "FILES",
    files_only: bool = True,
) -> tuple[bool, str]:
    """Launch fzf --multi styled with 3lectric6lass v1.2 tokens to select 1+ files (Tab marks multiple).

    Returns (selected, comma_separated_paths).
    """
    fzf_bin = shutil.which("fzf")
    if not fzf_bin:
        return False, current_value

    first_val = _first_selected_path(current_value)
    root = resolve_picker_root(first_val)
    list_cmd = build_path_candidates_cmd(root, dirs_only=False, files_only=files_only)
    fzf_cmd = [
        fzf_bin,
        "--multi",
        "--height=100%",
        "--layout=reverse",
        "--border",
        f"--prompt=Ψ {prompt_label} > ",
        f"--header=Root: {root}  (Tab=toggle multi, Enter=confirm, Esc=cancel)",
        build_fzf_color_arg(include_marker=True),
    ]

    rc, out = _run_fzf_picker(list_cmd, fzf_cmd)
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if rc == 0 and lines:
        return True, _format_selected_paths(lines)
    return False, current_value


def write_transport_file(text: str, *, tag: str = "prompt") -> Path:
    """Persist multi-line prompt/system text to a private PID-scoped transport file."""
    safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", tag).strip("._-") or "prompt"
    transport_dir = DEFAULT_STATE_DIR / "transport"
    transport_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(transport_dir, 0o700)
    except OSError:
        pass
    target = transport_dir / f"active_{safe_tag}_{os.getpid()}.txt"
    return atomic_write_text(target, text)


def copy_to_clipboard(text: str) -> tuple[bool, str]:
    """Copy text to the system clipboard (Wayland wl-copy, X11 xclip/xsel, macOS pbcopy)."""
    candidates: list[list[str]] = []
    wl_copy = shutil.which("wl-copy")
    is_wayland = bool(os.environ.get("WAYLAND_DISPLAY"))

    if is_wayland and wl_copy:
        candidates.append(["wl-copy"])
    if shutil.which("xclip"):
        candidates.append(["xclip", "-selection", "clipboard"])
    if shutil.which("xsel"):
        candidates.append(["xsel", "--clipboard", "--input"])
    if shutil.which("pbcopy"):
        candidates.append(["pbcopy"])
    if not is_wayland and wl_copy:
        candidates.append(["wl-copy"])

    for cmd in candidates:
        try:
            res = subprocess.run(
                cmd,
                input=text,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
            if res.returncode == 0:
                return True, cmd[0]
        except (OSError, subprocess.SubprocessError):
            continue
    return False, "none"


def open_file_in_editor(path: Path) -> bool:
    """Open an existing file directly in $VISUAL / $EDITOR (lf-style 'e' launch)."""
    target = path.expanduser()
    if not target.is_file():
        return False
    cmd = [*resolve_editor_cmd(), str(target)]
    try:
        return subprocess.call(cmd) == 0
    except OSError:
        return False


def open_text_in_editor_scratch(text: str, *, suffix: str = ".md") -> None:
    """Open read/scratch text (e.g. live console buffer) directly in $VISUAL / $EDITOR."""
    fd, tmp_name = tempfile.mkstemp(prefix="4ndr0burst_view_", suffix=suffix)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        try:
            subprocess.call([*resolve_editor_cmd(), str(tmp_path)])
        except OSError:
            pass
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
