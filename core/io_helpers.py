"""Non-destructive file I/O, $EDITOR prompt transport, fzf path picker, and rolling session helpers.

Invariants:
- Zero deletion of user files (no rm/unlink of user artifacts).
- Atomic writes via sibling .tmp + os.replace().
- Auto-incrementing filenames (_001, _002, ...) never overwrite prior outputs.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Final

DEFAULT_STATE_DIR: Final[Path] = Path.home() / ".local" / "state" / "4ndr0burst"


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
        if not candidate.exists():
            return candidate
        idx += 1


def latest_or_new_session(session_dir: Path, prefix: str = "session", suffix: str = ".json") -> Path:
    """Return the latest numbered session file if one exists, else session_001.json."""
    d = session_dir.expanduser()
    d.mkdir(parents=True, exist_ok=True)
    existing = sorted(d.glob(f"{prefix}_*{suffix}"))
    if existing:
        return existing[-1]
    return d / f"{prefix}_001{suffix}"


def resolve_editor_cmd() -> list[str]:
    """Resolve user editor from $VISUAL / $EDITOR with safe fallbacks."""
    raw = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "nvim"
    parts = shlex.split(raw)
    return parts if parts else ["vi"]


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
        rc = subprocess.call(cmd)
        if rc != 0:
            return False, initial_text
        updated = tmp_path.read_text(encoding="utf-8")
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
        if p.exists() and p.parent.is_dir():
            return p.parent
        if p.parent.is_dir():
            return p.parent
    return Path.home()


def build_path_candidates_cmd(search_root: Path, *, dirs_only: bool = False) -> list[str]:
    """Build a fast read-only candidate-listing command (prefers fd/fdfind, falls back to find)."""
    fd_bin = shutil.which("fd") or shutil.which("fdfind")
    root_str = str(search_root)
    if fd_bin:
        cmd = [fd_bin, "--max-depth", "5", "--exclude", ".git", "--exclude", "node_modules", "--exclude", "__pycache__"]
        if dirs_only:
            cmd.extend(["--type", "d"])
        cmd.extend([".", root_str])
        return cmd
    cmd = ["find", root_str, "-maxdepth", "5", "-not", "-path", "*/.git*"]
    if dirs_only:
        cmd.extend(["-type", "d"])
    return cmd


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
        "--color=bg:#080D11,bg+:#172229,fg:#C7D1D5,fg+:#15FFFF,hl:#15FFFF,hl+:#8FFFFF,pointer:#15FFFF,border:#26343B,prompt:#15FFFF,header:#8D9AA0,info:#78B99A",
    ]

    lister = subprocess.Popen(list_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        picker = subprocess.Popen(fzf_cmd, stdin=lister.stdout, stdout=subprocess.PIPE, text=True)
        if lister.stdout is not None:
            lister.stdout.close()
        out, _ = picker.communicate()
        selected = (out or "").strip()
        if picker.returncode == 0 and selected:
            return True, selected
        return False, current_value
    finally:
        if lister.poll() is None:
            lister.terminate()
            try:
                lister.wait(timeout=2)
            except subprocess.TimeoutExpired:
                lister.kill()
                lister.wait(timeout=1)

def pick_paths_with_fzf(
    current_value: str = "",
    *,
    prompt_label: str = "FILES",
) -> tuple[bool, str]:
    """Launch fzf --multi styled with 3lectric6lass v1.2 tokens to select 1+ files (Tab marks multiple).

    Returns (selected, comma_separated_paths).
    """
    fzf_bin = shutil.which("fzf")
    if not fzf_bin:
        return False, current_value

    first_val = current_value.split(",")[0].strip() if current_value else ""
    root = resolve_picker_root(first_val)
    list_cmd = build_path_candidates_cmd(root, dirs_only=False)
    fzf_cmd = [
        fzf_bin,
        "--multi",
        "--height=100%",
        "--layout=reverse",
        "--border",
        f"--prompt=Ψ {prompt_label} > ",
        f"--header=Root: {root}  (Tab=toggle multi, Enter=confirm, Esc=cancel)",
        "--color=bg:#080D11,bg+:#172229,fg:#C7D1D5,fg+:#15FFFF,hl:#15FFFF,hl+:#8FFFFF,pointer:#15FFFF,marker:#78B99A,border:#26343B,prompt:#15FFFF,header:#8D9AA0,info:#78B99A",
    ]

    lister = subprocess.Popen(list_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        picker = subprocess.Popen(fzf_cmd, stdin=lister.stdout, stdout=subprocess.PIPE, text=True)
        if lister.stdout is not None:
            lister.stdout.close()
        out, _ = picker.communicate()
        lines = [ln.strip() for ln in (out or "").splitlines() if ln.strip()]
        if picker.returncode == 0 and lines:
            return True, ", ".join(lines)
        return False, current_value
    finally:
        if lister.poll() is None:
            lister.terminate()
            try:
                lister.wait(timeout=2)
            except subprocess.TimeoutExpired:
                lister.kill()
                lister.wait(timeout=1)


def write_transport_file(text: str, *, tag: str = "prompt") -> Path:
    """Persist multi-line prompt/system text to a private transport file for --prompt-file/--system-file."""
    transport_dir = DEFAULT_STATE_DIR / "transport"
    transport_dir.mkdir(parents=True, exist_ok=True)
    target = transport_dir / f"active_{tag}.txt"
    return atomic_write_text(target, text)


def copy_to_clipboard(text: str) -> tuple[bool, str]:
    """Copy text to the system clipboard (Wayland wl-copy, X11 xclip/xsel, macOS pbcopy)."""
    candidates: list[list[str]] = []
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-copy"):
        candidates.append(["wl-copy"])
    if shutil.which("wl-copy") and ["wl-copy"] not in candidates:
        candidates.append(["wl-copy"])
    if shutil.which("xclip"):
        candidates.append(["xclip", "-selection", "clipboard"])
    if shutil.which("xsel"):
        candidates.append(["xsel", "--clipboard", "--input"])
    if shutil.which("pbcopy"):
        candidates.append(["pbcopy"])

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
        except Exception:
            continue
    return False, "none"


def open_file_in_editor(path: Path) -> bool:
    """Open an existing file directly in $VISUAL / $EDITOR (lf-style 'e' launch)."""
    target = path.expanduser()
    if not target.is_file():
        return False
    cmd = [*resolve_editor_cmd(), str(target)]
    return subprocess.call(cmd) == 0


def open_text_in_editor_scratch(text: str, *, suffix: str = ".md") -> None:
    """Open read/scratch text (e.g. live console buffer) directly in $VISUAL / $EDITOR."""
    fd, tmp_name = tempfile.mkstemp(prefix="4ndr0burst_view_", suffix=suffix)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        subprocess.call([*resolve_editor_cmd(), str(tmp_path)])
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
