"""Non-destructive file I/O, $EDITOR prompt transport, and rolling session helpers.

Invariants:
- Zero deletion of user files (no rm/unlink of user artifacts).
- Atomic writes via sibling .tmp + os.replace().
- Auto-incrementing filenames (_001, _002, ...) never overwrite prior outputs.
"""

from __future__ import annotations

import os
import shlex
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


def write_transport_file(text: str, *, tag: str = "prompt") -> Path:
    """Persist multi-line prompt/system text to a private transport file for --prompt-file/--system-file."""
    transport_dir = DEFAULT_STATE_DIR / "transport"
    transport_dir.mkdir(parents=True, exist_ok=True)
    target = transport_dir / f"active_{tag}.txt"
    return atomic_write_text(target, text)
