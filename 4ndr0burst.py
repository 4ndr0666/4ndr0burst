#!/usr/bin/env python3
"""4NDR0BURST — Unified linutil-style Modal GPU TUI & headless runner launcher.

Part of 4NDR0MEDA Research (Doctrine: 4ndr0neering | UI Spec: 3lectric6lass v1.2).
"""

from __future__ import annotations

import argparse
import shlex
import sys
import tomllib
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.catalog import (
    build_command,
    check_preconditions,
    initial_state_for_entry,
    load_catalog,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="4ndr0burst",
        description="Unified linutil-style terminal workbench for scale-to-zero Modal GPU runners.",
    )
    p.add_argument("--tabs-dir", type=Path, default=ROOT_DIR / "tabs", help="Path to tabs/ catalog directory.")
    p.add_argument("--list", action="store_true", help="List all tabs and runners (zero third-party deps).")
    p.add_argument("--check", action="store_true", help="Validate catalog TOML schema and preconditions.")
    p.add_argument("--preview", metavar="TAB/ID", help="Print exact command preview for a runner entry.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        tabs = load_catalog(args.tabs_dir)
    except (FileNotFoundError, ValueError, tomllib.TOMLDecodeError, OSError) as exc:
        print(f"[4ndr0burst] Catalog error: {exc}", file=sys.stderr)
        return 1

    if args.list:
        for t in tabs:
            print(f"[{t.tab_id}] {t.name} — {t.description}")
            for e in t.entries:
                full_id = f"{t.tab_id}/{e.entry_id}"
                print(f"  - {full_id:<28} gpu={e.default_gpu:<9} scale0={e.scaledown_s}s  {e.name}")
        return 0

    if args.check:
        failures = 0
        for t in tabs:
            for e in t.entries:
                checks = check_preconditions(e)
                summary = ", ".join(f"{'OK' if c.ok else 'WARN'}:{c.label}" for c in checks) or "none"
                print(f"{t.tab_id}/{e.entry_id}: {summary}")
                if any(not c.ok for c in checks):
                    failures += 1
        print(f"Catalog OK: {len(tabs)} tabs, {sum(len(t.entries) for t in tabs)} entries ({failures} with env warnings).")
        return 0

    if args.preview:
        target = args.preview.strip()
        for t in tabs:
            for e in t.entries:
                if f"{t.tab_id}/{e.entry_id}" == target:
                    st = initial_state_for_entry(e)
                    cmd, env = build_command(e, st, materialize_files=False)
                    prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
                    line = f"{prefix} {' '.join(shlex.quote(c) for c in cmd)}".strip()
                    print(line)
                    return 0
        print(f"Unknown runner '{target}'. Use --list to inspect available entries.", file=sys.stderr)
        return 2

    from tui.app import run_tui

    try:
        return run_tui(tabs)
    except RuntimeError as exc:
        print(f"[4ndr0burst] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
