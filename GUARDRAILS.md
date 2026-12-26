# 4NDR0BURST Engineering Guardrails

1. **Zero Idle Burn**: Every Modal runner pins `scaledown_window=20` and `max_containers=1`. No always-on web endpoints.
2. **Non-Destructive Outputs**: Never delete user files (`rm` / `modal volume rm` forbidden in runners). Write outputs atomically via `.tmp` + `os.replace()` with auto-incrementing `_001`/`_002` naming.
3. **Non-TTY Subprocess Discipline**: Always invoke `modal` and local verification subprocesses with `stdin=DEVNULL`, `PYTHONUNBUFFERED=1`, `NO_COLOR=1`, `TERM=dumb`, ANSI/CR stripping, and `start_new_session=True` so `SIGTERM` cleanly cancels the whole process group.
4. **Prompt Transport**: Pass `$EDITOR` multi-line prompts via `--prompt-file` and persisted system prompts via `--system-file` to avoid shell quoting and argv length limits.
5. **3lectric6lass v1.2 Parity**: `#15FFFF` is strictly reserved for active/focused filaments (`<5%` coverage). Inactive borders and tabs stay cold charcoal (`#202B31`/`#26343B`) with non-color cues (`┃`, `▸`, `[OK]`/`[WARN]`/`[ERR]`).
6. **Standalone Portability**: Adding a new model requires only one `tabs/<tab>/modal_<model>.py` + a `tab_data.toml` entry; `core/` and `tabs/` stay 100% Python stdlib.
