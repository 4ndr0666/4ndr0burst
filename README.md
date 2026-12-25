<p align="center">
  <img src="assets/banner.svg" alt="4NDR0BURST — 3lectric6lass v1.2 Banner" width="100%">
</p>

# Ψ 4NDR0BURST

> **4NDR0MEDA Research** · Doctrine: `4ndr0neering` · UI Spec: `3lectric6lass v1.2`

Unified `linutil`-style terminal workbench for scale-to-zero Modal GPU runners. Burst onto the cheapest viable cloud GPU, offload what does not need VRAM, stream output live with penny-level USD telemetry, and scale back to **$0 in 20 seconds**.

## Architecture

- **`4ndr0burst.py`**: Single CLI & TUI entrypoint (`--list`, `--check`, `--preview TAB/ID`, or interactive TUI).
- **`core/`** *(pure Python 3.11+ stdlib — zero third-party dependencies)*:
  - `catalog.py`: Declarative `tomllib` loader for `tabs/tabs.toml` and `tabs/<tab>/tab_data.toml`, precondition checks, and command builder.
  - `runner.py`: Shared non-TTY async subprocess streamer (`stdin=DEVNULL`, `NO_COLOR=1`, `TERM=dumb`, ANSI stripping, USD cost parser, `SIGTERM -> SIGKILL` cancel).
  - `io_helpers.py`: `$EDITOR` prompt transport, persisted `system_prompt.txt`, atomic `.tmp + os.replace()` writes, auto-incrementing `_001`/`_002` naming.
  - `theme_3lg.py`: Canonical `3lectric6lass v1.2` 24-bit TrueColor palette (`#0D1419` root, `#111A20` panel, `#080D11` recess, `#15FFFF` active filament only).
- **`tui/app.py`**: Thin `prompt_toolkit` presentation layer (`ColorDepth.TRUE_COLOR`, `HSplit`/`VSplit` tabbed workbench, selectable recessed stdout console, `run_in_terminal()` `$EDITOR` handoff).
- **`tabs/`**: Standalone Modal runners (`modal_qwen4.py`, `modal_firered_edit.py`, `modal_kandinsky_imagesr.py`) + declarative `tab_data.toml` manifests. Every `modal_*.py` remains 100% runnable standalone via `modal run`.

## Cost & Offload Matrix

| Tab / Runner | Default GPU | Hourly Rate | Scale-to-Zero | Key Offload / Optimization |
| :--- | :--- | :--- | :--- | :--- |
| `llm/qwen4-abliterated` | `L4` | $0.80/hr | 20s | `-ot per_layer_token_embd=CPU`, `Q8_0` KV cache, `-fa on`, SSE streaming |
| `image-edit/firered-edit` | `L40S` | $1.99/hr | 20s | Step-0 `text_encoder` CPU offload (`te_on_gpu` guard), `HF_XET_HIGH_PERFORMANCE=1` |
| `upscale/kandinsky-sr` | `L4` | $0.80/hr | 20s | `L4`-first fallback, TF32, `snapshots` volume cache check |
| `ops/*` | `LOCAL` | $0.00/hr | n/a | Read-only `modal app list` / `volume list` / `profile current` |

## Quick Start (Arch Linux)

```zsh
# Optional for interactive 3lectric6lass TrueColor TUI (headless CLI needs zero deps):
sudo pacman -S python-prompt_toolkit

# Verify catalog & preconditions (stdlib only):
python3 4ndr0burst.py --list
python3 4ndr0burst.py --check
python3 -m unittest discover -s tests -v

# Launch unified TUI:
./4ndr0burst.py
```

## Keybindings

- `1`–`4` / `Tab` / `Shift+Tab`: Switch tab (`LLM`, `Image Edit`, `Upscale`, `Ops / Cost`)
- `m`: Cycle model within the active tab
- `j`/`k` or `Up`/`Down`: Select parameter
- `Space` / `Enter`: Toggle boolean, cycle enum, edit inline, or open `$EDITOR`
- `e` / `s` / `u`: `$EDITOR` user prompt / persisted system prompt / clear system prompt
- `n`: Rotate to next numbered chat session (`session_NNN.json`, never overwrites)
- `r` / `x` / `c` / `q`: Run / Cancel (`SIGTERM`) / Clear console / Quit

## Tuning & Troubleshooting: Qwen4 Large Files & Continuations

### Context Window & Parameter Sizing (2,000+ Line Files)

Qwen4-35B-A3B supports a **1,048,576-token (1M) native context window**. Its 3:1 Gated DeltaNet linear-attention to sparse-attention architecture keeps KV-cache growth low, and `4ndr0burst` already enables `q8_0` KV-cache quantization with CPU PLE offload so 64K–128K context fits cleanly on an L4.

Typical source code averages **10–15 tokens/line** (~20K–30K tokens for 2,000 lines). Because Workbench defaults (`Context Size = 65536`, `Max Tokens = 8192`) handle most large files out of the box; bump further for multi-turn or full-file rewrites:

| Parameter | Default | Recommended (2K+ lines) | Notes |
| --- | --- | --- | --- |
| **Context Size** | `65536` | `65536` (or `131072`) | Use `131072` for multi-turn refactors on the same file. |
| **Max Tokens** | `8192` | `8192` – `16384` (up to `32768`) | ~1,000 lines of output takes ~10K–15K tokens. |
| **Quantization** | default | `4bit` *(optional)* | Sharper precision on large code refactors (L4 or L40S). |

> **Tip:** For large-file edits, ask Qwen4 for a **unified diff** instead of a full-file rewrite. Keeping output under ~1,000 tokens avoids `Max Tokens` cutoffs altogether.

### Continuing Truncated Output (Hit `Max Tokens`)

In default **`chat` mode**, completed partial output is already stored in your active `Session File` and saved under `~/qwen4/outputs/`:

1. Stay on the same `Session File` (`Session Mode = chat`; do **not** press `[n]`).
2. Raise **`Max Tokens`** to `16384` or `32768` (keep `Context Size` at `65536`+).
3. Press **`[e]`** and send an anchored continuation prompt:
   ```text
   Continue verbatim starting on the exact next line after:
   <paste the last 2–3 lines printed>

   Do not repeat any prior code, do not summarize, and output only the remaining code to the end of the file.
   ```
4. Press **`[r]`** to run, then stitch the two saved `.md` outputs together in `nvim`.

### Recovering from a Timeout (`ERR`)

Failed/timed-out runs do **not** append to `session_001.json`. Press **`e`** in the console pane to open the output buffer in `nvim`, grab the last ~50 lines generated, paste that tail alongside the remainder of your source file, and instruct Qwen4 to continue from that exact line.
