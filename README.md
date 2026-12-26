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
  - `llm_workbench.py`: Declarative `presets.toml` loader, multi-file context packer, pre-flight token budget estimator, unified `git diff -u` extractor, `git apply --check --recount` verifier, anchored continuation builder, and warm-container status parser.
  - `runner.py`: Shared non-TTY async subprocess streamer (`stdin=DEVNULL`, `NO_COLOR=1`, `TERM=dumb`, ANSI stripping, USD cost parser, `SIGTERM -> SIGKILL` cancel).
  - `io_helpers.py`: `$EDITOR` prompt transport, persisted `system_prompt.txt`, `fzf` single & multi-select path pickers, Wayland/X11 clipboard yank, `lf`-style `$EDITOR` launch, atomic `.tmp + os.replace()` writes, and auto-incrementing `_001`/`_002` naming.
  - `theme_3lg.py`: Canonical `3lectric6lass v1.2` 24-bit TrueColor palette (`#0D1419` root, `#111A20` panel, `#080D11` recess, `#15FFFF` active filament only).
- **`tui/app.py`**: Thin `prompt_toolkit` presentation layer (`ColorDepth.TRUE_COLOR`, auto-expanding `HUD-ZOOM` console, `ConsoleLexer` cyan model output vs. dim Modal logs, live `● HOT` / `○ COLD` container badge, and `run_in_terminal()` `$EDITOR`/`fzf` handoffs).
- **`tabs/`**: Standalone Modal runners (`modal_qwen4.py`, `modal_firered_edit.py`, `modal_kandinsky_imagesr.py`), declarative `tab_data.toml` manifests, and `tabs/llm/presets.toml`. Every `modal_*.py` remains 100% runnable standalone via `modal run`.

## Cost & Offload Matrix

| Tab / Runner | Default GPU | Hourly Rate | Scale-to-Zero | Key Offload / Optimization |
| :--- | :--- | :--- | :--- | :--- |
| `llm/qwen4-abliterated` | `L4` | $0.80/hr | 20s | `-ot per_layer_token_embd=CPU`, `Q8_0` KV cache, `-fa on`, `.spawn()` + `modal.Queue.ephemeral()` streaming |
| `image-edit/firered-edit` | `L40S` | $1.99/hr | 20s | Step-0 `text_encoder` CPU offload (`te_on_gpu` guard), `HF_XET_HIGH_PERFORMANCE=1` |
| `upscale/kandinsky-sr` | `L4` | $0.80/hr | 20s | `L4`-first fallback, TF32, `snapshots` volume cache check |
| `ops/*` | `LOCAL` | $0.00/hr | n/a | Read-only `modal container list`, `billing summary/report`, `app list`, `volume list`, `profile current` |

## Quick Start (Arch Linux)

```zsh
# Optional for interactive 3lectric6lass TrueColor TUI (headless CLI needs zero deps):
sudo pacman -S python-prompt_toolkit fzf wl-clipboard

# Verify catalog & preconditions (stdlib only):
python3 4ndr0burst.py --list
python3 4ndr0burst.py --check
python3 -m unittest discover -s tests -v

# Launch unified TUI:
./4ndr0burst.py
```

## Keybindings

### Workbench
- `1`–`4` / `Tab` / `Shift+Tab`: Switch tab (`LLM`, `Image Edit`, `Upscale`, `Ops / Cost`)
- `m`: Cycle model within the active tab
- `↑`/`↓` *(or `j`/`k`)*: Select parameter (or select command on `Ops / Cost`)
- `Space` / `Enter`: Toggle boolean, cycle enum, launch `fzf` directly on `path`/`files` fields (or edit inline with `Tab` path completion and `Ctrl-F` `fzf`), or open `$EDITOR`
- `p`: Open `fzf` picker (`fzf --multi` with `Tab` multi-select on `Context Files`)
- `e` / `s` / `u`: `$EDITOR` user prompt (or selected text file) / persisted system prompt / clear system prompt
- `o`: Toggle `Session Mode` (`one-shot` ↔ `chat`) to drop prior history and save credits on preset runs
- `n`: Rotate to next numbered chat session (`session_NNN.json`, never overwrites)
- `t`: Load and view the active `Session File` transcript in the expanded console
- `C` *(Shift+C)*: Load anchored continuation prompt from the last saved LLM response, active session, or console tail after `ERR`
- `a`: Apply last verified `.patch` (`git apply --recount --ignore-whitespace`) and run optional `Verify Cmd`
- `z` / `f`: Toggle `HUD-ZOOM` expanded console / toggle console focus
- `PgUp` / `PgDn`: Scroll console from anywhere
- `r` / `x` / `c` / `q`: Run / Cancel (`SIGTERM`) / Clear console / Quit

### Live Console (Vim Navigation)
- `j` / `k` / arrows, `g` / `gg`, `G`: Scroll line-by-line, jump to top, jump to bottom
- `v` / `V`: Toggle character-wise or line-wise visual selection
- `y`: Yank visual selection or current line (stripping `> ` prefixes) to system clipboard (`wl-copy` / `xclip` / `xsel` / `pbcopy`)
- `e`: Compose a follow-up reply in `$EDITOR` on the LLM tab (or open last saved output / console scratch buffer in `$EDITOR` on other tabs)
- `O` *(Shift+O)*: Open last saved text output file (or live console scratch buffer) directly in `$EDITOR` (`nvim`)
- `r` / `C`: Send reply / load anchored continuation directly from the console
- `Esc` *(or `i`)*: Exit visual mode / return from console

## LLM Audit & Unified-Diff Workbench

1. **Choose a `Task Preset`** (defined in `tabs/llm/presets.toml`):
   - `general`: Raw abliterated Qwen4 (no extra system framing).
   - `audit-diff`: Security/bug audit + single fenced unified `git diff -u` (`a/<path>` / `b/<path>`) + verification command, never rewriting full files.
   - `review-only`: Read-only high-signal code review ranked by severity.
   - `refactor-diff`: Minimal surgical refactor returning only a unified `git diff -u`.
   - `vlm-prompt`: Visual prompt crafting for FireRed / Kandinsky / Flux.
   - `pr-summary`: Conventional commit message and concise PR notes.
   *(Preset system prompts are written to a private transport file and never overwrite your persisted `~/qwen4/system_prompt.txt`.)*
2. **Attach local files with `Context Files`**: Press **`[p]`** (or `Space`/`Enter`) to open `fzf --multi` (`Tab` marks multiple files, `Enter` confirms). Attached files are packed as `=== FILE: <relpath> ===` blocks with automatic Git repo root detection.
3. **Check the Pre-Flight Token Budget & Auto-Mitigation**: The Pre-Flight Inspector displays `TOK:~in+out/64K (pct%) +NF` plus a `GUARD:` breakdown when `OVER` or when a preset carries stale session history. Pressing **`[r]`** while `OVER` automatically bumps `Context Size` to the next fitting tier (and `GPU Tier` to `L40S` if `>262K` or `8bit` on a 24 GB GPU), while **`[o]`** toggles `one-shot` to drop prior turns and save credits.
4. **Optional `Verify Cmd`**: Auto-inferred from attached files (or set manually, e.g., `node --check <file>`, `python3 -m py_compile`, `npm run check`) to run automatically after patch application.
5. **Run (`[r]`) → Auto-Extract & Verify → Apply (`[a]`)**:
   - On completion in `audit-diff` or `refactor-diff`, `4ndr0burst` extracts the fenced `diff` block into a sibling `.patch` file and dry-runs `git apply --check --recount --ignore-whitespace` (`--recount` fixes LLM hunk line-count drift automatically, with fail-closed hunk re-anchoring and a `.raw.patch` backup if line numbers drifted).
   - When the HUD shows **`PATCH OK [a]=apply`**, press **`[a]`** to apply the patch in the target repo and trigger `Verify Cmd`.
6. **Warm/Cold Container Status**: The header bar polls `modal container list` asynchronously every 30s and displays `● HOT(N)` while a container is active or `○ COLD` once scaled to zero.

## Tuning & Troubleshooting: Qwen4 Large Files & Continuations

### Context Window & Parameter Sizing (2,000+ Line Files)

Qwen4-35B-A3B supports a **1,048,576-token (1M) native context window**. Its 3:1 Gated DeltaNet linear-attention to sparse-attention architecture keeps KV-cache growth low, and `4ndr0burst` already enables `q8_0` KV-cache quantization with CPU PLE offload so 64K–128K context fits cleanly on an L4.

Typical source code averages **10–15 tokens/line** (~20K–30K tokens for 2,000 lines). Workbench defaults (`Context Size = 65536`, `Max Tokens = 8192`) handle most large files out of the box; bump further for multi-turn or full-file rewrites:

| Parameter | Default | Recommended (2K+ lines) | Notes |
| --- | --- | --- | --- |
| **Context Size** | `65536` | `65536` (or `131072`) | Use `131072` for multi-turn refactors on the same file. |
| **Max Tokens** | `8192` | `8192` – `16384` (up to `32768`) | ~1,000 lines of output takes ~10K–15K tokens. |
| **Quantization** | `3bit` | `4bit` *(optional)* | Sharper precision on large code refactors (L4 or L40S). |

> **Tip:** Prefer `Task Preset = audit-diff` or `refactor-diff` for large-file edits. Keeping output under ~1,000 tokens avoids `Max Tokens` cutoffs altogether.

### Continuing Truncated Output (Hit `Max Tokens`)

In default **`chat` mode**, completed partial output is already stored in your active `Session File` and saved under `~/qwen4/outputs/`:

1. Stay on the same `Session File` (`Session Mode = chat`; do **not** press `[n]`).
2. Raise **`Max Tokens`** to `16384` or `32768` (keep `Context Size` at `65536`+).
3. Press **`[C]`** *(Shift+C)* to auto-load an anchored continuation prompt from the last 3 lines of the saved output (press `[e]` if you want to tweak it).
4. Press **`[r]`** to run, then stitch the two saved `.md` outputs together in `nvim`.

### Recovering from a Timeout (`ERR`)

Failed/timed-out runs do **not** append to `session_001.json`. Press **`[C]`** *(Shift+C)* to grab the tail directly from the live console buffer, or press **`O`** *(Shift+O)* in the console pane to open the output buffer in `nvim` and copy the last ~50 lines into your next prompt.
