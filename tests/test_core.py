"""Unit tests for 4ndr0burst core & TUI helpers (stdlib unittest, zero third-party deps)."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import importlib.util
import io
import json
import math
import os
import queue
import re
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from core.catalog import (
    GPU_HOURLY_USD,
    MODAL_BASELINE_OVERHEAD_HR,
    MODAL_CPU_USD_PER_CORE_HR,
    MODAL_MEM_USD_PER_GIB_HR,
    ParamSpec,
    RunnerEntry,
    build_command,
    check_preconditions,
    container_hourly_usd,
    initial_state_for_entry,
    load_catalog,
)
from core.io_helpers import (
    atomic_write_text,
    build_path_candidates_cmd,
    copy_to_clipboard,
    latest_or_new_session,
    next_numbered_path,
    resolve_editor_cmd,
    resolve_picker_root,
    write_transport_file,
)
from core.llm_workbench import (
    PatchCheckResult,
    PromptPreset,
    _resolve_diff_target,
    apply_verified_patch,
    auto_mitigate_llm_state,
    build_continuation_prompt,
    compose_llm_payload,
    estimate_preflight_tokens,
    extract_unified_diff,
    find_latest_session,
    format_compact_cmd_preview,
    infer_verify_command,
    load_presets,
    pack_context_files,
    parse_context_overflow,
    parse_context_paths,
    parse_warm_containers,
    reanchor_unified_diff,
    render_session_transcript,
    validate_llm_dispatch_inputs,
    verify_and_save_patch,
)
from core.runner import (
    ASSISTANT_STREAM_PREFIX,
    AsyncProcessRunner,
    StreamLine,
    build_clean_env,
    extract_cost_usd,
    parse_stream_line,
    strip_ansi,
)
from core.theme_3lg import (
    BRAND_GLYPH,
    SPEC_VERSION,
    TOKENS,
    WORDMARK,
    build_fzf_color_arg,
    build_prompt_toolkit_style_dict,
)
from tui.app import (
    APP_VERSION,
    AUTO_COLLAPSE_COLS,
    active_nav_category,
    build_active_state_tokens,
    build_console_footer_tokens,
    build_hud_strip_tokens,
    build_llm_actions_tokens,
    build_workbench_footer_tokens,
    classify_console_line,
    detect_stage,
    estimate_live_cost_usd,
    extract_logical_yank_text,
    extract_saved_artifact,
    format_abbreviated_exec_line,
    format_saved_path,
    format_stopwatch_phases,
    normalize_console_tag,
    record_exec_debug_log,
    resolve_frame_styles,
    resolve_warm_status,
    scrollbar_arrow_visibility,
    should_show_navigation,
    truncate_with_ellipsis,
    unwrap_selected_display_text,
    validate_entry_dispatch_inputs,
    validate_numeric_param,
    wrap_console_line,
)

ROOT = Path(__file__).resolve().parent.parent


class TestTheme3lectric6lass(unittest.TestCase):
    def test_canonical_v12_hex_tokens(self) -> None:
        self.assertEqual(SPEC_VERSION, "1.2")
        self.assertEqual(BRAND_GLYPH, "Ψ")
        self.assertEqual(TOKENS["metal950"], "#080D11")
        self.assertEqual(TOKENS["metal900"], "#0D1419")
        self.assertEqual(TOKENS["metal850"], "#111A20")
        self.assertEqual(TOKENS["metal700"], "#26343B")
        self.assertEqual(TOKENS["inactiveGroove"], "#202B31")
        self.assertEqual(TOKENS["accentEmitter"], "#15FFFF")
        self.assertEqual(TOKENS["danger"], "#E32655")
        self.assertEqual(TOKENS["warning"], "#C58B43")
        self.assertEqual(TOKENS["success"], "#78B99A")

    def test_one_active_item_style_separation(self) -> None:
        style = build_prompt_toolkit_style_dict()
        # Inactive tabs and borders must never carry the cyan emitter
        self.assertNotIn("#15FFFF", style["tab.inactive"])
        self.assertNotIn("#15FFFF", style["frame.border"])
        self.assertNotIn("#15FFFF", style["badge.cold"])
        # Active filament and live model output carry the exact #15FFFF emitter
        self.assertIn("#15FFFF", style["tab.filament"])
        self.assertIn("#15FFFF", style["item.cursor"])
        self.assertIn("#15FFFF", style["console.model"])
        self.assertIn("#15FFFF", style["header.stage"])
        self.assertIn("#15FFFF", style["completion-menu.completion.current"])
        self.assertIn("#00666B", style["selected"])
        # Preset description must be visually distinct from the #15FFFF active preset name
        self.assertNotIn("#15FFFF", style["preset.desc"])
        self.assertIn("italic", style["preset.desc"])
        self.assertIn("#9AA7AC", style["preset.desc"])
        self.assertIn("#00666B", style["preset.desc.rail"])
        self.assertIn("#00666B", style["trace.rail"])
        self.assertIn("#00666B", style["trace.leader"])
        self.assertIn("#15FFFF", style["nav.header.active"])
        self.assertIn("italic", style["param.desc"])
        self.assertEqual(active_nav_category("llm", True, "preset"), "presets")
        self.assertEqual(active_nav_category("llm", True, "gpu"), "models")
        self.assertEqual(active_nav_category("ops", False, None, entry_count=1), "tabs")
        self.assertEqual(active_nav_category("ops", False, None, entry_count=6), "models")
        # Tab- & state-aware footer checks
        llm_idle = "".join(t for _, t in build_workbench_footer_tokens("llm", True))
        self.assertIn("new chat", llm_idle)
        self.assertIn("one-shot", llm_idle)
        self.assertNotIn("j/k", llm_idle)
        self.assertNotIn("apply patch", llm_idle)
        self.assertNotIn("continue", llm_idle)
        llm_post = "".join(t for _, t in build_workbench_footer_tokens("llm", True, has_llm_output=True, has_verified_patch=True))
        self.assertIn("continue", llm_post)
        self.assertIn("apply patch", llm_post)
        ops_bar = "".join(t for _, t in build_workbench_footer_tokens("ops", False))
        self.assertIn("select op", ops_bar)
        self.assertNotIn("new chat", ops_bar)
        img_bar = "".join(t for _, t in build_workbench_footer_tokens("image-edit", True))
        self.assertNotIn("new chat", img_bar)
        self.assertNotIn("one-shot", img_bar)


class TestCatalog(unittest.TestCase):
    def test_load_catalog_all_tabs(self) -> None:
        tabs = load_catalog(ROOT / "tabs")
        self.assertEqual([t.tab_id for t in tabs], ["llm", "image-edit", "upscale", "ops"])
        total_entries = sum(len(t.entries) for t in tabs)
        self.assertGreaterEqual(total_entries, 6)

    def test_qwen4_command_builder_chat_vs_oneshot(self) -> None:
        tabs = load_catalog(ROOT / "tabs")
        qwen = tabs[0].entries[0]
        st = initial_state_for_entry(qwen)
        st["prompt"] = "Explain Gated DeltaNet."
        st["chat_mode"] = "chat"
        cmd_chat, env_chat = build_command(qwen, st, materialize_files=False)
        self.assertEqual(env_chat.get("MODAL_GPU"), "L4")
        self.assertIn("--prompt-file", cmd_chat)
        self.assertIn("--session-file", cmd_chat)

        st["chat_mode"] = "one-shot"
        cmd_once, _ = build_command(qwen, st, materialize_files=False)
        self.assertNotIn("--session-file", cmd_once)

    def test_image_edit_and_upscale_params_match_worker_contracts(self) -> None:
        tabs = load_catalog(ROOT / "tabs")
        by_id = {t.tab_id: t for t in tabs}
        firered = by_id["image-edit"].entries[0]
        fr_params = {p.name: p for p in firered.params}
        self.assertEqual(fr_params["style"].default, "none")
        self.assertEqual(fr_params["style"].choices, ("none", "anything2real"))
        self.assertEqual(fr_params["steps"].default, 4)

        kand = by_id["upscale"].entries[0]
        kd_params = {p.name: p for p in kand.params}
        self.assertIn("0-8", kd_params["creativity"].help_text)
        self.assertTrue(0 <= int(kd_params["creativity"].default) <= 8)
        self.assertEqual(kd_params["scale"].choices, ("1", "2", "4"))


class TestIOHelpers(unittest.TestCase):
    def test_atomic_write_and_numbered_path_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p1 = next_numbered_path(d, "session", ".json")
            self.assertEqual(p1.name, "session_001.json")
            atomic_write_text(p1, '{"turns": []}\n')
            p2 = next_numbered_path(d, "session", ".json")
            self.assertEqual(p2.name, "session_002.json")
            self.assertEqual(p1.read_text(encoding="utf-8"), '{"turns": []}\n')

    def test_picker_root_and_candidates_cmd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            sample = d / "photo.png"
            sample.write_bytes(b"png")
            self.assertEqual(resolve_picker_root(str(d)), d)
            self.assertEqual(resolve_picker_root(str(sample)), d)
            self.assertEqual(resolve_picker_root(""), Path.home())

            cmd_all = build_path_candidates_cmd(d, dirs_only=False)
            cmd_dirs = build_path_candidates_cmd(d, dirs_only=True)
            self.assertIn(str(d), cmd_all)
            self.assertIn(str(d), cmd_dirs)
            self.assertTrue(("-type" in cmd_dirs and "d" in cmd_dirs) or ("--type" in cmd_dirs and "d" in cmd_dirs))


class TestRunner(unittest.TestCase):
    def test_clean_env_sets_wide_columns(self) -> None:
        env = build_clean_env()
        self.assertGreaterEqual(int(env["COLUMNS"]), 100)

    def test_ansi_strip_and_cost_parse(self) -> None:
        raw = "\x1b[36m[Qwen4] done 4.2s | est cost $0.0009\x1b[0m\r\n"
        clean = strip_ansi(raw)
        self.assertEqual(clean, "[Qwen4] done 4.2s | est cost $0.0009")
        self.assertAlmostEqual(extract_cost_usd(clean) or 0.0, 0.0009, places=6)

    def test_async_runner_streams_lines(self) -> None:
        runner = AsyncProcessRunner()
        lines: list[str] = []

        async def _go() -> int:
            res = await runner.run(
                ["python3", "-c", "print('hello'); print('est cost $0.0012')"],
                on_line=lines.append,
                timeout_s=10.0,
            )
            self.assertAlmostEqual(res.last_cost_usd or 0.0, 0.0012, places=6)
            return res.returncode

        rc = asyncio.run(_go())
        self.assertEqual(rc, 0)
        self.assertEqual(lines, ["hello", "est cost $0.0012"])


class TestConsoleHUD(unittest.TestCase):
    def test_classify_console_line_model_cyan_vs_modal_dim(self) -> None:
        self.assertEqual(classify_console_line("> Hello World"), "class:console.model")
        self.assertEqual(classify_console_line("Stopping app - local entrypoint completed."), "class:console.dim")
        self.assertEqual(classify_console_line("✓ App completed. View run at"), "class:console.dim")
        self.assertEqual(
            classify_console_line("[1/1] OK: echo_Hello_World_qwen4_3bit_001.md (3bit | 12 tok)"),
            "class:console.ok",
        )
        self.assertEqual(classify_console_line("[SAVED] Output written to: /tmp/out.md"), "class:console.ok")
        self.assertEqual(classify_console_line("[1/1] FAIL: timeout"), "class:console.err")
        self.assertEqual(classify_console_line("[WARN] Job already running."), "class:console.warn")

    def test_detect_stage_and_saved_artifact_extraction(self) -> None:
        stage = "DISPATCHING"
        stage = detect_stage("Initialized. View run at https://modal.com/...", stage)
        self.assertEqual(stage, "BOOTING WORKER")
        stage = detect_stage("[worker] Starting llama-server on NVIDIA L4...", stage)
        self.assertEqual(stage, "LOADING MODEL")
        stage = detect_stage("[worker] llama-server ready.", stage)
        self.assertEqual(stage, "MODEL READY")
        stage = detect_stage("> Hello World", stage)
        self.assertEqual(stage, "STREAMING")

        saved_file, saved_dir = "", ""
        ok_line = "[1/1] OK: echo_Hello_World_qwen4_3bit_001.md (3bit | 12 tok | 0.8s)"
        stage = detect_stage(ok_line, stage)
        self.assertEqual(stage, "SAVED")
        saved_file, saved_dir = extract_saved_artifact(ok_line, saved_file, saved_dir)
        fin_line = "Finished: 1 saved, 0 failed | inference compute: ~$0.0002 -> /home/andro/qwen4/outputs"
        saved_file, saved_dir = extract_saved_artifact(fin_line, saved_file, saved_dir)
        self.assertEqual(
            format_saved_path(saved_file, saved_dir),
            "/home/andro/qwen4/outputs/echo_Hello_World_qwen4_3bit_001.md",
        )
        stage = detect_stage("Stopping app - local entrypoint completed.", stage)
        self.assertEqual(stage, "FINISHING")


class TestLLMWorkbench(unittest.TestCase):
    def test_presets_load_and_compose_audit_diff(self) -> None:
        presets = load_presets(ROOT / "tabs" / "llm" / "presets.toml")
        self.assertIn("audit-diff", presets)
        self.assertTrue(presets["audit-diff"].expects_diff)
        self.assertFalse(presets["general"].expects_diff)

        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "sample.py"
            f.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            st = {
                "preset": "audit-diff",
                "context_files": str(f),
                "prompt": "Check for edge cases.",
                "system": "",
                "chat_mode": "one-shot",
                "ctx_size": 65536,
            }
            prompt, sys_txt, fcount, _ = compose_llm_payload(st, presets)
            self.assertEqual(fcount, 1)
            self.assertIn("=== FILE:", prompt)
            self.assertIn("def add(a, b):", prompt)
            self.assertIn("unified git diff", sys_txt.lower())

            est = estimate_preflight_tokens(st, presets)
            self.assertGreater(est.input_tokens, 20)
            self.assertEqual(est.file_count, 1)
            self.assertEqual(est.status, "OK")

            st_small = dict(st, ctx_size=10)
            est_over = estimate_preflight_tokens(st_small, presets)
            self.assertEqual(est_over.status, "OVER")

    def test_extract_and_verify_patch_with_git_apply_recount(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            target = repo / "app.py"
            target.write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")

            # Deliberately wrong hunk line counts (@@ -1,99 +1,99 @@) to prove --recount recovers
            md = repo / "out_001.md"
            md.write_text(
                "# Response\n\n```diff\n"
                "--- a/app.py\n"
                "+++ b/app.py\n"
                "@@ -1,99 +1,99 @@\n"
                " a = 1\n"
                "-b = 2\n"
                "+b = 42\n"
                " c = 3\n"
                "```\n",
                encoding="utf-8",
            )
            extracted = extract_unified_diff(md.read_text(encoding="utf-8"))
            self.assertIn("+b = 42", extracted)

            res = verify_and_save_patch(md, repo_root=repo)
            self.assertTrue(res.ok, res.detail)
            self.assertIsNotNone(res.patch_path)
            assert res.patch_path is not None
            self.assertTrue(res.patch_path.is_file())

            applied, msg = apply_verified_patch(res)
            self.assertTrue(applied, msg)
            self.assertIn("b = 42", target.read_text(encoding="utf-8"))

    def test_continuation_prompt_and_warm_container_parser(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            md = Path(td) / "run_001.md"
            md.write_text(
                "# Prompt\n\nhi\n\n## Response (3bit | 10 tok)\n\nline1\nline2\nline3\nline4\n",
                encoding="utf-8",
            )
            cont = build_continuation_prompt(md)
            self.assertIn("line2\nline3\nline4", cont)
            self.assertIn("Continue verbatim", cont)

        sample_table = (
            "│ ta-01MAKPTFJYZ3GV8ASXRQ7FE6XR │ ap-euU0lfO0eb0ZbPxybJnvk0 │ kandinsky-imagesr-2-0 │ 2026-12-24 03:41 CST │\n"
        )
        cnt, apps = parse_warm_containers(sample_table)
        self.assertEqual(cnt, 1)
        self.assertEqual(apps, ["kandinsky-imagesr-2-0"])
        self.assertEqual(parse_warm_containers("No active containers"), (0, []))

    def test_auto_mitigate_and_compact_cmd_preview(self) -> None:
        presets = load_presets(ROOT / "tabs" / "llm" / "presets.toml")
        for pid, p in presets.items():
            self.assertTrue(p.summary, f"preset {pid} missing summary")

        with tempfile.TemporaryDirectory() as td:
            big_file = Path(td) / "big.js"
            big_file.write_text("x" * 320_000, encoding="utf-8")  # ~80K tokens
            sess = Path(td) / "session_001.json"
            sess.write_text(json.dumps([{"role": "user", "content": "y" * 240_000}]), encoding="utf-8")  # ~60K tokens

            st = {
                "gpu": "L4",
                "preset": "review-only",
                "context_files": str(big_file),
                "prompt": "",
                "system": "",
                "chat_mode": "chat",
                "session_file": str(sess),
                "ctx_size": 65536,
                "max_tokens": 8192,
            }
            est = estimate_preflight_tokens(st, presets)
            self.assertEqual(est.status, "OVER")
            self.assertTrue(est.session_bloat_warn)
            self.assertEqual(est.recommended_ctx, 262144)
            self.assertIsNone(est.recommended_gpu)

            actions = auto_mitigate_llm_state(st, presets)
            self.assertEqual(st["ctx_size"], 262144)
            self.assertTrue(any("[AUTO-FIX]" in a for a in actions))
            self.assertTrue(any("[CREDIT-TIP]" in a for a in actions))

            # >262K tokens on L4 should auto-bump GPU to L40S
            st_huge = dict(st, ctx_size=65536, gpu="L4")
            big_file.write_text("x" * 1_100_000, encoding="utf-8")
            actions_huge = auto_mitigate_llm_state(st_huge, presets)
            self.assertEqual(st_huge["gpu"], "L40S")
            self.assertTrue(any("L40S" in a for a in actions_huge))

        preview = format_compact_cmd_preview(
            ["modal", "run", "/home/git/clone/4ndr0666/4ndr0burst/tabs/llm/modal_qwen4.py", "--session-file", "/home/andro/qwen4/sessions/session_001.json"],
            {"MODAL_GPU": "L4"},
        )
        self.assertIn("modal_qwen4.py", preview)
        self.assertNotIn("/home/git/clone/4ndr0666", preview)
        self.assertIn("session_001.json", preview)

    def test_validate_llm_dispatch_inputs_and_timeout_guards(self) -> None:
        presets = load_presets(ROOT / "tabs" / "llm" / "presets.toml")

        # 1. Task presets block empty prompt + empty context_files
        for pid in ("audit-diff", "review-only", "refactor-diff", "pr-summary"):
            ok, msg = validate_llm_dispatch_inputs({"preset": pid, "prompt": "", "context_files": ""}, presets)
            self.assertFalse(ok)
            self.assertIn("[WARN]", msg)
            self.assertIn("Space/Enter", msg)

        # 2. General also blocks completely empty dispatch
        ok_gen, msg_gen = validate_llm_dispatch_inputs({"preset": "general", "prompt": "   ", "context_files": ""}, presets)
        self.assertFalse(ok_gen)
        self.assertIn("[WARN]", msg_gen)

        # 3. Missing attached context file is rejected explicitly (Zero Silent Drops)
        ok_miss, msg_miss = validate_llm_dispatch_inputs(
            {"preset": "audit-diff", "prompt": "check", "context_files": "/tmp/definitely_missing_4ndr0_file.py"},
            presets,
        )
        self.assertFalse(ok_miss)
        self.assertIn("not found", msg_miss)

        # 4. Valid file or valid prompt passes
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "ok.py"
            f.write_text("print(1)\n", encoding="utf-8")
            ok_file, msg_file = validate_llm_dispatch_inputs(
                {"preset": "audit-diff", "prompt": "", "context_files": str(f)},
                presets,
            )
            self.assertTrue(ok_file, msg_file)

            ok_prompt, msg_prompt = validate_llm_dispatch_inputs(
                {"preset": "vlm-prompt", "prompt": "cyberpunk rain", "context_files": ""},
                presets,
            )
            self.assertTrue(ok_prompt, msg_prompt)

            # 5. git apply --check / apply timeouts fail closed cleanly
            md = Path(td) / "out.md"
            md.write_text("```diff\n--- a/ok.py\n+++ b/ok.py\n@@ -1 +1 @@\n-print(1)\n+print(2)\n```\n", encoding="utf-8")
            with mock.patch("core.llm_workbench.subprocess.run", side_effect=subprocess.TimeoutExpired("git", 30)):
                res = verify_and_save_patch(md, repo_root=Path(td))
                self.assertFalse(res.ok)
                self.assertIn("timed out", res.detail)

                applied, amsg = apply_verified_patch(
                    PatchCheckResult(True, res.patch_path, Path(td), "git apply", "ok")
                )
                self.assertFalse(applied)
                self.assertIn("timed out", amsg)

        # 6. Preset summaries wrap cleanly in 23-col left rail without orphan '-u' line
        for pid in ("audit-diff", "refactor-diff"):
            lines = textwrap.wrap(presets[pid].summary, width=23)
            self.assertFalse(any(ln.strip().startswith("-u") for ln in lines), f"orphan -u in {pid}: {lines}")


class TestCrossLayerContracts(unittest.TestCase):
    def test_all_toml_flags_match_modal_worker_main_signatures(self) -> None:
        tabs = load_catalog(ROOT / "tabs")
        for t in tabs:
            for e in t.entries:
                if e.kind != "modal":
                    continue
                self.assertIsNotNone(e.script)
                assert e.script is not None
                for g in (e.default_gpu, *e.gpu_choices):
                    self.assertIn(g, GPU_HOURLY_USD)
                tree = ast.parse(e.script.read_text(encoding="utf-8"))
                main_args: set[str] = set()
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef) and node.name == "main":
                        main_args = {a.arg.replace("_", "-") for a in node.args.args}
                for p in e.params:
                    if p.flag:
                        self.assertIn(p.flag.lstrip("-"), main_args, f"{t.tab_id}/{e.entry_id} flag {p.flag} not in main()")
                    if p.kind == "choice" and p.choices:
                        self.assertIn(str(p.default), p.choices)

    def test_all_tui_style_classes_defined_in_theme(self) -> None:
        style_keys = set(build_prompt_toolkit_style_dict().keys())
        app_src = (ROOT / "tui" / "app.py").read_text(encoding="utf-8")
        used = set(re.findall(r"class:([a-zA-Z0-9._-]+)", app_src))
        self.assertEqual(used - style_keys, set())
        ptk_builtins = {
            "",
            "completion-menu",
            "completion-menu.completion",
            "completion-menu.completion.current",
            "completion-menu.meta.completion",
            "completion-menu.meta.completion.current",
            "scrollbar.background",
            "scrollbar.button",
            "selected",
        }
        self.assertEqual((style_keys - ptk_builtins) - used, set())

    def test_non_llm_dispatch_guards_and_numeric_bounds(self) -> None:
        tabs = load_catalog(ROOT / "tabs")
        by_id = {t.tab_id: t for t in tabs}
        for tid in ("image-edit", "upscale"):
            entry = by_id[tid].entries[0]
            st = initial_state_for_entry(entry)
            ok, msg = validate_entry_dispatch_inputs(entry, st, {})
            self.assertFalse(ok)
            self.assertIn("[WARN]", msg)
            st["input_path"] = "/tmp/nonexistent_4ndr0_input_path.png"
            ok_miss, msg_miss = validate_entry_dispatch_inputs(entry, st, {})
            self.assertFalse(ok_miss)
            self.assertIn("not found", msg_miss)
            with tempfile.TemporaryDirectory() as td:
                st["input_path"] = td
                ok_dir, _ = validate_entry_dispatch_inputs(entry, st, {})
                self.assertTrue(ok_dir)

        self.assertTrue(validate_numeric_param("creativity", 4)[0])
        self.assertFalse(validate_numeric_param("creativity", 9)[0])
        self.assertTrue(validate_numeric_param("steps", 4)[0])
        self.assertFalse(validate_numeric_param("steps", 0)[0])
        self.assertFalse(validate_numeric_param("temperature", -0.1)[0])
        self.assertTrue(validate_numeric_param("seed", -1)[0])
        self.assertFalse(validate_numeric_param("seed", -2)[0])

    def test_auto_verify_cmd_non_git_unicode_patch_and_bloat_delta(self) -> None:
        # 1. Non-git directory with spaces + Unicode Ψ filename (real-world ~/qwen4/inputs case)
        with tempfile.TemporaryDirectory() as td:
            plain_dir = Path(td) / "inputs"
            plain_dir.mkdir()
            js_file = plain_dir / "4ndr0tools - LinkMasterΨ.user.js"
            js_file.write_text("const a = 1;\nconst b = 2;\nconst c = 3;\n", encoding="utf-8")

            # Auto-inferred Verify Cmd must quote spaces properly
            vcmd = infer_verify_command(str(js_file))
            self.assertIn("node --check", vcmd)
            self.assertIn("4ndr0tools - LinkMasterΨ.user.js", vcmd)

            presets = load_presets(ROOT / "tabs" / "llm" / "presets.toml")
            st = {
                "preset": "refactor-diff",
                "context_files": str(js_file),
                "prompt": "Fix b",
                "system": "",
                "chat_mode": "one-shot",
                "ctx_size": 65536,
            }
            eff_prompt, _, fcount, base_dir = compose_llm_payload(st, presets)
            self.assertEqual(fcount, 1)
            self.assertEqual(base_dir, plain_dir.resolve())
            self.assertIn("=== FILE: 4ndr0tools - LinkMasterΨ.user.js ===", eff_prompt)

            md = plain_dir / "out_001.md"
            md.write_text(
                "```diff\n"
                "--- a/4ndr0tools - LinkMasterΨ.user.js\n"
                "+++ b/4ndr0tools - LinkMasterΨ.user.js\n"
                "@@ -1,3 +1,3 @@\n"
                " const a = 1;\n"
                "-const b = 2;\n"
                "+const b = 42;\n"
                " const c = 3;\n"
                "```\n",
                encoding="utf-8",
            )
            pcheck = verify_and_save_patch(md, repo_root=base_dir)
            self.assertTrue(pcheck.ok, pcheck.detail)
            applied, amsg = apply_verified_patch(pcheck)
            self.assertTrue(applied, amsg)
            self.assertIn("const b = 42;", js_file.read_text(encoding="utf-8"))

            # 2. Session-bloat plain-English warning + exact ctx delta (256K vs 128K)
            big_js = plain_dir / "big.js"
            big_js.write_text("x" * 320_000, encoding="utf-8")  # ~80K tok
            sess = plain_dir / "session_001.json"
            sess.write_text(json.dumps([{"role": "user", "content": "y" * 240_000}]), encoding="utf-8")  # ~60K tok
            st_bloat = {
                "gpu": "L4",
                "preset": "refactor-diff",
                "context_files": str(big_js),
                "prompt": "refactor",
                "system": "",
                "chat_mode": "chat",
                "session_file": str(sess),
                "ctx_size": 65536,
                "max_tokens": 8192,
            }
            est = estimate_preflight_tokens(st_bloat, presets)
            self.assertTrue(est.session_bloat_warn)
            self.assertEqual(est.recommended_ctx, 262144)
            self.assertEqual(est.recommended_ctx_without_session, 131072)
            self.assertIn("WASTE:", est.mitigation_summary)
            self.assertIn("256K vs 128K", est.mitigation_summary)
            self.assertIn("new chat", est.mitigation_summary)

    def test_reanchor_drifted_llm_diff_and_fail_closed_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            plain_dir = Path(td) / "inputs"
            plain_dir.mkdir()
            js_file = plain_dir / "4ndr0tools - LinkMasterΨ.user.js"

            # Build a 460-line file with a real function around L435
            lines = [f"// filler line {i}" for i in range(1, 431)]
            lines.extend([
                "function parseTargetUrl(rawUrl) {",
                "    const trimmed = rawUrl.trim();",
                "    if (!trimmed) return null;",
                "    return trimmed.replace('http://', 'https://');",
                "}",
            ])
            lines.extend([f"// tail filler {i}" for i in range(436, 461)])
            js_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

            # 1. LLM guesses L409 (off by 22 lines), drifts 1 outer context line, omits subdir, uses octal Unicode
            drifted_md = plain_dir / "out_drifted.md"
            drifted_md.write_text(
                "```diff\n"
                '--- "a/inputs/4ndr0tools - LinkMaster\\316\\250.user.js"\n'
                '+++ "b/inputs/4ndr0tools - LinkMaster\\316\\250.user.js"\n'
                "@@ -409,5 +409,5 @@\n"
                " // hallucinated outer context line\n"
                "   const trimmed = rawUrl.trim();\n"
                "-  if (!trimmed) return null;\n"
                "+    if (!trimmed || trimmed.length > 2048) return null;\n"
                "   return trimmed.replace('http://', 'https://');\n"
                " // another drifted outer line\n"
                "```\n",
                encoding="utf-8",
            )
            pcheck = verify_and_save_patch(drifted_md, repo_root=plain_dir)
            self.assertTrue(pcheck.ok, pcheck.detail)
            self.assertIn("auto-reanchored 1 hunk(s)", pcheck.detail)
            self.assertTrue(drifted_md.with_suffix(".raw.patch").is_file())
            applied, amsg = apply_verified_patch(pcheck)
            self.assertTrue(applied, amsg)
            self.assertIn("trimmed.length > 2048", js_file.read_text(encoding="utf-8"))

            # 2. Genuinely hallucinated target lines must FAIL CLOSED with exact hunk diagnostic
            bad_md = plain_dir / "out_bad.md"
            bad_md.write_text(
                "```diff\n"
                "--- a/4ndr0tools - LinkMasterΨ.user.js\n"
                "+++ b/4ndr0tools - LinkMasterΨ.user.js\n"
                "@@ -409,3 +409,3 @@\n"
                " const totallyNonexistent = true;\n"
                "-doesNotExistAnywhere();\n"
                "+fixedCall();\n"
                " return false;\n"
                "```\n",
                encoding="utf-8",
            )
            bad_check = verify_and_save_patch(bad_md, repo_root=plain_dir)
            self.assertFalse(bad_check.ok)
            self.assertIn("Hunk #1 (claimed L409)", bad_check.detail)

            # 3. Ambiguous duplicate occurrences equidistant from claimed line must FAIL CLOSED
            dup_file = plain_dir / "dup.js"
            dup_file.write_text(
                "const a = 1;\n"
                + ("// sep\n" * 100)
                + "const x = 1;\n"
                + ("// sep\n" * 100)
                + "const x = 1;\n",
                encoding="utf-8",
            )
            ambig_diff = (
                "--- a/dup.js\n"
                "+++ b/dup.js\n"
                "@@ -151,1 +151,1 @@\n"
                "-const x = 1;\n"
                "+const x = 2;\n"
            )
            re_out, _, note = reanchor_unified_diff(ambig_diff, plain_dir)
            self.assertIsNone(re_out)
            self.assertIn("not found or ambiguous", note)

    def test_chat_turn2_reply_composition_and_console_tags(self) -> None:
        presets = load_presets(ROOT / "tabs" / "llm" / "presets.toml")
        st_turn2 = {
            "preset": "refactor-diff",
            "context_files": "",
            "prompt": "Now also check error handling in parseTargetUrl.",
            "system": "",
            "chat_mode": "chat",
        }
        eff_prompt, _, fcount, _ = compose_llm_payload(st_turn2, presets)
        self.assertEqual(fcount, 0)
        self.assertEqual(eff_prompt, "Now also check error handling in parseTargetUrl.")
        self.assertEqual(classify_console_line("[CHAT] Turn saved to session_001.json."), "class:console.ok")
        self.assertEqual(classify_console_line("[REPLY] Draft ready (42 chars) — press [r] to send."), "class:console.ok")

    def test_code_density_token_estimate_and_overflow_parser(self) -> None:
        presets = load_presets(ROOT / "tabs" / "llm" / "presets.toml")
        with tempfile.TemporaryDirectory() as td:
            # 180KB code session (~60K real tokens at 3.0 chars/tok, vs 45K at old //4)
            # With 8192 max_tokens + 2048 headroom, must auto-bump 65536 -> 131072 BEFORE dispatch
            sess = Path(td) / "session_001.json"
            sess.write_text(
                json.dumps([
                    {"role": "user", "content": "a" * 165_000},
                    {"role": "assistant", "content": "b" * 15_000},
                ]),
                encoding="utf-8",
            )
            st = {
                "gpu": "L4",
                "preset": "general",
                "context_files": "",
                "prompt": "Continue verbatim.",
                "system": "",
                "chat_mode": "chat",
                "session_file": str(sess),
                "ctx_size": 65536,
                "max_tokens": 8192,
            }
            est = estimate_preflight_tokens(st, presets)
            self.assertEqual(est.status, "OVER")
            self.assertEqual(est.recommended_ctx, 131072)
            auto_mitigate_llm_state(st, presets)
            self.assertEqual(st["ctx_size"], 131072)

        err_line = (
            '[1/1] FAIL: llama-server HTTP 400: {"error":{"code":400,'
            '"type":"exceed_context_size_error","n_prompt_tokens":65602,"n_ctx":65536}}'
        )
        self.assertEqual(parse_context_overflow(err_line), (65602, 65536))
        self.assertIsNone(parse_context_overflow("normal console line"))

    def test_session_resume_transcript_and_continuation_after_restart(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td)
            s1 = sdir / "session_001.json"
            s2 = sdir / "session_002.json"
            s1.write_text(json.dumps([{"role": "user", "content": "old"}]), encoding="utf-8")
            s2.write_text(
                json.dumps([
                    {
                        "role": "user",
                        "content": "Review this:\n\n=== FILE: big.user.js ===\n" + ("const x = 1;\n" * 500) + "=== END FILE: big.user.js ===",
                    },
                    {
                        "role": "assistant",
                        "content": "Finding 1: ok\nFinding 2: guard url\nconst safe = true;",
                    },
                ]),
                encoding="utf-8",
            )
            now = time.time()
            os.utime(s1, (now - 60, now - 60))
            os.utime(s2, (now, now))

            self.assertEqual(find_latest_session(sdir), s2)
            rendered, count = render_session_transcript(s2)
            self.assertEqual(count, 2)
            self.assertIn("SESSION TRANSCRIPT: session_002.json", rendered)
            self.assertIn("[attached file: big.user.js", rendered)
            self.assertIn("> const safe = true;", rendered)

            cont = build_continuation_prompt(None, console_text="", session_path=s2)
            self.assertIn("const safe = true;", cont)


def _load_cli_module() -> types.ModuleType:
    """Import 4ndr0burst.py cleanly by file path (filename begins with a digit)."""
    spec = importlib.util.spec_from_file_location("andr0burst_cli", ROOT / "4ndr0burst.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_mock_modal_module() -> types.ModuleType:
    """Construct a minimal pure-stdlib mock for modal so tabs/*/modal_*.py can be tested offline."""
    mod = types.ModuleType("modal")

    class _ImageStub:
        def __getattr__(self, _name: str) -> Any:
            return lambda *_args, **_kwargs: self

    class _AppStub:
        def __init__(self, name: str) -> None:
            self.name = name
            self.last_cls_kwargs: dict[str, Any] = {}

        def cls(self, **kwargs: Any) -> Any:
            if not kwargs.get("gpu"):
                raise ValueError(f"Invalid empty gpu spec: {kwargs!r}")
            self.last_cls_kwargs = kwargs
            return lambda cls_obj: cls_obj

        def local_entrypoint(self) -> Any:
            return lambda fn: fn

    class _VolumeStub:
        @staticmethod
        def from_name(*_args: Any, **_kwargs: Any) -> _VolumeStub:
            return _VolumeStub()

        def reload(self) -> None:
            return None

        def commit(self) -> None:
            return None

    class _SecretStub:
        @staticmethod
        def from_dict(data: dict[str, str]) -> dict[str, str]:
            return dict(data)

    class _QueueStub:
        def __init__(self) -> None:
            self.items: list[Any] = []

        def put(self, item: Any) -> None:
            self.items.append(item)

        def get(self, timeout: float = 0.0) -> Any:
            _ = timeout
            if not self.items:
                raise queue.Empty
            return self.items.pop(0)

        @staticmethod
        @contextlib.contextmanager
        def ephemeral() -> Any:
            yield _QueueStub()

    mod_any = cast_any(mod)
    mod_any.App = _AppStub
    mod_any.Volume = _VolumeStub
    mod_any.Secret = _SecretStub
    mod_any.Queue = _QueueStub
    mod_any.Image = types.SimpleNamespace(
        from_registry=lambda *_a, **_kw: _ImageStub(),
        debian_slim=lambda *_a, **_kw: _ImageStub(),
    )
    mod_any.parameter = lambda default=None: default
    mod_any.enter = lambda: (lambda fn: fn)
    mod_any.exit = lambda: (lambda fn: fn)
    mod_any.method = lambda: (lambda fn: fn)
    return mod


def cast_any(obj: Any) -> Any:
    return obj


def _load_modal_script(module_name: str, rel_path: str, modal_stub: types.ModuleType) -> types.ModuleType:
    sentinel = object()
    prev_modal = sys.modules.get("modal", sentinel)
    sys.modules["modal"] = modal_stub
    try:
        spec = importlib.util.spec_from_file_location(module_name, ROOT / rel_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if prev_modal is sentinel:
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = cast_any(prev_modal)


class TestCLIEntrypoint(unittest.TestCase):
    def test_parse_args_and_cli_list_check_preview_readonly(self) -> None:
        cli = _load_cli_module()
        parsed = cli.parse_args(["--tabs-dir", "/tmp/tabs", "--list", "--check", "--preview", "llm/qwen4-abliterated"])
        self.assertEqual(parsed.tabs_dir, Path("/tmp/tabs"))
        self.assertTrue(parsed.list)
        self.assertTrue(parsed.check)
        self.assertEqual(parsed.preview, "llm/qwen4-abliterated")

        with tempfile.TemporaryDirectory() as fake_home, mock.patch.dict(os.environ, {"HOME": fake_home}):
            buf_list = io.StringIO()
            with contextlib.redirect_stdout(buf_list):
                rc_list = cli.main(["--list"])
            self.assertEqual(rc_list, 0)
            self.assertIn("llm/qwen4-abliterated", buf_list.getvalue())
            self.assertIn("ops/modal-containers", buf_list.getvalue())

            buf_chk = io.StringIO()
            with contextlib.redirect_stdout(buf_chk):
                rc_chk = cli.main(["--check"])
            self.assertEqual(rc_chk, 0)
            self.assertIn("Catalog OK:", buf_chk.getvalue())

            buf_prev = io.StringIO()
            with contextlib.redirect_stdout(buf_prev):
                rc_prev = cli.main(["--preview", "llm/qwen4-abliterated"])
            self.assertEqual(rc_prev, 0)
            self.assertIn("modal_qwen4.py", buf_prev.getvalue())
            # Preview must remain strictly read-only (must NOT create ~/qwen4/sessions)
            self.assertFalse((Path(fake_home) / "qwen4").exists())

            err_unknown = io.StringIO()
            with contextlib.redirect_stderr(err_unknown):
                rc_unknown = cli.main(["--preview", "llm/nonexistent"])
            self.assertEqual(rc_unknown, 2)
            self.assertIn("Unknown runner", err_unknown.getvalue())

    def test_cli_corrupt_and_missing_catalog_exit_1(self) -> None:
        cli = _load_cli_module()
        with tempfile.TemporaryDirectory() as td:
            bad_dir = Path(td) / "corrupt"
            bad_dir.mkdir()
            (bad_dir / "tabs.toml").write_text("[[tabs\nbroken =", encoding="utf-8")
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = cli.main(["--tabs-dir", str(bad_dir), "--list"])
            self.assertEqual(rc, 1)
            self.assertIn("Catalog error:", err_buf.getvalue())

            missing_err = io.StringIO()
            with contextlib.redirect_stderr(missing_err):
                rc_miss = cli.main(["--tabs-dir", str(Path(td) / "missing"), "--list"])
            self.assertEqual(rc_miss, 1)
            self.assertIn("Catalog error:", missing_err.getvalue())


class TestCatalogWave2(unittest.TestCase):
    def _write_minimal_catalog(self, root: Path, tab_toml: str, presets_toml: str | None = None) -> Path:
        tabs_dir = root / "tabs"
        tab_dir = tabs_dir / "demo"
        tab_dir.mkdir(parents=True, exist_ok=True)
        (tabs_dir / "tabs.toml").write_text(
            '[[tabs]]\nid = "demo"\nname = "Demo"\ndescription = "Test"\n',
            encoding="utf-8",
        )
        (tab_dir / "worker.py").write_text("def main():\n    pass\n", encoding="utf-8")
        (tab_dir / "tab_data.toml").write_text(tab_toml, encoding="utf-8")
        if presets_toml is not None:
            (tab_dir / "presets.toml").write_text(presets_toml, encoding="utf-8")
        return tabs_dir

    def test_load_catalog_dynamic_presets_sync_and_schema_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Dynamic presets.toml sync overrides hardcoded preset choices in tab_data.toml
            tabs_dir = self._write_minimal_catalog(
                root,
                tab_toml=(
                    '[[entries]]\nid = "m1"\nname = "M1"\nkind = "modal"\nscript = "worker.py"\n'
                    '[[entries.params]]\nname = "preset"\nkind = "choice"\ndefault = "custom-a"\n'
                    'choices = ["stale"]\n'
                ),
                presets_toml=(
                    '[[presets]]\nid = "custom-a"\nlabel = "A"\n'
                    '[[presets]]\nid = "custom-b"\nlabel = "B"\n'
                ),
            )
            loaded = load_catalog(tabs_dir)
            self.assertEqual(loaded[0].entries[0].params[0].choices, ("custom-a", "custom-b"))

            # Invalid param kind
            bad_kind = self._write_minimal_catalog(
                root / "c1",
                tab_toml=(
                    '[[entries]]\nid = "m1"\nname = "M1"\nkind = "modal"\nscript = "worker.py"\n'
                    '[[entries.params]]\nname = "x"\nkind = "bogus"\n'
                ),
            )
            with self.assertRaisesRegex(ValueError, "Unsupported param kind"):
                load_catalog(bad_kind)

            # Duplicate param name
            dup_param = self._write_minimal_catalog(
                root / "c2",
                tab_toml=(
                    '[[entries]]\nid = "m1"\nname = "M1"\nkind = "modal"\nscript = "worker.py"\n'
                    '[[entries.params]]\nname = "x"\nkind = "str"\n'
                    '[[entries.params]]\nname = "x"\nkind = "int"\n'
                ),
            )
            with self.assertRaisesRegex(ValueError, "duplicate param name"):
                load_catalog(dup_param)

            # Bad choice default
            bad_default = self._write_minimal_catalog(
                root / "c3",
                tab_toml=(
                    '[[entries]]\nid = "m1"\nname = "M1"\nkind = "modal"\nscript = "worker.py"\n'
                    '[[entries.params]]\nname = "mode"\nkind = "choice"\ndefault = "z"\nchoices = ["a", "b"]\n'
                ),
            )
            with self.assertRaisesRegex(ValueError, "not in choices"):
                load_catalog(bad_default)

            # Missing local script
            miss_local = self._write_minimal_catalog(
                root / "c4",
                tab_toml='[[entries]]\nid = "l1"\nname = "L1"\nkind = "local"\nscript = "missing.py"\n',
            )
            with self.assertRaises(FileNotFoundError):
                load_catalog(miss_local)

    def test_check_preconditions_editor_modal_auth_and_unknown(self) -> None:
        entry = RunnerEntry(
            tab_id="llm",
            entry_id="test",
            name="Test",
            description="",
            kind="modal",
            script=None,
            command=(),
            default_gpu="L4",
            gpu_choices=(),
            scaledown_s=20,
            offload_note="",
            flags=(),
            preconditions=("editor", "modal_auth", "unknown_cond"),
        )
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "modal.toml"
            cfg.write_text("", encoding="utf-8")  # 0-byte must fail
            env_zero = {"MODAL_CONFIG_PATH": str(cfg), "VISUAL": "", "EDITOR": '"unterminated'}
            with (
                mock.patch.dict(os.environ, env_zero, clear=True),
                mock.patch("core.catalog.shutil.which", return_value=None),
            ):
                res = {r.label: r for r in check_preconditions(entry)}
                self.assertFalse(res["MODAL_AUTH"].ok)
                self.assertFalse(res["EDITOR"].ok)
                self.assertFalse(res["unknown_cond"].ok)
                self.assertIn("Unknown precondition", res["unknown_cond"].detail)

            cfg.write_text("[default]\ntoken_id = 'ak'\n", encoding="utf-8")
            env_ok = {"MODAL_CONFIG_PATH": str(cfg), "EDITOR": "nvim -u NONE"}
            with (
                mock.patch.dict(os.environ, env_ok, clear=True),
                mock.patch("core.catalog.shutil.which", return_value="/usr/bin/nvim"),
            ):
                res_ok = {r.label: r for r in check_preconditions(entry)}
                self.assertTrue(res_ok["MODAL_AUTH"].ok)
                self.assertTrue(res_ok["EDITOR"].ok)
                self.assertFalse(res_ok["unknown_cond"].ok)

    def test_build_command_materialize_local_path_expansion_and_non_llm_flags(self) -> None:
        tabs = load_catalog(ROOT / "tabs")
        by_id = {t.tab_id: t for t in tabs}

        # 1. materialize_files=True with explicit presets arg
        qwen = by_id["llm"].entries[0]
        custom_presets = {
            "custom": PromptPreset("custom", "Custom", "desc", False, "SYS_RULE", "PREFIX_TXT")
        }
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("core.io_helpers.DEFAULT_STATE_DIR", Path(td)),
        ):
            st = initial_state_for_entry(qwen)
            st["preset"] = "custom"
            st["prompt"] = "Do audit"
            st["system"] = ""
            st["output_dir"] = "~/qwen4/outputs"
            cmd, env = build_command(qwen, st, materialize_files=True, presets=custom_presets)
            self.assertEqual(env["MODAL_GPU"], "L4")
            p_idx = cmd.index("--prompt-file")
            s_idx = cmd.index("--system-file")
            o_idx = cmd.index("--output-dir")
            self.assertTrue(Path(cmd[p_idx + 1]).is_file())
            self.assertIn("Do audit", Path(cmd[p_idx + 1]).read_text(encoding="utf-8"))
            self.assertEqual(Path(cmd[s_idx + 1]).read_text(encoding="utf-8"), "SYS_RULE")
            self.assertEqual(cmd[o_idx + 1], str(Path("~/qwen4/outputs").expanduser()))

        # 2. kind="local" with params + env_var + path expansion
        local_entry = RunnerEntry(
            tab_id="ops",
            entry_id="custom-local",
            name="Local",
            description="",
            kind="local",
            script=None,
            command=("echo",),
            default_gpu="LOCAL",
            gpu_choices=(),
            scaledown_s=0,
            offload_note="",
            flags=(),
            preconditions=(),
            params=(
                ParamSpec("token", "Token", "str", env_var="MY_TOKEN", default="abc"),
                ParamSpec("flag_b", "Flag", "bool", flag="--verbose", default=True),
                ParamSpec("dir", "Dir", "path", flag="--dir", default="~/work"),
            ),
        )
        lcmd, lenv = build_command(local_entry, {"token": "xyz", "flag_b": True, "dir": "~/work"})
        self.assertEqual(lenv, {"MY_TOKEN": "xyz"})
        self.assertEqual(lcmd, ["echo", "--verbose", "--dir", str(Path("~/work").expanduser())])

        # 3. image-edit and upscale flags
        fr = by_id["image-edit"].entries[0]
        fr_st = initial_state_for_entry(fr)
        fr_st.update({"input_path": "~/pics/a.png", "combine": True, "recursive": True, "steps": 8, "style": "anything2real", "seed": 42})
        fr_cmd, fr_env = build_command(fr, fr_st)
        self.assertEqual(fr_env["MODAL_GPU"], "L40S")
        self.assertIn("--combine", fr_cmd)
        self.assertIn("--recursive", fr_cmd)
        self.assertIn("--steps", fr_cmd)
        self.assertEqual(fr_cmd[fr_cmd.index("--input-path") + 1], str(Path("~/pics/a.png").expanduser()))

        kd = by_id["upscale"].entries[0]
        kd_st = initial_state_for_entry(kd)
        kd_st.update({"input_path": "~/pics/b.png", "scale": "4", "creativity": 6, "recursive": True})
        kd_cmd, kd_env = build_command(kd, kd_st)
        self.assertEqual(kd_env["MODAL_GPU"], "L4")
        self.assertIn("--recursive", kd_cmd)
        self.assertEqual(kd_cmd[kd_cmd.index("--scale") + 1], "4")
        self.assertEqual(kd_cmd[kd_cmd.index("--creativity") + 1], "6")


class TestIOHelpersWave2(unittest.TestCase):
    def test_latest_or_new_session_readonly_and_numeric_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            nonexistent = Path(td) / "does_not_exist"
            cand = latest_or_new_session(nonexistent)
            self.assertEqual(cand, nonexistent / "session_001.json")
            self.assertFalse(nonexistent.exists())

            sdir = Path(td) / "sessions"
            sdir.mkdir()
            (sdir / "session_999.json").write_text("[]", encoding="utf-8")
            (sdir / "session_1000.json").write_text("[]", encoding="utf-8")
            (sdir / "session_002.json").write_text("[]", encoding="utf-8")
            self.assertEqual(latest_or_new_session(sdir).name, "session_1000.json")

    def test_next_numbered_path_skips_broken_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            broken = d / "session_001.json"
            os.symlink("/nonexistent/target/file.json", broken)
            self.assertTrue(os.path.lexists(broken))
            self.assertFalse(broken.exists())
            nxt = next_numbered_path(d, "session", ".json")
            self.assertEqual(nxt.name, "session_002.json")

    def test_write_transport_file_pid_sanitized_and_0700(self) -> None:
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("core.io_helpers.DEFAULT_STATE_DIR", Path(td)),
        ):
            out = write_transport_file("hello payload", tag="../../bad tag!@#")
            self.assertTrue(out.is_file())
            self.assertEqual(out.parent, Path(td) / "transport")
            self.assertIn(f"_{os.getpid()}.txt", out.name)
            self.assertNotIn("..", out.name)
            self.assertNotIn("/", out.name)
            self.assertEqual(out.read_text(encoding="utf-8"), "hello payload")
            mode = stat.S_IMODE(out.parent.stat().st_mode)
            self.assertEqual(mode, 0o700)

    def test_resolve_editor_cmd_fallbacks_and_malformed_quotes(self) -> None:
        with (
            mock.patch.dict(os.environ, {"VISUAL": "", "EDITOR": '"unterminated'}, clear=True),
            mock.patch("core.io_helpers.shutil.which", side_effect=lambda b: "/usr/bin/vim" if b == "vim" else None),
        ):
            self.assertEqual(resolve_editor_cmd(), ["vim"])

        with (
            mock.patch.dict(os.environ, {"VISUAL": "", "EDITOR": ""}, clear=True),
            mock.patch("core.io_helpers.shutil.which", return_value=None),
        ):
            self.assertEqual(resolve_editor_cmd(), ["vi"])

    def test_copy_to_clipboard_wayland_vs_x11_order(self) -> None:
        called: list[list[str]] = []

        def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            called.append(cmd)
            return subprocess.CompletedProcess(cmd, 0)

        with (
            mock.patch.dict(os.environ, {"WAYLAND_DISPLAY": "wayland-1"}, clear=False),
            mock.patch("core.io_helpers.shutil.which", side_effect=lambda b: f"/usr/bin/{b}" if b in ("wl-copy", "xclip") else None),
            mock.patch("core.io_helpers.subprocess.run", side_effect=_fake_run),
        ):
            ok, backend = copy_to_clipboard("abc")
            self.assertTrue(ok)
            self.assertEqual(backend, "wl-copy")

        called.clear()
        env_x11 = {k: v for k, v in os.environ.items() if k != "WAYLAND_DISPLAY"}
        with (
            mock.patch.dict(os.environ, env_x11, clear=True),
            mock.patch("core.io_helpers.shutil.which", side_effect=lambda b: f"/usr/bin/{b}" if b in ("wl-copy", "xclip") else None),
            mock.patch("core.io_helpers.subprocess.run", side_effect=_fake_run),
        ):
            ok2, backend2 = copy_to_clipboard("abc")
            self.assertTrue(ok2)
            self.assertEqual(backend2, "xclip")
            self.assertEqual(called[0][0], "xclip")

    def test_build_path_candidates_cmd_files_only_and_double_dash_safety(self) -> None:
        dash_dir = Path("/tmp/-leading-dash")
        with mock.patch("core.io_helpers.shutil.which", side_effect=lambda b: "/usr/bin/fd" if b == "fd" else None):
            cmd = build_path_candidates_cmd(dash_dir, files_only=True)
            self.assertIn("--type", cmd)
            self.assertIn("f", cmd)
            self.assertIn("--", cmd)
            self.assertLess(cmd.index("--"), cmd.index(str(dash_dir)))

        with mock.patch("core.io_helpers.shutil.which", return_value=None):
            fcmd = build_path_candidates_cmd(dash_dir, files_only=True)
            self.assertEqual(fcmd[0], "find")
            self.assertIn("-type", fcmd)
            self.assertIn("f", fcmd)

    def test_parse_context_paths_quote_aware_and_fzf_colors(self) -> None:
        raw = '"/tmp/dir,1/a,b.py", \'/tmp/c;d.py\', /tmp/plain.py'
        parsed = parse_context_paths(raw)
        self.assertEqual(
            [str(p) for p in parsed],
            ["/tmp/dir,1/a,b.py", "/tmp/c;d.py", "/tmp/plain.py"],
        )

        color_single = build_fzf_color_arg(include_marker=False)
        color_multi = build_fzf_color_arg(include_marker=True)
        self.assertTrue(color_single.startswith("--color="))
        self.assertIn(TOKENS["accentEmitter"], color_single)
        self.assertIn(TOKENS["metal950"], color_single)
        self.assertNotIn("marker:", color_single)
        self.assertIn(f"marker:{TOKENS['success']}", color_multi)


class TestRunnerWave2(unittest.TestCase):
    def test_strip_ansi_st_osc_and_colon_sgr(self) -> None:
        raw = "\x1b]0;Window Title\x1b\\\x1b[38:2:21:255:255mHELLO\x1b[0m\r\n"
        self.assertEqual(strip_ansi(raw), "HELLO")

    def test_extract_cost_usd_filters_model_lines_and_bare_billing(self) -> None:
        self.assertIsNone(extract_cost_usd("> est cost $99.99"))
        self.assertIsNone(extract_cost_usd("  > inference compute: ~$1.2345"))
        self.assertIsNone(extract_cost_usd("Monthly Total: $12.34"))
        self.assertAlmostEqual(extract_cost_usd("est cost $0.0012") or 0.0, 0.0012, places=6)
        self.assertAlmostEqual(
            extract_cost_usd("Finished: 1 saved, 0 failed | inference compute: ~$0.0045 (~0.45c)") or 0.0,
            0.0045,
            places=6,
        )

    def test_async_runner_large_line_over_64kib(self) -> None:
        runner = AsyncProcessRunner()
        lines: list[str] = []

        async def _go() -> int:
            res = await runner.run(
                ["python3", "-c", "print('A' * 102400)"],
                on_line=lines.append,
                timeout_s=10.0,
            )
            return res.returncode

        rc = asyncio.run(_go())
        self.assertEqual(rc, 0)
        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0]), 102400)

    def test_async_runner_cancel_timeout_and_concurrent_rejection(self) -> None:
        runner = AsyncProcessRunner()

        # 1. Timeout expiration
        timeout_lines: list[str] = []

        async def _run_timeout() -> Any:
            return await runner.run(
                ["python3", "-c", "import time; time.sleep(30)"],
                on_line=timeout_lines.append,
                timeout_s=0.3,
            )

        res_to = asyncio.run(_run_timeout())
        self.assertEqual(res_to.returncode, -15)
        self.assertTrue(res_to.cancelled)
        self.assertTrue(any("[TIMEOUT]" in ln for ln in timeout_lines))

        # 2. Explicit cancel() + concurrent run rejection
        async def _run_cancel_and_concurrent() -> tuple[Any, bool]:
            ready = asyncio.Event()

            def _on_line(line: str) -> None:
                if line == "READY":
                    ready.set()

            task = asyncio.create_task(
                runner.run(
                    ["python3", "-c", "import time; print('READY', flush=True); time.sleep(30)"],
                    on_line=_on_line,
                    timeout_s=15.0,
                )
            )
            await asyncio.wait_for(ready.wait(), timeout=5.0)
            rejected = False
            try:
                await runner.run(["python3", "-c", "print(1)"], on_line=lambda _: None)
            except RuntimeError:
                rejected = True
            cancelled = await runner.cancel()
            self.assertTrue(cancelled)
            res_c = await task
            return res_c, rejected

        res_cancel, rejected = asyncio.run(_run_cancel_and_concurrent())
        self.assertTrue(rejected)
        self.assertTrue(res_cancel.cancelled)
        self.assertFalse(runner.is_running)


class TestLLMWorkbenchWave2(unittest.TestCase):
    def test_resolve_diff_target_blocks_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cwd = Path(td) / "repo"
            cwd.mkdir()
            outside = Path(td) / "secret.txt"
            outside.write_text("secret\n", encoding="utf-8")

            p1, _ = _resolve_diff_target("../secret.txt", cwd)
            p2, _ = _resolve_diff_target(str(outside), cwd)
            self.assertIsNone(p1)
            self.assertIsNone(p2)

    def test_pack_context_files_bounded_read_and_oserror_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "big.txt"
            f.write_text("0123456789ABCDEF", encoding="utf-8")
            block, count, _, _ = pack_context_files(str(f), max_bytes_per_file=8)
            self.assertEqual(count, 1)
            self.assertIn("truncated at 8 bytes", block)
            self.assertIn("01234567", block)
            self.assertNotIn("ABCDEF", block)

            # OSError during open skips file gracefully
            f2 = Path(td) / "err.txt"
            f2.write_text("abc", encoding="utf-8")
            with mock.patch.object(Path, "open", side_effect=OSError("perm denied")):
                b2, c2, _, _ = pack_context_files(str(f2))
                self.assertEqual(c2, 0)
                self.assertEqual(b2, "")

    def test_validate_dispatch_unknown_preset_and_unreadable_file(self) -> None:
        presets = load_presets(ROOT / "tabs" / "llm" / "presets.toml")
        ok_unk, msg_unk = validate_llm_dispatch_inputs(
            {"preset": "nonexistent-preset", "prompt": "hi", "context_files": ""},
            presets,
        )
        self.assertFalse(ok_unk)
        self.assertIn("Unknown preset", msg_unk)

        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "locked.py"
            f.write_text("x = 1\n", encoding="utf-8")
            with mock.patch("core.llm_workbench.os.access", return_value=False):
                ok_unr, msg_unr = validate_llm_dispatch_inputs(
                    {"preset": "general", "prompt": "hi", "context_files": str(f)},
                    presets,
                )
                self.assertFalse(ok_unr)
                self.assertIn("not readable", msg_unr)

    def test_compose_llm_payload_preserves_prefix_for_review_and_pr_summary(self) -> None:
        presets = load_presets(ROOT / "tabs" / "llm" / "presets.toml")
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "mod.py"
            f.write_text("def f():\n    return 1\n", encoding="utf-8")
            for pid in ("review-only", "pr-summary"):
                eff_prompt, _, fcount, _ = compose_llm_payload(
                    {"preset": pid, "prompt": "Focus on races", "context_files": str(f), "system": ""},
                    presets,
                )
                self.assertEqual(fcount, 1)
                self.assertIn(presets[pid].prompt_prefix, eff_prompt)
                self.assertIn("Additional operator instructions:\nFocus on races", eff_prompt)

    def test_preflight_live_reply_over_not_masked_8bit_bump_and_over_1m(self) -> None:
        presets = load_presets(ROOT / "tabs" / "llm" / "presets.toml")
        with tempfile.TemporaryDirectory() as td:
            big_file = Path(td) / "big.py"
            big_file.write_text("x" * 240_000, encoding="utf-8")
            sess = Path(td) / "session_001.json"
            sess.write_text(json.dumps([{"role": "user", "content": "y" * 60_000}]), encoding="utf-8")

            st: dict[str, Any] = {
                "gpu": "L4",
                "quant": "3bit",
                "preset": "review-only",
                "context_files": str(big_file),
                "prompt": "check",
                "system": "",
                "chat_mode": "chat",
                "session_file": str(sess),
                "ctx_size": 65536,
                "max_tokens": 8192,
            }
            # 1. OVER is NOT masked by session_bloat_warn
            est = estimate_preflight_tokens(st, presets, is_live_chat_reply=False)
            self.assertTrue(est.session_bloat_warn)
            self.assertEqual(est.status, "OVER")
            self.assertIn("WASTE:", est.mitigation_summary)
            self.assertIn("OVER (", est.mitigation_summary)

            # 2. is_live_chat_reply=True suppresses session_bloat_warn
            est_live = estimate_preflight_tokens(st, presets, is_live_chat_reply=True)
            self.assertFalse(est_live.session_bloat_warn)
            self.assertNotIn("WASTE:", est_live.mitigation_summary)

            # 3. 8bit quant on L4 and A10G auto-bumps to L40S
            for low_gpu in ("L4", "A10G"):
                st_8bit: dict[str, Any] = {
                    "gpu": low_gpu,
                    "quant": "8bit",
                    "preset": "general",
                    "context_files": "",
                    "prompt": "hello",
                    "system": "",
                    "chat_mode": "one-shot",
                    "ctx_size": 65536,
                    "max_tokens": 4096,
                }
                est_8 = estimate_preflight_tokens(st_8bit, presets)
                self.assertEqual(est_8.recommended_gpu, "L40S")
                actions_8 = auto_mitigate_llm_state(st_8bit, presets)
                self.assertEqual(st_8bit["gpu"], "L40S")
                self.assertTrue(any("8bit quant" in a for a in actions_8))

            # 4. >1M context warning
            huge_sess = Path(td) / "huge_session.json"
            huge_sess.write_text(json.dumps([{"role": "user", "content": "z" * 3_300_000}]), encoding="utf-8")
            st_1m: dict[str, Any] = {
                "gpu": "L40S",
                "quant": "3bit",
                "preset": "general",
                "context_files": "",
                "prompt": "continue",
                "system": "",
                "chat_mode": "chat",
                "session_file": str(huge_sess),
                "ctx_size": 1048576,
                "max_tokens": 8192,
            }
            est_1m = estimate_preflight_tokens(st_1m, presets)
            self.assertEqual(est_1m.status, "OVER")
            self.assertIn("exceeds 1M", est_1m.mitigation_summary)
            acts_1m = auto_mitigate_llm_state(st_1m, presets)
            self.assertTrue(any("exceeds 1M" in a for a in acts_1m))

    def test_extract_unified_diff_embedded_backticks_multi_block_and_trailing_prose(self) -> None:
        # 1. Embedded triple backticks inside diff lines do not truncate extraction
        md_backticks = (
            "Here is the patch:\n```diff\n"
            "--- a/doc.md\n"
            "+++ b/doc.md\n"
            "@@ -1,2 +1,4 @@\n"
            " # Title\n"
            "+```python\n"
            "+print(1)\n"
            "+```\n"
            " end\n"
            "```\n"
        )
        ex1 = extract_unified_diff(md_backticks)
        self.assertIn("+```python", ex1)
        self.assertIn("+print(1)", ex1)
        self.assertIn(" end", ex1)

        # 2. Multi-block diff fences are combined
        md_multi = (
            "```diff\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n```\n"
            "And second file:\n"
            "```diff\n--- a/b.py\n+++ b/b.py\n@@ -1 +1 @@\n-y = 1\n+y = 2\n```\n"
        )
        ex2 = extract_unified_diff(md_multi)
        self.assertIn("--- a/a.py", ex2)
        self.assertIn("--- a/b.py", ex2)

        # 3. Raw unfenced diff strips trailing prose
        raw_prose = (
            "Intro text.\n"
            "--- a/a.py\n"
            "+++ b/a.py\n"
            "@@ -1,2 +1,2 @@\n"
            " a = 1\n"
            "-b = 2\n"
            "+b = 3\n"
            "Verification: run python3 -m unittest\n"
        )
        ex3 = extract_unified_diff(raw_prose)
        self.assertIn("+b = 3", ex3)
        self.assertNotIn("Verification:", ex3)

    def test_reanchor_deleted_dashes_eof_no_newline_and_multi_hunk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # File without trailing newline, containing "-- " comment and two distant sections
            lines = [
                "-- old header",
                "a = 1",
                "b = 2",
                *[f"mid_{i} = {i}" for i in range(1, 20)],
                "tail_a = 10",
                "tail_b = 20",
            ]
            target = d / "sample.sql"
            target.write_text("\n".join(lines), encoding="utf-8")  # intentionally NO trailing newline

            diff = (
                "--- a/sample.sql\n"
                "+++ b/sample.sql\n"
                "@@ -99,3 +99,3 @@\n"
                "--- old header\n"
                "+-- new header\n"
                " a = 1\n"
                " b = 2\n"
                "@@ -150,2 +150,2 @@\n"
                " tail_a = 10\n"
                "-tail_b = 20\n"
                "+tail_b = 99\n"
                r"\ No newline at end of file" + "\n"
            )
            re_diff, count, note = reanchor_unified_diff(diff, d)
            self.assertIsNotNone(re_diff, note)
            assert re_diff is not None
            self.assertEqual(count, 2)
            self.assertIn("--- old header", re_diff)
            self.assertIn(r"\ No newline at end of file", re_diff)

            md = d / "out.md"
            md.write_text(f"```diff\n{diff}```\n", encoding="utf-8")
            pcheck = verify_and_save_patch(md, repo_root=d)
            self.assertTrue(pcheck.ok, pcheck.detail)
            applied, amsg = apply_verified_patch(pcheck)
            self.assertTrue(applied, amsg)
            final_text = target.read_text(encoding="utf-8")
            self.assertIn("-- new header", final_text)
            self.assertIn("tail_b = 99", final_text)
            self.assertFalse(final_text.endswith("\n"))

    def test_apply_verified_patch_rejects_unverified_result(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.patch"
            p.write_text("dummy", encoding="utf-8")
            bad = PatchCheckResult(False, p, Path(td), "git apply", "dry-run failed")
            with mock.patch("core.llm_workbench.subprocess.run") as mrun:
                ok, msg = apply_verified_patch(bad)
                self.assertFalse(ok)
                self.assertIn("Refusing to apply unverified patch", msg)
                mrun.assert_not_called()

    def test_infer_verify_command_multi_language(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            py_f = d / "a.py"
            sh_f = d / "b.sh"
            js_f = d / "c.json"
            tm_f = d / "d.toml"
            for p in (py_f, sh_f, js_f, tm_f):
                p.write_text("x\n", encoding="utf-8")
            cmd = infer_verify_command(f"{py_f}, {sh_f}, {js_f}, {tm_f}")
            self.assertIn("python3 -m py_compile", cmd)
            self.assertIn("bash -n", cmd)
            self.assertIn("python3 -m json.tool", cmd)
            self.assertIn("tomllib.loads", cmd)

    def test_continuation_prompt_response_in_prompt_and_console_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            md = Path(td) / "out.md"
            md.write_text(
                "# Prompt\n\nPlease fix ## Response parsing\n\n"
                "## Response (3bit | 20 tok)\n\nreal1\nreal2\nreal3\n",
                encoding="utf-8",
            )
            cont = build_continuation_prompt(md)
            self.assertIn("real1\nreal2\nreal3", cont)
            self.assertNotIn("Please fix", cont)

            cont_console = build_continuation_prompt(
                None,
                console_text="noise\n> alpha\n> beta\n> gamma\n",
                session_path=None,
            )
            self.assertIn("alpha\nbeta\ngamma", cont_console)

    def test_parse_warm_containers_ascii_pipe_and_overflow_key_order(self) -> None:
        ascii_table = "| ta-01ABC | ap-01XYZ | qwen4-35b-a3b-cloudroom | running |\n"
        self.assertEqual(parse_warm_containers(ascii_table), (1, ["qwen4-35b-a3b-cloudroom"]))

        reversed_err = (
            'llama-server HTTP 400: {"type":"exceed_context_size_error","n_ctx":65536,"n_prompt_tokens":70001}'
        )
        self.assertEqual(parse_context_overflow(reversed_err), (70001, 65536))


class TestConsoleHUDWave2(unittest.TestCase):
    def test_firered_and_kandinsky_artifact_stage_and_classify(self) -> None:
        # FireRed batch
        fr_ok = "[1/1] OK: photo_2k_s4_001.png (1024x1024 -> 2048x2048 | 4.0s)"
        fr_fin = "Finished: 1 edited, 0 failed | inference compute: ~$0.0022 (~0.22c) -> /home/u/firered/edited"
        self.assertEqual(detect_stage("[1/1] Editing photo.png -> photo_2k_s4_001.png ...", "IDLE"), "EDITING")
        self.assertEqual(detect_stage(fr_fin, "EDITING"), "SAVED")
        self.assertEqual(classify_console_line(fr_fin), "class:console.ok")
        sf, sd = extract_saved_artifact(fr_ok, "", "")
        sf, sd = extract_saved_artifact(fr_fin, sf, sd)
        self.assertEqual(format_saved_path(sf, sd), "/home/u/firered/edited/photo_2k_s4_001.png")

        # FireRed --combine (`| out=...` fallback)
        comb_job = "Job: 2 file(s) (multi-ref combined) | mode=high_detail | out=/home/u/firered/edited"
        comb_ok = "[1/1] OK: ref_ref2_2k_s4_001.png (summary)"
        cf, cd = extract_saved_artifact(comb_job, "", "")
        cf, cd = extract_saved_artifact(comb_ok, cf, cd)
        self.assertEqual(format_saved_path(cf, cd), "/home/u/firered/edited/ref_ref2_2k_s4_001.png")

        # Kandinsky batch/recursive
        kd_ok = "[1/2] OK: sub/img_x2_c4_001.png (512x512 -> 1024x1024 | x2 c4)"
        kd_fin = "Finished: 2 upscaled, 0 failed | inference compute: ~$0.0011 -> /home/u/kardinsky/upscaled"
        self.assertEqual(detect_stage("[1/2] Upscaling img.png -> sub/img_x2_c4_001.png ...", "IDLE"), "UPSCALING")
        self.assertEqual(detect_stage(kd_fin, "UPSCALING"), "SAVED")
        self.assertEqual(classify_console_line(kd_fin), "class:console.ok")
        kf, kd_dir = extract_saved_artifact(kd_ok, "", "")
        kf, kd_dir = extract_saved_artifact(kd_fin, kf, kd_dir)
        self.assertEqual(format_saved_path(kf, kd_dir), "/home/u/kardinsky/upscaled/sub/img_x2_c4_001.png")

        # DONE ERR / CANCELLED / generic stream fallback (not cyan)
        self.assertEqual(classify_console_line("--- DONE [ERR rc=1] 1.2s ---"), "class:console.err")
        self.assertEqual(classify_console_line("--- DONE [CANCELLED] 0.4s ---"), "class:console.warn")
        self.assertEqual(classify_console_line("plain stdout message"), "class:console.stream")
        style = build_prompt_toolkit_style_dict()
        self.assertNotIn("#15FFFF", style["console"])
        self.assertNotIn("#15FFFF", style["console.stream"])

    def test_validate_numeric_param_nonfinite_and_all_bounds(self) -> None:
        for bad_val in (math.nan, math.inf, -math.inf):
            ok, msg = validate_numeric_param("temperature", bad_val)
            self.assertFalse(ok)
            self.assertIn("finite", msg)

        # All 6 bounded params
        self.assertTrue(validate_numeric_param("creativity", 0)[0])
        self.assertTrue(validate_numeric_param("creativity", 8)[0])
        self.assertFalse(validate_numeric_param("creativity", -1)[0])
        self.assertTrue(validate_numeric_param("steps", 1)[0])
        self.assertTrue(validate_numeric_param("steps", 50)[0])
        self.assertFalse(validate_numeric_param("steps", 51)[0])
        self.assertTrue(validate_numeric_param("temperature", 0.0)[0])
        self.assertTrue(validate_numeric_param("temperature", 2.0)[0])
        self.assertFalse(validate_numeric_param("temperature", 2.1)[0])
        self.assertTrue(validate_numeric_param("max_tokens", 1)[0])
        self.assertTrue(validate_numeric_param("max_tokens", 131072)[0])
        self.assertFalse(validate_numeric_param("max_tokens", 0)[0])
        self.assertFalse(validate_numeric_param("max_tokens", 131073)[0])
        self.assertTrue(validate_numeric_param("ctx_size", 1024)[0])
        self.assertTrue(validate_numeric_param("ctx_size", 1048576)[0])
        self.assertFalse(validate_numeric_param("ctx_size", 512)[0])
        self.assertFalse(validate_numeric_param("ctx_size", 1048577)[0])
        self.assertTrue(validate_numeric_param("seed", 2**31 - 1)[0])
        self.assertFalse(validate_numeric_param("seed", 2**31)[0])

    def test_footer_tokens_dynamic_tab_count_and_states(self) -> None:
        f1 = "".join(t for _, t in build_workbench_footer_tokens("llm", True, tab_count=1))
        self.assertIn("1/Tab", f1)
        f6 = "".join(t for _, t in build_workbench_footer_tokens("llm", True, tab_count=6, has_llm_output=True, has_verified_patch=True))
        self.assertIn("1-6/Tab", f6)
        self.assertIn("continue", f6)
        self.assertIn("apply patch", f6)


class TestModalWorkers(unittest.TestCase):
    def test_empty_modal_gpu_fallback_all_three_workers(self) -> None:
        modal_stub = _make_mock_modal_module()
        with mock.patch.dict(os.environ, {"MODAL_GPU": ""}, clear=False):
            q4 = _load_modal_script("test_modal_qwen4", "tabs/llm/modal_qwen4.py", modal_stub)
            fr = _load_modal_script("test_modal_firered", "tabs/image-edit/modal_firered_edit.py", modal_stub)
            kd = _load_modal_script("test_modal_kandinsky", "tabs/upscale/modal_kandinsky_imagesr.py", modal_stub)

        self.assertEqual(q4.GPU_SPEC, ["L4", "L40S", "A100-40GB", "A100-80GB"])
        self.assertEqual(fr.GPU_SPEC, ["L40S", "A100-40GB", "A100-80GB"])
        self.assertEqual(kd.GPU_SPEC, ["L4", "A10G", "L40S", "A100-40GB"])

    def test_qwen4_reasoning_streaming_corrupt_session_and_cli_validation(self) -> None:
        modal_stub = _make_mock_modal_module()
        q4 = _load_modal_script("test_modal_qwen4_beh", "tabs/llm/modal_qwen4.py", modal_stub)

        # 1. reasoning_content + content streaming
        worker = q4.Qwen4Worker()
        worker.base_url = "http://127.0.0.1:8089"
        worker.gpu_name = "NVIDIA L4"
        worker.quant = "3bit"
        sse_lines = [
            b"data: " + json.dumps({"choices": [{"delta": {"reasoning_content": "thought 1"}}]}).encode() + b"\n",
            b"data: " + json.dumps({"choices": [{"delta": {"reasoning_content": " thought 2"}}]}).encode() + b"\n",
            b"data: "
            + json.dumps({"choices": [{"delta": {"content": "answer"}}], "usage": {"completion_tokens": 7}}).encode()
            + b"\n",
            b"data: [DONE]\n",
        ]

        class _FakeResp:
            def __enter__(self) -> Any:
                return iter(sse_lines)

            def __exit__(self, *_args: object) -> None:
                return None

        sq = cast_any(modal_stub).Queue()
        with mock.patch.object(q4.urllib.request, "urlopen", return_value=_FakeResp()):
            summary, cost = worker.stream_chat([{"role": "user", "content": "hi"}], sq, reasoning="on")
        streamed = "".join(payload for kind, payload, _ in sq.items if kind == "tok")
        self.assertEqual(streamed, "<think>\nthought 1 thought 2\n</think>\n\nanswer")
        self.assertIn("7 tok", summary)
        self.assertGreaterEqual(cost, 0.0)

        # 2. Corrupt session_file fails closed (exit 2) without overwriting
        with tempfile.TemporaryDirectory() as td:
            corrupt = Path(td) / "corrupt.json"
            corrupt.write_text("{broken json", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                q4.main(prompt="hi", session_file=str(corrupt), output_dir=td)
            self.assertEqual(cm.exception.code, 2)
            self.assertEqual(corrupt.read_text(encoding="utf-8"), "{broken json")

            # 3. CLI validation errors all exit 2
            bad_calls: list[dict[str, Any]] = [
                {"prompt": "hi", "quant": "9bit"},
                {"prompt": "hi", "reasoning": "yes"},
                {"prompt": "hi", "temperature": -0.5},
                {"prompt": "hi", "max_tokens": 0},
                {"prompt": "hi", "ctx_size": 512},
                {"prompt": "hi", "system_file": str(Path(td) / "no_sys.txt")},
                {"prompt": "   "},
            ]
            for kw in bad_calls:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm_bad:
                    q4.main(output_dir=td, **kw)
                self.assertEqual(cm_bad.exception.code, 2, f"expected exit 2 for {kw}")

    def test_firered_cli_validation_image_exts_and_no_24gb_gpus(self) -> None:
        tabs = {t.tab_id: t for t in load_catalog(ROOT / "tabs")}
        fr_entry = tabs["image-edit"].entries[0]
        self.assertNotIn("L4", fr_entry.gpu_choices)
        self.assertNotIn("A10G", fr_entry.gpu_choices)
        gpu_param = next(p for p in fr_entry.params if p.name == "gpu")
        self.assertEqual(gpu_param.choices, ("L40S", "A100-40GB", "A100-80GB"))

        modal_stub = _make_mock_modal_module()
        fr = _load_modal_script("test_modal_firered_beh", "tabs/image-edit/modal_firered_edit.py", modal_stub)
        with tempfile.TemporaryDirectory() as td:
            txt = Path(td) / "note.txt"
            txt.write_text("not an image", encoding="utf-8")
            for kw in (
                {"input_path": str(txt)},
                {"input_path": str(Path(td) / "missing.png")},
                {"input_path": td, "steps": 0},
                {"input_path": td, "steps": 51},
                {"input_path": td, "style": "invalid"},
                {"input_path": td, "seed": -2},
            ):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    fr.main(output_dir=td, **kw)
                self.assertEqual(cm.exception.code, 2, f"expected exit 2 for {kw}")

    def test_kandinsky_cli_validation_gpu_order_and_exif_transpose(self) -> None:
        tabs = {t.tab_id: t for t in load_catalog(ROOT / "tabs")}
        kd_entry = tabs["upscale"].entries[0]
        self.assertEqual(kd_entry.gpu_choices, ("L4", "A10G", "L40S", "A100-40GB"))
        gpu_param = next(p for p in kd_entry.params if p.name == "gpu")
        self.assertEqual(gpu_param.choices, ("L4", "A10G", "L40S", "A100-40GB"))

        kd_src = (ROOT / "tabs" / "upscale" / "modal_kandinsky_imagesr.py").read_text(encoding="utf-8")
        self.assertIn("ImageOps.exif_transpose", kd_src)

        modal_stub = _make_mock_modal_module()
        kd = _load_modal_script("test_modal_kandinsky_beh", "tabs/upscale/modal_kandinsky_imagesr.py", modal_stub)
        with tempfile.TemporaryDirectory() as td:
            txt = Path(td) / "note.txt"
            txt.write_text("not an image", encoding="utf-8")
            for kw in (
                {"input_path": str(txt)},
                {"input_path": str(Path(td) / "missing.png")},
                {"input_path": td, "scale": 3},
                {"input_path": td, "creativity": -1},
                {"input_path": td, "creativity": 9},
            ):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    kd.main(output_dir=td, **kw)
                self.assertEqual(cm.exception.code, 2, f"expected exit 2 for {kw}")


class TestLane1TelemetryAndWorkers(unittest.TestCase):
    def test_l4_base_rate_container_overhead_and_lowest_cost_baselines(self) -> None:
        # 1. L4 base rate updated $0.80 -> $0.74/hr ($0.000206/s)
        self.assertAlmostEqual(GPU_HOURLY_USD["L4"], 0.74, places=6)
        self.assertAlmostEqual(GPU_HOURLY_USD["L4"] / 3600.0, 0.0002055556, places=6)

        # 2. container_hourly_usd with explicit CPU/RAM vs baseline fallback vs LOCAL
        gpu_hr, total_hr = container_hourly_usd("L4", cpu=4.0, memory_mib=32768)
        expected_overhead = 4.0 * MODAL_CPU_USD_PER_CORE_HR + 32.0 * MODAL_MEM_USD_PER_GIB_HR
        self.assertAlmostEqual(gpu_hr, 0.74, places=6)
        self.assertAlmostEqual(total_hr, 0.74 + expected_overhead, places=6)
        self.assertAlmostEqual(total_hr, 1.184384, places=5)

        gpu_base, total_base = container_hourly_usd("L4")
        self.assertAlmostEqual(gpu_base, 0.74, places=6)
        self.assertAlmostEqual(total_base, 0.74 + MODAL_BASELINE_OVERHEAD_HR, places=6)

        self.assertEqual(container_hourly_usd("LOCAL"), (0.0, 0.0))
        self.assertEqual(container_hourly_usd(""), (0.0, 0.0))
        fuzzy_gpu, fuzzy_tot = container_hourly_usd("NVIDIA L4", cpu=4.0, memory_mib=32768)
        self.assertAlmostEqual(fuzzy_gpu, 0.74, places=6)
        self.assertAlmostEqual(fuzzy_tot, total_hr, places=6)

        # 3. Catalog lowest-cost baselines preserved across all tabs
        tabs = {t.tab_id: t for t in load_catalog(ROOT / "tabs")}
        qwen = tabs["llm"].entries[0]
        firered = tabs["image-edit"].entries[0]
        kand = tabs["upscale"].entries[0]

        self.assertEqual(qwen.default_gpu, "L4")
        self.assertEqual(qwen.scaledown_s, 20)
        self.assertAlmostEqual(qwen.cpu, 4.0, places=6)
        self.assertEqual(qwen.memory_mib, 32768)
        qwen_gpu_param = next(p for p in qwen.params if p.name == "gpu")
        self.assertIn("$0.74/hr", qwen_gpu_param.help_text)
        self.assertNotIn("$0.80", qwen_gpu_param.help_text)

        self.assertEqual(firered.default_gpu, "L40S")
        self.assertEqual(firered.scaledown_s, 20)
        self.assertNotIn("L4", firered.gpu_choices)

        self.assertEqual(kand.default_gpu, "L4")
        self.assertEqual(kand.scaledown_s, 20)
        kand_gpu_param = next(p for p in kand.params if p.name == "gpu")
        self.assertIn("$0.74/hr", kand_gpu_param.help_text)
        self.assertNotIn("$0.80", kand_gpu_param.help_text)

        # 4. Worker decorators and GPU rate helpers across all 3 Modal workers
        modal_stub = _make_mock_modal_module()
        q4 = _load_modal_script("test_l1_q4", "tabs/llm/modal_qwen4.py", modal_stub)
        self.assertEqual(q4.L4_BASE_HOURLY_USD, 0.74)
        self.assertEqual(q4.WORKER_CPU, 4.0)
        self.assertEqual(q4.WORKER_MEMORY_MIB, 32768)
        self.assertEqual(q4.app.last_cls_kwargs["scaledown_window"], 20)
        self.assertEqual(q4.app.last_cls_kwargs["max_containers"], 1)
        self.assertEqual(q4.app.last_cls_kwargs["cpu"], 4.0)
        self.assertEqual(q4.app.last_cls_kwargs["memory"], 32768)
        self.assertAlmostEqual(q4._gpu_base_hourly("NVIDIA L4"), 0.74, places=6)
        self.assertAlmostEqual(q4._container_overhead_hourly(4.0, 32768), expected_overhead, places=5)
        self.assertAlmostEqual(q4._gpu_rate_per_sec("NVIDIA L4"), total_hr / 3600.0, places=7)

        fr = _load_modal_script("test_l1_fr", "tabs/image-edit/modal_firered_edit.py", modal_stub)
        self.assertEqual(fr.app.last_cls_kwargs["scaledown_window"], 20)
        self.assertEqual(fr.app.last_cls_kwargs["max_containers"], 1)
        self.assertAlmostEqual(fr._gpu_rate_per_sec("NVIDIA L4"), (0.74 + 0.07) / 3600.0, places=7)

        kd = _load_modal_script("test_l1_kd", "tabs/upscale/modal_kandinsky_imagesr.py", modal_stub)
        self.assertEqual(kd.app.last_cls_kwargs["scaledown_window"], 20)
        self.assertEqual(kd.app.last_cls_kwargs["max_containers"], 1)
        self.assertAlmostEqual(kd._gpu_rate_per_sec("NVIDIA L4"), (0.74 + 0.07) / 3600.0, places=7)

    def test_structured_assistant_stream_tagging_and_role_aware_cost_parsing(self) -> None:
        self.assertEqual(ASSISTANT_STREAM_PREFIX, "\x1e")

        # parse_stream_line strips ANSI + leading RS sentinel
        ev_asst = parse_stream_line(f"\x1b[36m{ASSISTANT_STREAM_PREFIX}> quoted diff line\x1b[0m\r\n")
        self.assertEqual(ev_asst, StreamLine(text="> quoted diff line", is_assistant=True))

        ev_sys = parse_stream_line("\x1b[32m> est cost $0.0025\x1b[0m\n")
        self.assertEqual(ev_sys, StreamLine(text="> est cost $0.0025", is_assistant=False))

        # Role-aware extract_cost_usd
        self.assertIsNone(extract_cost_usd("est cost $0.0042", is_assistant=True))
        self.assertAlmostEqual(extract_cost_usd("> est cost $0.0042", is_assistant=False) or 0.0, 0.0042, places=6)
        self.assertIsNone(extract_cost_usd("> plain quote $9.99", is_assistant=False))
        self.assertIsNone(extract_cost_usd(f"{ASSISTANT_STREAM_PREFIX}est cost $0.0042", is_assistant=None))
        self.assertIsNone(extract_cost_usd("> est cost $0.0042", is_assistant=None))

        # AsyncProcessRunner streams both on_event (StreamLine) and backward-compatible on_line (str)
        runner = AsyncProcessRunner()
        events: list[StreamLine] = []
        plain_lines: list[str] = []
        script = (
            "print('\\x1e> est cost $99.99'); "
            "print('> quoted non-assistant'); "
            "print('Finished: 1 saved | inference compute: ~$0.0018')"
        )

        async def _go() -> Any:
            return await runner.run(
                [sys.executable, "-c", script],
                on_event=events.append,
                on_line=plain_lines.append,
                timeout_s=10.0,
            )

        res = asyncio.run(_go())
        self.assertEqual(res.returncode, 0)
        self.assertAlmostEqual(res.last_cost_usd or 0.0, 0.0018, places=6)
        self.assertEqual(
            events,
            [
                StreamLine(text="> est cost $99.99", is_assistant=True),
                StreamLine(text="> quoted non-assistant", is_assistant=False),
                StreamLine(text="Finished: 1 saved | inference compute: ~$0.0018", is_assistant=False),
            ],
        )
        self.assertEqual(plain_lines, [ev.text for ev in events])

    def test_qwen4_target_before_spawn_streaming_on_first_token_prefill_heartbeat_and_pluralization(self) -> None:
        modal_stub = _make_mock_modal_module()
        q4 = _load_modal_script("test_l1_q4_flow", "tabs/llm/modal_qwen4.py", modal_stub)
        self.assertEqual(q4.ASSISTANT_STREAM_PREFIX, "\x1e")

        # 1. Word-boundary slug snapping (no mid-word truncation like 'peepl')
        slug = q4._slug_from_prompt("Explain why thoughtful people build resilient terminal tools", max_len=32)
        self.assertLessEqual(len(slug), 32)
        self.assertFalse(slug.endswith(("peop", "peepl", "bui")))
        self.assertEqual(slug, "Explain_why_thoughtful_people")
        self.assertEqual(q4._sanitize_stem("supercalifragilisticexpialidocious", max_len=10), "supercalif")
        self.assertEqual(q4._sanitize_stem("   !!!   "), "prompt")

        # 2. Uppercase [WORKER] tags across all 3 worker scripts (no legacy lowercase '[worker]')
        for rel in (
            "tabs/llm/modal_qwen4.py",
            "tabs/image-edit/modal_firered_edit.py",
            "tabs/upscale/modal_kandinsky_imagesr.py",
        ):
            src = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("[worker]", src, f"legacy lowercase [worker] found in {rel}")
            self.assertIn("[WORKER]", src, f"expected uppercase [WORKER] in {rel}")

        # 3. Prefill heartbeat (>PREFILL_HEARTBEAT_S) stops once first token arrives + container rate summary
        worker = q4.Qwen4Worker()
        worker.base_url = "http://127.0.0.1:8089"
        worker.gpu_name = "NVIDIA L4"
        worker.quant = "3bit"
        sse_chunks = [
            b"data: " + json.dumps({"choices": [{"delta": {"content": "hello"}}], "usage": {"completion_tokens": 5}}).encode() + b"\n",
            b"data: [DONE]\n",
        ]

        class _DelayedResp:
            def __enter__(self) -> Any:
                def _iter() -> Any:
                    time.sleep(0.08)
                    yield from sse_chunks

                return _iter()

            def __exit__(self, *_args: object) -> None:
                return None

        sq = cast_any(modal_stub).Queue()
        hb_out = io.StringIO()
        with (
            mock.patch.object(q4, "PREFILL_HEARTBEAT_S", 0.025),
            mock.patch.object(q4.urllib.request, "urlopen", return_value=_DelayedResp()),
            contextlib.redirect_stdout(hb_out),
        ):
            summary, cost = worker.stream_chat([{"role": "user", "content": "hi"}], sq, reasoning="off")

        self.assertIn("[WORKER] Prefilling prompt...", hb_out.getvalue())
        self.assertIn("$0.74/hr GPU", summary)
        self.assertIn("$1.18/hr container", summary)
        self.assertIn("total (~$", summary)
        self.assertGreater(cost, 0.0)

        # 4. Target printed BEFORE worker.stream_chat.spawn, Streaming... ONLY on first tok, \x1e> prefix, pluralization
        with tempfile.TemporaryDirectory() as td:
            out_buf = io.StringIO()
            spawn_snapshots: list[str] = []

            class _FakeCall:
                def get(self, timeout: float | None = None) -> tuple[str, float]:
                    _ = timeout
                    return ("3bit | 4 tok | 0.5s | est ~$0.0002 total", 0.0002)

            class _FakeStreamMethod:
                def spawn(self, messages: Any, **kwargs: Any) -> _FakeCall:
                    _ = messages
                    spawn_snapshots.append(out_buf.getvalue())
                    q_obj = kwargs["stream_q"]
                    q_obj.put(("tok", "Line one\n> quoted line", 0.0))
                    q_obj.put(("__DONE__", "3bit | 4 tok | 0.5s | est ~$0.0002 total", 0.0002))
                    return _FakeCall()

            class _FakeWorkerCls:
                def __init__(self, **_kwargs: Any) -> None:
                    self.stream_chat = _FakeStreamMethod()

            with (
                mock.patch.object(q4, "Qwen4Worker", _FakeWorkerCls),
                contextlib.redirect_stdout(out_buf),
            ):
                q4.main(prompt="Hello world", output_dir=td)

            full_out = out_buf.getvalue()
            self.assertEqual(len(spawn_snapshots), 1)
            # Target printed BEFORE spawn; Streaming... NOT printed before spawn
            self.assertIn("[1/1] Target → Hello_world_qwen4_3bit_001.md", spawn_snapshots[0])
            self.assertNotIn("Streaming...", spawn_snapshots[0])
            # Single prompt pluralization + Streaming... after first token + RS prefix on assistant lines
            self.assertIn("Job: 1 prompt |", full_out)
            self.assertIn("[1/1] Streaming...", full_out)
            self.assertIn(f"{ASSISTANT_STREAM_PREFIX}> Line one", full_out)
            self.assertIn(f"{ASSISTANT_STREAM_PREFIX}> > quoted line", full_out)
            self.assertLess(full_out.index("Target →"), full_out.index("Streaming..."))
            self.assertLess(full_out.index("Streaming..."), full_out.index(f"{ASSISTANT_STREAM_PREFIX}> Line one"))

            # Multi-prompt manifest uses plural "2 prompts"
            manifest_path = Path(td) / "batch.txt"
            manifest_path.write_text("First prompt\n---\nSecond prompt\n", encoding="utf-8")
            out_buf2 = io.StringIO()
            with (
                mock.patch.object(q4, "Qwen4Worker", _FakeWorkerCls),
                contextlib.redirect_stdout(out_buf2),
            ):
                q4.main(manifest=str(manifest_path), output_dir=td)
            self.assertIn("Job: 2 prompts |", out_buf2.getvalue())


class TestLane2HUDFocusAndState(unittest.TestCase):
    def test_resolve_warm_status_never_cold_alongside_active_worker_stages(self) -> None:
        active_stages = (
            "LOADING MODEL",
            "MODEL READY",
            "PREFILLING",
            "STREAMING",
            "EDITING",
            "UPSCALING",
            "SAVED",
            "FINISHING",
        )
        for stg in active_stages:
            is_warm, lbl = resolve_warm_status(0, [], is_running=True, op_stage=stg)
            self.assertTrue(is_warm, f"expected warm for {stg}")
            self.assertEqual(lbl, "● WARM")
            self.assertNotIn("COLD", lbl)

        self.assertEqual(
            resolve_warm_status(1, ["qwen4-35b-a3b-cloudroom"], is_running=False, op_stage="IDLE"),
            (True, "● HOT(1)"),
        )
        self.assertEqual(
            resolve_warm_status(0, [], is_running=True, op_stage="BOOTING WORKER"),
            (False, "◌ BOOTING"),
        )
        self.assertEqual(
            resolve_warm_status(0, [], is_running=False, op_stage="IDLE"),
            (False, "○ COLD"),
        )
        self.assertEqual(
            resolve_warm_status(None, [], is_running=False, op_stage="IDLE"),
            (False, ""),
        )

    def test_split_stopwatch_phases_live_cost_and_active_state_sidebar(self) -> None:
        self.assertEqual(format_stopwatch_phases(job_started_at=None), "IDLE")
        self.assertEqual(
            format_stopwatch_phases(job_started_at=100.0, now=112.4, is_running=True),
            "BOOT 12.4s",
        )
        self.assertEqual(
            format_stopwatch_phases(
                job_started_at=100.0,
                model_ready_at=112.4,
                now=115.8,
                is_running=True,
                op_stage="PREFILLING",
            ),
            "BOOT 12.4s · PREFILL 03.4s",
        )
        self.assertEqual(
            format_stopwatch_phases(
                job_started_at=100.0,
                model_ready_at=112.4,
                first_token_at=115.8,
                job_ended_at=120.0,
                is_running=False,
            ),
            "BOOT 12.4s · GEN 04.2s",
        )

        # estimate_live_cost_usd
        self.assertIsNone(estimate_live_cost_usd(10.0, 1.18, is_running=True, is_local=True))
        self.assertAlmostEqual(
            estimate_live_cost_usd(36.0, 1.18, is_running=True) or 0.0,
            0.0118,
            places=6,
        )
        self.assertAlmostEqual(
            estimate_live_cost_usd(36.0, 1.18, final_cost_usd=0.0042, is_running=False) or 0.0,
            0.0042,
            places=6,
        )

        # // ACTIVE STATE sidebar tokens (LLM + non-LLM)
        llm_state = {
            "chat_mode": "chat",
            "session_file": "/home/u/qwen4/sessions/session_003.json",
            "quant": "4bit",
            "ctx_size": 131072,
            "temperature": 0.2,
            "reasoning": "on",
            "context_files": "a.py, b.py",
            "prompt": "Audit this diff carefully",
        }
        toks = build_active_state_tokens(
            "llm",
            llm_state,
            session_turns=4,
            tok_summary="~12.3K+8K/128K",
            est_usd=0.0034,
            auto_bumps=["AUTO: 128K", "AUTO: L40S"],
        )
        self.assertIn(("class:sidebar.header", "\n // ACTIVE STATE\n"), toks)
        rendered = "".join(t for _, t in toks)
        for expected in (
            "session_003.json",
            "turn 4",
            "CHAT",
            "quant 4bit",
            "ctx 128K",
            "temp 0.2",
            "reason on",
            "files 2",
            "draft 25c",
            "TOK: ~12.3K+8K/128K",
            "EST: $0.0034",
            "AUTO: 128K · AUTO: L40S",
        ):
            self.assertIn(expected, rendered)

        img_toks = build_active_state_tokens(
            "image-edit",
            {"input_path": "/tmp/photo.png", "steps": 4, "style": "anything2real"},
            est_usd=0.0022,
            gpu_label="L40S",
        )
        img_txt = "".join(t for _, t in img_toks)
        self.assertIn("gpu L40S", img_txt)
        self.assertIn("input photo.png", img_txt)
        self.assertIn("steps 4", img_txt)
        self.assertIn("EST: $0.0022", img_txt)

    def test_focus_borders_app_version_single_stage_running_cancel_and_structured_roles(self) -> None:
        # 1. Focused vs unfocused border & label contrast without cyan border bloat
        self.assertEqual(resolve_frame_styles(True), ("class:frame.border.active", "class:frame.label.active"))
        self.assertEqual(resolve_frame_styles(False), ("class:frame.border", "class:frame.label"))
        style = build_prompt_toolkit_style_dict()
        self.assertNotEqual(style["frame.border"], style["frame.border.active"])
        self.assertNotEqual(style["frame.label"], style["frame.label.active"])
        self.assertNotIn("#15FFFF", style["frame.border"])
        self.assertNotIn("#15FFFF", style["frame.border.active"])
        self.assertIn(TOKENS["metal950"], style["badge.warm"])
        self.assertIn(TOKENS["success"], style["badge.warm"])

        # 2. APP_VERSION & 4NDR0BURST header title (3LECTRIC6LASS moved off title) + single STAGE:
        self.assertRegex(APP_VERSION, r"^\d+\.\d+\.\d+$")
        self.assertEqual(WORDMARK, "4NDR0BURST")
        app_src = (ROOT / "tui" / "app.py").read_text(encoding="utf-8")
        self.assertIn('f"{WORDMARK} v{APP_VERSION}"', app_src)
        self.assertNotIn("3LECTRIC6LASS", app_src.split("def render_header", 1)[1].split("def render_hud_strip", 1)[0])
        self.assertIn('[REPLY] Sent ({len(dispatched_prompt)}c)', app_src)

        # 3. Active-run cancel footer (both workbench and console footers surface c cancel / x stop)
        wb_run_toks = build_workbench_footer_tokens("llm", True, is_running=True)
        wb_run_txt = "".join(t for _, t in wb_run_toks)
        self.assertIn("c cancel", wb_run_txt)
        self.assertIn("x stop", wb_run_txt)
        self.assertIn(("class:footer.key.danger", "c"), wb_run_toks)

        con_run_toks = build_console_footer_tokens("llm", is_running=True)
        con_run_txt = "".join(t for _, t in con_run_toks)
        self.assertIn("c cancel", con_run_txt)
        self.assertIn("x stop", con_run_txt)
        self.assertIn(("class:footer.key.danger", "c"), con_run_toks)

        # 4. Structured assistant roles in classify_console_line & detect_stage
        self.assertEqual(classify_console_line("[ERROR] inside model text", is_assistant=True), "class:console.model")
        self.assertEqual(classify_console_line("> quoted diff line", is_assistant=False), "class:console.stream")
        self.assertEqual(classify_console_line("> legacy model line", is_assistant=None), "class:console.model")
        self.assertEqual(classify_console_line("[WORKER] Starting llama-server...", is_assistant=False), "class:console.dim")

        self.assertEqual(detect_stage("[WORKER] Starting llama-server on NVIDIA L4...", "BOOTING WORKER"), "LOADING MODEL")
        self.assertEqual(detect_stage("[WORKER] llama-server ready.", "LOADING MODEL"), "MODEL READY")
        self.assertEqual(detect_stage("[WORKER] Prefilling prompt... (3.1s elapsed)", "MODEL READY"), "PREFILLING")
        self.assertEqual(detect_stage("[1/1] Streaming...", "PREFILLING"), "STREAMING")
        self.assertEqual(detect_stage("plain token", "PREFILLING", is_assistant=True), "STREAMING")
        self.assertEqual(detect_stage("> non-assistant quote", "MODEL READY", is_assistant=False), "MODEL READY")


class TestLane3LayoutWrappingAndCopy(unittest.TestCase):
    def test_hud_strip_dedup_ellipsis_and_responsive_autocollapse(self) -> None:
        # 1. Sub-header removes duplicate right-aligned keybinds & duplicate STAGE:, uses explicit ellipsis
        long_prompt = "Audit this entire repository for race conditions and memory leaks across workers"
        hud_toks = build_hud_strip_tokens(
            "Qwen4-35B-A3B Cloudroom",
            "llm",
            {"chat_mode": "chat", "prompt": long_prompt},
            cols=100,
            tok_summary="~1.2K+8K/64K",
            est_usd=0.0011,
            has_verified_patch=True,
            saved_path="/home/u/qwen4/outputs/audit_qwen4_3bit_001.md",
        )
        hud_txt = "".join(t for _, t in hud_toks)
        self.assertIn("CHAT", hud_txt)
        self.assertIn("TOK: ~1.2K+8K/64K", hud_txt)
        self.assertIn(f"DRAFT: {len(long_prompt)}c", hud_txt)
        self.assertIn("EST: $0.0011", hud_txt)
        self.assertIn("PATCH OK [a] apply", hud_txt)
        self.assertNotIn("STAGE:", hud_txt)
        self.assertNotIn("[O]", hud_txt)
        self.assertNotIn("[z]", hud_txt)
        self.assertNotIn("open .md", hud_txt)

        # Wide HUD includes clipped prompt with explicit '…'
        hud_wide = "".join(
            t
            for _, t in build_hud_strip_tokens(
                "Qwen4",
                "llm",
                {"chat_mode": "chat", "prompt": long_prompt},
                cols=160,
            )
        )
        self.assertIn("prompt:", hud_wide)
        self.assertIn("…", hud_wide)

        # 2. truncate_with_ellipsis across edge widths
        self.assertEqual(truncate_with_ellipsis("", 10), "")
        self.assertEqual(truncate_with_ellipsis("short", 10), "short")
        self.assertEqual(truncate_with_ellipsis("line1\nline2", 10), "line1…")
        self.assertEqual(truncate_with_ellipsis("abcdefghij", 5), "abcd…")
        self.assertEqual(truncate_with_ellipsis("abcdefghij", 1), "…")
        self.assertEqual(truncate_with_ellipsis("abcdefghij", 0), "")

        # 3. Responsive <120 cols auto-collapse & z zoom <-> z unzoom footer flip
        self.assertEqual(AUTO_COLLAPSE_COLS, 120)
        self.assertFalse(should_show_navigation(119, console_focused=True, console_expanded=False))
        self.assertTrue(should_show_navigation(119, console_focused=False, console_expanded=False))
        self.assertFalse(should_show_navigation(119, console_focused=False, console_expanded=True))
        self.assertTrue(should_show_navigation(120, console_focused=True, console_expanded=True))

        wb_unzoomed = "".join(t for _, t in build_workbench_footer_tokens("llm", True, is_zoomed=False))
        wb_zoomed = "".join(t for _, t in build_workbench_footer_tokens("llm", True, is_zoomed=True))
        self.assertIn("z zoom", wb_unzoomed)
        self.assertIn("z unzoom", wb_zoomed)

        con_unzoomed = "".join(t for _, t in build_console_footer_tokens("llm", is_zoomed=False))
        con_zoomed = "".join(t for _, t in build_console_footer_tokens("llm", is_zoomed=True))
        self.assertIn("z zoom", con_unzoomed)
        self.assertIn("z unzoom", con_zoomed)

    def test_word_boundary_wrap_hanging_gutter_url_safety_and_logical_yank(self) -> None:
        # 1. Assistant line wraps at word boundaries with hanging '> ' continuation gutter
        asst_line = "> - First bullet with several distinct words that should wrap cleanly at spaces"
        wrapped = wrap_console_line(asst_line, 34, is_assistant=True)
        self.assertGreater(len(wrapped), 1)
        self.assertFalse(wrapped[0][1])
        self.assertTrue(all(is_cont for _, is_cont in wrapped[1:]))
        self.assertTrue(all(seg.startswith("> ") for seg, _ in wrapped))
        # Bullet hanging indent on continuation lines (">   ...")
        self.assertTrue(all(seg.startswith(">   ") for seg, _ in wrapped[1:]))
        # No word split mid-word ("several", "distinct", "cleanly" stay intact)
        joined_words = " ".join(seg.removeprefix("> ").strip() for seg, _ in wrapped)
        self.assertEqual(joined_words, asst_line.removeprefix("> "))

        # 2. Copy-safe URLs stay intact on a single display row even when exceeding width
        long_url = "https://modal.com/apps/4ndr0666/main/deployed/qwen4-35b-a3b-cloudroom?run=ap-1234567890"
        url_wrapped = wrap_console_line(f"View run at {long_url} now", 36, is_assistant=False)
        self.assertTrue(any(long_url in seg for seg, _ in url_wrapped), f"URL split across rows: {url_wrapped}")

        # 3. Logical line yank (y) recovers full unwrapped line from any display row
        logical: list[tuple[str, bool | None]] = [
            (asst_line, True),
            ("plain second line", False),
        ]
        disp_meta: list[tuple[int, bool | None, bool]] = []
        disp_rows: list[str] = []
        for lidx, (raw_ln, role) in enumerate(logical):
            for seg, is_cont in wrap_console_line(raw_ln, 34, is_assistant=role):
                disp_rows.append(seg)
                disp_meta.append((lidx, role, is_cont))
        disp_to_log = [m[0] for m in disp_meta]

        # Yanking a continuation row returns the entire unwrapped logical line once without '> '
        yanked_single = extract_logical_yank_text(logical, disp_to_log, start_row=1, end_row=1)
        self.assertEqual(yanked_single, asst_line.removeprefix("> "))

        # Yanking across all rows deduplicates wrapped rows of logical line 0
        yanked_all = extract_logical_yank_text(logical, disp_to_log, start_row=0, end_row=len(disp_rows) - 1)
        self.assertEqual(yanked_all, f"{asst_line.removeprefix('> ')}\nplain second line")

        # Character-wise visual selection across synthetic wrap joins cleanly back to one logical line
        raw_sel = "\n".join(disp_rows[:2])
        unwrapped = unwrap_selected_display_text(raw_sel, disp_meta, start_row=0)
        self.assertNotIn("\n", unwrapped)
        self.assertNotIn("> ", unwrapped)

    def test_abbreviated_exec_line_debug_log_copy_hygiene_and_scrollbar_visibility(self) -> None:
        # 1. Abbreviated echoed '$ modal run' omits transport paths & shortens script/session basenames
        argv = [
            "modal",
            "run",
            "/home/antigravity/4ndr0666/4ndr0burst/tabs/llm/modal_qwen4.py",
            "--quant",
            "3bit",
            "--prompt-file",
            "/home/u/.local/state/4ndr0burst/transport/qwen4_prompt_123.txt",
            "--system-file",
            "/home/u/.local/state/4ndr0burst/transport/qwen4_system_123.txt",
            "--session-file",
            "/home/u/qwen4/sessions/session_007.json",
            "--output-dir",
            "/home/u/qwen4/outputs",
            "--ctx-size",
            "65536",
        ]
        abbr = format_abbreviated_exec_line(argv, {"MODAL_GPU": "L4"})
        self.assertTrue(abbr.startswith("$ MODAL_GPU=L4 modal run modal_qwen4.py"))
        self.assertIn("--session-file session_007.json", abbr)
        self.assertIn("--quant 3bit", abbr)
        self.assertIn("--ctx-size 65536", abbr)
        self.assertNotIn("--prompt-file", abbr)
        self.assertNotIn("--system-file", abbr)
        self.assertNotIn("--output-dir", abbr)
        self.assertNotIn("/home/antigravity", abbr)

        # Full command preserved in debug/session log
        with tempfile.TemporaryDirectory() as td:
            log_file = Path(td) / "cache" / "exec_debug.log"
            full_cmd = "MODAL_GPU=L4 " + " ".join(argv)
            written = record_exec_debug_log(full_cmd, log_path=log_file)
            self.assertEqual(written, log_file)
            self.assertTrue(log_file.is_file())
            self.assertIn("--prompt-file", log_file.read_text(encoding="utf-8"))
            self.assertEqual(stat.S_IMODE(log_file.parent.stat().st_mode), 0o700)

        # 2. // LLM ACTIONS rename, keycap styling, .patch + check spacing, [t] vs [O] clarity
        act_idle = build_llm_actions_tokens(has_verified_patch=False, session_bloat_tokens=0)
        act_idle_txt = "".join(t for _, t in act_idle)
        self.assertIn("// LLM ACTIONS", act_idle_txt)
        self.assertNotIn("// PRESET USAGE", act_idle_txt)
        self.assertIn("[t] transcript (TUI)", act_idle_txt)
        self.assertIn("[O] open .md (nvim)", act_idle_txt)
        self.assertIn("[a] apply .patch + check", act_idle_txt)
        self.assertIn(("class:keycap", "[a]"), act_idle)

        act_hot = build_llm_actions_tokens(has_verified_patch=True, session_bloat_tokens=15000)
        self.assertIn(("class:param.hint.active", "[a]"), act_hot)
        self.assertIn("+15.0K prior sess tok", "".join(t for _, t in act_hot))

        # 3. Unified '│' / '·' footer separators, 'r send' casing, explicit [t] vs [O] in footers
        wb_txt = "".join(t for _, t in build_workbench_footer_tokens("llm", True))
        self.assertIn(" │ ", wb_txt)
        self.assertIn(" · ", wb_txt)
        self.assertIn("t transcript (TUI)", wb_txt)
        self.assertIn("O open .md (nvim)", wb_txt)
        self.assertIn("r run", wb_txt)

        con_txt = "".join(t for _, t in build_console_footer_tokens("llm"))
        self.assertIn(" │ ", con_txt)
        self.assertIn(" · ", con_txt)
        self.assertIn("r send", con_txt)
        self.assertIn("t transcript (TUI)", con_txt)
        self.assertIn("O open .md (nvim)", con_txt)

        # 4. Tag casing normalization ([WORKER] vs [CHAT])
        self.assertEqual(normalize_console_tag("[worker] llama-server ready.", is_assistant=False), "[WORKER] llama-server ready.")
        self.assertEqual(normalize_console_tag("[CHAT] Turn saved.", is_assistant=False), "[CHAT] Turn saved.")
        self.assertEqual(normalize_console_tag("[worker] literal in model output", is_assistant=True), "[worker] literal in model output")

        # 5. Tail-locked scrollbar hides 'v' arrow at bottom
        self.assertEqual(scrollbar_arrow_visibility(scroll_offset=0, visible_height=20, total_lines=10), (False, False))
        self.assertEqual(scrollbar_arrow_visibility(scroll_offset=0, visible_height=20, total_lines=50), (False, True))
        self.assertEqual(scrollbar_arrow_visibility(scroll_offset=10, visible_height=20, total_lines=50), (True, True))
        self.assertEqual(scrollbar_arrow_visibility(scroll_offset=30, visible_height=20, total_lines=50), (True, False))
        self.assertEqual(scrollbar_arrow_visibility(scroll_offset=35, visible_height=20, total_lines=50), (True, False))


class TestPrePushHardeningChecks(unittest.TestCase):
    """Pre-push guarantees: zero \\x1e leakage, v0.4.3-v0.4.6 parity, and c/C/edit keybind isolation."""

    def test_zero_assistant_stream_prefix_leakage_across_all_persisted_and_yanked_outputs(self) -> None:
        modal_stub = _make_mock_modal_module()
        q4 = _load_modal_script("modal_qwen4_leak_check", "tabs/llm/modal_qwen4.py", modal_stub)
        # Build a drifted diff inside the streamed model response so verify_and_save_patch writes BOTH .patch and .raw.patch
        drifted_reply = (
            "Here is the fix:\n"
            "> quoted context line\n"
            "```diff\n"
            "--- a/app.py\n"
            "+++ b/app.py\n"
            "@@ -1,3 +1,3 @@\n"
            " line_10 = 10\n"
            "-line_11 = 11\n"
            "+line_11 = 110\n"
            " line_12 = 12\n"
            "```\n"
        )

        class _FakeCall:
            def get(self, timeout: float | None = None) -> tuple[str, float]:
                _ = timeout
                return ("0.4s | 42 tok | est ~$0.0001 total (~$0.0001 GPU; $0.74/hr GPU, $1.18/hr container)", 0.0001)

        class _FakeStreamChat:
            def spawn(
                self,
                messages: list[dict[str, str]],
                *,
                stream_q: Any,
                temperature: float,
                max_tokens: int,
                reasoning: str,
            ) -> _FakeCall:
                _ = (messages, temperature, max_tokens, reasoning)
                for line in drifted_reply.splitlines(keepends=True):
                    stream_q.put(("tok", line, 0.0))
                stream_q.put(("__DONE__", "0.4s | 42 tok | est ~$0.0001 total (~$0.0001 GPU; $0.74/hr GPU, $1.18/hr container)", 0.0001))
                return _FakeCall()

        class _FakeWorker:
            def __init__(self, **_kwargs: Any) -> None:
                self.stream_chat = _FakeStreamChat()

        with tempfile.TemporaryDirectory() as td:
            repo_dir = Path(td) / "repo"
            repo_dir.mkdir()
            target_py = repo_dir / "app.py"
            target_py.write_text(
                "\n".join(f"line_{i} = {i}" for i in range(1, 20)) + "\n",
                encoding="utf-8",
            )
            out_dir = Path(td) / "outputs"
            sess_file = Path(td) / "sessions" / "session_001.json"
            debug_log = Path(td) / "cache" / "exec_debug.log"

            stdout_buf = io.StringIO()
            with (
                mock.patch.object(q4, "Qwen4Worker", _FakeWorker),
                contextlib.redirect_stdout(stdout_buf),
            ):
                q4.main(
                    prompt="fix line 11 in app.py",
                    output_dir=str(out_dir),
                    session_file=str(sess_file),
                )

            streamed_stdout = stdout_buf.getvalue()
            # Stdout transport carries \x1e prefix for runner classification...
            self.assertIn(f"{ASSISTANT_STREAM_PREFIX}> ", streamed_stdout)

            # 1. Saved .md output must contain ZERO \x1e bytes
            md_files = list(out_dir.glob("*.md"))
            self.assertEqual(len(md_files), 1)
            md_bytes = md_files[0].read_bytes()
            self.assertNotIn(b"\x1e", md_bytes)

            # 2. session_*.json must contain ZERO \x1e bytes
            self.assertTrue(sess_file.is_file())
            self.assertNotIn(b"\x1e", sess_file.read_bytes())

            # 3. .patch AND .raw.patch (via auto-reanchor) must contain ZERO \x1e bytes
            pcheck = verify_and_save_patch(md_files[0], repo_root=repo_dir)
            self.assertTrue(pcheck.ok, pcheck.detail)
            self.assertIsNotNone(pcheck.patch_path)
            assert pcheck.patch_path is not None
            raw_patch_path = md_files[0].with_suffix(".raw.patch")
            self.assertTrue(pcheck.patch_path.is_file())
            self.assertTrue(raw_patch_path.is_file())
            self.assertNotIn(b"\x1e", pcheck.patch_path.read_bytes())
            self.assertNotIn(b"\x1e", raw_patch_path.read_bytes())

            # 4. exec_debug.log must contain ZERO \x1e bytes (even if passed stray RS byte)
            record_exec_debug_log(f"MODAL_GPU=L4 modal run modal_qwen4.py {ASSISTANT_STREAM_PREFIX}", log_path=debug_log)
            self.assertTrue(debug_log.is_file())
            self.assertNotIn(b"\x1e", debug_log.read_bytes())

            # 5. Stream parsing + clipboard yank (both line-wise and char-wise) must contain ZERO \x1e bytes
            logical: list[tuple[str, bool | None]] = []
            for raw_ln in streamed_stdout.splitlines():
                ev = parse_stream_line(raw_ln)
                self.assertNotIn(ASSISTANT_STREAM_PREFIX, ev.text)
                logical.append((ev.text, ev.is_assistant))
            # Also include a synthetic raw \x1e line to confirm defense-in-depth stripping in yank helpers
            logical.append((f"{ASSISTANT_STREAM_PREFIX}> defensive check line", True))

            disp_meta: list[tuple[int, bool | None, bool]] = []
            disp_rows: list[str] = []
            for lidx, (ln_text, role) in enumerate(logical):
                for seg, is_cont in wrap_console_line(ln_text, 40, is_assistant=role):
                    disp_rows.append(seg)
                    disp_meta.append((lidx, role, is_cont))
            disp_to_log = [m[0] for m in disp_meta]

            yanked_lines = extract_logical_yank_text(
                logical,
                disp_to_log,
                start_row=0,
                end_row=len(disp_rows) - 1,
                strip_assistant_prefix=True,
            )
            self.assertNotIn(ASSISTANT_STREAM_PREFIX, yanked_lines)
            self.assertIn("> quoted context line", yanked_lines)

            unwrapped_sel = unwrap_selected_display_text(
                "\n".join(disp_rows) + f"\n{ASSISTANT_STREAM_PREFIX}> tail",
                disp_meta,
                start_row=0,
            )
            self.assertNotIn(ASSISTANT_STREAM_PREFIX, unwrapped_sel)

    def test_v043_to_v046_feature_parity_and_c_keybind_isolation(self) -> None:
        # 1. Confirm v0.4.3-v0.4.6 symbols are intact in core.llm_workbench and wired in tui/app.py
        wb_src = (ROOT / "core" / "llm_workbench.py").read_text(encoding="utf-8")
        app_src = (ROOT / "tui" / "app.py").read_text(encoding="utf-8")
        for sym in (
            "reanchor_unified_diff",
            "find_latest_session",
            "render_session_transcript",
            "parse_context_overflow",
        ):
            self.assertIn(f"def {sym}(", wb_src)
        self.assertIn("reanchor_unified_diff(", wb_src)
        for sym in ("find_latest_session", "render_session_transcript", "parse_context_overflow"):
            self.assertIn(f"{sym}(", app_src)
        self.assertIn("verify_and_save_patch", app_src)

        # 2. AST-verify 'c' vs 'C' keybind isolation and non-collision with inline editing
        tree = ast.parse(app_src)
        c_bindings: list[tuple[str, str, str]] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "add"
                    and dec.args
                    and isinstance(dec.args[0], ast.Constant)
                    and dec.args[0].value in ("c", "C")
                ):
                    filt = ""
                    for kw in dec.keywords:
                        if kw.arg == "filter":
                            filt = ast.unparse(kw.value)
                    c_bindings.append((str(dec.args[0].value), node.name, filt))

        self.assertEqual(
            sorted(c_bindings),
            [
                ("C", "_continue_llm_output", "not_editing"),
                ("c", "_clear_or_cancel_console", "not_editing"),
            ],
        )


class TestPatchTargetResolutionAndSessionContext(unittest.TestCase):
    def test_single_attached_file_alias_drifted_hunks_and_apply(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            target = td_path / "m3u8.user.js"
            filler = [f"// filler line {i}" for i in range(1, 2201)]
            file_lines = [
                "// ==UserScript==",
                "// @name         4ndr0tools - m3u8++",
                "// @grant        GM_download",
                "// @run-at       document-start",
                "// ==/UserScript==",
                *filler,
                "const barBtn = bar.querySelector('.number-indicator');",
                "function initWidget() {",
                "    rootDiv.style.display = 'none';",
                "}",
            ]
            target.write_text("\n".join(file_lines) + "\n", encoding="utf-8")

            # LLM hallucinates filename from @name, drifts line numbers by ~2100 lines, and miscounts hunks
            md = td_path / "reply.md"
            md.write_text(
                "```diff\n"
                "--- a/4ndr0tools - m3u8++.user.js\n"
                "+++ b/4ndr0tools - m3u8++.user.js\n"
                "@@ -2,3 +2,5 @@\n"
                " // @grant        GM_download\n"
                "+// @grant        GM_registerMenuCommand\n"
                " // @run-at       document-start\n"
                "@@ -109,3 +110,9 @@\n"
                " const barBtn = bar.querySelector('.number-indicator');\n"
                "+rootDiv.style.right = '10px';\n"
                "+rootDiv.style.bottom = '10px';\n"
                " function initWidget() {\n"
                "```\n",
                encoding="utf-8",
            )

            res = verify_and_save_patch(md, repo_root=None, context_files=[target])
            self.assertTrue(res.ok, res.detail)
            self.assertIn("auto-reanchored 2 hunk(s)", res.detail)
            self.assertIsNotNone(res.patch_path)
            assert res.patch_path is not None
            patch_txt = res.patch_path.read_text(encoding="utf-8")
            self.assertIn("--- a/m3u8.user.js", patch_txt)
            self.assertIn("+++ b/m3u8.user.js", patch_txt)
            self.assertTrue(md.with_suffix(".raw.patch").is_file())

            ok, msg = apply_verified_patch(res)
            self.assertTrue(ok, msg)
            updated = target.read_text(encoding="utf-8")
            self.assertIn("GM_registerMenuCommand", updated)
            self.assertIn("rootDiv.style.right = '10px';", updated)

    def test_subdirectory_attached_file_and_ambiguous_basename_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "src").mkdir()
            (repo / "dist").mkdir()
            src_file = repo / "src" / "tool.user.js"
            dist_file = repo / "dist" / "tool.user.js"
            body = "const a = 1;\nconst b = 2;\nconst c = 3;\n"
            src_file.write_text(body, encoding="utf-8")
            dist_file.write_text(body, encoding="utf-8")

            # LLM drops src/ prefix in diff header
            raw_diff = (
                "--- a/tool.user.js\n"
                "+++ b/tool.user.js\n"
                "@@ -1,3 +1,3 @@\n"
                " const a = 1;\n"
                "-const b = 2;\n"
                "+const b = 42;\n"
                " const c = 3;\n"
            )

            # Without context_files, ambiguous src/ vs dist/ MUST fail closed
            re_none, _, note = reanchor_unified_diff(raw_diff, repo)
            self.assertIsNone(re_none)
            self.assertIn("not found", note)

            # With context_files specifying src/tool.user.js, resolves deterministically
            re_ok, hunks, _ = reanchor_unified_diff(raw_diff, repo, context_files=[src_file])
            self.assertIsNotNone(re_ok)
            assert re_ok is not None
            self.assertEqual(hunks, 1)
            self.assertIn("--- a/src/tool.user.js", re_ok)
            self.assertIn("+++ b/src/tool.user.js", re_ok)

            # Unique nested file resolves even without context_files
            unique_file = repo / "src" / "unique_mod.js"
            unique_file.write_text(body, encoding="utf-8")
            resolved_p, resolved_rel = _resolve_diff_target("unique_mod.js", repo)
            self.assertEqual(resolved_p, unique_file.resolve())
            self.assertEqual(resolved_rel, "src/unique_mod.js")

            # Traversal still blocked even when context_files is provided
            bad_p, _ = _resolve_diff_target("../tool.user.js", repo, context_files=[src_file], single_file_diff=True)
            self.assertIsNone(bad_p)

    def test_tui_session_context_and_presets_verbatim_path_rules(self) -> None:
        app_src = (ROOT / "tui" / "app.py").read_text(encoding="utf-8")
        self.assertIn("session_context_files", app_src)
        self.assertIn("session_repo_root", app_src)
        self.assertIn("context_files=dispatched_ctx_paths", app_src)

        presets = load_presets(ROOT / "tabs" / "llm" / "presets.toml")
        for pid in ("audit-diff", "refactor-diff"):
            self.assertIn(pid, presets)
            sys_prompt = presets[pid].system_prompt
            self.assertIn("=== FILE: <path> ===", sys_prompt)
            self.assertIn("@name", sys_prompt)


class TestUpscaleMultiSelectBatch(unittest.TestCase):
    def test_upscale_input_path_multi_select_manifest_and_validation(self) -> None:
        tabs = load_catalog(ROOT / "tabs")
        by_id = {t.tab_id: t for t in tabs}
        kd = by_id["upscale"].entries[0]
        kd_params = {p.name: p for p in kd.params}
        self.assertEqual(kd_params["input_path"].kind, "files")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            img1 = d / "shot one.png"
            img2 = d / "shot_two.jpg"
            sub = d / "nested"
            sub.mkdir()
            img3 = sub / "shot_three.webp"
            for p in (img1, img2, img3):
                p.write_bytes(b"fake")

            raw_multi = f'"{img1}", {img2}, {sub}'
            st = initial_state_for_entry(kd)
            st["input_path"] = raw_multi

            # Validation passes when all paths exist, fails closed when any path is missing
            ok, msg = validate_entry_dispatch_inputs(kd, st, {})
            self.assertTrue(ok, msg)

            st_bad = dict(st, input_path=f"{img1}, {d / 'missing.png'}")
            ok_bad, msg_bad = validate_entry_dispatch_inputs(kd, st_bad, {})
            self.assertFalse(ok_bad)
            self.assertIn("missing.png", msg_bad)

            # Preview mode emits --manifest <3 files>
            cmd_preview, _ = build_command(kd, st, materialize_files=False)
            self.assertIn("--manifest", cmd_preview)
            self.assertNotIn("--input-path", cmd_preview)
            self.assertEqual(cmd_preview[cmd_preview.index("--manifest") + 1], "<3 files>")

            # Materialized mode writes newline-delimited manifest transport file
            cmd_real, _ = build_command(kd, st, materialize_files=True)
            self.assertIn("--manifest", cmd_real)
            manifest_path = Path(cmd_real[cmd_real.index("--manifest") + 1])
            self.assertTrue(manifest_path.is_file())
            lines = manifest_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines, [str(img1), str(img2), str(sub)])

            # Single file still emits --input-path
            st_single = dict(st, input_path=str(img1))
            cmd_single, _ = build_command(kd, st_single, materialize_files=False)
            self.assertIn("--input-path", cmd_single)
            self.assertNotIn("--manifest", cmd_single)
            self.assertEqual(cmd_single[cmd_single.index("--input-path") + 1], str(img1))



class TestImageEditMultiInput(unittest.TestCase):
    def test_image_edit_multi_input_catalog_validation_and_commands(self) -> None:
        tabs = load_catalog(ROOT / "tabs")
        by_id = {t.tab_id: t for t in tabs}
        fr = by_id["image-edit"].entries[0]
        fr_params = {p.name: p for p in fr.params}
        self.assertEqual(fr_params["input_path"].kind, "files")
        self.assertEqual(fr_params["ref_images"].kind, "files")
        self.assertEqual(fr_params["ref_images"].flag, "--ref-image")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            base_img = d / "person base.png"
            ref2 = d / "outfit_ref2.png"
            ref3 = d / "style_ref3.jpg"
            for p in (base_img, ref2, ref3):
                p.write_bytes(b"fake")

            # 1. Multi-select input_path -> --manifest (ordered)
            st = initial_state_for_entry(fr)
            st["input_path"] = f'"{base_img}", {ref2}'
            st["combine"] = True
            ok, msg = validate_entry_dispatch_inputs(fr, st, {})
            self.assertTrue(ok, msg)

            cmd_prev, _ = build_command(fr, st, materialize_files=False)
            self.assertIn("--manifest", cmd_prev)
            self.assertEqual(cmd_prev[cmd_prev.index("--manifest") + 1], "<2 files>")
            self.assertIn("--combine", cmd_prev)

            cmd_mat, _ = build_command(fr, st, materialize_files=True)
            mpath = Path(cmd_mat[cmd_mat.index("--manifest") + 1])
            self.assertEqual(mpath.read_text(encoding="utf-8").splitlines(), [str(base_img), str(ref2)])

            # 2. Single input_path + single ref_images -> --input-path + --ref-image
            st_ref1 = initial_state_for_entry(fr)
            st_ref1["input_path"] = str(base_img)
            st_ref1["ref_images"] = str(ref2)
            ok1, msg1 = validate_entry_dispatch_inputs(fr, st_ref1, {})
            self.assertTrue(ok1, msg1)
            cmd_ref1, _ = build_command(fr, st_ref1, materialize_files=False)
            self.assertEqual(cmd_ref1[cmd_ref1.index("--input-path") + 1], str(base_img))
            self.assertEqual(cmd_ref1[cmd_ref1.index("--ref-image") + 1], str(ref2))

            # 3. Single input_path + 2 ref_images -> --input-path + --ref-image-manifest
            st_ref2 = initial_state_for_entry(fr)
            st_ref2["input_path"] = str(base_img)
            st_ref2["ref_images"] = f"{ref2}, {ref3}"
            cmd_ref2_prev, _ = build_command(fr, st_ref2, materialize_files=False)
            self.assertEqual(cmd_ref2_prev[cmd_ref2_prev.index("--ref-image-manifest") + 1], "<2 files>")
            cmd_ref2_mat, _ = build_command(fr, st_ref2, materialize_files=True)
            rmpath = Path(cmd_ref2_mat[cmd_ref2_mat.index("--ref-image-manifest") + 1])
            self.assertEqual(rmpath.read_text(encoding="utf-8").splitlines(), [str(ref2), str(ref3)])

            # 4. Missing ref_images fails closed
            st_bad_ref = dict(st_ref1, ref_images=str(d / "missing_ref.png"))
            ok_bad, msg_bad = validate_entry_dispatch_inputs(fr, st_bad_ref, {})
            self.assertFalse(ok_bad)
            self.assertIn("missing_ref.png", msg_bad)

    def test_firered_worker_multi_input_order_and_ref_composition(self) -> None:
        modal_stub = _make_mock_modal_module()
        fr = _load_modal_script("test_modal_firered_multi", "tabs/image-edit/modal_firered_edit.py", modal_stub)

        captured_calls: list[list[bytes]] = []

        class _FakeRemote:
            def remote(self, images_bytes, **_kwargs):
                captured_calls.append(list(images_bytes))
                return b"PNG_OUT", "1024x1024 -> 2048x2048 | ok", 0.002

        class _FakeWorker:
            edit_bytes = _FakeRemote()

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            out_dir = d / "out"
            img1 = d / "img1.png"
            img2 = d / "img2.png"
            img3 = d / "img3.png"
            img1.write_bytes(b"IMG_1")
            img2.write_bytes(b"IMG_2")
            img3.write_bytes(b"IMG_3")

            with mock.patch.object(fr, "FireRedEditWorker", return_value=_FakeWorker()):
                # Case A: --manifest (2 files) + --combine
                m1 = d / "m1.txt"
                m1.write_text(f"{img1}\n{img2}\n", encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()):
                    fr.main(manifest=str(m1), output_dir=str(out_dir), combine=True)
                self.assertEqual(captured_calls[-1], [b"IMG_1", b"IMG_2"])

                # Case B: --input-path img1 + --ref-image img2 (combine=False still passes both!)
                with contextlib.redirect_stdout(io.StringIO()):
                    fr.main(input_path=str(img1), ref_image=str(img2), output_dir=str(out_dir), combine=False)
                self.assertEqual(captured_calls[-1], [b"IMG_1", b"IMG_2"])

                # Case C: --input-path img1 + --ref-image-manifest (img2, img3)
                rm = d / "rm.txt"
                rm.write_text(f"{img2}\n{img3}\n", encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()):
                    fr.main(input_path=str(img1), ref_image_manifest=str(rm), output_dir=str(out_dir), combine=False)
                self.assertEqual(captured_calls[-1], [b"IMG_1", b"IMG_2", b"IMG_3"])

if __name__ == "__main__":
    unittest.main()
