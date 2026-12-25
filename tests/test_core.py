"""Unit tests for 4ndr0burst core & TUI helpers (stdlib unittest, zero third-party deps)."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from core.catalog import build_command, initial_state_for_entry, load_catalog
from core.io_helpers import (
    atomic_write_text,
    build_path_candidates_cmd,
    next_numbered_path,
    resolve_picker_root,
)
from core.runner import AsyncProcessRunner, extract_cost_usd, strip_ansi
from core.theme_3lg import BRAND_GLYPH, SPEC_VERSION, TOKENS, build_prompt_toolkit_style_dict
from tui.app import (
    active_nav_category,
    build_workbench_footer_tokens,
    classify_console_line,
    detect_stage,
    extract_saved_artifact,
    format_saved_path,
    validate_entry_dispatch_inputs,
    validate_numeric_param,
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
        from core.runner import build_clean_env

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
        from core.llm_workbench import compose_llm_payload, estimate_preflight_tokens, load_presets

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
        import subprocess
        from core.llm_workbench import apply_verified_patch, extract_unified_diff, verify_and_save_patch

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
            self.assertTrue(res.patch_path.is_file())

            applied, msg = apply_verified_patch(res)
            self.assertTrue(applied, msg)
            self.assertIn("b = 42", target.read_text(encoding="utf-8"))

    def test_continuation_prompt_and_warm_container_parser(self) -> None:
        from core.llm_workbench import build_continuation_prompt, parse_warm_containers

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
        import json
        from core.llm_workbench import (
            auto_mitigate_llm_state,
            estimate_preflight_tokens,
            format_compact_cmd_preview,
            load_presets,
        )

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
        import subprocess
        import textwrap
        from unittest import mock
        from core.llm_workbench import (
            PatchCheckResult,
            apply_verified_patch,
            load_presets,
            validate_llm_dispatch_inputs,
            verify_and_save_patch,
        )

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
        import ast
        from core.catalog import GPU_HOURLY_USD

        tabs = load_catalog(ROOT / "tabs")
        for t in tabs:
            for e in t.entries:
                if e.kind != "modal":
                    continue
                self.assertIsNotNone(e.script)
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
        import re

        style_keys = set(build_prompt_toolkit_style_dict().keys())
        app_src = (ROOT / "tui" / "app.py").read_text(encoding="utf-8")
        used = set(re.findall(r"class:([a-zA-Z0-9._-]+)", app_src))
        self.assertEqual(used - style_keys, set())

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
        import json
        from core.llm_workbench import (
            apply_verified_patch,
            compose_llm_payload,
            estimate_preflight_tokens,
            infer_verify_command,
            load_presets,
            verify_and_save_patch,
        )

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
        from core.llm_workbench import (
            apply_verified_patch,
            reanchor_unified_diff,
            verify_and_save_patch,
        )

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
        from core.llm_workbench import compose_llm_payload, load_presets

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
        import json
        from core.llm_workbench import (
            auto_mitigate_llm_state,
            estimate_preflight_tokens,
            load_presets,
            parse_context_overflow,
        )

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
        import json, os, time
        from core.llm_workbench import (
            build_continuation_prompt,
            find_latest_session,
            render_session_transcript,
        )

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


if __name__ == "__main__":
    unittest.main()
