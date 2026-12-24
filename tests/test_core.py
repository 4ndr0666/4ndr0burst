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
    classify_console_line,
    detect_stage,
    extract_saved_artifact,
    format_saved_path,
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


if __name__ == "__main__":
    unittest.main()
