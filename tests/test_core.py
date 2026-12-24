"""Unit tests for 4ndr0burst core (stdlib unittest, zero third-party deps)."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from core.catalog import build_command, initial_state_for_entry, load_catalog
from core.io_helpers import atomic_write_text, next_numbered_path
from core.runner import AsyncProcessRunner, extract_cost_usd, strip_ansi
from core.theme_3lg import BRAND_GLYPH, SPEC_VERSION, TOKENS, build_prompt_toolkit_style_dict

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
        # Active filament carries the exact #15FFFF emitter
        self.assertIn("#15FFFF", style["tab.filament"])
        self.assertIn("#15FFFF", style["item.cursor"])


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


if __name__ == "__main__":
    unittest.main()
