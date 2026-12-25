"""Shared non-TTY Modal/local subprocess runner with ANSI stripping and cost telemetry.

Zero third-party dependencies (pure Python stdlib asyncio + subprocess).
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import signal
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07|\r")
COST_RE = re.compile(r"\$([0-9]+\.[0-9]{2,6})")


def strip_ansi(line: str) -> str:
    """Remove ANSI CSI/OSC sequences and carriage returns from streamed output."""
    return ANSI_RE.sub("", line).rstrip("\n")


def extract_cost_usd(line: str) -> float | None:
    """Parse a USD dollar figure from a Modal runner telemetry line if present."""
    if "est" not in line.lower() and "cost" not in line.lower() and "$" not in line:
        return None
    m = COST_RE.search(line)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def build_clean_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Construct a non-TTY, color-free, unbuffered subprocess environment."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["NO_COLOR"] = "1"
    env["TERM"] = "dumb"
    term_cols = shutil.get_terminal_size((140, 40)).columns
    env["COLUMNS"] = str(max(100, term_cols - 34))
    if extra_env:
        env.update(extra_env)
    return env


@dataclass
class RunResult:
    returncode: int
    elapsed_s: float
    last_cost_usd: float | None
    cancelled: bool = False


class AsyncProcessRunner:
    """Single-slot non-blocking subprocess runner with clean cancellation."""

    def __init__(self) -> None:
        self._proc: asyncio.subprocess.Process | None = None
        self._cancelled: bool = False

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def cancel(self) -> bool:
        """Terminate the active subprocess group cleanly (SIGTERM -> SIGKILL fallback)."""
        proc = self._proc
        if proc is None or proc.returncode is not None:
            return False
        self._cancelled = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return True
        except PermissionError:
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                proc.kill()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass
        return True

    async def run(
        self,
        argv: list[str],
        *,
        extra_env: dict[str, str] | None = None,
        on_line: Callable[[str], Awaitable[None] | None],
        timeout_s: float | None = None,
    ) -> RunResult:
        """Execute argv with stdin=DEVNULL, streaming cleaned lines via on_line."""
        if self.is_running:
            raise RuntimeError("A job is already running; cancel it before starting another.")

        self._cancelled = False
        t0 = time.monotonic()
        last_cost: float | None = None
        env = build_clean_env(extra_env)

        self._proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        assert self._proc.stdout is not None

        async def _pump() -> None:
            nonlocal last_cost
            assert self._proc is not None and self._proc.stdout is not None
            while True:
                raw = await self._proc.stdout.readline()
                if not raw:
                    break
                text = strip_ansi(raw.decode("utf-8", errors="replace"))
                if not text:
                    continue
                parsed = extract_cost_usd(text)
                if parsed is not None:
                    last_cost = parsed
                res = on_line(text)
                if asyncio.iscoroutine(res):
                    await res

        try:
            if timeout_s is not None:
                await asyncio.wait_for(_pump(), timeout=timeout_s)
            else:
                await _pump()
            rc = await self._proc.wait()
        except asyncio.TimeoutError:
            await self.cancel()
            res = on_line(f"[TIMEOUT] Process exceeded {timeout_s:.0f}s and was terminated.")
            if asyncio.iscoroutine(res):
                await res
            rc = -15
        finally:
            self._proc = None

        return RunResult(
            returncode=rc,
            elapsed_s=time.monotonic() - t0,
            last_cost_usd=last_cost,
            cancelled=self._cancelled,
        )
