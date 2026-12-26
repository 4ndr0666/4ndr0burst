"""Shared non-TTY Modal/local subprocess runner with ANSI stripping and cost telemetry.

Zero third-party dependencies (pure Python stdlib asyncio + subprocess).
"""

from __future__ import annotations

import asyncio
import inspect
import os
import re
import shutil
import signal
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

ANSI_RE = re.compile(r"\x1b\[[0-9;:?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\r")
COST_RE = re.compile(r"\$([0-9]+\.[0-9]{2,6})")
STREAM_READER_LIMIT = 4 * 1024 * 1024
_COST_TELEMETRY_MARKERS = ("est", "cost", "compute", "~$")


def strip_ansi(line: str) -> str:
    """Remove ANSI CSI/OSC sequences and carriage returns from streamed output."""
    return ANSI_RE.sub("", line).rstrip("\n")


def extract_cost_usd(line: str) -> float | None:
    """Parse a USD dollar figure from a Modal runner telemetry line if present."""
    if line.lstrip().startswith(">"):
        return None
    low = line.lower()
    if not any(marker in low for marker in _COST_TELEMETRY_MARKERS):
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

    @staticmethod
    async def _terminate_proc(proc: asyncio.subprocess.Process) -> None:
        """Terminate a subprocess group cleanly (SIGTERM -> SIGKILL fallback)."""
        if proc.returncode is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except PermissionError:
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            except PermissionError:
                proc.kill()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                pass

    async def cancel(self) -> bool:
        """Terminate the active subprocess group cleanly (SIGTERM -> SIGKILL fallback)."""
        proc = self._proc
        if proc is None or proc.returncode is not None:
            return False
        self._cancelled = True
        await self._terminate_proc(proc)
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

        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            start_new_session=True,
            limit=STREAM_READER_LIMIT,
        )
        self._proc = proc
        stdout = proc.stdout
        if stdout is None:
            await self._terminate_proc(proc)
            self._proc = None
            raise RuntimeError("Subprocess stdout pipe unavailable.")

        async def _pump() -> None:
            nonlocal last_cost
            while True:
                raw = await stdout.readline()
                if not raw:
                    break
                text = strip_ansi(raw.decode("utf-8", errors="replace"))
                if not text:
                    continue
                parsed = extract_cost_usd(text)
                if parsed is not None:
                    last_cost = parsed
                res = on_line(text)
                if inspect.isawaitable(res):
                    await res

        try:
            if timeout_s is not None:
                await asyncio.wait_for(_pump(), timeout=timeout_s)
            else:
                await _pump()
            rc = await proc.wait()
        except TimeoutError:
            await self.cancel()
            res = on_line(f"[TIMEOUT] Process exceeded {timeout_s:.0f}s and was terminated.")
            if inspect.isawaitable(res):
                await res
            rc = -15
        finally:
            if proc.returncode is None:
                try:
                    await self._terminate_proc(proc)
                except asyncio.CancelledError:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        try:
                            proc.kill()
                        except ProcessLookupError:
                            pass
                    raise
            self._proc = None

        return RunResult(
            returncode=rc,
            elapsed_s=time.monotonic() - t0,
            last_cost_usd=last_cost,
            cancelled=self._cancelled,
        )
