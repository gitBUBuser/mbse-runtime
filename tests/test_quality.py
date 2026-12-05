# SPDX-License-Identifier: Apache-2.0
"""Quality targets: nothing blocks the event loop, map concurrency limits, logging set up, benchmark."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import pathlib
import subprocess
import sys
import time

import pytest

from mbse_runtime import cli, compose, scheduler
from mbse_runtime.clock import POLL
from mbse_runtime.context import runtime as current
from mbse_runtime.graph import Activity, Node
from mbse_runtime.keys import Key, table
from mbse_runtime.program import Manifest

HERE = pathlib.Path(__file__).resolve().parent


def probe(mode: str, **env: str) -> subprocess.CompletedProcess[str]:
    base = {key: value for key, value in os.environ.items() if not key.startswith("MBSE_")}
    run = subprocess.run(
        [sys.executable, str(HERE / "quality_probe.py"), mode],
        env={**base, "MBSE_TIME_SCALE": "0", **env},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
        cwd=HERE,
    )
    assert run.returncode == 0, run.stderr
    return run


def test_nothing_blocks_the_event_loop_for_100_ms():
    for _ in range(3):  # a busy machine can stall one attempt; code that blocks stalls all three
        run = probe("offline", PYTHONASYNCIODEBUG="1")
        assert json.loads(run.stdout.splitlines()[-1]) == {"scenarios": 12}
        slow = [line for line in run.stderr.splitlines() if line.startswith("Executing ") and " took " in line]
        if not slow:
            return
    pytest.fail("the event loop was blocked:\n" + "\n".join(slow))


def test_first_live_use_never_imports_on_the_event_loop():
    report = json.loads(probe("live").stdout.splitlines()[-1])
    assert report == {
        "llm_before_loop": True,
        "frozen": True,
        "mcp_failed_to_start": True,
        "imported_on_loop": {"litellm": False, "mcp.client.stdio": False},
    }


def test_a_sync_node_does_not_block_the_loop():
    activity = Activity("Main", table([Key("x", 0)]), [Node("slow", lambda state: time.sleep(0.3) or {"x": 1})], entries=("slow",))
    ticks = 0

    async def go():
        nonlocal ticks
        task = asyncio.create_task(scheduler.run_activity(current(), activity, {}))
        while not task.done():
            await asyncio.sleep(POLL)
            ticks += 1
        return await task

    assert asyncio.run(go())["x"] == 1
    assert ticks >= 3


@pytest.mark.parametrize(("limit", "most"), [("2", 2), (None, 6)])
def test_map_concurrency_limit(monkeypatch, limit, most):
    if limit:
        monkeypatch.setenv("MBSE_MAP_CONCURRENCY", limit)
    running = peak = 0

    async def worker(state):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05)
        running -= 1
        return {"item": state["item"]}

    async def fan_out(state):
        results = await compose.map_items(current(), state, list(range(6)), [Node("worker", worker)], item_key="item", team="team")
        return {"items": [result["item"] for result in results]}

    activity = Activity("Main", table([Key("items", [])]), [Node("fan_out", fan_out)], entries=("fan_out",))
    assert asyncio.run(scheduler.run_activity(current(), activity, {}))["items"] == list(range(6))
    assert peak == most


def test_the_program_sets_up_logging(monkeypatch, capsys):
    logger = logging.getLogger("mbse_runtime")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "propagate", logger.propagate)
    monkeypatch.setattr(logger, "level", logger.level)

    async def run_runtime():
        return {"Main": {"x": 1}}

    monkeypatch.setattr(current(), "run_program", lambda manifest: run_runtime())
    cli.run(current(), Manifest("t", ()))
    assert len(logger.handlers) == 1
    assert logger.getEffectiveLevel() == logging.WARNING
    assert json.loads(capsys.readouterr().out) == {"x": 1}


def test_the_benchmark_has_a_recorded_baseline():
    baseline = json.loads((HERE.parent / "benchmarks" / "baseline.json").read_text(encoding="utf-8"))
    assert len(baseline["scenarios"]) == 12
    assert all(entry["ms"] > 0 and entry["steps"] > 0 for entry in baseline["scenarios"].values())
