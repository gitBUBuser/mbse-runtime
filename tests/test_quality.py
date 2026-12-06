# SPDX-License-Identifier: Apache-2.0
"""Quality targets: nothing blocks the event loop, map concurrency limits, logging set up, benchmark."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Any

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
        check=False,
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


def test_public_repository_hygiene():
    """Generic public hygiene: no OS home paths, no secret tokens, no blanket noqa, no type-ignore comments."""
    repo_root = HERE.parent
    skip_dirs = {".git", ".venv", ".pytest_cache", ".ruff_cache", ".basedpyright", "__pycache__", "build", "dist"}
    # Build patterns dynamically so this check never matches itself.
    home_patterns = [
        ("windows-home", re.compile("C:" + r"[/\\]" + "Users" + r"[/\\]", re.IGNORECASE)),
        ("macos-home", re.compile(r"(?<![A-Za-z0-9_])/" + "Users/[A-Za-z0-9._-]+/")),
        ("linux-home", re.compile(r"(?<![A-Za-z0-9_])/" + "home/[A-Za-z0-9._-]+/")),
    ]
    secret_patterns = [
        ("anthropic-key", re.compile("sk-" + "ant-[A-Za-z0-9_-]{8,}")),
        ("api-key", re.compile("sk-" + "[A-Za-z0-9]{20,}")),
        ("github-token", re.compile("ghp" + "_[A-Za-z0-9]{20,}")),
        ("aws-key", re.compile("AKI" + "A[0-9A-Z]{16}")),
        ("private-key", re.compile("BEGIN [A-Z ]*" + "PRIVATE KEY")),
    ]
    blanket_noqa = re.compile(r"#\s*" + "noqa" + r"\s*(?:#.*)?$")
    type_ignore = re.compile(r"#\s*" + "type:" + r"\s*ignore\b|#\s*" + "pyright:" + r"\s*ignore\b")

    issues: list[str] = []
    for path in sorted(repo_root.rglob("*")):
        rel = path.relative_to(repo_root)
        if any(part in skip_dirs or part.endswith(".egg-info") for part in rel.parts) or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        rel_str = rel.as_posix()
        is_python = path.suffix == ".py"
        for lineno, line in enumerate(text.splitlines(), 1):
            for name, pat in (*home_patterns, *secret_patterns):
                if pat.search(line):
                    issues.append(f"{rel_str}:{lineno}: {name}")
            if is_python and blanket_noqa.search(line):
                issues.append(f"{rel_str}:{lineno}: blanket noqa")
            if is_python and type_ignore.search(line):
                issues.append(f"{rel_str}:{lineno}: ignore comment")

    assert not issues, "Public repository hygiene violations:\n" + "\n".join(issues)


def test_audit_file_writes_do_not_block_the_event_loop(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """Slow audit file writes run off the event loop while keeping all lines in order."""
    import builtins

    from mbse_runtime import Runtime, approvals

    audit_file = tmp_path / "audit.jsonl"
    monkeypatch.setenv("MBSE_APPROVAL_AUDIT_FILE", str(audit_file))
    monkeypatch.setenv("MBSE_APPROVAL", "yes")
    real_open = builtins.open

    def slow_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if str(file) == str(audit_file) and (args[:1] == ("a",) or kwargs.get("mode") == "a"):
            time.sleep(0.15)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", slow_open)

    async def scenario() -> tuple[Any, int]:
        rt = Runtime()
        ticks = 0

        async def run_and_flush() -> Any:
            value = await approvals.ask("n1", "Approve", "ok?")
            await rt.approvals.flush_audit()
            return value

        with rt.activate():
            task = asyncio.create_task(run_and_flush())
            while not task.done():
                await asyncio.sleep(POLL)
                ticks += 1
            result = await task
        rt.close()
        return result, ticks

    result, ticks = asyncio.run(scenario())
    assert result == "yes"
    assert ticks >= 2
    lines = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()]
    assert [line["type"] for line in lines] == ["approval_requested", "approval_answered"]


def test_sync_capability_functions_do_not_block_the_event_loop() -> None:
    """Sync resource and prompt capability functions execute off the event loop."""
    from mbse_runtime import Runtime
    from mbse_runtime.handlers import LoadContext, capability

    def slow_resource(item: str = "") -> str:
        time.sleep(0.25)
        return f"res:{item}"

    class FakeCode:
        def resource(self, _cap: Any) -> Any:
            return slow_resource

    model = {
        "capabilities": [{"id": "c1", "kind": "resource", "name": "r", "parameters": {"properties": {"item": {"type": "string"}}}}],
    }
    load = LoadContext("pkg", ".", model, {"name": "Main"}, table([Key("out", ""), Key("item", "a")]), code=FakeCode())
    step = capability.build_read(
        {"title": "Read", "key": "out", "uri": "mem://{item}", "bindings": {}, "source": {"capability": "c1"}},
        load,
    )

    async def scenario() -> tuple[Any, int]:
        rt = Runtime()
        ticks = 0
        with rt.activate():
            out = step({"item": "x"})
            assert out is not None and not isinstance(out, dict)
            task = asyncio.ensure_future(out)
            while not task.done():
                await asyncio.sleep(POLL)
                ticks += 1
            result = await task
        rt.close()
        return result, ticks

    result, ticks = asyncio.run(scenario())
    assert result == {"out": "res:x"}
    assert ticks >= 2


def test_failed_program_leaves_no_leaked_tasks_or_webhook_sockets() -> None:
    """A failing triggered program cancels sibling triggers and stops even lazily started webhook servers."""
    from mbse_runtime import Runtime
    from mbse_runtime.program import ActivityPlan, Every, Webhook

    def boom(_state: Any) -> dict[str, Any]:
        raise RuntimeError("step exploded")

    async def scenario() -> tuple[set[asyncio.Task[Any]], tuple[str, int] | None]:
        rt = Runtime()
        activity = Activity(
            "Main",
            table([Key("x", 0)]),
            [Node("boom", boom)],
            entries=("boom",),
        )
        manifest = Manifest(
            "leak_check",
            (ActivityPlan("Main", activity, start=True, triggers=(Every(60.0), Webhook("/hook"))),),
        )
        before_tasks = set(asyncio.all_tasks())
        await rt.webhooks.ensure_serving()
        assert rt.webhooks.address is not None
        with pytest.raises(RuntimeError, match="step exploded"):
            await rt.run_program(manifest)
        await asyncio.sleep(0)
        after_tasks = set(asyncio.all_tasks()) - before_tasks
        return after_tasks, rt.webhooks.address

    leaked_tasks, webhook_addr = asyncio.run(scenario())
    assert leaked_tasks == set()
    assert webhook_addr is None
