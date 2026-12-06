# SPDX-License-Identifier: Apache-2.0
"""The runtime container: isolation, configuration precedence, no work on import."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from mbse_runtime import END, Activity, ActivityPlan, Key, Manifest, Node, Runtime, RuntimeConfig
from mbse_runtime.approvals import ask
from mbse_runtime.keys import table
from mbse_runtime.llm import call_llm

SRC = Path(__file__).resolve().parents[1] / "src"


class Quiet:
    """An approval channel that only records what it was sent (the test answers)."""

    name = "t"

    def __init__(self) -> None:
        self.sent: list[Any] = []
        self.received: asyncio.Event | None = None

    async def send(self, request: Any) -> None:
        self.sent.append(request)
        if self.received is not None:
            self.received.set()

    async def settled(self, request: Any, outcome: dict[str, Any]) -> None:
        return None


async def _agent(state: dict[str, Any]) -> dict[str, Any]:
    return {"answer": await call_llm("Agent", "p", {})}


async def _approve(state: dict[str, Any]) -> dict[str, Any]:
    return {"ok": await ask("approve", "Approve", "go?", options=("yes", "no"), channels=["t"])}


def _manifest(name: str) -> Manifest:
    act = Activity(
        name,
        table([Key("answer", ""), Key("ok", "")]),
        [Node("agent", _agent, id="agent"), Node("approve", _approve, id="approve")],
        edges=[("agent", "approve"), ("approve", END)],
        entries=("agent",),
    )
    return Manifest("t", (ActivityPlan(name, act, start=True),), llm={})


def _runtime(tmp_path: Path, **environ: str) -> tuple[Runtime, Quiet, list[dict[str, Any]]]:
    env = {"MBSE_TIME_SCALE": "0", "MBSE_CONFIG": str(tmp_path / "none.toml"), **environ}
    rt = Runtime(RuntimeConfig(environ=env))
    channel = Quiet()
    rt.hooks.use(SimpleNamespace(APPROVAL_CHANNELS={"t": channel}))
    seen: list[dict[str, Any]] = []
    rt.events.add_sink(seen.append)
    return rt, channel, seen


async def _post(port: int, path: str, body: dict[str, Any]) -> int:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    data = json.dumps(body).encode()
    writer.write(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
    await writer.drain()
    raw = await reader.read()
    writer.close()
    return int(raw.split()[1])


def test_two_runtimes_run_concurrently_and_share_nothing(tmp_path, capsys):
    a, channel_a, events_a = _runtime(tmp_path, MBSE_MAX_LLM_CALLS="5")
    b, channel_b, events_b = _runtime(tmp_path)

    async def answer_both() -> None:
        assert channel_a.received is not None and channel_b.received is not None
        await asyncio.wait_for(asyncio.gather(channel_a.received.wait(), channel_b.received.wait()), 5)
        request_a, request_b = channel_a.sent[0], channel_b.sent[0]
        assert [r.id for r in a.approvals.pending()] == [request_a.id]  # each broker holds its own question
        assert [r.id for r in b.approvals.pending()] == [request_b.id]
        assert await a.webhooks.ensure_serving() and await b.webhooks.ensure_serving()
        port_a, port_b = a.webhooks.address[1], b.webhooks.address[1]
        assert port_a != port_b  # port 0 in code: no collision
        # B's question is unknown to A's server; A's own is answered there with its token
        assert await _post(port_a, f"/approvals/{request_b.id}", {"token": request_b.token, "answer": "yes"}) == 404
        assert await _post(port_a, f"/approvals/{request_a.id}", {"token": request_a.token, "answer": "yes"}) == 200
        assert b.approvals.answer(request_b.id, "no", channel="t") == "answered"
        await a.webhooks.stop()
        await b.webhooks.stop()

    async def both() -> list[Any]:
        channel_a.received = asyncio.Event()
        channel_b.received = asyncio.Event()
        return await asyncio.gather(a.run_program(_manifest("A")), b.run_program(_manifest("B")), answer_both())

    states_a, states_b, _ = asyncio.run(both())
    assert states_a["A"]["ok"] == "yes" and states_b["B"]["ok"] == "no"
    assert a.llm.budget.totals()["calls"] == 1 and b.llm.budget.totals()["calls"] == 1  # budgets: one call each
    assert {e["activity"] for e in events_a if e["type"] == "run_started"} == {"A"}  # events: each its own
    assert {e["activity"] for e in events_b if e["type"] == "run_started"} == {"B"}
    assert not any(e.get("request") == channel_b.sent[0].id for e in events_a)
    assert [len(r.runners) for r in (a, b)] == [1, 1]
    capsys.readouterr()


def test_the_command_line_wins_then_the_environment_then_mbse_toml_then_the_model(tmp_path):
    toml = tmp_path / "mbse.toml"
    toml.write_text('[models]\ndefault = "toml/m"\n', encoding="utf-8")

    def default_model(**config: Any) -> str:
        rt = Runtime(RuntimeConfig(**config))
        rt.llm.configure(default_model="model/m")
        return rt.llm.default_model()

    env = {"MBSE_DEFAULT_MODEL": "env/m"}
    assert default_model(environ=env, config_path=str(toml), default_model="cli/m") == "cli/m"
    assert default_model(environ=env, config_path=str(toml)) == "env/m"
    assert default_model(environ={}, config_path=str(toml)) == "toml/m"
    assert default_model(environ={}, config_path=str(tmp_path / "none.toml")) == "model/m"


def test_the_configuration_reads_its_own_environment_never_os_environ(monkeypatch):
    monkeypatch.setenv("MBSE_TIME_SCALE", "7")
    monkeypatch.setenv("MBSE_LLM", "live")
    config = RuntimeConfig(environ={"MBSE_TIME_SCALE": "0.5"})
    assert config.time_scale == 0.5 and config.llm_mode == "offline"
    assert config.webhook_port_in_force() == 0 and RuntimeConfig(environ={}, default_webhook_port=8765).webhook_port_in_force() == 8765
    assert RuntimeConfig(environ={"MBSE_WEBHOOK_PORT": "9000"}).webhook_port_in_force() == 9000


def test_two_runtimes_load_the_same_hooks_file_as_two_modules(tmp_path):
    hooks = tmp_path / "hooks.py"
    hooks.write_text("CALLS = []\n\ndef on_run_start(run):\n    CALLS.append(run)\n", encoding="utf-8")
    a, b = Runtime(RuntimeConfig(environ={})), Runtime(RuntimeConfig(environ={}))
    a.hooks.load_file(str(hooks))
    b.hooks.load_file(str(hooks))
    asyncio.run(a.hooks.call("on_run_start", "A#1"))
    assert a.hooks.module.CALLS == ["A#1"] and b.hooks.module.CALLS == []
    assert a.hooks.module is not b.hooks.module


def test_a_hooks_file_imports_from_its_own_package(tmp_path):
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "helpers.py").write_text("NAME = 'helper'\n", encoding="utf-8")
    (package / "hooks.py").write_text("from .helpers import NAME\n", encoding="utf-8")
    sys.path.insert(0, str(tmp_path))
    try:
        rt = Runtime(RuntimeConfig(environ={}))
        rt.hooks.load_file(str(package / "hooks.py"), "pkg")
        assert rt.hooks.get("NAME") == "helper"
    finally:
        sys.path.remove(str(tmp_path))
        for name in [m for m in sys.modules if m == "pkg" or m.startswith("pkg.")]:
            del sys.modules[name]


def test_importing_the_runtime_starts_nothing_and_reads_nothing():
    code = (
        "import os, sys, threading\n"
        "before = set(threading.enumerate())\n"
        "import mbse_runtime, mbse_runtime.cli, mbse_runtime.llm, mbse_runtime.mcp, mbse_runtime.approvals\n"
        "assert set(threading.enumerate()) == before, 'a thread started on import'\n"
        "assert 'litellm' not in sys.modules and 'mcp' not in sys.modules, 'a heavy import on import'\n"
        "assert not [k for k in os.environ if k.startswith('MBSE_') and k not in START], 'the environment changed'\n"
    )
    environment = {"PYTHONPATH": str(SRC), "SYSTEMROOT": "C:\\Windows", "PATH": ""}
    done = subprocess.run(
        [sys.executable, "-c", "START = set()\n" + code], capture_output=True, text=True, env=environment, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
