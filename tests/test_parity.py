# SPDX-License-Identifier: Apache-2.0
"""Parity of the offline and live paths: a dry run starts no process, opens no connection and reads no server secret,
and the model and MCP switches stay independent."""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import litellm
import pytest
from ir_support import agent_step, envelope, tiny_model, write_package
from test_llm_call import message
from test_mcp import in_run, server

from mbse_runtime import Runtime, RuntimeConfig, launch, llm
from mbse_runtime import mcp as m
from mbse_runtime.context import runtime as current
from mbse_runtime.ir.load import load as ir_load

__all__ = ["server"]  # the live stdio server fixture of test_mcp


class Spy(Mapping[str, str]):
    """An environment that records which names are read."""

    def __init__(self, values: Mapping[str, str]) -> None:
        self.given = dict(values)
        self.read: set[str] = set()

    def __getitem__(self, name: str) -> str:
        self.read.add(name)
        return self.given[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.given)

    def __len__(self) -> int:
        return len(self.given)


def _server_steps() -> list[dict[str, Any]]:
    source = {"server": "docs"}
    return [
        envelope(
            "read_resource",
            id="r",
            name="read",
            title="Read",
            source=source,
            uri="notes://{topic}",
            key="notes",
            bindings={"topic": {"kind": "lit", "value": "bees"}},
        ),
        envelope("call_tool", id="c", name="call", title="Call", source=source, tool="lookup", key="found", arguments=[]),
        envelope("get_prompt", id="p", name="prompt", title="Prompt", source=source, prompt="review", key="asked", arguments=[]),
        agent_step("a", "Agent", mcp_servers=["docs"], output={"mode": "plain", "key": "reply"}),
    ]


def test_a_dry_run_starts_no_process_opens_no_connection_and_reads_no_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = "parity_dry_run"
    model = tiny_model(
        name,
        _server_steps(),
        [("r", "c"), ("c", "p"), ("p", "a")],
        ("notes", "found", "asked", "reply"),
        default_model="m",
        mcp={"docs": {"transport": "stdio", "command": "no-such-program", "env_from": ["SYNTHETIC_SECRET"]}},
    )
    write_package(tmp_path, name, model, offline_json={"servers": {"docs": {"tools": {"lookup": None}}}})
    monkeypatch.syspath_prepend(str(tmp_path))
    used: list[str] = []

    def guard(what: str) -> Any:
        def refuse(*args: Any, **kwargs: Any) -> Any:
            used.append(what)
            raise AssertionError(f"a dry run must not {what}")

        return refuse

    environ = Spy({**os.environ, "SYNTHETIC_SECRET": "synthetic-value"})
    manifest = ir_load(name, scripted=True)
    rt = Runtime(RuntimeConfig(environ=environ, code="scripted"))

    async def go() -> Any:
        loop = asyncio.get_running_loop()  # its own sockets exist before the guards
        monkeypatch.setattr(subprocess.Popen, "__init__", guard("start a process"))
        monkeypatch.setattr(loop, "subprocess_exec", guard("start a process"))
        monkeypatch.setattr(loop, "create_connection", guard("open a connection"))
        monkeypatch.setattr(socket, "create_connection", guard("open a connection"))
        monkeypatch.setattr(socket, "getaddrinfo", guard("look up a host"))
        monkeypatch.setattr(launch, "build", guard("resolve a launch"))
        monkeypatch.setattr(m.McpManager, "resolve", guard("resolve a launch"))
        return await rt.run_program(manifest)

    states = asyncio.run(go())

    assert used == []
    assert states["Main"]["notes"] == "[read notes://bees]" and states["Main"]["found"] == "[call lookup]"
    assert "SYNTHETIC_SECRET" not in environ.read


@pytest.mark.parametrize("model_mode", [None, "live"])
@pytest.mark.parametrize("mcp_mode", [None, "live"])
def test_the_model_and_mcp_switches_are_independent(
    server: Any, monkeypatch: pytest.MonkeyPatch, model_mode: str | None, mcp_mode: str | None
) -> None:
    for variable, value in (("MBSE_LLM", model_mode), ("MBSE_MCP", mcp_mode)):
        if value is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, value)
    current().llm.set_client(None)
    calls: list[dict[str, Any]] = []

    async def acompletion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return message("from the provider double")

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    monkeypatch.setattr(litellm, "completion_cost", lambda **kwargs: 0.0)

    async def body() -> tuple[str, str]:
        read = await m.mcp_read_resource("demo", "memo://note")
        return read, await llm.call_llm("Ask", "Be brief.", {}, "Name a bee.", "")

    read, reply = in_run(body)

    assert read == ("v1" if mcp_mode else "[read memo://note]")
    assert server.count() == (1 if mcp_mode else 0)
    assert (reply == "from the provider double", len(calls)) == (bool(model_mode), 1 if model_mode else 0)
    current().llm.set_client(None)
