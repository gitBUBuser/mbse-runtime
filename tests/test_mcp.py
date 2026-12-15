# SPDX-License-Identifier: Apache-2.0
"""MCP client: stubs, one session per server per run, owner tasks, tools, results, prompts."""

from __future__ import annotations

import asyncio
import sys
import textwrap
from typing import Any, cast

import pytest

from mbse_runtime import context, failures
from mbse_runtime import mcp as m
from mbse_runtime.context import runtime as current

SERVER = '''
import os, sys
from mcp.server.fastmcp import FastMCP

with open(os.environ["STARTS_FILE"], "a") as f:
    f.write("start\\n")

app = FastMCP("demo")
STATE = {"n": 0}

@app.tool()
def add(a: int, b: int) -> str:
    """Adds two numbers."""
    STATE["n"] += 1
    return f"{a + b} (call {STATE['n']})"

@app.tool()
def boom() -> str:
    """Always fails."""
    raise ValueError("kaput")

@app.resource("memo://note")
def note() -> str:
    return open(os.environ["NOTE_FILE"]).read()

@app.resource("memo://item/{name}")
def item(name: str) -> str:
    return "item " + name

@app.prompt()
def review(code: str) -> str:
    return "Review: " + code

@app.prompt()
def convo() -> list:
    from mcp.server.fastmcp.prompts import base
    return [base.UserMessage("hi"), base.AssistantMessage("hello")]

app.run("stdio")
'''


@pytest.fixture
def server(tmp_path, monkeypatch):
    script = tmp_path / "srv.py"
    script.write_text(textwrap.dedent(SERVER), encoding="utf-8")
    starts = tmp_path / "starts.txt"
    note = tmp_path / "note.txt"
    note.write_text("v1", encoding="utf-8")
    monkeypatch.setenv("MBSE_MCP", "live")
    monkeypatch.setenv("MBSE_LLM", "claude")
    current().mcp.configure(
        {
            "demo": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(script)],
                "env": {"STARTS_FILE": str(starts), "NOTE_FILE": str(note)},
            }
        }
    )

    class Handle:
        def count(self) -> int:
            return len(starts.read_text().splitlines()) if starts.exists() else 0

        def write_note(self, text: str) -> None:
            note.write_text(text, encoding="utf-8")

    return Handle()


def in_run(coro_fn):
    """Runs `coro_fn()` as a top-level run: resources set, closed at the end (failed runs too)."""

    async def go():
        run = context.RunInfo(path="T#1", activity="T")
        token = context.RUN.set(run)
        try:
            return await coro_fn()
        finally:
            context.RUN.reset(token)
            await run.resources.aclose()

    return asyncio.run(go())


def test_offline_stubs_equal_the_dry_run(monkeypatch):
    monkeypatch.delenv("MBSE_MCP", raising=False)
    monkeypatch.delenv("MBSE_LLM", raising=False)
    current().mcp.configure({})
    assert asyncio.run(m.load_mcp_tools(["x"])) == []
    assert asyncio.run(m.mcp_read_resource("x", "memo://note")) == "[read memo://note]"
    assert asyncio.run(m.mcp_call_tool("x", "add", {"a": 1})) == "[call add]"
    assert asyncio.run(m.mcp_get_prompt("x", "review", {"code": "a draft", "tone": "dry"})) == "[prompt review(code = a draft, tone = dry)]"
    assert asyncio.run(m.mcp_get_prompt("x", "p", {})) == "[prompt p()]"


def test_six_reads_in_one_run_start_one_server(server):
    async def body():
        for _ in range(3):
            assert await m.mcp_read_resource("demo", "memo://note") == "v1"
        got = await asyncio.gather(*(m.mcp_read_resource("demo", f"memo://item/{i}") for i in range(3)))
        assert got == ["item 0", "item 1", "item 2"]

    in_run(body)
    assert server.count() == 1


def test_two_runs_start_two_servers(server):
    async def body():
        await m.mcp_read_resource("demo", "memo://note")

    in_run(body)
    in_run(body)
    assert server.count() == 2


def test_reads_are_not_cached_within_a_run(server):
    async def body():
        assert await m.mcp_read_resource("demo", "memo://note") == "v1"
        server.write_note("v2")
        assert await m.mcp_read_resource("demo", "memo://note") == "v2"

    in_run(body)


def test_session_is_closed_after_a_failed_run(server):
    seen = {}

    async def go():
        run = context.RunInfo(path="T#1", activity="T")
        token = context.RUN.set(run)
        try:
            await m.mcp_read_resource("demo", "memo://note")
            seen["srv"] = run.resources.values[(m._RUN_KEY, id(current().mcp))].servers["demo"]
            raise RuntimeError("node failed")
        finally:
            context.RUN.reset(token)
            await run.resources.aclose()

    with pytest.raises(RuntimeError):
        asyncio.run(go())
    srv = seen["srv"]
    assert srv.session is None and srv._task.done()


def test_outside_a_run_each_call_starts_its_own_server(server):
    async def body():
        await m.mcp_read_resource("demo", "memo://note")
        await m.mcp_read_resource("demo", "memo://note")
        return await m.mcp_call_tool("demo", "add", {"a": 1, "b": 2})

    assert asyncio.run(body()) == "3 (call 1)"
    assert server.count() == 3


def test_tools_become_toolspecs_and_share_the_run_session(server):
    async def body():
        tools = await m.load_mcp_tools(["demo"])
        again = await m.load_mcp_tools(["demo"])
        assert [t.name for t in again] == [t.name for t in tools]
        add = next(t for t in tools if t.name == "add")
        assert add.description == "Adds two numbers."
        assert add.parameters["properties"]["a"]["type"] == "integer"
        assert set(add.parameters["required"]) == {"a", "b"}
        assert add.metadata["mbse_server"] == "demo"
        assert await add.ainvoke({"a": 2, "b": 3}) == "5 (call 1)"
        # stateful server: the same session sees the earlier call
        assert await add.ainvoke({"a": 1, "b": 1}) == "2 (call 2)"
        return tools

    in_run(body)
    assert server.count() == 1


def test_tool_listing_is_cached_per_run(server):
    async def body():
        await m.load_mcp_tools(["demo"])
        srv = context.resources().values[(m._RUN_KEY, id(current().mcp))].servers["demo"]
        first = srv.tools
        await m.load_mcp_tools(["demo"])
        assert srv.tools is first

    in_run(body)


def test_a_models_mcp_tools_go_live_only_under_the_mcp_switch(
    server: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One switch: MBSE_MCP=live alone lists the server's tools (offline models); MBSE_LLM=live alone lists stubs and
    logs one warning per run."""
    monkeypatch.delenv("MBSE_LLM", raising=False)
    names = in_run(lambda: m.load_mcp_tools(["demo"]))
    assert "add" in [tool.name for tool in names] and server.count() == 1
    monkeypatch.setenv("MBSE_LLM", "live")
    monkeypatch.delenv("MBSE_MCP", raising=False)
    seen: list[dict[str, Any]] = []
    current().events.add_sink(seen.append)
    for _ in range(2):
        assert in_run(lambda: m.load_mcp_tools(["demo"])) == []
    assert server.count() == 1
    notes = [e for e in seen if e["type"] == "log" and e["level"] == "warning" and "stubs" in e["message"]]
    assert len(notes) == 1
    assert [r.getMessage() for r in caplog.records if r.name == "mbse_runtime.mcp" and "stubs" in r.getMessage()] == [notes[0]["message"]]

    # attached to the IDE: the event alone reaches it, no second line on stderr
    caplog.clear()
    current().mcp.configure({"demo": {"transport": "stdio", "command": sys.executable, "args": []}})  # a new run: the note may come again
    monkeypatch.setattr(current(), "ide", cast(Any, object()))
    in_run(lambda: m.load_mcp_tools(["demo"]))
    monkeypatch.undo()
    assert not [r for r in caplog.records if "stubs" in r.getMessage()]
    assert len([e for e in seen if e["type"] == "log" and "stubs" in e["message"]]) == 2


def test_is_error_result_comes_back_as_text(server):
    async def body():
        text = await m.mcp_call_tool("demo", "boom", {})
        assert "kaput" in text

    in_run(body)


def test_non_text_blocks_and_empty_errors():
    from mcp import types

    image = types.ImageContent(type="image", data="AAAA", mimeType="image/png")
    text = types.TextContent(type="text", text="hi")
    assert m._result_text(types.CallToolResult(content=[text, image])) == "hi\n[image image/png]"
    assert m._result_text(types.CallToolResult(content=[], isError=True)) == "MCP tool returned an error with empty content."


def test_prompt_text_shaping(server):
    async def body():
        assert await m.mcp_get_prompt("demo", "review", {"code": "x = 1"}) == "Review: x = 1"
        assert await m.mcp_get_prompt("demo", "convo", {}) == "user: hi\n\nassistant: hello"

    in_run(body)


def test_a_server_that_fails_to_start_raises_once_and_is_not_retried(tmp_path, monkeypatch):
    monkeypatch.setenv("MBSE_MCP", "live")
    monkeypatch.setenv("MBSE_MCP_START_TIMEOUT", "20")
    script = tmp_path / "bad.py"
    script.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
    current().mcp.configure({"bad": {"transport": "stdio", "command": sys.executable, "args": [str(script)]}})

    async def body():
        for _ in range(2):
            with pytest.raises(m.McpError) as info:
                await m.mcp_read_resource("bad", "memo://x")
            assert failures.category(info.value, "llm") == "tool"  # a tool failure even under an agent step
            assert "bad" in str(info.value)

    in_run(body)


def test_unknown_server_and_overrides(monkeypatch):
    monkeypatch.setenv("MBSE_MCP", "live")
    current().mcp.configure({})
    with pytest.raises(m.McpError):
        asyncio.run(m.mcp_read_resource("nope", "x://y"))
    monkeypatch.setattr(current().settings, "table", lambda name: {"a": {"command": "other", "bogus": 1}})
    current().mcp.configure({"a": {"transport": "stdio", "command": "orig", "args": []}})
    assert current().mcp.connections["a"]["command"] == "other" and "bogus" not in current().mcp.connections["a"]


# ---------------------------------------------------------------- resource triggers

PUSH_SERVER = """
import asyncio, sys
import mcp.server.stdio
import mcp.types as types
from mcp.server.lowlevel import Server
from pydantic import AnyUrl

server = Server("push")
STATE = {"n": 0}

@server.list_resources()
async def lr():
    return [types.Resource(uri=AnyUrl("memo://live"), name="live")]

@server.read_resource()
async def rr(uri):
    from mcp.server.lowlevel.helper_types import ReadResourceContents
    return [ReadResourceContents(content=f"v{STATE['n']}", mime_type="text/plain")]

@server.subscribe_resource()
async def sub(uri):
    session = server.request_context.session
    async def pump():
        for i in (1, 2):
            await asyncio.sleep(0.2)
            STATE["n"] = i
            await session.send_resource_updated(uri)
    asyncio.get_running_loop().create_task(pump())

async def main():
    async with mcp.server.stdio.stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())

asyncio.run(main())
"""


def test_resource_trigger_rereads_on_every_update(tmp_path, monkeypatch):
    monkeypatch.setenv("MBSE_MCP", "live")
    script = tmp_path / "push.py"
    script.write_text(textwrap.dedent(PUSH_SERVER), encoding="utf-8")
    current().mcp.configure({"push": {"transport": "stdio", "command": sys.executable, "args": [str(script)]}})

    async def body():
        events: asyncio.Queue = asyncio.Queue()
        task = asyncio.create_task(m.subscribe_resource(current(), "push", "memo://live", lambda: "unused", events))
        got = [await asyncio.wait_for(events.get(), 20), await asyncio.wait_for(events.get(), 20)]
        assert got[-1] == "v2" and got[0] in ("v1", "v2")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(body())


def test_resource_trigger_polls_when_subscriptions_are_unsupported(server, monkeypatch):
    monkeypatch.setenv("MBSE_TIME_SCALE", "0.05")
    box = {"v": "a"}

    async def body():
        events: asyncio.Queue = asyncio.Queue()
        task = asyncio.create_task(m.subscribe_resource(current(), "demo", "memo://note", lambda: box["v"], events))
        getter = asyncio.ensure_future(events.get())
        for i in range(400):  # the fallback starts after the server round trip: keep changing until it notices
            box["v"] = f"b{i}"
            done, _ = await asyncio.wait({getter}, timeout=0.05)
            if done:
                break
        assert getter.result().startswith("b")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(body())


def test_resource_trigger_offline_polls(monkeypatch):
    monkeypatch.delenv("MBSE_MCP", raising=False)
    monkeypatch.setenv("MBSE_TIME_SCALE", "0.05")
    box = {"v": 1}

    async def body():
        events: asyncio.Queue = asyncio.Queue()

        async def read():
            return box["v"]

        task = asyncio.create_task(m.subscribe_resource(current(), "x", "memo://n", read, events))
        await asyncio.sleep(0.2)
        box["v"] = 2
        assert await asyncio.wait_for(events.get(), 10) == "2"
        task.cancel()

    asyncio.run(body())


# ---------------------------------------------------------------- network transports

HTTP_SERVER = '''
import sys
from mcp.server.fastmcp import FastMCP

app = FastMCP("net", host="127.0.0.1", port=int(sys.argv[2]))

@app.tool()
def echo(text: str) -> str:
    """Echoes."""
    return "echo " + text

@app.resource("memo://note")
def note() -> str:
    return "net note"

app.run(sys.argv[1])
'''


@pytest.mark.parametrize("transport,mode,path", [("sse", "sse", "/sse"), ("streamable_http", "streamable-http", "/mcp")])
def test_network_transports(tmp_path, monkeypatch, transport, mode, path):
    import socket
    import subprocess
    import time

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    script = tmp_path / "net.py"
    script.write_text(textwrap.dedent(HTTP_SERVER), encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(script), mode, str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.3).close()
                break
            except OSError:
                time.sleep(0.1)
        monkeypatch.setenv("MBSE_MCP", "live")
        monkeypatch.setenv("MBSE_LLM", "claude")
        current().mcp.configure({"net": {"transport": transport, "url": f"http://127.0.0.1:{port}{path}"}})

        async def body():
            assert await m.mcp_read_resource("net", "memo://note") == "net note"
            tools = await m.load_mcp_tools(["net"])
            assert await tools[0].ainvoke({"text": "hi"}) == "echo hi"

        in_run(body)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
