# SPDX-License-Identifier: Apache-2.0
"""MCP client: stubs, one session per server per run, owner tasks, tools, results, prompts."""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
import threading
import time
from pathlib import Path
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

@app.tool()
def die() -> str:
    """Ends the server process before it answers."""
    os._exit(3)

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
    """What a model is told of an `isError` reply: its text, as the tool's result."""
    from mbse_runtime.llm.tool_call import call_tool

    async def body():
        offered = {t.name: t for t in await m.load_mcp_tools(["demo"])}
        outcome: dict[str, Any] = {}
        text = await call_tool(current(), "Agent", offered, "boom", {}, outcome)
        assert "kaput" in text and "failed" not in text and outcome == {"approval": "free"}

    in_run(body)


def test_the_same_is_error_reply_fails_a_direct_call_as_tool_and_the_server_rule_escalates_it(server: Any):
    from mbse_runtime.llm.tool_call import call_tool

    async def body():
        with pytest.raises(m.McpError, match="boom") as direct:
            await m.mcp_call_tool("demo", "boom", {})
        assert failures.category(direct.value, "llm") == "tool" and "kaput" in str(direct.value)
        offered = {t.name: t for t in await m.load_mcp_tools(["demo"])}
        current().llm.configure(server_failing_tools={"demo": ["boom"]})
        with pytest.raises(m.McpToolError) as escalated:
            await call_tool(current(), "Agent", offered, "boom", {})
        assert (getattr(escalated.value, "mbse_type", None), getattr(escalated.value, "mbse_step", None)) == ("tool", "Agent")

    in_run(body)


def test_a_lost_connection_is_named_and_the_next_run_starts_a_fresh_server(server: Any):
    async def body():
        with pytest.raises(m.McpError) as first:  # the server ends while it answers
            await m.mcp_call_tool("demo", "die", {})
        assert "demo" in str(first.value) and "stopped: connection lost" in str(first.value)
        assert failures.category(first.value, "llm") == "tool"
        with pytest.raises(m.McpError, match="stopped: connection lost") as again:  # retired for this run: no new process
            await m.mcp_read_resource("demo", "memo://note")
        assert failures.category(again.value, "llm") == "tool"

    in_run(body)
    assert server.count() == 1

    async def next_run():
        return await m.mcp_call_tool("demo", "add", {"a": 1, "b": 2})

    assert in_run(next_run) == "3 (call 1)"
    assert server.count() == 2


def test_non_text_blocks_and_empty_errors():
    from mcp import types

    image = types.ImageContent(type="image", data="AAAA", mimeType="image/png")
    text = types.TextContent(type="text", text="hi")
    assert m.result_text(types.CallToolResult(content=[text, image])) == "hi\n[image image/png]"
    assert m.result_text(types.CallToolResult(content=[], isError=True)) == "MCP tool returned an error with empty content."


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


def test_a_server_that_does_not_start_in_time_fails_as_timeout(tmp_path: Any, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MBSE_MCP", "live")
    monkeypatch.setenv("MBSE_MCP_START_TIMEOUT", "0.5")
    script = tmp_path / "slow.py"
    script.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    current().mcp.configure({"slow": {"transport": "stdio", "command": sys.executable, "args": [str(script)]}})

    async def body():
        with pytest.raises(m.McpError, match=r"timed out after 0\.5 s") as failed:
            await m.mcp_read_resource("slow", "memo://x")
        assert failures.category(failed.value, "llm") == "timeout" and "slow" in str(failed.value)
        assert not failures.catches(failed.value, "llm", ["tool"])

    in_run(body)


def test_a_caller_that_is_cancelled_while_the_server_starts_leaves_the_start_to_the_next(tmp_path: Any, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MBSE_MCP", "live")
    starts = tmp_path / "starts.txt"
    script = tmp_path / "slow.py"
    script.write_text(
        f"open({str(starts)!r}, 'a').write('start\\n')\n"
        "import time\ntime.sleep(0.8)\nfrom mcp.server.fastmcp import FastMCP\nFastMCP('slow').run('stdio')\n",
        encoding="utf-8",
    )
    current().mcp.configure({"slow": {"transport": "stdio", "command": sys.executable, "args": [str(script)]}})

    def started() -> None:
        deadline = time.time() + 20
        while time.time() < deadline and not starts.exists():
            time.sleep(0.02)

    async def body() -> None:
        srv = current().mcp.server("slow")
        first, second = asyncio.create_task(srv.ensure()), asyncio.create_task(srv.ensure())
        await asyncio.to_thread(started)
        first.cancel()
        assert await second is not None and starts.read_text().count("start") == 1
        await srv.close()
        # and a start nobody waits for any more is stopped at once, not waited for
        starts.unlink()
        other = current().mcp.server("slow")
        only = asyncio.create_task(other.ensure())
        await asyncio.to_thread(started)
        only.cancel()
        await asyncio.gather(only, return_exceptions=True)
        await asyncio.wait_for(other.close(), 5)
        assert not [t for t in asyncio.all_tasks() if t.get_name().startswith("mcp-")]

    asyncio.run(body())


def test_the_http_client_never_gives_up_before_the_start_and_call_timeouts(monkeypatch: pytest.MonkeyPatch):
    import mcp.client.sse
    import mcp.shared._httpx_utils

    seen: list[Any] = []

    def stop(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr(mcp.client.sse, "sse_client", stop)
    monkeypatch.setattr(mcp.shared._httpx_utils, "create_mcp_http_client", stop)
    limits = {"timeouts": {"start_s": 90, "call_s": 900}}
    current().mcp.configure({kind: {"transport": kind, "url": "http://127.0.0.1:9/mcp", **limits} for kind in ("sse", "streamable_http")})

    async def body() -> None:
        for kind in ("sse", "streamable_http"):
            with pytest.raises(m.McpError, match="stop here"):
                await current().mcp.server(kind).ensure()

    asyncio.run(body())
    assert (seen[0]["timeout"], seen[0]["sse_read_timeout"]) == (900, 900)
    assert (seen[1]["timeout"].connect, seen[1]["timeout"].read) == (900, 900)


PAGED = """
import json, os
import anyio, mcp.types as t
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
server = Server("paged")
schemas = json.loads(os.environ["SCHEMAS"])

@server.list_tools()
async def list_tools(request: t.ListToolsRequest) -> t.ListToolsResult:
    at = int((request.params.cursor if request.params else None) or 0)
    following = str(at + 1) if at + 1 < len(schemas) else os.environ.get("AT_THE_END")
    return t.ListToolsResult(tools=[t.Tool(name=f"tool{at}", inputSchema=schemas[at])], nextCursor=following)

@server.call_tool(validate_input=False)
async def call_tool(name, arguments):
    return [t.TextContent(type="text", text=f"{name} {json.dumps(arguments)}")]

async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())

anyio.run(main)
"""


def _paged(tmp_path: Any, schemas: list[dict[str, Any]], **env: str) -> dict[str, Any]:
    script = tmp_path / "paged.py"
    script.write_text(PAGED, encoding="utf-8")
    return {"transport": "stdio", "command": sys.executable, "args": [str(script)], "env": {"SCHEMAS": json.dumps(schemas), **env}}


@pytest.mark.parametrize("env", [{}, {"AT_THE_END": "1"}], ids=["an end", "a server that starts over"])
def test_every_page_of_a_tool_listing_is_read(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, env: dict[str, str]
):
    monkeypatch.setenv("MBSE_MCP", "live")
    plain = {"type": "object", "properties": {}}
    connection = _paged(tmp_path, [plain] * 3, **env)
    stored = {"tools": [{"name": f"tool{n}", "parameters": plain} for n in range(3)]}
    current().mcp.configure({"paged": connection, "stored": {**connection, "interface": stored}})

    async def body() -> None:
        assert {t.name for t in await m.load_mcp_tools(["paged"])} == {"tool0", "tool1", "tool2"}
        await m.load_mcp_tools(["stored"])

    in_run(body)
    assert not [r for r in caplog.records if "stored interface" in r.getMessage()]  # nothing differs: no warning


def test_a_live_schema_in_its_own_dialect_is_checked_and_one_that_is_no_schema_leaves_the_call_to_the_server(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
):
    from mbse_runtime.llm import tool_call

    monkeypatch.setenv("MBSE_MCP", "live")
    pair = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "properties": {"at": {"type": "array", "items": [{"type": "number"}, {"type": "number"}]}},
    }
    invalid = {"type": "object", "properties": {"n": {"type": "integer", "required": True}}}
    current().mcp.configure({"odd": _paged(tmp_path, [pair, invalid])})

    async def body() -> None:
        offered = {t.name: t for t in await m.load_mcp_tools(["odd"])}
        for spec in (offered["tool0"], await m.direct_spec("odd", "tool0")):
            with pytest.raises(Exception, match="is not of type 'number'"):
                await tool_call.invoke(current(), "step", spec, {"at": ["x", 1]})
            assert await tool_call.invoke(current(), "step", spec, {"at": [1, 2]}) == 'tool0 {"at": [1, 2]}'
        for spec in (offered["tool1"], await m.direct_spec("odd", "tool1")):
            assert spec.metadata["mbse_args"] == "unchecked"
            assert await tool_call.invoke(current(), "step", spec, {"n": "x"}) == 'tool1 {"n": "x"}'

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


def test_a_polling_watcher_on_stdio_starts_one_process(server: Any, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MBSE_TIME_SCALE", "0.05")

    async def read() -> str:  # what the program's resource trigger reads with
        return await m.mcp_read_resource("demo", "memo://note")

    async def body():
        events: asyncio.Queue[str] = asyncio.Queue()
        task = asyncio.create_task(m.subscribe_resource(current(), "demo", "memo://note", read, events))
        for i in range(3):  # three changes = at least three polls after the subscription was refused
            for n in range(400):
                server.write_note(f"v{i}-{n}")
                try:
                    got = await asyncio.wait_for(events.get(), 0.1)
                except asyncio.TimeoutError:
                    continue
                assert got.startswith(f"v{i}-")
                break
            else:
                pytest.fail("the watcher never saw the change")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(body())
    assert server.count() == 1


def test_a_watcher_whose_read_fails_reports_it_once_and_closes_its_server(server: Any, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MBSE_TIME_SCALE", "0.05")
    reads: list[int] = []

    async def read() -> str:
        reads.append(1)
        if len(reads) > 2:
            raise m.McpError("the read failed")
        return "same"

    async def body():
        with pytest.raises(m.McpError, match="the read failed"):
            await m.subscribe_resource(current(), "demo", "memo://note", read, asyncio.Queue[str]())

    asyncio.run(body())
    assert len(reads) == 3  # ended at the first failure: no read after it
    assert server.count() == 1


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


# ---------------------------------------------------------------- a stored interface

ADD_SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}


def _stored(*, with_add: bool = True, schema: dict[str, Any] | None = None) -> dict[str, Any]:
    tools = [{"name": "add", "description": "Stored add", "parameters": schema or ADD_SCHEMA}] if with_add else []
    tools.append({"name": "ghost", "description": "Stored only", "parameters": {"type": "object", "properties": {}}})
    return {"tools": tools if with_add else []}


def _configure_stored(server: Any, interface: dict[str, Any]) -> None:
    connection = dict(current().mcp.connection("demo"))
    connection["interface"] = interface
    current().mcp.configure({"demo": connection})


def test_a_stored_interface_is_what_a_model_is_offered_and_checks_arguments_before_the_effect(
    server: Any, caplog: pytest.LogCaptureFixture
) -> None:
    from mbse_runtime.llm import tool_call

    _configure_stored(server, _stored())

    async def body() -> None:
        tools = {t.name: t for t in await m.load_mcp_tools(["demo"])}
        assert list(tools) == ["add", "ghost"]  # the stored tools only: the live boom and die are not offered
        assert tools["add"].description == "Stored add"
        assert "mbse_args" not in (tools["add"].metadata or {})
        for wrong in ({"a": "3", "b": 2}, {"a": 1}):  # no coercion, a required name missing
            with pytest.raises(Exception, match=r"is not of type 'integer'|required property"):
                await tool_call.invoke(current(), "step", tools["add"], wrong)
        # the server saw none of them: its first call is still call 1
        assert await tool_call.invoke(current(), "step", tools["add"], {"a": 2, "b": 3}) == "5 (call 1)"
        await m.load_mcp_tools(["demo"])  # compared once per run

    in_run(body)
    warnings = [r.getMessage() for r in caplog.records if r.name == "mbse_runtime.mcp" and "stored interface" in r.getMessage()]
    assert len(warnings) == 1
    assert "boom" in warnings[0] and "ghost" in warnings[0] and "Fetch from server" in warnings[0]
    assert "a, b" not in warnings[0]  # the schema of add equals the stored one: not reported


def test_a_changed_live_schema_is_a_warning_and_the_stored_schema_stays(server: Any, caplog: pytest.LogCaptureFixture) -> None:
    _configure_stored(server, _stored(schema={"type": "object", "properties": {"a": {"type": "string"}}}))
    tools = {t.name: t for t in in_run(lambda: m.load_mcp_tools(["demo"]))}
    assert tools["add"].parameters["properties"] == {"a": {"type": "string"}}
    message = next(r.getMessage() for r in caplog.records if "stored interface" in r.getMessage() or "differs" in r.getMessage())
    assert "the schema of add differs from the stored one" in message and "Fetch from server" in message


def test_an_empty_stored_tool_list_offers_zero_tools_and_an_unlisted_direct_call_fails_first(server: Any) -> None:
    _configure_stored(server, {"tools": []})
    assert in_run(lambda: m.load_mcp_tools(["demo"])) == []
    with pytest.raises(Exception, match="not in the stored interface of MCP server 'demo'") as raised:
        in_run(lambda: m.direct_spec("demo", "add"))
    assert getattr(raised.value, "mbse_category", None) == "tool" and getattr(raised.value, "mbse_retry", True) is False


def test_offline_stubs_of_a_stored_interface_carry_its_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    from mbse_runtime.llm import tool_call

    monkeypatch.delenv("MBSE_MCP", raising=False)
    monkeypatch.delenv("MBSE_LLM", raising=False)
    current().mcp.configure({"demo": {"transport": "stdio", "command": "x", "interface": _stored()}})

    async def body() -> None:
        tools = {t.name: t for t in await m.load_mcp_tools(["demo"])}
        assert tools["add"].parameters == ADD_SCHEMA and tools["add"].description == "Stored add"
        with pytest.raises(Exception, match="is not of type 'integer'"):
            await tool_call.invoke(current(), "step", tools["add"], {"a": "x", "b": 1})
        assert await tool_call.invoke(current(), "step", tools["add"], {"a": 1, "b": 1}) == "[call add]"
        direct = await m.direct_spec("demo", "add")
        assert direct.parameters == ADD_SCHEMA and "mbse_args" not in (direct.metadata or {})
        with pytest.raises(Exception, match="not in the stored interface"):
            await m.direct_spec("demo", "other")

    asyncio.run(body())


CORPUS = json.loads((Path(__file__).parent / "data" / "schema_corpus.json").read_text(encoding="utf-8"))["schemas"]


@pytest.mark.parametrize("case", CORPUS, ids=[case["name"] for case in CORPUS])
def test_which_schemas_can_be_stored(case: dict[str, Any]) -> None:
    """One corpus for whoever writes a stored interface: what a producer accepts must load here."""
    from mbse_runtime import interface

    messages = {"invalid": "is not valid JSON Schema", "outside": "refers outside the schema", "nowhere": "names nothing inside"}
    if (problem := case.get("problem")) is None:
        interface.check_schema(case["schema"], "tool")
    else:
        with pytest.raises(interface.InterfaceError, match=messages[problem]):
            interface.check_schema(case["schema"], "tool")


def test_a_pattern_python_cannot_read_is_left_to_the_server() -> None:
    from mbse_runtime.toolspec import check_arguments

    schema = {"type": "object", "properties": {"a": {"type": "string", "pattern": "^\\p{L}+$"}, "b": {"type": "string", "pattern": "^x"}}}
    assert check_arguments({"a": "1"}, schema) == {"a": "1"}
    for wrong in ({"a": 1}, {"b": "y"}):  # every other rule holds, a pattern both read included
        with pytest.raises(Exception, match=r"is not of type 'string'|does not match"):
            check_arguments(wrong, schema)


def test_a_schema_never_makes_the_runtime_fetch_an_address_or_open_a_file(tmp_path: Any) -> None:
    """A live tool's schema is the server's: a `$ref` in it is no way to reach what only this machine can."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from mbse_runtime.llm.schema import answer
    from mbse_runtime.toolspec import check_arguments

    asked: list[str] = []

    class Internal(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            asked.append(self.path)
            self.send_error(404)

    secret = tmp_path / "secret.json"
    secret.write_text('{"const": "sentinel-secret-7f3a91c2"}', encoding="utf-8")
    with HTTPServer(("127.0.0.1", 0), Internal) as internal:
        threading.Thread(target=internal.serve_forever, daemon=True).start()
        address = f"http://127.0.0.1:{internal.server_port}/internal"
        for dialect in ("https://json-schema.org/draft/2020-12/schema", "http://json-schema.org/draft-07/schema#"):
            for outside in ({"$ref": address}, {"$id": address, "$ref": "other.json"}, {"$ref": secret.as_uri()}):
                schema = {"$schema": dialect, "type": "object", "properties": {"a": outside, "b": {"type": "string"}}}
                assert check_arguments({"a": 1}, schema) == {"a": 1}  # left to the server that wrote it
                with pytest.raises(Exception, match="is not of type 'string'"):  # every other rule holds
                    check_arguments({"a": 1, "b": 2}, schema)
                with pytest.raises(Exception, match=r"Unresolvable|other\.json|secret\.json|internal"):
                    answer(schema, {"a": 1})  # a model's structured answer: checked whole or not at all
        internal.shutdown()
    assert asked == []


@pytest.mark.parametrize(
    ("schema", "problem"),
    [
        ({"$ref": "https://example.invalid/schema.json"}, "refers outside the schema"),
        ({"type": "object", "properties": {"a": {"$ref": "other.json#/x"}}}, "refers outside the schema"),
        ({"type": "object", "properties": {"a": {"$ref": "#/$defs/missing"}}}, "names nothing inside"),
        ({"type": "object", "properties": {"a": {"type": "no-such-type"}}}, "not valid JSON Schema"),
        ({"type": "object", "description": "x" * 70_000}, "larger than"),
    ],
)
def test_a_stored_schema_that_leaves_itself_or_breaks_a_limit_is_refused(schema: dict[str, Any], problem: str) -> None:
    from mbse_runtime import interface

    with pytest.raises(interface.InterfaceError, match=problem):
        interface.check("demo", {"interface": {"tools": [{"name": "t", "parameters": schema}]}})
    deep: dict[str, Any] = {"type": "object"}
    for _ in range(40):
        deep = {"type": "object", "properties": {"x": deep}}
    with pytest.raises(interface.InterfaceError, match="nested deeper"):
        interface.check("demo", {"interface": {"tools": [{"name": "t", "parameters": deep}]}})
    interface.check(
        "demo",
        {
            "interface": {
                "tools": [
                    {
                        "name": "t",
                        "parameters": {"type": "object", "$defs": {"a": {"type": "string"}}, "properties": {"x": {"$ref": "#/$defs/a"}}},
                    }
                ]
            }
        },
    )
