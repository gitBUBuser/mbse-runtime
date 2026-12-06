# SPDX-License-Identifier: Apache-2.0
"""The capability, approval, signal and wait handlers, triggers, MCP connections and local SSE
servers of the IR, and the FastMCP helpers.

Hand-written IR fragments check each handler with a fake MCP / approval broker that records every call and result.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import inspect
import os
import socket
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jsonschema
import pytest

from mbse_runtime import approvals, mcp
from mbse_runtime.context import runtime as current
from mbse_runtime.graph import Node
from mbse_runtime.handlers import HANDLERS, LoadContext
from mbse_runtime.ir import build
from mbse_runtime.ir.load import schema
from mbse_runtime.keys import Key, table
from mbse_runtime.program import After, Every, FileChanged, OnSignal, ResourceChanged, Webhook
from mbse_runtime.toolspec import ToolSpec

HERE = Path(__file__).resolve().parent


# --- fragments ---------------------------------------------------------------------------------------------------------


def node(kind: str, **fields: Any) -> dict[str, Any]:
    """A step of the IR, valid against the schema."""
    step = {"kind": kind, "id": "node_1", "name": "step_one", "title": "Step one", "category": "tool", "guard": True, **fields}
    defs = schema()["$defs"]
    jsonschema.Draft202012Validator({"$ref": "#/$defs/Node", "$defs": defs}).validate(step)
    return step


def key(name: str) -> dict[str, Any]:
    return {"kind": "key", "key": name}


def lit(value: Any) -> dict[str, Any]:
    return {"kind": "lit", "value": value}


class FakeCode:
    """The code provider's capability side (the code provider has the real ones): recorded calls, canned answers."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def tool(self, capability: dict[str, Any]) -> ToolSpec:
        async def run(args: dict[str, Any]) -> Any:
            self.calls.append((f"tool {capability['name']}", args))
            return {"echo": args}

        return ToolSpec(name=capability["name"], description="", parameters={"type": "object", "properties": {}}, run=run)

    def resource(self, capability: dict[str, Any]):
        def read(**params: Any) -> str:
            self.calls.append((f"resource {capability['name']}", params))
            return f"<{capability['name']} {params}>"

        return read

    def prompt(self, capability: dict[str, Any]):
        def render(**arguments: Any) -> str:
            self.calls.append((f"prompt {capability['name']}", arguments))
            return f"[{capability['name']} {arguments}]"

        return render


CAPABILITIES = [
    {"id": "cap_tool", "kind": "tool", "name": "scale", "code": {"module": "capabilities.scale", "function": "scale"}},
    {
        "id": "cap_resource",
        "kind": "resource",
        "name": "topic",
        "uri": "docs://{topic}/{lang}",
        "code": {"module": "capabilities.topic", "function": "topic"},
        "parameters": {"type": "object", "properties": {"topic": {"type": "string"}, "lang": {"type": "string"}}},
    },
    {"id": "cap_prompt", "kind": "prompt", "name": "summarize", "code": {"module": "capabilities.summarize", "function": "summarize"}},
]


def context(*keys: Key, code: Any = None) -> LoadContext:
    return LoadContext(
        package="pkg",
        root="",
        model={"capabilities": CAPABILITIES, "mcp": {}},
        activity={},
        keys=table(keys),
        code=code or FakeCode(),
    )


def run(step, state: dict[str, Any] | None = None) -> Any:
    async def go() -> Any:
        result = step(state or {})
        return await result if inspect.isawaitable(result) else result

    return asyncio.run(go())


class FakeMcp:
    """mcp_read_resource / mcp_call_tool / mcp_get_prompt with a record of every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    async def read(self, server: str, uri: str) -> str:
        self.calls.append(("read", server, uri))
        return f"read:{uri}"

    async def call(self, server: str, tool: str, arguments: dict[str, Any]) -> str:
        self.calls.append(("call", server, tool, arguments))
        return f"called:{tool}"

    async def prompt(self, server: str, name: str, arguments: dict[str, str]) -> str:
        self.calls.append(("prompt", server, name, arguments))
        return f"prompt:{name}"


@pytest.fixture
def fake_mcp(monkeypatch) -> FakeMcp:
    fake = FakeMcp()
    monkeypatch.setattr(mcp, "mcp_read_resource", fake.read)
    monkeypatch.setattr(mcp, "mcp_call_tool", fake.call)
    monkeypatch.setattr(mcp, "mcp_get_prompt", fake.prompt)
    return fake


class FakeAsk:
    def __init__(self, answer: Any = "yes") -> None:
        self.answer = answer
        self.calls: list[tuple[str, str, str, dict[str, Any]]] = []

    async def __call__(self, node_id: str, name: str, question: str, **kwargs: Any) -> Any:
        self.calls.append((node_id, name, question, kwargs))
        return self.answer


@pytest.fixture
def fake_ask(monkeypatch) -> FakeAsk:
    fake = FakeAsk()
    monkeypatch.setattr(approvals, "ask", fake)
    return fake


def test_the_registry_has_every_capability_kind():
    assert {"approval", "read_resource", "call_tool", "get_prompt", "send_signal", "wait"} <= set(HANDLERS)


# --- approval ----------------------------------------------------------------------------------------------------------

APPROVAL = dict(
    question="Commit {{ msg }}?\n{{other}} {{msg}} {{unknown}}",
    key="approval",
    options=[],
    default=None,
    timeout=None,
    channels=[],
    fail_on_timeout=False,
)


def test_an_approval_asks_with_the_filled_question_and_writes_the_answer(fake_ask):
    step = HANDLERS["approval"](node("approval", **APPROVAL), context(Key("msg"), Key("other"), Key("approval")))
    result = run(step, {"msg": "fix", "other": 3})
    assert result == {"approval": "yes"}
    # {{unknown}} is no key of the activity: it stays as typed; the exact token spelling (spaces) is replaced
    assert fake_ask.calls == [("node_1", "Step one", "Commit fix?\n3 fix {{unknown}}", {})]


def test_an_approval_passes_only_what_the_model_gives(fake_ask):
    fields = {
        **APPROVAL,
        "options": ["yes", "no"],
        "default": {"value": "no"},
        "timeout": 30.0,
        "channels": ["ide", "console"],
        "fail_on_timeout": True,
    }
    run(HANDLERS["approval"](node("approval", **fields), context(Key("approval"))), {})
    assert fake_ask.calls[0][3] == {
        "options": ["yes", "no"],
        "default": "no",
        "timeout": 30.0,
        "channels": ["ide", "console"],
        "fail_on_timeout": True,
    }


def test_a_default_of_null_text_is_still_passed(fake_ask):
    run(HANDLERS["approval"](node("approval", **{**APPROVAL, "default": {"value": None}}), context(Key("approval"))), {})
    assert fake_ask.calls[0][3] == {"default": None}


def test_an_approval_without_a_key_writes_nothing_and_an_append_key_gets_one_item(fake_ask):
    assert run(HANDLERS["approval"](node("approval", **{**APPROVAL, "key": None}), context(Key("approval"))), {}) == {}
    step = HANDLERS["approval"](node("approval", **APPROVAL), context(Key("approval", [], reducer="append")))
    assert run(step, {}) == {"approval": ["yes"]}


def test_an_approval_asks_the_real_broker(rt, monkeypatch):
    monkeypatch.setenv("MBSE_APPROVAL", "deny")  # answers at once
    step = HANDLERS["approval"](node("approval", **{**APPROVAL, "options": ["allow", "deny"]}), context(Key("approval")))
    assert run(step, {}) == {"approval": "deny"}


# --- read / call / get prompt ------------------------------------------------------------------------------------------


def read_node(source, uri="sessions://transcripts/{session}/{page}", bindings=None, key_="history"):
    return node("read_resource", source=source, uri=uri, bindings={"session": key("session")} if bindings is None else bindings, key=key_)


def test_a_server_read_fills_bound_placeholders_and_leaves_unbound_ones(fake_mcp):
    step = HANDLERS["read_resource"](read_node({"server": "sessions"}), context(Key("session"), Key("history")))
    assert run(step, {"session": "s1"}) == {"history": "read:sessions://transcripts/s1/{page}"}
    assert fake_mcp.calls == [("read", "sessions", "sessions://transcripts/s1/{page}")]


def test_a_value_of_a_binding_is_str_wrapped_and_may_be_any_value(fake_mcp):
    step = HANDLERS["read_resource"](
        read_node({"server": "s"}, uri="x://{a}/{b}", bindings={"a": lit(3), "b": key("flag")}), context(Key("flag"), Key("history"))
    )
    run(step, {"flag": True})
    assert fake_mcp.calls == [("read", "s", "x://3/True")]


def test_a_read_without_a_key_still_reads(fake_mcp):
    step = HANDLERS["read_resource"](read_node({"server": "s"}, key_=None), context(Key("session")))
    assert run(step, {"session": "s1"}) == {}
    assert len(fake_mcp.calls) == 1


def test_a_read_into_an_append_key_gives_one_item(fake_mcp):
    step = HANDLERS["read_resource"](read_node({"server": "s"}), context(Key("session"), Key("history", [], reducer="append")))
    assert run(step, {"session": "a"}) == {"history": ["read:sessions://transcripts/a/{page}"]}


def test_a_read_of_a_capability_passes_every_parameter_as_text():
    code = FakeCode()
    step = HANDLERS["read_resource"](
        read_node({"capability": "cap_resource"}, bindings={"topic": key("n")}), context(Key("n"), Key("lang"), Key("history"), code=code)
    )
    result = run(step, {"n": 7, "lang": "de"})
    # a bound parameter is str(value); an unbound one is str(state.get(name, ""))
    assert code.calls == [("resource topic", {"topic": "7", "lang": "de"})]
    assert result == {"history": "<topic {'topic': '7', 'lang': 'de'}>"}
    assert run(step, {"n": 7}) == {"history": "<topic {'topic': '7', 'lang': ''}>"}


@pytest.mark.parametrize(
    "kind, fields",
    [
        ("read_resource", dict(uri="u", bindings={})),
        ("call_tool", dict(tool="t", arguments=[])),
        ("get_prompt", dict(prompt="p", arguments=[])),
    ],
)
def test_nothing_wired_writes_nothing(kind, fields, fake_mcp):
    step = HANDLERS[kind](node(kind, source=None, key="history", **fields), context(Key("history")))
    assert run(step, {}) == {}
    assert fake_mcp.calls == []


def call_node(source, key_="persisted"):
    return node(
        "call_tool",
        source=source,
        tool="append_transcript",
        key=key_,
        arguments=[{"name": "session", "value": key("session")}, {"name": "n", "value": lit(2)}],
    )


def test_a_server_call_passes_raw_values_in_order(fake_mcp):
    step = HANDLERS["call_tool"](call_node({"server": "sessions"}), context(Key("session"), Key("persisted")))
    assert run(step, {"session": ["a"]}) == {"persisted": "called:append_transcript"}
    assert fake_mcp.calls == [("call", "sessions", "append_transcript", {"session": ["a"], "n": 2})]
    assert list(fake_mcp.calls[0][3]) == ["session", "n"]


def test_a_tool_function_call_is_text_of_ainvoke():
    code = FakeCode()
    step = HANDLERS["call_tool"](call_node({"capability": "cap_tool"}), context(Key("session"), Key("persisted"), code=code))
    result = run(step, {"session": "s"})
    assert code.calls == [("tool scale", {"session": "s", "n": 2})]
    assert result == {"persisted": "{'echo': {'session': 's', 'n': 2}}"}  # str(...)


def test_a_call_without_a_key_still_calls(fake_mcp):
    step = HANDLERS["call_tool"](call_node({"server": "s"}, key_=None), context(Key("session")))
    assert run(step, {"session": "s"}) == {}
    assert len(fake_mcp.calls) == 1


def prompt_node(source):
    return node(
        "get_prompt",
        source=source,
        prompt="summarize",
        key="text",
        arguments=[{"name": "topic", "value": key("n")}, {"name": "style", "value": lit("")}],
    )


def test_prompt_arguments_are_always_text(fake_mcp):
    step = HANDLERS["get_prompt"](prompt_node({"server": "docs"}), context(Key("n"), Key("text")))
    assert run(step, {"n": 5}) == {"text": "prompt:summarize"}
    assert fake_mcp.calls == [("prompt", "docs", "summarize", {"topic": "5", "style": ""})]


def test_a_prompt_function_is_called_with_text_arguments():
    code = FakeCode()
    step = HANDLERS["get_prompt"](prompt_node({"capability": "cap_prompt"}), context(Key("n"), Key("text"), code=code))
    assert run(step, {"n": 5}) == {"text": "[summarize {'topic': '5', 'style': ''}]"}


def test_the_offline_server_answers_are_the_stubs_of_the_runtime(rt):
    rt.mcp.configure({"docs": {"transport": "stdio", "command": "x", "args": []}})
    read = HANDLERS["read_resource"](read_node({"server": "docs"}, uri="docs://{t}", bindings={"t": lit("bees")}), context(Key("history")))
    call = HANDLERS["call_tool"](call_node({"server": "docs"}), context(Key("persisted")))
    prompt = HANDLERS["get_prompt"](prompt_node({"server": "docs"}), context(Key("text")))
    assert run(read) == {"history": "[read docs://bees]"}
    assert run(call, {"session": "x"}) == {"persisted": "[call append_transcript]"}
    assert run(prompt, {"n": 1}) == {"text": "[prompt summarize(topic = 1, style = )]"}


# --- signals and waits -------------------------------------------------------------------------------------------------


def test_a_signal_is_delivered_to_every_listener_now(rt):
    async def go():
        queue = rt.signals.listen("new_ticket")
        step = HANDLERS["send_signal"](node("send_signal", signal="new_ticket", payload=key("ticket")), context(Key("ticket")))
        await step({"ticket": {"id": 4}})
        bare = HANDLERS["send_signal"](node("send_signal", signal="new_ticket", payload=None), context())
        await bare({})
        return [queue.get_nowait(), queue.get_nowait()]

    assert asyncio.run(go()) == [{"id": 4}, None]


def test_a_signal_wait_says_it_waits_and_writes_the_payload(rt):
    events: list[dict[str, Any]] = []
    rt.events.add_sink(events.append)
    step = HANDLERS["wait"](node("wait", event="signal", signal="go", key="payload"), context(Key("payload")))

    async def go():
        waiting = asyncio.ensure_future(step({}))
        for _ in range(5):
            await asyncio.sleep(0)
        rt.signals.send("go", {"a": 1})
        return await waiting

    assert asyncio.run(go()) == {"payload": {"a": 1}}
    assert [(e["node"], e["signal"]) for e in events if e["type"] == "waiting"] == [("node_1", "go")]


def test_a_signal_wait_without_a_key_or_with_an_append_key(rt):
    async def go(step):
        waiting = asyncio.ensure_future(step({}))
        for _ in range(5):
            await asyncio.sleep(0)
        rt.signals.send("go", 7)
        return await waiting

    assert asyncio.run(go(HANDLERS["wait"](node("wait", event="signal", signal="go", key=None), context()))) == {}
    append = HANDLERS["wait"](node("wait", event="signal", signal="go", key="seen"), context(Key("seen", [], reducer="append")))
    assert asyncio.run(go(append)) == {"seen": [7]}


def test_a_time_wait_sleeps_the_model_seconds_on_the_clock(rt, monkeypatch):
    slept: list[float] = []

    async def sleep(seconds: float, **kwargs: Any) -> None:
        slept.append(seconds)

    monkeypatch.setattr(rt.clock, "sleep", sleep)
    assert run(HANDLERS["wait"](node("wait", event="time", seconds=0.5), context())) == {}
    assert slept == [0.5]


def test_a_wait_of_none_does_not_wait(rt, monkeypatch):
    monkeypatch.setattr(rt.clock, "sleep", lambda *a, **k: pytest.fail("slept"))
    assert run(HANDLERS["wait"](node("wait", event="none"), context())) == {}


# --- triggers and MCP connections of the loader ------------------------------------------------------------------------


def model_with(triggers, mcp_servers=None, capabilities=()):
    sys.path.insert(0, str(HERE))
    import test_ir

    model = test_ir.golden_model()
    model["activities"][0]["triggers"] = triggers
    model["mcp"] = mcp_servers or {}
    model["capabilities"] = list(capabilities)
    return model, test_ir


def build_manifest(monkeypatch, model, test_ir, code=None):
    test_ir.forget_package()
    monkeypatch.syspath_prepend(str(test_ir.GOLDEN))
    expressions = importlib.import_module("milestone_committer.expressions")
    if code is not None:
        monkeypatch.setattr(sys.modules["mbse_runtime.ir.load"], "code_provider", lambda package, scripted: code)
    manifest = build(
        model,
        package="milestone_committer",
        folder=str(test_ir.GOLDEN_PACKAGE),
        expressions=expressions,
        scripted=True,
        handlers={**test_ir.STUBS, "wait": test_ir.stub},
    )
    test_ir.forget_package()
    return manifest


def trigger(kind: str, **fields: Any) -> dict[str, Any]:
    return {"kind": kind, "id": f"trg_{kind}", "label": f"T {kind}", "payload_key": None, "entry": None, **fields}


def test_every_kind_of_trigger_loads_with_its_arguments(monkeypatch):
    model, test_ir = model_with(
        [
            trigger("every", seconds=1800, payload_key="commit_sha"),
            trigger("after", seconds=5, entry=[]),
            trigger("webhook", path="/hook", skip=True),
            trigger("signal", signal="ticket", payload_key="warning"),
            trigger("file", pattern="src/**/*.py"),
        ]
    )
    activity = model["activities"][0]
    entry_id = activity["nodes"][0]["id"]
    names = {n["id"]: n["name"] for n in activity["nodes"]}
    model["activities"][0]["triggers"][0]["entry"] = [entry_id]
    manifest = build_manifest(monkeypatch, model, test_ir)
    triggers = manifest.activities[0].triggers
    assert triggers == (
        Every(1800.0, payload_key="commit_sha", entry=(names[entry_id],), id="trg_every", label="T every"),
        After(5.0, payload_key=None, entry=(), id="trg_after", label="T after"),
        Webhook("/hook", payload_key=None, entry=None, id="trg_webhook", label="T webhook", skip=True),
        OnSignal("ticket", payload_key="warning", entry=None, id="trg_signal", label="T signal", skip=False),
        FileChanged("src/**/*.py", payload_key=None, entry=None, id="trg_file", label="T file", skip=False),
    )
    assert isinstance(triggers[0].seconds, float)


def test_a_resource_trigger_on_a_server_names_the_server(monkeypatch):
    model, test_ir = model_with([trigger("resource", uri="sensor://live", source={"server": "sensor_stream"}, skip=True)])
    (resource,) = build_manifest(monkeypatch, model, test_ir).activities[0].triggers
    assert isinstance(resource, ResourceChanged)
    assert (resource.uri, resource.server, resource.read, resource.skip) == ("sensor://live", "sensor_stream", None, True)


def test_a_resource_trigger_on_a_package_resource_reads_with_text_parameters(monkeypatch):
    code = FakeCode()
    model, test_ir = model_with(
        [trigger("resource", uri="docs://{topic}/{lang}", source={"capability": "cap_resource"})], capabilities=CAPABILITIES
    )
    (resource,) = build_manifest(monkeypatch, model, test_ir, code).activities[0].triggers
    assert resource.server is None
    assert resource.read({"topic": 4}) == "<topic {'topic': '4', 'lang': ''}>"
    assert code.calls == [("resource topic", {"topic": "4", "lang": ""})]


def test_mcp_connections_are_built_for_the_runtimes_own_interpreter(monkeypatch):
    model, test_ir = model_with(
        [],
        {
            "workspace": {"transport": "stdio", "script": "servers/workspace_server.py"},
            "sensor": {"transport": "sse", "url": "http://127.0.0.1:8931/sse", "local_script": "servers/sensor_server.py"},
            "ext": {"transport": "stdio", "command": "npx", "args": ["-y", "pkg"]},
            "remote": {"transport": "streamable_http", "url": "https://x/mcp"},
        },
    )
    manifest = build_manifest(monkeypatch, model, test_ir)
    workspace = manifest.mcp["workspace"]
    assert workspace["command"] == sys.executable
    assert Path(workspace["args"][0]) == Path(manifest.root) / "servers" / "workspace_server.py"
    # the script imports mbse_runtime.fastmcp: it must find the runtime that started it
    assert Path(workspace["env"]["PYTHONPATH"].split(os.pathsep)[0]) == Path(mcp.__file__).parent.parent
    assert manifest.mcp["sensor"] == {"transport": "sse", "url": "http://127.0.0.1:8931/sse"}
    assert manifest.mcp["ext"] == {"transport": "stdio", "command": "npx", "args": ["-y", "pkg"]}
    assert manifest.mcp["remote"] == {"transport": "streamable_http", "url": "https://x/mcp"}
    assert len(manifest.before) == 1  # the SSE server with a local script


def test_a_model_without_local_servers_has_nothing_to_run_before(monkeypatch):
    model, test_ir = model_with([], {"ext": {"transport": "stdio", "command": "x", "args": []}})
    assert build_manifest(monkeypatch, model, test_ir).before == ()


def test_the_askers_and_signal_waits_come_from_the_nodes(monkeypatch):
    model, test_ir = model_with([])
    model["activities"][0]["nodes"].append(
        {**node("wait", event="signal", signal="go", key=None), "id": "w1", "name": "wait_for_go", "title": "Wait for go"}
    )
    manifest = build_manifest(monkeypatch, model, test_ir)
    assert manifest.signal_waits == {"w1": "go"}
    assert manifest.askers == ("node_00000000000a",)


# --- local SSE servers -------------------------------------------------------------------------------------------------

LISTENER = textwrap.dedent("""
    import socket, sys, time
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", int(sys.argv[1])))
    server.listen()
    time.sleep(60)
""")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def sse_script(tmp_path: Path, port: int, body: str = LISTENER) -> str:
    script = tmp_path / "sensor_server.py"
    script.write_text(body.replace("int(sys.argv[1])", str(port)), encoding="utf-8")
    return str(script)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch):
    processes: list[Any] = []
    real = asyncio.create_subprocess_exec

    async def spawn(*args: Any, **kwargs: Any) -> Any:
        process = await real(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    yield processes
    for process in processes:
        if process.returncode is None:
            process.terminate()


def test_local_servers_start_only_in_a_live_mcp_run(rt, tmp_path, started):
    port = free_port()
    rt.mcp.configure({"sensor": {"transport": "sse", "url": f"http://127.0.0.1:{port}/sse"}})
    asyncio.run(mcp.start_local_servers(rt, {"sensor": sse_script(tmp_path, port)}))
    assert started == []


def test_a_local_sse_server_is_started_and_waited_for(rt, tmp_path, started, monkeypatch, capsys):
    monkeypatch.setenv("MBSE_MCP", "live")
    port = free_port()
    rt.mcp.configure({"sensor": {"transport": "sse", "url": f"http://127.0.0.1:{port}/sse"}})
    script = sse_script(tmp_path, port)

    async def scenario() -> None:
        try:
            await mcp.start_local_servers(rt, {"sensor": script})
            assert len(started) == 1
            _, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), timeout=1.0)
            writer.close()
            await writer.wait_closed()
            assert f"[mcp] started {script} at http://127.0.0.1:{port}/sse" in capsys.readouterr().err
            await mcp.start_local_servers(rt, {"sensor": script})  # already listening: left alone
            assert len(started) == 1
        finally:
            await rt.mcp.stop_local_servers()

    asyncio.run(scenario())


def test_a_local_sse_server_that_never_listens_is_an_error(rt, tmp_path, started, monkeypatch):
    monkeypatch.setenv("MBSE_MCP", "live")
    port = free_port()
    rt.mcp.configure({"sensor": {"transport": "sse", "url": f"http://127.0.0.1:{port}/sse"}})
    script = sse_script(tmp_path, port, "raise SystemExit(3)\n")
    with pytest.raises(RuntimeError, match=rf"MCP server .*sensor_server\.py did not start listening on 127\.0\.0\.1:{port}"):
        asyncio.run(mcp.start_local_servers(rt, {"sensor": script}))


def test_the_loaders_before_function_starts_the_servers_on_the_active_runtime(rt, tmp_path, started, monkeypatch):
    monkeypatch.setenv("MBSE_MCP", "live")
    port = free_port()
    model, test_ir = model_with([], {"sensor": {"transport": "sse", "url": f"http://127.0.0.1:{port}/sse", "local_script": "servers/s.py"}})
    manifest = build_manifest(monkeypatch, model, test_ir)
    root = Path(manifest.root)
    (root / "servers").mkdir(parents=True, exist_ok=True)
    try:
        (root / "servers" / "s.py").write_text(LISTENER.replace("int(sys.argv[1])", str(port)), encoding="utf-8")
        rt.mcp.configure(manifest.mcp)

        async def scenario() -> None:
            try:
                await manifest.before[0]()
                _, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), timeout=1.0)
                writer.close()
                await writer.wait_closed()
            finally:
                await rt.mcp.stop_local_servers()

        asyncio.run(scenario())
    finally:
        (root / "servers" / "s.py").unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            (root / "servers").rmdir()


# --- the FastMCP helpers -----------------------------------------------------------------------------------------------


class FakeLowLevelServer:
    """The decorators of `mcp._mcp_server` that `install_subscriptions` registers its handlers with."""

    def __init__(self) -> None:
        self.handlers: dict[str, Any] = {}
        self.request_context = SimpleNamespace(session=None)

    def subscribe_resource(self):
        return lambda function: self.handlers.setdefault("subscribe", function)

    def unsubscribe_resource(self):
        return lambda function: self.handlers.setdefault("unsubscribe", function)


class FakeSession:
    def __init__(self, fail: bool = False) -> None:
        self.sent: list[str] = []
        self.fail = fail

    async def send_resource_updated(self, uri: Any) -> None:
        if self.fail:
            raise ConnectionError("gone")
        self.sent.append(str(uri))


def subscribed(hook=None):
    pytest.importorskip("pydantic")
    from mbse_runtime.fastmcp import install_subscriptions

    low = FakeLowLevelServer()
    notify = install_subscriptions(SimpleNamespace(_mcp_server=low), hook)
    return low, notify


def test_subscribers_are_notified_until_they_unsubscribe():
    low, notify = subscribed()
    a, b = FakeSession(), FakeSession()

    async def go():
        for session in (a, b):
            low.request_context.session = session
            await low.handlers["subscribe"]("sensor://live")
        await notify("sensor://live")
        await notify("other://x")  # nobody subscribed
        low.request_context.session = a
        await low.handlers["unsubscribe"]("sensor://live")
        await notify("sensor://live")

    asyncio.run(go())
    assert a.sent == ["sensor://live"]
    assert b.sent == ["sensor://live", "sensor://live"]


def test_a_subscriber_that_went_away_is_dropped():
    low, notify = subscribed()
    gone, alive = FakeSession(fail=True), FakeSession()

    async def go():
        for session in (gone, alive):
            low.request_context.session = session
            await low.handlers["subscribe"]("u://1")
        await notify("u://1")
        await notify("u://1")

    asyncio.run(go())
    assert alive.sent == ["u://1", "u://1"] and gone.sent == []


@pytest.mark.parametrize("is_async", [False, True])
def test_the_on_subscribe_hook_runs_on_each_subscription_and_is_looked_up_late(is_async):
    seen: list[str] = []
    namespace: dict[str, Any] = {}
    low, _ = subscribed(lambda: namespace.get("on_subscribe"))

    async def go():
        low.request_context.session = FakeSession()
        await low.handlers["subscribe"]("u://0")  # no hook defined yet
        if is_async:

            async def on_subscribe(uri: str) -> None:
                seen.append(uri)
        else:

            def on_subscribe(uri: str) -> None:
                seen.append(uri)

        namespace["on_subscribe"] = on_subscribe
        await low.handlers["subscribe"]("u://1")
        await low.handlers["subscribe"]("u://2")

    asyncio.run(go())
    assert seen == ["u://1", "u://2"]


def test_the_helper_installs_on_a_real_fastmcp_server():
    pytest.importorskip("mcp.server.fastmcp")
    from mcp.server.fastmcp import FastMCP
    from mcp.types import SubscribeRequest, UnsubscribeRequest

    from mbse_runtime.fastmcp import install_subscriptions

    server = FastMCP("Sensors")
    notify = install_subscriptions(server, lambda: None)
    handlers = server._mcp_server.request_handlers
    assert SubscribeRequest in handlers and UnsubscribeRequest in handlers
    assert inspect.iscoroutinefunction(notify)


# --- optional keys, as the Personal Agent binds them ---------------------------------------------------------------------


def test_an_optional_key_fills_a_uri_and_an_argument_with_what_the_state_has(fake_mcp):
    read = HANDLERS["read_resource"](
        read_node(
            {"server": "sessions"}, uri="sessions://transcripts/{session}", bindings={"session": {**key("session"), "optional": True}}
        ),
        context(Key("history")),
    )
    call = HANDLERS["call_tool"](
        node(
            "call_tool",
            source={"server": "approved_exec"},
            tool="run_approved",
            key="announcements",
            arguments=[{"name": "command", "value": {**key("elevated"), "optional": True}}],
        ),
        context(Key("announcements")),
    )
    assert run(read, {"session": "chat:42:subagent", "history": "before"}) == {"history": "read:sessions://transcripts/chat:42:subagent"}
    assert run(read, {"session": ""}) == {"history": "read:sessions://transcripts/"}
    assert run(read, {}) == {"history": "read:sessions://transcripts/None"}  # a missing optional key is None, as text
    assert run(call, {"elevated": "git status"}) == {"announcements": "called:run_approved"}
    run(call, {})
    assert fake_mcp.calls[3:] == [
        ("call", "approved_exec", "run_approved", {"command": "git status"}),
        ("call", "approved_exec", "run_approved", {"command": None}),
    ]


def test_a_node_built_from_the_loader_is_a_step_the_scheduler_runs(rt, fake_ask):
    """The handlers plug into graph.Node like every other (`fn` is async)."""
    step = HANDLERS["approval"](node("approval", **APPROVAL), context(Key("msg"), Key("other"), Key("approval")))
    graph_node = Node("step_one", step, title="Step one", id="node_1")
    assert inspect.iscoroutinefunction(graph_node.fn)
    assert current() is rt
