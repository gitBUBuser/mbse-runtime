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
import itertools
import os
import socket
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jsonschema
import pytest

from mbse_runtime import approvals, failures, mcp
from mbse_runtime.context import runtime as current
from mbse_runtime.graph import Node
from mbse_runtime.handlers import HANDLERS, LoadContext
from mbse_runtime.ir import build
from mbse_runtime.ir.load import schema
from mbse_runtime.keys import Key, table
from mbse_runtime.program import After, Every, FileChanged, OnSignal, ResourceChanged, Webhook
from mbse_runtime.text import UnfilledPlaceholder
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

    async def __call__(self, node_id: str, name: str, question: str, *, detail: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        self.calls.append((node_id, name, question, kwargs))
        if detail is not None:
            detail["defaulted"] = False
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


def read_node(source, uri="sessions://transcripts/{session}/{page}", bindings=None, key_: str | None = "history"):
    return node("read_resource", source=source, uri=uri, bindings={"session": key("session")} if bindings is None else bindings, key=key_)


def test_a_server_read_fills_its_placeholders(fake_mcp: FakeMcp) -> None:
    step = HANDLERS["read_resource"](
        read_node({"server": "sessions"}, uri="sessions://transcripts/{session}"), context(Key("session"), Key("history"))
    )
    assert run(step, {"session": "s 1"}) == {"history": "read:sessions://transcripts/s%201"}
    assert fake_mcp.calls == [("read", "sessions", "sessions://transcripts/s%201")]


@pytest.mark.parametrize("state", [{"session": "s1"}, {"session": None}], ids=["no line", "no value"])
def test_a_placeholder_nothing_fills_fails_the_step_before_any_request(fake_mcp: FakeMcp, state: dict[str, Any]) -> None:
    step = HANDLERS["read_resource"](read_node({"server": "sessions"}), context(Key("session"), Key("history")))
    with pytest.raises(UnfilledPlaceholder, match="nothing fills"):
        run(step, state)
    assert fake_mcp.calls == []


def test_a_value_of_a_binding_may_be_any_value(fake_mcp: FakeMcp) -> None:
    step = HANDLERS["read_resource"](
        read_node({"server": "s"}, uri="x://h/{a}/{b}", bindings={"a": lit(3), "b": key("flag")}), context(Key("flag"), Key("history"))
    )
    run(step, {"flag": True})
    assert fake_mcp.calls == [("read", "s", "x://h/3/true")]


def test_a_read_without_a_key_still_reads(fake_mcp: FakeMcp) -> None:
    step = HANDLERS["read_resource"](read_node({"server": "s"}, uri="s://h/{session}", key_=None), context(Key("session")))
    assert run(step, {"session": "s1"}) == {}
    assert len(fake_mcp.calls) == 1


def test_a_read_into_an_append_key_gives_one_item(fake_mcp: FakeMcp) -> None:
    step = HANDLERS["read_resource"](
        read_node({"server": "s"}, uri="s://h/{session}"), context(Key("session"), Key("history", [], reducer="append"))
    )
    assert run(step, {"session": "a"}) == {"history": ["read:s://h/a"]}


def test_a_read_of_a_capability_passes_every_parameter_as_text():
    code = FakeCode()
    step = HANDLERS["read_resource"](
        read_node({"capability": "cap_resource"}, uri="docs://{topic}/{lang}", bindings={"topic": key("n")}),
        context(Key("n"), Key("lang"), Key("history"), code=code),
    )
    result = run(step, {"n": 7, "lang": "de"})
    # a parameter is its value as text; an unbound one takes the state key of its name
    assert code.calls == [("resource topic", {"topic": "7", "lang": "de"})]
    assert result == {"history": "<topic {'topic': '7', 'lang': 'de'}>"}
    with pytest.raises(UnfilledPlaceholder, match="lang"):  # it is a placeholder of the URI: the function is not called
        run(step, {"n": 7})
    assert len(code.calls) == 1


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


@pytest.mark.parametrize(
    ("interface", "outcome"),
    [
        ({"tools": [{"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]}, "loads"),
        ({"tools": []}, "loads"),  # an empty list is a reviewed server that offers nothing
        ({"tools": [{"name": "t", "parameters": {"$ref": "https://example.invalid/s.json"}}]}, "refers outside"),
        ({"tools": [{"name": "t", "parameters": {"type": "object"}}, {"name": "t", "parameters": {"type": "object"}}]}, "twice"),
    ],
)
def test_a_servers_stored_interface_loads_into_its_connection_or_is_refused(
    monkeypatch: pytest.MonkeyPatch, interface: dict[str, Any], outcome: str
) -> None:
    server = {"transport": "streamable_http", "url": "https://docs.example/mcp", "interface": interface}
    model, test_ir = model_with([], {"docs": server})
    if outcome == "loads":
        manifest = build_manifest(monkeypatch, model, test_ir)
        assert manifest.mcp["docs"]["interface"] == interface
    else:
        with pytest.raises(Exception, match=outcome):
            build_manifest(monkeypatch, model, test_ir)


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
    assert Path(workspace["launch_env"]["PYTHONPATH"].split(os.pathsep)[0]) == Path(mcp.__file__).parent.parent
    # so does the script of a package server that is reached by its URL: the runtime starts it too
    assert manifest.mcp["sensor"] == {"transport": "sse", "url": "http://127.0.0.1:8931/sse", "launch_env": workspace["launch_env"]}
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
            with pytest.raises(mcp.McpError, match=rf"port {port} is already in use"):  # not ours: a listener is no proof
                await mcp.start_local_servers(rt, {"sensor": script})
            assert len(started) == 1
        finally:
            await rt.mcp.stop_local_servers()

    asyncio.run(scenario())


def test_a_local_sse_server_that_never_listens_is_an_error(rt, tmp_path, started, monkeypatch):
    monkeypatch.setenv("MBSE_MCP", "live")
    port = free_port()
    rt.mcp.configure({"sensor": {"transport": "sse", "url": f"http://127.0.0.1:{port}/sse"}})
    script = sse_script(tmp_path, port, "raise SystemExit(3)\n")
    with pytest.raises(mcp.McpError, match=rf"MCP server 'sensor' on 127\.0\.0\.1:{port}: the script exited with code 3"):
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


@pytest.mark.parametrize("is_async", [False, True])
def test_a_decoded_resource_receives_the_text_that_was_filled_in(is_async: bool) -> None:
    pytest.importorskip("mcp.server.fastmcp")
    from mcp.server.fastmcp import FastMCP
    from pydantic import AnyUrl

    from mbse_runtime.fastmcp import decoded_uri
    from mbse_runtime.text import fill_uri

    server = FastMCP("Docs")
    if is_async:

        @server.resource("docs://{topic}/p/{page}")
        @decoded_uri
        async def read_later(topic: str, page: str) -> str:
            return f"{topic}|{page}"

    else:

        @server.resource("docs://{topic}/p/{page}")
        @decoded_uri
        def read_now(topic: str, page: str) -> str:
            return f"{topic}|{page}"

    uri = fill_uri("docs://{topic}/p/{page}", {"topic": "a b/c", "page": "50%20 é"})
    contents = list(asyncio.run(server.read_resource(AnyUrl(uri))))
    assert [c.content for c in contents] == ["a b/c|50%20 é"]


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
    with pytest.raises(UnfilledPlaceholder, match="'session' has no value"):  # a missing optional key is no value
        run(read, {})
    assert run(call, {"elevated": "git status"}) == {"announcements": "called:run_approved"}
    run(call, {})
    assert fake_mcp.calls[2:] == [
        ("call", "approved_exec", "run_approved", {"command": "git status"}),
        ("call", "approved_exec", "run_approved", {"command": None}),
    ]


def test_a_node_built_from_the_loader_is_a_step_the_scheduler_runs(rt, fake_ask):
    """The handlers plug into graph.Node like every other (`fn` is async)."""
    step = HANDLERS["approval"](node("approval", **APPROVAL), context(Key("msg"), Key("other"), Key("approval")))
    graph_node = Node("step_one", step, title="Step one", id="node_1")
    assert inspect.iscoroutinefunction(graph_node.fn)
    assert current() is rt


# --- call_tool with a tool handle --------------------------------------------------------------------------------------

HANDLE_KEYS = (
    Key("tools"),
    Key("calls"),
    Key("messages", [], reducer="append"),
    Key("result"),
    Key("error"),
    Key("approval"),
    Key("allowed", [], reducer="append"),
)
REVIEW_TOOL = {
    "kind": "activity",
    "name": "review",
    "activity": "act_review",
    "description": "Reviews a topic.",
    "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}},
    "inputs": ["topic"],
    "outputs": ["verdict"],
}
LISTED = {
    **node(
        "list_tools",
        tools=[{"kind": "capability", "id": "cap_tool"}, REVIEW_TOOL],
        mcp_servers=["docs"],
        results=[{"key": "tools", "param": "tools"}],
    ),
    "id": "n_list",
    "name": "list",
    "title": "List",
}
OUTPUTS = [{"key": "result", "param": "result"}, {"key": "error", "param": "error"}, {"key": "approval", "param": "approval"}]


def handle_call(**fields: Any) -> dict[str, Any]:
    """A `call_tool` step of the handle form (the other form's fields empty), writing every output."""
    fields = {"source": None, "tool": "", "key": None, "arguments": [], **fields}
    return {**node("call_tool", **fields), "id": "n_run", "name": "run_tool", "title": "Run tool"}


def asked(**fields: Any) -> dict[str, Any]:
    """The model's tool call (state `calls`) among the listed tools; its tool message goes to `messages`."""
    return handle_call(call=key("calls"), tools=key("tools"), results=[*OUTPUTS, {"key": "messages", "param": "message"}], **fields)


class Failing(FakeCode):
    def tool(self, capability: dict[str, Any]) -> ToolSpec:
        async def run(args: dict[str, Any]) -> Any:
            raise ValueError("bad thing")

        return ToolSpec(name=capability["name"], description="", parameters={"type": "object", "properties": {}}, run=run)


def review_activity() -> Any:
    from mbse_runtime.graph import Activity

    async def judge(state: Any) -> dict[str, Any]:
        return {"verdict": f"{state['topic']} is fine"}

    keys = table([Key("topic", "", shared=False), Key("verdict", "", shared=False)])
    return Activity("Review", keys, [Node("judge", judge, title="Judge", id="n_judge")], entries=("judge",))


def play_handles(*steps: dict[str, Any], state: dict[str, Any], code: Any = None) -> dict[str, Any]:
    """`list_tools`, then these steps, as one activity on the test's runtime (the server `docs` has one stub tool)."""
    from mbse_runtime import scheduler
    from mbse_runtime.graph import Activity
    from mbse_runtime.offline import OfflineData

    current().offline.configure(OfflineData.of({"servers": {"docs": {"tools": {"lookup": None}}}}))
    load = LoadContext(
        package="pkg",
        root="",
        model={"capabilities": CAPABILITIES, "mcp": {}},
        activity={},
        keys=table(HANDLE_KEYS),
        code=code or FakeCode(),
        activities={"act_review": review_activity()},
    )
    built = [Node(s["name"], HANDLERS[s["kind"]](s, load), title=s["title"], id=s["id"]) for s in (LISTED, *steps)]
    names = [n.name for n in built]
    act = Activity("Main", table(HANDLE_KEYS), built, edges=list(itertools.pairwise(names)), entries=(names[0],))
    return asyncio.run(scheduler.run_activity(current(), act, state))


@pytest.fixture
def seen(rt: Any) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    rt.events.add_sink(collected.append)
    return collected


@pytest.mark.parametrize(
    "call, result, told",
    [
        ({"id": "c1", "name": "scale", "args": {"x": 1}}, {"echo": {"x": 1}}, "{'echo': {'x': 1}}"),  # a capability
        ({"id": "c2", "name": "review", "args": {"topic": "bees"}}, "bees is fine", "bees is fine"),  # an activity
        ({"id": "c3", "name": "lookup", "args": {}}, "[call lookup]", "[call lookup]"),  # an MCP server's (a stub)
    ],
)
def test_a_handle_call_runs_the_tool_the_model_asked_for_and_tells_the_model(
    seen: list[dict[str, Any]], call: dict[str, Any], result: Any, told: str
):
    final = play_handles(asked(), state={"calls": call})
    assert (final["result"], final["error"], final["approval"]) == (result, None, "free")
    assert final["messages"] == [{"role": "tool", "tool_call_id": call["id"], "parts": [{"kind": "text", "text": told}]}]
    (ended,) = [e for e in seen if e["type"] == "node_finished" and e["node"] == "n_run"]
    assert (ended["tool"], ended["result"], ended["approval"]) == (call["name"], told, "free")


def test_one_handle_is_called_with_the_steps_arguments():
    code = FakeCode()
    step = handle_call(handle={"kind": "key", "key": "tools", "path": [0]}, arguments=[{"name": "x", "value": lit(2)}])
    final = play_handles({**step, "results": [{"key": "messages", "param": "message"}]}, state={}, code=code)
    assert code.calls == [("tool scale", {"x": 2})]
    assert final["messages"] == [{"role": "tool", "parts": [{"kind": "text", "text": "{'echo': {'x': 2}}"}]}]  # no call: no id


def test_a_handle_call_goes_through_the_hook_and_the_gate_and_tells_the_model_why_a_tool_did_not_run(monkeypatch: pytest.MonkeyPatch):
    from llm_support import with_hooks

    requests: list[Any] = []
    answers = ["deny", "allow always"]
    asked_for: list[dict[str, Any]] = []

    def before_tool(request: Any) -> bool:
        requests.append(request)
        return "danger" not in request.args

    async def ask(**kwargs: Any) -> str:
        asked_for.append(kwargs)
        return answers.pop(0)

    with_hooks(monkeypatch, before_tool=before_tool)
    monkeypatch.setattr(current().approvals, "ask", ask)
    current().llm.configure(tool_approvals={"cap_tool": ("unknown", (), "allowed")}, memory_keys={"allowed": True})
    cases = [
        ({"id": "c1", "name": "scale", "args": {"danger": 1}}, "Tool 'scale': the call was blocked by a policy.", None, "blocked"),
        ({"id": "c2", "name": "scale", "args": {"x": 1}}, "Tool 'scale': the call was denied by a person.", None, "denied"),
        ({"id": "c3", "name": "nope", "args": {}}, "Unknown tool 'nope'", "Unknown tool 'nope'", None),
        (
            {"id": "c4", "name": "scale", "args": {}, "error": "its arguments were not a JSON object"},
            "Tool 'scale': its arguments were not a JSON object",
            "its arguments were not a JSON object",
            None,
        ),
    ]
    for call, told, error, approval in cases:
        final = play_handles(asked(), state={"calls": call})
        assert (final["messages"][-1]["parts"][0]["text"], final["result"], final["error"], final["approval"]) == (
            told,
            None,
            error,
            approval,
        )
    assert [(r.node, r.name, r.args) for r in requests] == [("Run tool", "scale", {"danger": 1}), ("Run tool", "scale", {"x": 1})]
    assert [(a["node"], a["question"]) for a in asked_for] == [
        ("n_run", "Run tool wants to call scale x=1. Allow once, allow always or deny?")
    ]
    final = play_handles(asked(), state={"calls": {"id": "c5", "name": "scale", "args": {"x": 1}}})  # "allow always"
    assert (final["result"], final["approval"], final["allowed"]) == ({"echo": {"x": 1}}, "always", ["scale x=1"])  # the step's memory


def test_a_tool_that_raises_is_told_to_the_model_or_fails_the_step():
    call = {"id": "c1", "name": "scale", "args": {}}
    final = play_handles(asked(), state={"calls": call}, code=Failing())
    assert (final["messages"][-1]["parts"][0]["text"], final["result"], final["error"]) == (
        "Tool 'scale' failed: bad thing",
        None,
        "bad thing",
    )
    with pytest.raises(ValueError, match="bad thing") as failed:
        play_handles(asked(on_failure=lit("fail_step")), state={"calls": call}, code=Failing())
    info = failures.error_info(failed.value, "python", "?")  # tagged by the call, not by the step around it
    assert (info["type"], info["step"]) == ("tool", "Run tool")
    current().llm.configure(failing_tools=["cap_tool"])  # the tool's own rule fails the step whatever the step says
    with pytest.raises(ValueError, match="bad thing"):
        play_handles(asked(on_failure=lit("report_to_model")), state={"calls": call}, code=Failing())
    with pytest.raises(ValueError, match=r"Run tool: on_failure must be report_to_model or fail_step \(got 'retry'\)"):
        play_handles(asked(on_failure=lit("retry")), state={"calls": call})


def test_a_call_step_without_a_handle_goes_through_the_hook_and_the_gate(monkeypatch: pytest.MonkeyPatch, fake_ask: FakeAsk):
    from llm_support import with_hooks

    from mbse_runtime.toolspec import ToolBlocked, ToolDenied

    hooked: list[Any] = []
    blocked = [True]

    async def broker_ask(**kwargs: Any) -> Any:  # the gate asks through the runtime's broker
        return await fake_ask(kwargs["node"], kwargs["name"], kwargs["question"])

    monkeypatch.setattr(current().approvals, "ask", broker_ask)
    with_hooks(monkeypatch, before_tool=lambda request: hooked.append(request) or not blocked[0])
    current().llm.configure(tool_approvals={"cap_tool": ("always", (), "")})
    code = FakeCode()
    step = HANDLERS["call_tool"](call_node({"capability": "cap_tool"}), context(Key("session"), Key("persisted"), code=code))
    with pytest.raises(ToolBlocked):  # the hook stops it before any question
        run(step, {"session": "s"})
    assert (len(hooked), fake_ask.calls, code.calls) == (1, [], [])
    blocked[0], fake_ask.answer = False, "deny"
    with pytest.raises(ToolDenied):  # a person denies it: one question, nothing ran, nothing was written
        run(step, {"session": "s"})
    assert (len(hooked), len(fake_ask.calls), code.calls) == (2, 1, [])
    fake_ask.answer = "allow once"
    assert run(step, {"session": "s"}) == {"persisted": "{'echo': {'session': 's', 'n': 2}}"}
    assert (len(hooked), len(fake_ask.calls), len(code.calls)) == (3, 2, 1)


def test_the_handle_form_is_checked_when_the_model_loads(monkeypatch: pytest.MonkeyPatch):
    from mbse_runtime.ir import IrError

    load = context(*HANDLE_KEYS)
    bad = [
        (handle_call(call=key("calls"), tools=key("tools"), handle=key("tools")), "sets exactly one of call and handle"),
        (handle_call(call=key("calls")), "tools come with call"),
        (handle_call(handle=key("tools"), tools=key("tools")), "tools come with call"),
        (handle_call(call=key("calls"), tools=key("tools"), arguments=[{"name": "x", "value": lit(1)}]), "a call brings its own arguments"),
        (handle_call(handle=key("tools"), tool="scale"), 'has no source, tool or key \\(they are null, "" and null\\)'),
        (
            handle_call(handle=key("tools"), results=[{"key": "nowhere", "param": "result"}]),
            "writes result to 'nowhere', which is not a key",
        ),
    ]
    for step, problem in bad:
        with pytest.raises(IrError, match=f"^Run tool: .*{problem}"):
            HANDLERS["call_tool"](step, load)
    rule = {"mode": "always", "allow": [], "memory_key": None}
    for capabilities, askers in (
        ([{**CAPABILITIES[0], "approval": rule}], ("node_00000000000a", "n_run")),
        (CAPABILITIES[:1], ("node_00000000000a",)),
    ):
        model, test_ir = model_with([], capabilities=capabilities)
        model["activities"][0]["nodes"].append(handle_call(handle=key("changed_files")))
        monkeypatch.setitem(test_ir.STUBS, "call_tool", test_ir.stub)
        assert build_manifest(monkeypatch, model, test_ir).askers == askers  # the handle may name any tool that asks


# --- the outcomes of a direct MCP call ------------------------------------------------------------------------------


class OutcomeSession:
    """A session whose `call_tool` answers with a reply, raises, or is slow."""

    def __init__(self, reply: Any = None, *, error: BaseException | None = None, delay: float = 0.0) -> None:
        self.reply, self.error, self.delay = reply, error, delay
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.called = asyncio.Event()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, arguments))
        self.called.set()
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.reply


class OutcomeServer(mcp.ServerConnection):
    async def ensure(self) -> Any:
        return self.session

    async def close(self) -> None:
        return None


def serve(monkeypatch: pytest.MonkeyPatch, session: OutcomeSession, call_timeout: float = 0.05) -> None:
    monkeypatch.setenv("MBSE_MCP", "live")
    connection = {"transport": "stdio", "command": "secret-command-xyz", "args": ["--token", "tok-123456"]}
    server = OutcomeServer("docs", connection, 5.0, call_timeout=call_timeout)
    server.session = session
    monkeypatch.setattr(current().mcp, "server", lambda key, message_handler=None: server)


def error_reply(*texts: str) -> Any:
    from mcp import types

    return types.CallToolResult(content=[types.TextContent(type="text", text=t) for t in texts], isError=True)


def server_call(monkeypatch: pytest.MonkeyPatch, session: OutcomeSession, call_timeout: float = 0.05) -> mcp.McpError:
    """Runs the direct server call step against the session; returns the failure (the step wrote nothing)."""
    serve(monkeypatch, session, call_timeout)
    step = HANDLERS["call_tool"](call_node({"server": "docs"}), context(Key("session"), Key("persisted")))
    with pytest.raises(mcp.McpError) as failed:
        run(step, {"session": ["a"], "persisted": "stale"})
    assert len(session.calls) == 1  # no repeated call
    return failed.value


@pytest.mark.parametrize("reply", [error_reply("kaput", "more"), error_reply()], ids=["text", "empty"])
def test_an_is_error_reply_fails_a_direct_step_as_tool(monkeypatch: pytest.MonkeyPatch, reply: Any):
    failure = server_call(monkeypatch, OutcomeSession(reply))
    assert failures.category(failure, "python") == "tool"
    assert "docs" in str(failure)


def test_a_call_that_outlasts_its_timeout_fails_as_timeout_and_no_tool_retry_takes_it(monkeypatch: pytest.MonkeyPatch):
    failure = server_call(monkeypatch, OutcomeSession(error_reply("late"), delay=5.0))
    assert failures.category(failure, "python") == "timeout"
    assert not failures.catches(failure, "python", ["tool"]) and failures.catches(failure, "python", ["timeout"])
    assert "docs" in str(failure)


def test_an_sdk_failure_is_a_scrubbed_tool_failure_naming_the_server(monkeypatch: pytest.MonkeyPatch):
    failure = server_call(monkeypatch, OutcomeSession(error=RuntimeError("could not run secret-command-xyz --token tok-123456")))
    assert failures.category(failure, "llm") == "tool"
    assert "docs" in str(failure) and "secret-command-xyz" not in str(failure) and "tok-123456" not in str(failure)


def test_a_stop_during_a_call_is_a_cancellation_not_a_failure(monkeypatch: pytest.MonkeyPatch):
    session = OutcomeSession(error_reply("late"), delay=5.0)
    serve(monkeypatch, session, call_timeout=30.0)

    async def body() -> None:
        task = asyncio.ensure_future(mcp.mcp_call_tool("docs", "append_transcript", {}))
        await asyncio.wait_for(session.called.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(body())
