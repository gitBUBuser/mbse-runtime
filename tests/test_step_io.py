# SPDX-License-Identifier: Apache-2.0
"""What crossed a step's boundary (`stepio`): `node_finished.io`, one step of each kind at a time.

Each step runs as the only step of an activity on the test's runtime (the conftest checks every event against
events.schema.json). A table lists, per kind, the exact names of its inputs and outputs and its effect.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any, ClassVar

import pytest
from core_support import activity, keys, record, run

from mbse_runtime import Runtime, RuntimeConfig, mcp, scheduler, stepio
from mbse_runtime.graph import Control, Node
from mbse_runtime.handlers import EFFECTS, HANDLERS, LoadContext
from mbse_runtime.ir.load import GuardReading, guarded_route
from mbse_runtime.keys import Key, table
from mbse_runtime.toolspec import ToolSpec


def lit(value: Any) -> dict[str, Any]:
    return {"kind": "lit", "value": value}


def key(name: str) -> dict[str, Any]:
    return {"kind": "key", "key": name}


CAPABILITIES = [
    {"id": "cap_tool", "kind": "tool", "name": "scale", "code": {"module": "capabilities.scale", "function": "scale"}},
    {"id": "cap_resource", "kind": "resource", "name": "topic", "uri": "docs://{topic}", "parameters": {"properties": {"topic": {}}}},
    {"id": "cap_prompt", "kind": "prompt", "name": "summarize", "code": {"module": "capabilities.summarize", "function": "summarize"}},
]


class Provider:
    """The code provider: the user functions by name, the capabilities as plain functions."""

    def function(self, ref: dict[str, str]) -> Any:
        return {"keep": lambda n: n + 1, "pair": lambda n: {"a": n, "b": n * 2}, "state": lambda state: {"n": 9, "other": 1}}[
            ref["function"]
        ]

    def tool(self, capability: dict[str, Any]) -> ToolSpec:
        async def invoke(args: dict[str, Any]) -> Any:
            return {"echo": args}

        return ToolSpec(name=capability["name"], description="", parameters={"type": "object", "properties": {}}, run=invoke)

    def resource(self, capability: dict[str, Any]) -> Any:
        return lambda **params: f"<{capability['name']} {params}>"

    def prompt(self, capability: dict[str, Any]) -> Any:
        return lambda **arguments: f"[{capability['name']} {arguments}]"


def step(kind: str, key_names: tuple[str, ...] = ("n", "out"), **fields: Any) -> Node:
    """The step of an IR node of `kind` as a graph node with its effect, ready to run."""
    ir = {"kind": kind, "id": "n1", "name": "s", "title": "Step", "category": "python", "guard": True, **fields}
    load = LoadContext(
        package="p",
        root="",
        model={"capabilities": CAPABILITIES, "mcp": {}, "activities": [{"keys": [{"name": k} for k in key_names]}]},
        activity={},
        keys=table([Key(name) for name in key_names]),
        code=Provider(),
    )
    return Node("s", HANDLERS[kind](ir, load), title="Step", id="n1", effect=EFFECTS.get(kind))


def finish(node: Node, state: dict[str, Any] | None = None, *, key_names: tuple[str, ...] = ("n", "out")) -> dict[str, Any]:
    """The step's `node_finished` after one run (a failing run too)."""
    seen = record("node_finished")
    act = activity([node], keys=keys(*(Key(name) for name in key_names)), entries=("s",))
    with contextlib.suppress(Exception):  # a step that fails still has its event
        run(act, state or {})
    return seen[0]


def io_of(event: dict[str, Any]) -> dict[str, Any]:
    assert "io" in event, event
    return event["io"]


# --- one step of each kind -------------------------------------------------------------------------------------------


def test_a_pass_step_says_only_what_it_does_outside_the_run():
    assert io_of(finish(step("pass"))) == {"effect": "pure"}


def test_an_assign_step_reports_each_assigned_key_with_its_last_value():
    event = finish(step("assign", lines=[{"key": "n", "value": lit(1), "text": "n = 1"}, {"key": "n", "value": lit(2), "text": "n = 2"}]))
    assert io_of(event) == {"outputs": {"n": 2}, "effect": "pure"}


def test_a_failing_assign_line_keeps_the_lines_before_it():
    boom = {"kind": "key", "key": "missing"}
    event = finish(
        step("assign", lines=[{"key": "n", "value": lit(1), "text": "n = 1"}, {"key": "out", "value": boom, "text": "out = missing"}])
    )
    assert io_of(event)["outputs"] == {"n": 1} and event["error"]


def test_a_code_step_with_pins_reports_its_inputs_and_outputs_by_pin():
    event = finish(
        step(
            "code",
            form="pins",
            code={"module": "m", "function": "pair"},
            source="return None",
            inputs=[{"name": "n", "value": key("n")}],
            outputs=[{"pin": "a", "key": "n"}, {"pin": "b", "key": "out"}],
        ),
        {"n": 4},
    )
    assert io_of(event) == {"inputs": {"n": 4}, "outputs": {"a": 4, "b": 8}, "effect": "write"}


def test_a_code_step_in_the_state_form_reports_the_state_and_the_update_as_returned():
    event = finish(step("code", form="state", code={"module": "m", "function": "state"}, source="return None"), {"n": 1})
    reported = io_of(event)
    assert reported["inputs"]["state"]["n"] == 1 and reported["outputs"] == {"update": {"n": 9, "other": 1}}


def test_a_raise_step_keeps_its_inputs_when_it_fails():
    event = finish(step("raise", value=lit("bad"), error_type="timeout"))
    assert io_of(event) == {"inputs": {"value": "bad", "error_type": "timeout"}, "effect": "pure"} and event["error"] == "bad"


def test_a_signal_is_reported_by_its_sender_and_its_listeners(rt: Runtime):
    seen = record("signal_sent", "node_finished")

    async def go() -> None:
        queue = rt.signals.listen("go")
        assert queue is not None
        node = step("send_signal", signal="go", payload=lit({"a": 1}))
        await scheduler.run_activity(rt, activity([node], entries=("s",)), {})

    asyncio.run(go())
    sent, finished = seen
    assert sent["node"] == "n1" and sent["listeners"] == 1
    assert io_of(finished) == {"inputs": {"signal": "go", "payload": {"a": 1}}, "outputs": {"listeners": 1}, "effect": "write"}


def test_a_signal_wait_reports_the_signal_and_its_payload(rt: Runtime):
    seen = record("node_finished")
    node = step("wait", event="signal", signal="go", key="out")

    async def go() -> None:
        waiting = asyncio.ensure_future(scheduler.run_activity(rt, activity([node], entries=("s",)), {}))
        for _ in range(10):
            await asyncio.sleep(0)
        rt.signals.send("go", {"a": 1})
        await waiting

    asyncio.run(go())
    assert io_of(seen[0]) == {"inputs": {"signal": "go"}, "outputs": {"payload": {"a": 1}}, "effect": "wait"}


def test_a_time_wait_says_how_long_and_until_when_on_the_virtual_clock():
    runtime = Runtime(RuntimeConfig(environ={"MBSE_CLOCK": "virtual"}))
    seen: list[dict[str, Any]] = []
    runtime.events.add_sink(seen.append)
    node = step("wait", event="time", seconds=30)
    with runtime.activate():
        asyncio.run(scheduler.run_activity(runtime, activity([node], entries=("s",)), {}))
    waiting = next(e for e in seen if e["type"] == "waiting")
    assert (waiting["node"], waiting["seconds"], waiting["until"]) == ("n1", 30.0, 30.0)
    finished = next(e for e in seen if e["type"] == "node_finished")
    assert io_of(finished) == {"inputs": {"seconds": 30.0}, "outputs": {"until": 30.0}, "effect": "wait"}


def test_an_approval_reports_the_question_the_answer_and_who_gave_it():
    runtime = Runtime(RuntimeConfig(environ={"MBSE_APPROVAL": "yes"}))
    seen: list[dict[str, Any]] = []
    runtime.events.add_sink(seen.append)
    node = step(
        "approval",
        question="Commit {{n}}?",
        key="out",
        options=["yes", "no"],
        default=None,
        timeout=30,
        channels=[],
        fail_on_timeout=False,
    )
    with runtime.activate():
        asyncio.run(scheduler.run_activity(runtime, activity([node], keys=keys(Key("n"), Key("out")), entries=("s",)), {"n": 3}))
    reported = io_of(next(e for e in seen if e["type"] == "node_finished"))
    assert reported["inputs"] == {"question": "Commit 3?", "options": ["yes", "no"], "timeout": 30.0}
    assert reported["outputs"] == {
        "effective_timeout": 30.0,
        "timed_out": False,
        "answered_by": "MBSE_APPROVAL",
        "channel": "env",
        "waited": 0.0,
        "answer": "yes",
    }
    assert reported["effect"] == "wait"


def test_a_capability_function_step_reports_what_it_was_given_and_returned():
    read = step(
        "read_resource",
        key_names=("out",),
        source={"capability": "cap_resource"},
        uri="docs://{topic}",
        bindings={"topic": lit("bees")},
        key="out",
    )
    assert io_of(finish(read, key_names=("out",))) == {
        "inputs": {"capability": "cap_resource", "parameters": {"topic": "bees"}},
        "outputs": {"text": "<topic {'topic': 'bees'}>", "size": 25},
        "effect": "read",
    }
    call = step(
        "call_tool",
        key_names=("out",),
        source={"capability": "cap_tool"},
        tool="scale",
        arguments=[{"name": "k", "value": lit(2)}],
        key="out",
    )
    assert io_of(finish(call, key_names=("out",))) == {
        "inputs": {"capability": "cap_tool", "tool": "scale", "arguments": {"k": 2}},
        "outputs": {"result": "{'echo': {'k': 2}}"},
        "effect": "write",
    }
    prompt = step(
        "get_prompt",
        key_names=("out",),
        source={"capability": "cap_prompt"},
        prompt="summarize",
        arguments=[{"name": "t", "value": lit("x")}],
        key="out",
    )
    assert io_of(finish(prompt, key_names=("out",))) == {
        "inputs": {"capability": "cap_prompt", "prompt": "summarize", "arguments": {"t": "x"}},
        "outputs": {"text": "[summarize {'t': 'x'}]"},
        "effect": "read",
    }


@pytest.mark.parametrize("is_error", [False, True])
def test_an_mcp_step_reports_the_server_key_the_result_and_what_the_flattening_dropped(
    monkeypatch: pytest.MonkeyPatch, rt: Runtime, is_error: bool
):
    from mbse_runtime import mcp

    rt.mcp.configure({"docs": {"transport": "stdio", "command": "never-started-command", "args": ["--token", "abcdefghijkl"]}})
    monkeypatch.setenv("MBSE_MCP", "live")

    class Block:
        def __init__(self, kind: str, text: str | None = None) -> None:
            self.type, self.text = kind, text

    class Result:
        content: ClassVar[list[Block]] = [Block("text", "found"), Block("image")]
        isError = is_error

    class Session:
        async def call_tool(self, tool: str, arguments: dict[str, Any]) -> Result:
            return Result()

    class Server(mcp.ServerConnection):
        async def ensure(self) -> Any:
            return self.session

    class Use:
        async def __aenter__(self) -> Any:
            server = Server("docs", {}, 5.0, call_timeout=5.0)
            server.session = Session()
            return server

        async def __aexit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr(type(rt.mcp), "live", property(lambda self: True))
    monkeypatch.setattr(type(rt.mcp), "use", lambda self, server: Use())
    node = step(
        "call_tool",
        key_names=("out",),
        source={"server": "docs"},
        tool="search",
        arguments=[{"name": "q", "value": lit("bees")}],
        key="out",
    )
    reported = io_of(finish(node, key_names=("out",)))
    assert reported["inputs"] == {"server": "docs", "tool": "search", "arguments": {"q": "bees"}}  # the instance key, no connection field
    seen = {"is_error": is_error, "content_kinds": ["text", "image"], "lossy": True, "arguments_checked": False}  # the fake lists no tools
    # an error reply fails the step (nothing was produced); the facts are reported either way
    assert reported["outputs"] == (seen if is_error else {"result": "found\n[image]", **seen})


# --- routes, failure, caps, secrets ----------------------------------------------------------------------------------


def test_a_route_reports_the_guards_it_evaluated_and_the_one_that_held():
    guards = [
        (lambda state: state["n"] > 5, "big", GuardReading("Big", {"kind": "expr", "source": "n > 5", "reads": ["n"]})),
        (lambda state: state["n"] > 1, "small", GuardReading("Small", {"kind": "expr", "source": "n > 1", "reads": ["n"]})),
    ]
    routes = {"s": guarded_route(guards, "other", "Other")}
    nodes: list[Node | Control] = [
        Node("s", lambda state: {}, title="Step", id="n1", effect="pure"),
        Node("big", lambda s: {}),
        Node("small", lambda s: {}),
    ]
    seen = record("node_finished")
    run(activity(nodes, ("s", "big"), ("s", "small"), entries=("s",), routes=routes, keys=keys(Key("n"))), {"n": 3})
    assert io_of(seen[0])["outputs"] == {
        "route": {
            "chosen": "Small",
            "guards": [
                {"to": "Big", "source": "n > 5", "held": False, "reads": {"n": 3}},
                {"to": "Small", "source": "n > 1", "held": True, "reads": {"n": 3}},
            ],
        }
    }


def test_a_route_whose_guard_raises_keeps_the_guards_before_it():
    def boom(state: dict[str, Any]) -> bool:
        raise ValueError("no")

    guards = [(lambda state: False, "a", GuardReading("A", {"kind": "lit"})), (boom, "b", GuardReading("B", {"kind": "lit"}))]
    nodes: list[Node | Control] = [
        Node("s", lambda state: {}, title="Step", id="n1", effect="pure"),
        Node("a", lambda s: {}),
        Node("b", lambda s: {}),
    ]
    seen = record("node_finished")
    with pytest.raises(ValueError, match="no"):
        run(
            activity(nodes, ("s", "a"), ("s", "b"), entries=("s",), routes={"s": guarded_route(guards, "a", "A")}, keys=keys(Key("n"))),
            {"n": 3},
        )
    route = io_of(seen[0])["outputs"]["route"]
    assert route["chosen"] is None and [g["to"] for g in route["guards"]] == ["A"]


def test_a_value_over_the_cap_is_cut_and_its_siblings_stay():
    lines = [{"key": "n", "value": lit("x" * 200_000), "text": "n = big"}, {"key": "out", "value": lit("small"), "text": "out = small"}]
    outputs = io_of(finish(step("assign", lines=lines)))["outputs"]
    assert outputs["out"] == "small" and outputs["n"]["$truncated"] > stepio.VALUE_CAP and len(outputs["n"]["preview"]) == 200


def test_connection_values_and_credential_variables_never_reach_a_report(monkeypatch: pytest.MonkeyPatch, rt: Runtime):
    rt.mcp.configure(
        {"docs": {"transport": "sse", "url": "https://host/x?key=querysecret", "headers": {"Authorization": "Bearer headersecret"}}}
    )
    monkeypatch.setenv("SERVICE_API_TOKEN", "environmentsecret")
    text = "querysecret headersecret environmentsecret fine"
    reported = io_of(finish(step("assign", lines=[{"key": "n", "value": lit(text), "text": "n = text"}])))
    assert reported["outputs"] == {"n": "[hidden] [hidden] [hidden] fine"}


def test_an_mcp_start_failure_names_the_server_and_leaves_the_connection_out(rt: Runtime):
    connection = {"transport": "stdio", "command": "run-secret-server", "args": ["--token", "abcdefghijkl"]}
    shown = mcp.shown_without(OSError("cannot run run-secret-server --token abcdefghijkl"), connection)
    assert shown == "cannot run [hidden] [hidden] [hidden]"


def test_nothing_is_recorded_while_nobody_listens():
    runtime = Runtime(RuntimeConfig(environ={}))
    node = step("assign", lines=[{"key": "n", "value": lit(1), "text": "n = 1"}])
    with runtime.activate():
        asyncio.run(scheduler.run_activity(runtime, activity([node], entries=("s",)), {}))
        assert not runtime.events.observed
        info = scheduler.node_info(node, {})
    assert info.io is None


def test_a_step_that_runs_other_steps_has_no_effect_and_a_plain_node_no_io():
    seen = record("node_finished")
    run(activity([Node("a", lambda state: {})]), {})
    assert "io" not in seen[0]
    assert "call" not in EFFECTS and "agent" not in EFFECTS and "team" not in EFFECTS


def test_the_recorded_values_are_copies():
    value = [1]
    copied = stepio.snapshot(value)
    value.append(2)
    assert copied == [1] and stepio.snapshot(object).startswith("<class")
