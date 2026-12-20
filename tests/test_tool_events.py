# SPDX-License-Identifier: Apache-2.0
"""The inner steps of an agent's turn (`llm/trace.py`, protocol/PROTOCOL.md 3.5): the tool listing, each model call and
each tool call as a `node_started` / `node_finished` pair tagged with the turn's `frame`, and the warning when the tool
rounds run out.

Each turn runs as the only step of an activity ("Main", step `main_agent`, node id `n_main`) on the test's runtime, with
a scripted model; the conftest checks every event against events.schema.json.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import logging
import types
from typing import Any

import pytest
from llm_support import clean, in_run, tool_spec, with_hooks

from mbse_runtime import ide, llm, scheduler
from mbse_runtime.clock import POLL
from mbse_runtime.context import runtime as current
from mbse_runtime.graph import Activity, Node, Retry
from mbse_runtime.handlers import LoadContext, agent
from mbse_runtime.handlers import team as team_handler
from mbse_runtime.keys import Key, table
from mbse_runtime.llm import schema as answers
from mbse_runtime.toolspec import ToolSpec

KEYS = table([Key("topic", "bees"), Key("answer", ""), Key("title", ""), Key("approved", [], reducer="append")])
TURN = "Main#1/main_agent#1"
FRAME = {"run_path": "Main#1", "node": "n_main", "path": TURN}


@pytest.fixture(autouse=True)
def events(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    return clean(monkeypatch)


class Scripted:
    """The model: the given replies in turn, the last one again and again (an exception is raised); a structured answer
    fills each text field with its name."""

    def __init__(self, *replies: llm.Reply | Exception) -> None:
        self.replies = list(replies)

    async def complete(
        self, node: Any, model: Any, system: Any, messages: Any, tools: Any = None, *, prompt: Any = None, node_id: str = ""
    ) -> Any:
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def complete_structured(
        self, node: Any, model: Any, system: Any, messages: Any, schema: Any, *, prompt: Any = None, node_id: str = ""
    ) -> Any:
        return {name: f"{name}!" if isinstance(value, str) else value for name, value in answers.fields(schema).items()}


def calling(*calls: tuple[str, str, dict[str, Any]], text: str = "") -> llm.Reply:
    return llm.Reply(text, [llm.ToolCall(i, n, a) for i, n, a in calls], stop_reason="tool_calls")


class Provider:
    """The code provider: the capability tools by id."""

    def __init__(self, tools: dict[str, ToolSpec]) -> None:
        self.tools = tools

    def tool(self, capability: dict[str, Any]) -> ToolSpec:
        return copy.copy(self.tools[capability["id"]])


def cap(capability: str) -> dict[str, Any]:
    return {"kind": "capability", "id": capability}


STRUCTURED = {
    "mode": "structured",
    "key": None,
    "schema": {"type": "object", "properties": {"title": {"type": "string", "default": ""}}},
    "pins": [{"pin": "title", "key": "title"}],
}


def agent_config(tools: list[dict[str, Any]] | None = None, *, output: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "instructions": "prompts/main/agent.md",
        "instructions_from": None,
        "persona": {"role": "", "goal": "", "backstory": ""},
        "model": None,
        "model_from": None,
        "fallbacks": None,
        "context": [{"kind": "instructions", "role": "system"}, {"kind": "data", "role": "user", "keys": ["topic"]}],
        "tools": tools or [],
        "mcp_servers": [],
        "output": output or {"mode": "plain", "key": "answer"},
    }


def main(
    config: dict[str, Any], tools: dict[str, ToolSpec] | None = None, *, activities: Any = None, retry: Retry | None = None
) -> Activity:
    """The activity whose only step is the agent `config`, with these capability tools and activities to call."""
    tools = tools or {}
    capabilities = [{"id": capability, "kind": "tool", "name": spec.name, "code": {}} for capability, spec in tools.items()]
    load = LoadContext(
        package="p",
        root=".",
        model={"capabilities": capabilities, "blocks": [], "mcp": {}},
        activity={},
        keys=KEYS,
        expressions=types.SimpleNamespace(),
        code=Provider(tools),
        prompts={"prompts/main/agent.md": "Write about {{topic}}."}.__getitem__,
        activities=activities or {},
    )
    fn = agent.turn(config, load, title="Main agent", node_id="n_main")
    return Activity(
        "Main", KEYS, [Node("main_agent", fn, title="Main agent", kind="llm", id="n_main", retry=retry)], entries=("main_agent",)
    )


def play(act: Activity, inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    return asyncio.run(scheduler.run_activity(current(), act, inputs or {}))


def inner(events: list[dict[str, Any]], kind: str | None = None, node: str | None = None) -> list[dict[str, Any]]:
    """The events of the inner steps (and the rounds warning), optionally of one type and step of the body. A model
    call's `llm_usage` has the frame too, but it is the acting step's event."""
    return [e for e in events if "frame" in e and e["type"] != "llm_usage" and kind in (None, e["type"]) and node in (None, e.get("node"))]


def steps(events: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """The inner steps as (started / finished, step of the body, run path)."""
    return [(e["type"].removeprefix("node_"), e["node"], e["run_path"]) for e in inner(events) if e["type"] != "log"]


def timeline(events: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """Every node event, model call and inner warning as (type, node, run path), in order."""
    kinds = ("node_started", "node_finished", "llm_usage")
    return [(e["type"], e["node"], e["run_path"]) for e in events if e["type"] in kinds or (e["type"] == "log" and "frame" in e)]


# --- a turn's inner steps --------------------------------------------------------------------------------------------


def test_a_tool_loop_turn_reports_its_listing_each_model_call_and_each_tool_call_in_its_frame(events: list[dict[str, Any]]):
    calls: list[Any] = []
    tools = {"cap_search": tool_spec("search", "found bees", calls), "cap_count": tool_spec("count", 3, calls)}
    current().llm.set_client(Scripted(calling(("c1", "search", {"q": "bees"}), ("c2", "count", {})), llm.Reply("Bees are busy.")))
    assert play(main(agent_config([cap("cap_search"), cap("cap_count")]), tools))["answer"] == "Bees are busy."
    loop1, loop2 = f"{TURN}/loop#1", f"{TURN}/loop#2"
    assert timeline(events) == [
        ("node_started", "n_main", "Main#1"),
        ("node_started", "list_tools", TURN),
        ("node_finished", "list_tools", TURN),
        ("node_started", "llm_tools", loop1),
        ("llm_usage", "n_main", "Main#1"),  # the model call still names the acting step
        ("node_finished", "llm_tools", loop1),
        ("node_started", "call_tool", f"{loop1}/tool_calls[0]"),
        ("node_finished", "call_tool", f"{loop1}/tool_calls[0]"),
        ("node_started", "call_tool", f"{loop1}/tool_calls[1]"),
        ("node_finished", "call_tool", f"{loop1}/tool_calls[1]"),
        ("node_started", "llm_tools", loop2),
        ("llm_usage", "n_main", "Main#1"),
        ("node_finished", "llm_tools", loop2),
        ("node_finished", "n_main", "Main#1"),
    ]
    assert calls == [("search", {"q": "bees"}), ("count", {})]
    assert all(e["frame"] == FRAME and e["activity"] == "StandardAgent" for e in inner(events))
    usage = [e for e in events if e["type"] == "llm_usage"]  # charged to the acting step, tagged with the inner step
    assert [(e["node"], e["step"], e["run_path"], e["frame"], e["path"]) for e in usage] == [
        ("n_main", "Main agent", "Main#1", FRAME, loop1),
        ("n_main", "Main agent", "Main#1", FRAME, loop2),
    ]
    assert all(e["keys"] == [] and "next" not in e for e in inner(events, "node_finished"))
    (listed,) = inner(events, "node_finished", "list_tools")
    assert listed["tools"] == ["search", "count"] and listed["error"] is None
    first, second = inner(events, "node_finished", "llm_tools")
    assert (first["round"], first["rounds"], first["text"], first["tool_calls"]) == (1, 10, "", ["search", "count"])
    assert (second["round"], second["rounds"], second["text"], second["tool_calls"]) == (2, 10, "Bees are busy.", [])
    started = inner(events, "node_started", "call_tool")
    assert [(e["round"], e["rounds"], e["item"], e["tool"], e["args"], e["tool_id"], "server" in e) for e in started] == [
        (1, 10, 0, "search", {"q": "bees"}, "cap_search", False),
        (1, 10, 1, "count", {}, "cap_count", False),
    ]
    finished = inner(events, "node_finished", "call_tool")
    assert [(e["item"], e["tool"], e["result"], e["approval"], e["error"]) for e in finished] == [
        (0, "search", "found bees", "free", None),
        (1, "count", "3", "free", None),
    ]
    assert [e["type"] for e in events].count("state") == 1  # the inner steps write nothing


def test_a_plain_turn_reports_one_text_call_and_a_structured_turn_one_schema_call(events: list[dict[str, Any]]):
    current().llm.set_client(Scripted(llm.Reply("Bees are busy.")))
    play(main(agent_config()))
    assert steps(events) == [("started", "llm_text", TURN), ("finished", "llm_text", TURN)]
    assert inner(events, "node_finished")[0]["text"] == "Bees are busy."
    events.clear()
    assert play(main(agent_config(output=STRUCTURED)), {"topic": "wasps"})["title"] == "title!"
    assert steps(events) == [("started", "llm_schema", TURN), ("finished", "llm_schema", TURN)]
    assert inner(events, "node_finished")[0]["fields"] == {"title": "title!"}


def test_with_tools_a_structured_turn_structures_the_loops_answer_as_a_draft(events: list[dict[str, Any]]):
    current().llm.set_client(Scripted(calling(("c1", "search", {})), llm.Reply("draft")))
    assert play(main(agent_config([cap("cap_search")], output=STRUCTURED), {"cap_search": tool_spec("search")}))["title"] == "title!"
    assert [node for kind, node, _ in steps(events) if kind == "started"] == [
        "list_tools",
        "llm_tools",
        "call_tool",
        "llm_tools",
        "llm_schema_draft",
    ]
    assert inner(events, "node_finished", "llm_schema_draft")[0]["fields"] == {"title": "title!"}


def test_each_verdict_of_the_approval_gate_is_on_the_calls_end(monkeypatch: pytest.MonkeyPatch, events: list[dict[str, Any]]):
    asked: list[str] = []
    answers_given = ["allow once", "allow always", "deny"]

    async def ask(**request: Any) -> str:
        asked.append(request["question"])
        return answers_given.pop(0)

    monkeypatch.setattr(current().approvals, "ask", ask)
    with_hooks(monkeypatch, before_tool=lambda call: False if call.args.get("command") == "danger" else None)
    current().llm.configure(
        tool_approvals={"cap_run": ("unknown", ("run command=git status",), "approved")}, memory_keys={"approved": True}
    )
    commands = ["git status", "ls", "make", "make test", "make test", "rm -rf /", "danger"]
    round_one = [(f"c{i}", "run", {"command": command}) for i, command in enumerate(commands)]
    current().llm.set_client(Scripted(calling(*round_one, ("c7", "free", {})), llm.Reply("done")))
    tools = {"cap_run": tool_spec("run", "ran", mbse_server="exec"), "cap_free": tool_spec("free")}
    final = play(main(agent_config([cap("cap_run"), cap("cap_free")]), tools), {"approved": ["run command=ls"]})
    assert [(e["item"], e["approval"], e["result"]) for e in inner(events, "node_finished", "call_tool")] == [
        (0, "allowlist", "ran"),
        (1, "remembered", "ran"),  # in the run's state
        (2, "once", "ran"),
        (3, "always", "ran"),
        (4, "remembered", "ran"),  # allowed always a call ago
        (5, "denied", "Tool 'run': the call was denied by a person."),
        (6, "blocked", "Tool 'run': the call was blocked by a policy."),
        (7, "free", "ok"),
    ]
    assert len(asked) == 3 and final["approved"] == ["run command=ls", "run command=make test"]
    started = inner(events, "node_started", "call_tool")
    assert [(e.get("server"), e["tool_id"]) for e in started] == [("exec", "cap_run")] * 7 + [(None, "cap_free")]


def test_a_failed_call_an_unknown_tool_and_bad_arguments_are_on_the_calls_end_and_the_turn_goes_on(events: list[dict[str, Any]]):
    bad = llm.ToolCall("c2", "boom", {}, error="its arguments were not a JSON object")
    round_one = llm.Reply("", [llm.ToolCall("c0", "boom", {}), llm.ToolCall("c1", "nope", {}), bad], stop_reason="tool_calls")
    current().llm.set_client(Scripted(round_one, llm.Reply("fine")))
    assert play(main(agent_config([cap("cap_boom")]), {"cap_boom": tool_spec("boom", ValueError("bad thing"))}))["answer"] == "fine"
    assert [(e["tool"], e["error"], e["result"], e.get("approval")) for e in inner(events, "node_finished", "call_tool")] == [
        ("boom", "bad thing", "Tool 'boom' failed: bad thing", "free"),
        ("nope", "Unknown tool 'nope'", "Unknown tool 'nope'", None),
        ("boom", "its arguments were not a JSON object", "Tool 'boom': its arguments were not a JSON object", None),
    ]
    assert "tool_id" not in inner(events, "node_started", "call_tool")[1]  # a tool the agent does not have


def test_a_tool_whose_failure_fails_the_step_ends_its_call_with_the_failure(events: list[dict[str, Any]]):
    current().llm.configure(failing_tools=["cap_boom"])
    current().llm.set_client(Scripted(calling(("c1", "boom", {}))))
    with pytest.raises(ValueError, match="bad thing"):
        play(main(agent_config([cap("cap_boom")]), {"cap_boom": tool_spec("boom", ValueError("bad thing"))}))
    (ended,) = inner(events, "node_finished", "call_tool")
    assert (ended["error"], ended["approval"], "result" in ended) == ("bad thing", "free", False)
    assert timeline(events)[-2:] == [("node_finished", "call_tool", f"{TURN}/loop#1/tool_calls[0]"), ("node_finished", "n_main", "Main#1")]


def test_a_failed_model_call_ends_its_step_with_the_failure_and_a_retry_is_the_next_turn(events: list[dict[str, Any]]):
    current().llm.set_client(Scripted(RuntimeError("model down"), llm.Reply("Bees are busy.")))
    assert play(main(agent_config(), retry=Retry(2, 0)))["answer"] == "Bees are busy."
    second = "Main#1/main_agent#2"
    assert steps(events) == [
        ("started", "llm_text", TURN),
        ("finished", "llm_text", TURN),
        ("started", "llm_text", second),
        ("finished", "llm_text", second),
    ]
    failed, answered = inner(events, "node_finished")
    assert "model down" in failed["error"] and "text" not in failed
    assert (answered["error"], answered["text"], answered["frame"]["path"]) == (None, "Bees are busy.", second)


# --- rounds that run out ---------------------------------------------------------------------------------------------


def test_a_turn_whose_only_tool_round_runs_out_warns_and_runs_none_of_its_tools(
    events: list[dict[str, Any]], caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.INFO, logger="mbse_runtime")
    calls: list[Any] = []
    current().llm.configure(agent_rounds={"n_main": 1})
    current().llm.set_client(Scripted(calling(("c1", "search", {}))))
    assert play(main(agent_config([cap("cap_search")]), {"cap_search": tool_spec("search", calls=calls)}))["answer"] == ""
    message = (
        "Main agent used its only tool round: the tools the last reply asked for (search) were not run, as no model would see "
        "their results. The answer is that reply's text (empty)."
    )
    assert calls == []
    assert timeline(events)[-3:] == [
        ("node_finished", "llm_tools", f"{TURN}/loop#1"),
        ("log", "warn_rounds", TURN),
        ("node_finished", "n_main", "Main#1"),
    ]
    (warning,) = inner(events, "log")
    assert warning == {**warning, "level": "warning", "message": message, "frame": FRAME, "round": 1, "rounds": 1}
    assert [(r.levelno, r.getMessage()) for r in caplog.records if r.name == "mbse_runtime.llm.trace"] == [(logging.INFO, message)]


def test_a_structured_turn_whose_rounds_run_out_warns_before_its_structuring_call(events: list[dict[str, Any]]):
    current().llm.configure(max_tool_rounds=2)
    current().llm.set_client(Scripted(calling(("c1", "search", {}), ("c2", "count", {}), text="half an answer")))
    tools = {"cap_search": tool_spec("search"), "cap_count": tool_spec("count")}
    assert play(main(agent_config([cap("cap_search"), cap("cap_count")], output=STRUCTURED), tools))["title"] == "title!"
    (warning,) = inner(events, "log")
    assert warning["message"] == (
        "Main agent used all 2 tool rounds: the tools the last reply asked for (search, count) were not run, as no model would "
        "see their results. The structuring call gets that reply's text as its draft."
    )
    assert (warning["round"], warning["rounds"]) == (2, 2)
    assert [t[:2] for t in timeline(events)[-5:]] == [
        ("log", "warn_rounds"),
        ("node_started", "llm_schema_draft"),
        ("llm_usage", "n_main"),
        ("node_finished", "llm_schema_draft"),
        ("node_finished", "n_main"),
    ]


def test_the_last_rounds_calls_reach_no_hook_no_approval_and_no_tool(monkeypatch: pytest.MonkeyPatch, events: list[dict[str, Any]]):
    hooked: list[str] = []
    asked: list[str] = []
    calls: list[Any] = []

    async def ask(**request: Any) -> str:
        asked.append(request["question"])
        return "allow once"

    monkeypatch.setattr(current().approvals, "ask", ask)
    with_hooks(monkeypatch, before_tool=lambda call: hooked.append(call.name))
    current().llm.configure(max_tool_rounds=2, tool_approvals={"cap_run": ("always", (), "")})
    first, last = calling(("c1", "run", {"command": "ls"})), calling(("c2", "run", {"command": "rm"}), text="so far")
    current().llm.set_client(Scripted(first, last))
    tools = {"cap_run": tool_spec("run", "ran", calls=calls)}
    assert play(main(agent_config([cap("cap_run")]), tools))["answer"] == "so far"
    assert (hooked, len(asked), calls) == (["run"], 1, [("run", {"command": "ls"})])  # the first round's call only
    assert [e["item"] for e in inner(events, "node_started", "call_tool")] == [0]
    (warning,) = inner(events, "log")
    assert warning["message"] == (
        "Main agent used all 2 tool rounds: the tools the last reply asked for (run) were not run, as no model would see "
        "their results. The answer is that reply's text."
    )


def test_a_loop_that_answers_in_its_last_round_does_not_warn(events: list[dict[str, Any]]):
    current().llm.configure(max_tool_rounds=2)
    current().llm.set_client(Scripted(calling(("c1", "search", {})), llm.Reply("done")))
    play(main(agent_config([cap("cap_search")]), {"cap_search": tool_spec("search")}))
    assert inner(events, "log") == []


def test_the_loop_without_a_frame_reports_nothing(events: list[dict[str, Any]]):
    """Code that runs the tool loop itself (no frame): no inner steps, no warning; as before."""
    current().llm.configure(max_tool_rounds=1)
    current().llm.set_client(Scripted(calling(("c1", "search", {}))))

    async def go() -> str:
        with in_run():
            return await llm.call_llm_with_tools("Agent", "p", {}, [tool_spec("search")])

    assert asyncio.run(go()) == ""
    assert inner(events) == []


# --- what stays the acting step's ------------------------------------------------------------------------------------


def test_the_node_hooks_see_the_turn_and_an_event_sink_sees_its_inner_steps(monkeypatch: pytest.MonkeyPatch):
    started: list[str] = []
    ended: list[str] = []
    seen: list[str] = []

    def on_event(event: dict[str, Any]) -> None:
        if "frame" in event and event["type"] == "node_started":
            seen.append(event["node"])

    with_hooks(
        monkeypatch,
        on_node_start=lambda run, info: started.append(info.id),
        on_node_end=lambda run, info, update, error: ended.append(info.id),
        on_event=on_event,
    )
    current().llm.set_client(Scripted(calling(("c1", "search", {})), llm.Reply("done")))
    play(main(agent_config([cap("cap_search")]), {"cap_search": tool_spec("search")}))
    current().events.flush_blocking()  # user sinks run on their own lanes
    assert started == ended == ["n_main"]
    assert seen == ["list_tools", "llm_tools", "call_tool", "llm_tools"]


def test_debug_stepping_holds_the_turn_once_and_none_of_its_inner_steps(events: list[dict[str, Any]]):
    current().debug.stepping = True
    current().llm.set_client(Scripted(calling(("c1", "search", {})), llm.Reply("done")))
    act = main(agent_config([cap("cap_search")]), {"cap_search": tool_spec("search")})

    async def go() -> dict[str, Any]:
        task = asyncio.create_task(scheduler.run_activity(current(), act, {}))
        held, deadline = 0, asyncio.get_running_loop().time() + 5
        while not task.done():
            assert asyncio.get_running_loop().time() < deadline, "the run did not end"
            count = sum(e["type"] == "paused" for e in events)
            if count > held:
                held = count
                ide.command(current(), "step", {})
            await asyncio.sleep(POLL)
        return await task

    assert asyncio.run(go())["answer"] == "done"
    assert [(e["run_path"], e["node"]) for e in events if e["type"] == "paused"] == [("Main#1", "n_main")]
    assert len(steps(events)) == 8


def test_the_inner_steps_of_a_turn_keep_the_order_of_their_fields(events: list[dict[str, Any]]):
    """The one builder of the inner shape (`llm/trace.py`) is shared with real frames: this turn's events are as they were."""
    current().llm.set_client(Scripted(calling(("c1", "search", {})), llm.Reply("done")))
    play(main(agent_config([cap("cap_search")]), {"cap_search": tool_spec("search")}))
    orders = {(e["type"], e["node"]): list(e) for e in inner(events) if e["type"] in ("node_started", "node_finished")}
    head = ["type", "seq", "run_path", "activity", "node", "frame"]
    tail = ["keys", "error", "duration", "io"]  # `io`: what crossed the step's boundary, last (the recorder listens)
    assert orders[("node_started", "list_tools")] == head
    assert orders[("node_finished", "list_tools")] == [*head, "tools", *tail]
    assert orders[("node_started", "llm_tools")] == [*head, "round", "rounds"]
    assert orders[("node_finished", "llm_tools")] == [*head, "round", "rounds", "text", "tool_calls", "stop_reason", *tail]
    assert orders[("node_started", "call_tool")] == [*head, "round", "rounds", "item", "tool", "args", "tool_id"]
    assert orders[("node_finished", "call_tool")] == [*head, "round", "rounds", "item", "tool", "approval", "result", *tail]


def test_the_inner_steps_of_a_turn_report_what_crossed_their_boundary(events: list[dict[str, Any]]):
    """`io` of an inner step is built from what it reports (`Trace.step`): the tool call's tool and arguments, what the
    model gets back and the gate's verdict; the model call's reply."""
    current().llm.set_client(Scripted(calling(("c1", "search", {"q": "bees"})), llm.Reply("done")))
    play(main(agent_config([cap("cap_search")]), {"cap_search": tool_spec("search")}))
    done = {e["node"]: e["io"] for e in reversed(inner(events)) if e["type"] == "node_finished"}  # the first of each kind
    assert done["list_tools"] == {"outputs": {"tools": ["search"]}, "effect": "read"}
    assert done["call_tool"]["effect"] == "write"
    assert done["call_tool"]["inputs"] == {"tool": "search", "arguments": {"q": "bees"}, "tool_id": "cap_search"}
    assert done["call_tool"]["outputs"]["approval"] == "free" and "result" in done["call_tool"]["outputs"]
    assert done["llm_tools"]["outputs"]["tool_calls"] == ["search"] and done["llm_tools"]["effect"] == "read"


def test_an_activity_called_as_a_tool_runs_below_the_inner_call_tool_step_inside_the_calls_pair(events: list[dict[str, Any]]):
    async def check(state: dict[str, Any]) -> dict[str, Any]:
        return {"verdict": f"{state['code']} looks fine"}

    review_keys = table([Key("code", "", shared=False), Key("verdict", "", shared=False)])
    review = Activity("Review", review_keys, [Node("check", check, id="n_check")], entries=("check",))
    entry = {
        "kind": "activity",
        "name": "review",
        "activity": "act_review",
        "description": "Reviews.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
        "inputs": ["code"],
        "outputs": ["verdict"],
    }
    current().llm.set_client(Scripted(calling(("c1", "review", {"code": "x = 1"})), llm.Reply("done")))
    play(main(agent_config([entry]), activities={"act_review": review}))
    order = timeline(events)
    call = f"{TURN}/loop#1/tool_calls[0]"
    at = order.index(("node_started", "call_tool", call))
    assert order[at : at + 4] == [
        ("node_started", "call_tool", call),
        ("node_started", "n_check", f"{call}/call_tool"),  # the callee's run: an ordinary run below the call_tool step
        ("node_finished", "n_check", f"{call}/call_tool"),
        ("node_finished", "call_tool", call),
    ]
    assert inner(events, "node_finished", "call_tool")[0]["result"] == "x = 1 looks fine"


def test_tool_approvals_keep_the_acting_steps_key_and_waiting_event_without_a_frame(
    events: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(current(), "config", dataclasses.replace(current().config, ide="127.0.0.1:1"))
    current().llm.configure(tool_approvals={"cap_run": ("always", (), "")})
    current().llm.set_client(Scripted(calling(("c1", "run", {"command": "ls"})), llm.Reply("done")))
    act = main(agent_config([cap("cap_run")]), {"cap_run": tool_spec("run", "ran")})

    async def go() -> dict[str, Any]:
        task = asyncio.create_task(scheduler.run_activity(current(), act, {}))
        deadline = asyncio.get_running_loop().time() + 5
        while not task.done():
            assert asyncio.get_running_loop().time() < deadline, "the approval did not arrive"
            waiting = [e for e in events if e["type"] == "waiting"]
            if waiting:
                ide.command(current(), "answer", {"request": waiting[0]["request"], "answer": "allow once"})
                break
            await asyncio.sleep(POLL)
        return await task

    assert asyncio.run(go())["answer"] == "done"
    for kind in ("waiting", "approval_requested", "approval_settled"):
        (ev,) = [e for e in events if e["type"] == kind]
        assert "frame" not in ev and ev["run_path"] == "Main#1" and ev["node"] == "n_main"
    (requested,) = [e for e in events if e["type"] == "approval_requested"]
    assert requested["key"] == ["Main#1", "n_main", 1]
    assert inner(events, "node_finished", "call_tool")[0]["approval"] == "once"


def test_team_agent_workers_report_their_own_frames_and_the_lead_stays_silent(events: list[dict[str, Any]]):
    def team_load(keys: Any, tools: dict[str, ToolSpec]) -> LoadContext:
        caps = [{"id": cid, "kind": "tool", "name": spec.name, "code": {}} for cid, spec in tools.items()]
        return LoadContext(
            package="p",
            root=".",
            model={"capabilities": caps, "blocks": [], "mcp": {}},
            activity={},
            keys=keys,
            expressions=types.SimpleNamespace(),
            code=Provider(tools),
            prompts={"prompts/main/lead.md": "Summarize.", "prompts/main/worker.md": "Help on {{topic}}."}.__getitem__,
            activities={},
        )

    def make_team(process: str, **extra: Any) -> dict[str, Any]:
        return {
            "kind": "team",
            "id": "n_lead",
            "name": "lead",
            "title": "Lead",
            "process": process,
            "lead": {
                **agent_config(output={"mode": "plain", "key": "answer"}),
                "instructions": "prompts/main/lead.md",
            },
            "workers": [
                {
                    "kind": "agent",
                    "id": "n_worker",
                    "name": "worker",
                    "title": "Worker",
                    "agent": {
                        **agent_config([cap("cap_search")], output={"mode": "plain", "key": "note"}),
                        "instructions": "prompts/main/worker.md",
                    },
                }
            ],
            "max_rounds": None,
            "max_steps": 10,
            "pins": False,
            "tool_run": False,
            **extra,
        }

    tools = {"cap_search": tool_spec("search", "hits")}

    seq_keys = table([Key("topic", "bees"), Key("note", ""), Key("answer", "")])
    current().llm.set_client(Scripted(calling(("c1", "search", {})), llm.Reply("worker done"), llm.Reply("lead done")))
    seq_fn = team_handler.build(make_team("sequential"), team_load(seq_keys, tools))
    seq_act = Activity("Main", seq_keys, [Node("lead", seq_fn, title="Lead", id="n_lead")], entries=("lead",))
    play(seq_act)
    seq_frames = {(e["frame"]["run_path"], e["frame"]["node"], e["frame"]["path"]) for e in inner(events)}
    assert seq_frames == {("Main#1", "n_worker", "Main#1/worker#1")}
    assert all(e["frame"]["node"] != "n_lead" for e in inner(events))
    usage = [(e["node"], e.get("path")) for e in events if e["type"] == "llm_usage"]  # the lead's own call: no frame
    assert usage == [("n_worker", "Main#1/worker#1/loop#1"), ("n_worker", "Main#1/worker#1/loop#2"), ("n_lead", None)]

    events.clear()
    map_keys = table([Key("topics", ["a", "b"]), Key("topic", ""), Key("note", ""), Key("answer", "")])
    current().llm.set_client(Scripted(llm.Reply("item done")))
    map_fn = team_handler.build(
        {
            **make_team("map", over="topics", item_key="topic"),
            "workers": [
                {
                    "kind": "agent",
                    "id": "n_worker",
                    "name": "worker",
                    "title": "Worker",
                    "agent": {**agent_config(output={"mode": "plain", "key": "note"}), "instructions": "prompts/main/worker.md"},
                }
            ],
        },
        team_load(map_keys, {}),
    )
    map_act = Activity("Main", map_keys, [Node("lead", map_fn, title="Lead", id="n_lead")], entries=("lead",))
    play(map_act)
    map_frames = {(e["frame"]["run_path"], e["frame"]["node"], e["frame"]["path"]) for e in inner(events)}
    assert map_frames == {
        ("Main#1/lead[0]/worker", "n_worker", "Main#1/lead[0]/worker/worker#1"),
        ("Main#1/lead[1]/worker", "n_worker", "Main#1/lead[1]/worker/worker#1"),
    }
    assert all(e["frame"]["node"] != "n_lead" for e in inner(events))
