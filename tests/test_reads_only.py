# SPDX-License-Identifier: Apache-2.0
"""Steps that are run on their token's own state (`handlers.reads_only`, `Node.reads_only`, `pipeline.work`).

Contract: every kind marked `reads_only` leaves the state it is given as it was, and its update holds no object of that
state. The loader marks a step only when none of its ValueRefs is an expression (user code gets the state itself)."""

from __future__ import annotations

import asyncio
import copy
import inspect
import itertools
from collections.abc import Callable
from typing import Any

import pytest
from llm_support import clean
from test_llm_call import Recording
from test_tool_handles import LIST, RUN, Provider, key, step

from mbse_runtime import llm, mcp, scheduler
from mbse_runtime.context import runtime as current
from mbse_runtime.graph import Activity, Node
from mbse_runtime.handlers import HANDLERS, LoadContext, is_reads_only
from mbse_runtime.ir.load import has_expression
from mbse_runtime.keys import Key, table
from mbse_runtime.offline import OfflineData

MESSAGES = [
    {"role": "system", "parts": [{"kind": "text", "text": "Be brief.", "source": "instructions"}]},
    {"role": "user", "parts": [{"kind": "text", "text": "Name a bee."}]},
]
NESTED = {"deep": [1, {"inner": [2, 3]}], "more": {"a": [[1], [2]]}}


FLAGGED = ["approval", "call_tool", "get_prompt", "list_tools", "llm_call", "pass", "read_resource", "router", "wait"]
NOT_FLAGGED = ["agent", "assign", "call", "code", "raise", "send_signal", "team"]  # user code, user expressions, or state handed on


class Probe:
    """A step function's wrapper: the state it is given must be as it was after the call; it remembers the update."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        assert is_reads_only(fn), "the handler is not marked reads_only"
        self.fn = fn
        self.result: Any = None

    async def __call__(self, state: Any) -> Any:
        before = copy.deepcopy(state)
        result = self.fn(state)
        if asyncio.iscoroutine(result):
            result = await result
        assert state == before, "the step changed the state it was given"
        assert result is None or isinstance(result, dict)
        self.result = result
        return result


@pytest.fixture(autouse=True)
def events(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    collected = clean(monkeypatch)
    current().offline.configure(OfflineData.of({"servers": {"docs": {"tools": {"lookup": None}}}}))

    async def read(server: str, uri: str) -> Any:
        return {"uri": uri, "rows": copy.deepcopy(NESTED)}

    async def prompt(server: str, name: str, arguments: Any) -> Any:
        return [{"role": "user", "content": str(arguments)}]

    monkeypatch.setattr(mcp, "mcp_read_resource", read)
    monkeypatch.setattr(mcp, "mcp_get_prompt", prompt)
    current().llm.set_client(Recording(llm.Reply("A bumblebee.")))
    return collected


KEYS = table(
    [
        Key("messages", [], reducer="append"),
        Key("nested", None),
        Key("reply", None),
        Key("out", None),
        Key("tools", None),
        Key("given", None),
    ]
)


def loader() -> LoadContext:
    capabilities = [{"id": "cap_search", "kind": "tool", "name": "search", "code": {"module": "c", "function": "search"}}]
    model = {"capabilities": capabilities, "blocks": [], "mcp": {}}
    review = Activity("Review", table([Key("topic", "", shared=False), Key("verdict", "", shared=False)]), [], entries=())
    return LoadContext(package="p", root=".", model=model, activity={}, keys=KEYS, code=Provider(), activities={"act_review": review})


def envelope(kind: str, name: str, **fields: Any) -> dict[str, Any]:
    return step(kind, f"n_{name}", name, name.capitalize(), **fields) | {"category": "python"}


def sample(kind: str) -> dict[str, Any]:
    """One node of this kind, reading the nested values of the state where it can (a key, an argument, a message list)."""
    name = "probe"
    match kind:
        case "pass" | "router":
            return envelope(kind, name)
        case "wait":
            return envelope(kind, name, event="time", seconds=0, key=None)
        case "approval":
            return envelope(
                kind, name, question="Go on?", options=[], default=None, timeout=None, channels=[], fail_on_timeout=False, key="out"
            )
        case "read_resource":
            return envelope(kind, name, source={"server": "docs"}, uri="docs://note", bindings={}, key="out")
        case "get_prompt":
            args = [{"name": "rows", "value": key("nested")}]
            return envelope(kind, name, source={"server": "docs"}, prompt="p", arguments=args, key="out")
        case "llm_call":
            reply = [{"key": "reply", "param": "reply"}, {"key": "messages", "param": "reply"}]
            return envelope(kind, name, messages=key("messages"), results=reply)
        case "list_tools":
            return LIST | {"name": name}
        case "call_tool":
            return RUN | {"name": name, "arguments": [{"name": "q", "value": key("nested", "deep")}]}
        case _:
            raise AssertionError(f"no sample node for the kind {kind!r}")


def objects(value: Any) -> set[int]:
    """The ids of every list and dict inside `value` (itself included)."""
    found: set[int] = set()
    if isinstance(value, (list, dict)):
        found.add(id(value))
        for item in value.values() if isinstance(value, dict) else value:
            found |= objects(item)
    return found


def run_kind(kind: str) -> tuple[dict[str, Any], dict[str, Any], Probe]:
    """Runs a step of this kind on a state of nested lists and dicts; (the state it began with, the final state, the probe)."""
    load = loader()
    probe = Probe(HANDLERS[kind](sample(kind), load))
    nodes = [Node("probe", probe, title="Probe", id="n_probe", reads_only=True)]
    if kind == "call_tool":  # the handles it runs come from a list_tools step before it
        nodes[:0] = [Node("tools", HANDLERS["list_tools"](LIST, load), title="List", id="n_list"), handing_on()]
    act = Activity("Main", KEYS, nodes, edges=list(itertools.pairwise(n.name for n in nodes)), entries=(nodes[0].name,))
    begin = {"messages": copy.deepcopy(MESSAGES), "nested": copy.deepcopy(NESTED), "reply": {"keep": [1, [2]]}}
    final = asyncio.run(scheduler.run_activity(current(), act, copy.deepcopy(begin)))
    return begin, final, probe


def handing_on() -> Node:
    async def hand_on(state: Any) -> dict[str, Any]:
        return {"given": copy.deepcopy(state["tools"])}

    return Node("hand_on", hand_on, title="Hand on", id="n_hand_on")


def test_the_flagged_kinds_are_exactly_these_and_every_other_kind_is_listed_as_not_flagged():
    assert sorted(HANDLERS) == sorted(FLAGGED + NOT_FLAGGED), "a new kind: decide whether it is read only, then list it"
    for kind in NOT_FLAGGED:
        assert "@reads_only" not in inspect.getsource(HANDLERS[kind]), kind


@pytest.mark.parametrize("kind", FLAGGED)
def test_a_flagged_kind_leaves_the_state_as_it_was_and_its_update_holds_nothing_of_it(kind: str):
    begin, final, probe = run_kind(kind)  # the probe asserts the state is unchanged after the step
    assert probe.result is not None
    for name in probe.result:
        assert not (objects(final[name]) & objects(begin)), f"{kind}: key {name!r} is an object of the state"
    for name in ("nested", "reply"):
        assert name in probe.result or final[name] == begin[name]


def test_a_reads_only_step_gets_the_state_itself_and_its_update_is_copied():
    seen: dict[str, Any] = {}

    async def hand_out(state: Any) -> dict[str, Any]:
        seen["state"] = state
        return {"reply": state["nested"]}

    node = Node("hand_out", hand_out, reads_only=True)
    keys = table([Key("nested", None), Key("reply", None)])
    final = asyncio.run(
        scheduler.run_activity(current(), Activity("Main", keys, [node], entries=("hand_out",)), {"nested": copy.deepcopy(NESTED)})
    )
    assert final["reply"] == NESTED and final["reply"] is not seen["state"]["nested"]


def test_a_step_that_is_not_reads_only_still_gets_a_copy():
    async def mutate(state: Any) -> dict[str, Any]:
        state["nested"]["deep"].append("changed")
        return {}

    keys = table([Key("nested", None)])
    final = asyncio.run(
        scheduler.run_activity(
            current(), Activity("Main", keys, [Node("mutate", mutate)], entries=("mutate",)), {"nested": copy.deepcopy(NESTED)}
        )
    )
    assert final["nested"] == NESTED


def test_the_loader_marks_a_step_only_when_no_value_ref_is_an_expression():
    plain = {"kind": "pass", "args": [{"value": {"kind": "key", "key": "x"}}]}
    nested = {"kind": "pass", "args": [{"value": {"kind": "lit", "value": [1]}}, {"inner": [{"value": {"kind": "expr", "id": "e1"}}]}]}
    assert not has_expression(plain)
    assert has_expression(nested)
    for kind in FLAGGED:  # a flagged kind that holds an expression anywhere, however deep, is run on a copy
        node = sample(kind)
        assert not has_expression(node), kind
        assert has_expression({**node, "extra": [{"inner": {"value": {"kind": "expr", "id": "e1"}}}]}), kind


def test_events_and_final_state_are_the_same_with_and_without_the_copy():
    def play(reads_only: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        current().llm.set_client(Recording(llm.Reply("A bumblebee.")))
        seen: list[dict[str, Any]] = []
        current().events.add_sink(lambda e: seen.append({k: v for k, v in e.items() if k not in ("seq", "duration", "ts", "time", "at")}))
        ask = HANDLERS["llm_call"](
            envelope(
                "llm_call",
                "ask",
                messages={"kind": "key", "key": "messages"},
                results=[{"key": "reply", "param": "reply"}, {"key": "messages", "param": "reply"}],
            ),
            loader(),
        )
        nodes = [
            Node("ask", ask, title="ask", id="n_ask", reads_only=reads_only),
            Node("ask2", ask, title="ask2", id="n_ask2", reads_only=reads_only),
        ]
        act = Activity("Main", KEYS, nodes, edges=[("ask", "ask2")], entries=("ask",))
        final = asyncio.run(scheduler.run_activity(current(), act, {"messages": copy.deepcopy(MESSAGES)}))
        return final, [e for e in seen if e["type"] in ("state", "node_finished")]

    on, off = play(True), play(False)
    assert on[0] == off[0] and on[0]["messages"][-1]["role"] == "assistant"
    assert [e for e in on[1] if e["type"] == "state"] == [e for e in off[1] if e["type"] == "state"]


def test_a_before_llm_hook_that_changes_the_call_in_place_cannot_change_the_state(monkeypatch: pytest.MonkeyPatch):
    def before_llm(call: Any) -> None:
        ran.append(1)
        for message in call.messages:
            for tool_call in message.get("tool_calls", []):
                tool_call["function"]["arguments"] = "{}"
                tool_call["extra"] = 1
        call.provider_options["nested"]["list"].append("changed")
        call.provider_options["nested"]["added"] = True

    ran: list[int] = []
    monkeypatch.setattr(current().hooks, "get", lambda name, default=None: before_llm if name == "before_llm" else default)
    keys = table([*KEYS.values(), Key("options", None)])
    messages = [
        *MESSAGES,
        {
            "role": "assistant",
            "parts": [{"kind": "text", "text": "Looking."}],
            "tool_calls": [{"id": "c1", "name": "search", "args": {"q": {"words": ["bee", "wasp"]}}}],
        },
        {"role": "tool", "tool_call_id": "c1", "parts": [{"kind": "text", "text": "hits"}]},
    ]
    state = {"messages": messages, "options": {"nested": {"list": [1, 2]}}}
    node = envelope(
        "llm_call", "probe", messages=key("messages"), provider_options=key("options"), results=[{"key": "reply", "param": "reply"}]
    )
    fn = HANDLERS["llm_call"](node, loader())
    seen: list[dict[str, Any]] = []

    def watch(state: Any) -> None:  # a step after it: what the token's own state holds now
        seen.append(state)

    nodes = [Node("probe", fn, title="Probe", id="n_probe", reads_only=True), Node("watch", watch, title="Watch", id="n_watch")]
    act = Activity("Main", keys, nodes, edges=[("probe", "watch")], entries=("probe",))
    asyncio.run(scheduler.run_activity(current(), act, copy.deepcopy(state)))
    assert ran and seen[0]["messages"] == messages and seen[0]["options"] == state["options"]


def test_a_calc_that_holds_an_expression_gets_the_copy_and_one_without_does_not():
    calc = {
        "kind": "calc",
        "name": "template",
        "inputs": {"vars": {"kind": "calc", "name": "compose_messages", "inputs": {"items": [{"kind": "expr", "id": "e1"}]}}},
    }
    plain = {"kind": "calc", "name": "template", "inputs": {"vars": {"kind": "key", "key": "x"}}}
    for kind in FLAGGED:
        node = sample(kind)
        assert has_expression({**node, "extra": calc}), kind
        assert not has_expression({**node, "extra": plain}), kind
