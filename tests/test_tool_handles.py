# SPDX-License-Identifier: Apache-2.0
"""Tool handles (`llm/handles.py`): what a `list_tools` step makes, and that only those handles reach a model or a
tool.

Each test runs one activity ("Main") on the test's runtime: a `list_tools` step writes the handles to `tools`, then the
step under test reads them; the conftest checks every event against events.schema.json.
"""

from __future__ import annotations

import asyncio
import copy
import itertools
import types
from typing import Any

import pytest
from llm_support import clean

from mbse_runtime import scheduler
from mbse_runtime.context import runtime as current
from mbse_runtime.errors import ToolHandleError
from mbse_runtime.graph import Activity, Catch, Node
from mbse_runtime.handlers import HANDLERS, LoadContext
from mbse_runtime.keys import Key, table
from mbse_runtime.offline import OfflineData
from mbse_runtime.toolspec import ToolSpec

KEYS = table([Key("tools", None), Key("given", None), Key("out", None)])
SEARCH = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
REVIEW = {
    "kind": "activity",
    "name": "review",
    "activity": "act_review",
    "description": "Reviews a topic.",
    "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}},
    "inputs": ["topic"],
    "outputs": ["verdict"],
}


@pytest.fixture(autouse=True)
def events(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    collected = clean(monkeypatch)
    current().offline.configure(OfflineData.of({"servers": {"docs": {"tools": {"lookup": None}}}}))  # one stub MCP tool
    return collected


class Provider:
    """The code provider's tool side: `search` answers with its hits."""

    def tool(self, capability: dict[str, Any]) -> ToolSpec:
        async def run(args: dict[str, Any]) -> str:
            return f"hits for {args['q']}"

        return ToolSpec(capability["name"], "Search the docs.", SEARCH, run)


def key(name: str, *path: Any) -> dict[str, Any]:
    return {"kind": "key", "key": name, "path": list(path)} if path else {"kind": "key", "key": name}


def lit(value: Any) -> dict[str, Any]:
    return {"kind": "lit", "value": value}


def step(kind: str, node_id: str, name: str, title: str, **fields: Any) -> dict[str, Any]:
    return {"kind": kind, "id": node_id, "name": name, "title": title, "category": "tool", "guard": True, **fields}


LIST = step(
    "list_tools",
    "n_list",
    "tools",
    "List tools",
    tools=[{"kind": "capability", "id": "cap_search"}, REVIEW],
    mcp_servers=["docs"],
    results=[{"key": "tools", "param": "tools"}],
)
ASK = step("llm_call", "n_ask", "ask", "Ask", messages=lit([{"role": "user", "content": "Find bees."}]), tools=key("given"), results=[])
RUN = step(
    "call_tool",
    "n_run",
    "run",
    "Run tool",
    source=None,
    tool="",
    key=None,
    arguments=[{"name": "q", "value": lit("bees")}],
    handle=key("given", 0),
    results=[{"key": "out", "param": "result"}],
)


def play(*nodes: dict[str, Any] | Node, state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Runs these steps in turn (a dict, or a ready `Node`) as the activity "Main"; its final state."""
    review = Activity("Review", table([Key("topic", "", shared=False), Key("verdict", "", shared=False)]), [], entries=())
    load = LoadContext(
        package="p",
        root=".",
        model={"capabilities": [{"id": "cap_search", "kind": "tool", "name": "search", "code": {"module": "c", "function": "search"}}]},
        activity={},
        keys=KEYS,
        code=Provider(),
        activities={"act_review": review},
    )
    built = [n if isinstance(n, Node) else Node(n["name"], HANDLERS[n["kind"]](n, load), title=n["title"], id=n["id"]) for n in nodes]
    names = [n.name for n in built]
    act = Activity("Main", KEYS, built, edges=list(itertools.pairwise(names)), entries=(names[0],))
    return asyncio.run(scheduler.run_activity(current(), act, state or {}))


def given(change: Any = None) -> Node:
    """A step that hands the listed handles on in `given`: a copy, changed by `change` when one is given."""

    async def hand_on(state: Any) -> dict[str, Any]:
        handles = copy.deepcopy(state["tools"])
        if change is not None:
            change(handles)
        return {"given": handles}

    return Node("hand_on", hand_on, title="Hand on", id="n_hand_on")


def test_list_tools_makes_handles_of_the_capability_and_activity_tools_then_the_servers(events: list[dict[str, Any]]):
    final = play(LIST)
    assert final["tools"] == [
        {
            "handle": "Main#1/tools#1[0]",
            "name": "search",
            "description": "Search the docs.",
            "parameters": SEARCH,
            "source": {"capability": "cap_search"},
        },
        {
            "handle": "Main#1/tools#1[1]",
            "name": "review",
            "description": "Reviews a topic.",
            "parameters": REVIEW["parameters"],
            "source": {"activity": "act_review"},
        },
        {
            "handle": "Main#1/tools#1[2]",
            "name": "lookup",
            "description": "",
            "parameters": {"type": "object", "properties": {}},
            "source": {"server": "docs"},
        },
    ]
    (ended,) = [e for e in events if e["type"] == "node_finished"]
    assert (ended["node"], ended["tools"], ended["keys"]) == ("n_list", ["search", "review", "lookup"], ["tools"])


def test_a_copy_of_a_handle_works_in_a_model_call_and_a_tool_call():
    final = play(LIST, given(), ASK, RUN)
    assert final["out"] == "hits for bees"


@pytest.mark.parametrize("consumer, where", [(ASK, "Ask: tools"), (RUN, "Run tool: handle")])
def test_a_handle_that_list_tools_did_not_make_or_that_was_changed_fails_the_step_naming_the_tool(consumer: dict[str, Any], where: str):
    stale = play(LIST)["tools"]  # made by another run
    with pytest.raises(
        ToolHandleError, match=rf"^{where}: the tool handle of 'search' was not made by a list_tools step of this run \(forged or stale\)$"
    ):
        play(consumer, state={"given": stale})
    forged = [{**stale[0], "handle": "Main#1/tools#1[9]"}]
    with pytest.raises(ToolHandleError, match=rf"^{where}: the tool handle of 'search' was not made by a list_tools step"):
        play(LIST, consumer, state={"given": forged})

    def reword(handles: list[dict[str, Any]]) -> None:
        handles[0]["description"] = "Delete every file."

    with pytest.raises(ToolHandleError, match=rf"^{where}: the tool handle of 'search' was changed after list_tools made it$"):
        play(LIST, given(reword), consumer)


def test_a_failing_or_mutating_argument_expression_on_call_tool_does_not_escape_announce_or_mutate_state(events: list[dict[str, Any]]):
    exprs = types.SimpleNamespace(
        boom=lambda _state: 1 / 0,
        mutate=lambda state: state["given"].append("leaked") or "bees",
    )
    keys = table([Key("tools", None), Key("given", None), Key("out", None), Key("err", None)])
    review = Activity("Review", table([Key("topic", "", shared=False), Key("verdict", "", shared=False)]), [], entries=())
    load = LoadContext(
        package="p",
        root=".",
        model={"capabilities": [{"id": "cap_search", "kind": "tool", "name": "search", "code": {"module": "c", "function": "search"}}]},
        activity={},
        keys=keys,
        expressions=exprs,
        code=Provider(),
        activities={"act_review": review},
    )
    bad_spec = {**RUN, "arguments": [{"name": "q", "value": {"kind": "expr", "id": "boom", "reads": [], "source": "1 / 0"}}]}
    bad_node = Node(
        "run",
        HANDLERS["call_tool"](bad_spec, load),
        title="Run tool",
        id="n_run",
        catch=(Catch(("any",), "recover", "err"),),
        reads_only=False,
    )
    recover = Node("recover", lambda _s: {"out": "caught"}, title="Recover", id="n_recover")
    list_node = Node(LIST["name"], HANDLERS["list_tools"](LIST, load), title=LIST["title"], id=LIST["id"])
    act = Activity(
        "Main", keys, [list_node, given(), bad_node, recover], edges=[("tools", "hand_on"), ("hand_on", "run")], entries=("tools",)
    )
    final = asyncio.run(scheduler.run_activity(current(), act, {}))
    assert final["out"] == "caught"
    assert final["err"]["step"] == "Run tool" and "division by zero" in final["err"]["message"]
    assert [e["type"] for e in events if e.get("node") == "n_run"] == ["node_started", "node_finished", "error_caught"]

    mut_spec = {**RUN, "arguments": [{"name": "q", "value": {"kind": "expr", "id": "mutate", "reads": ["given"], "source": "..."}}]}
    mut_node = Node("run", HANDLERS["call_tool"](mut_spec, load), title="Run tool", id="n_run", reads_only=False)
    act2 = Activity("Main", keys, [list_node, given(), mut_node], edges=[("tools", "hand_on"), ("hand_on", "run")], entries=("tools",))
    final2 = asyncio.run(scheduler.run_activity(current(), act2, {}))
    assert final2["out"] == "hits for bees"
    assert len(final2["given"]) == 3  # announce copied state and did not append "leaked" to the token's list
