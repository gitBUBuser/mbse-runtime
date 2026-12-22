# SPDX-License-Identifier: Apache-2.0
"""Offline answers and scripted user code: the model's dry-run answers (`offline.json`) and
MBSE_CODE=scripted, where none of the package's user modules is imported (the IDE's dry run)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from ir_support import agent_step, capability, code_step, read_step, tiny_model, write_package

from mbse_runtime import Runtime, RuntimeConfig, context, offline, stepio
from mbse_runtime.context import NODE, PLACE, NodeInfo, Place
from mbse_runtime.ir.load import load as ir_load
from mbse_runtime.llm import call_llm, call_llm_structured, call_llm_with_tools, tool_call
from mbse_runtime.llm.offline import ScriptedClient
from mbse_runtime.mcp import McpToolError, load_mcp_tools, mcp_call_tool, mcp_get_prompt, mcp_read_resource
from mbse_runtime.offline import OfflineData, failure_of, parse_payload, pin_values, turn_of
from mbse_runtime.tools import tool

# --- answer lines -------------------------------------------------------------------------------------------------


def test_a_line_is_json_when_it_parses_else_its_text():
    assert parse_payload('{"a": 1}') == {"a": 1}
    assert parse_payload(" 42 ") == 42
    assert parse_payload("plain words") == "plain words"
    assert parse_payload("  ") is None


def test_error_lines_name_a_category_a_class_or_nothing():
    from mbse_runtime import failures

    own = failure_of("!error")
    assert str(own) == "failed (dry-run answer)" and failures.category(own, "python") == "python"
    tool_failure = failure_of("!error: tool: the disk is full")
    assert str(tool_failure) == "the disk is full" and failures.category(tool_failure, "python") == "tool"
    timeout = failure_of("!error: timeout")
    assert isinstance(timeout, TimeoutError) and str(timeout) == "timeout error (dry-run answer)"
    value = failure_of("!error: ValueError: bad input")
    assert type(value) is ValueError and str(value) == "bad input"
    custom = failure_of("!error: RateLimitError: slow down")
    assert type(custom).__name__ == "RateLimitError" and failures.category(custom, "llm") == "llm"
    assert failure_of("!errors are fine") is None
    assert failure_of("all good") is None


def test_calls_lines_call_tools_then_answer():
    turn = turn_of('!calls [{"name": "search", "args": {"q": "bees"}}] => found => twice')
    assert turn is not None and turn.calls == (("search", {"q": "bees"}),) and turn.answer == "found => twice"
    assert turn_of('!calls [{"name": "only"}]') == offline.Turn((("only", {}),), "")
    assert turn_of("!calls not json") is None
    assert turn_of("an answer") is None


def test_pins_fill_by_name_or_the_first_output():
    two = [["score", 0, True], ["notes", "", None]]
    assert pin_values('{"score": 7}', two) == {"score": 7, "notes": ""}
    assert pin_values("12", [["score", 0, False]]) == 12
    assert pin_values("12", [["label", "", True]]) == "12"
    assert pin_values('{"label": "x"}', [["label", "", True]]) == "x"
    assert pin_values('{"k": 1}', None) == {"k": 1}
    assert pin_values("not keys", None) is None


def test_each_use_takes_the_next_line_and_the_last_repeats(rt):
    rt.offline.configure(OfflineData.of({"answers": {"n1": ["one", "two"]}}))
    assert [rt.offline.next_line("n1") for _ in range(3)] == ["one", "two", "two"]
    assert rt.offline.uses == {"n1": 3}
    assert rt.offline.next_line("other") is None


# --- the offline LLM ----------------------------------------------------------------------------------------------


def _agents(rt: Runtime, lines: dict[str, list[str]]) -> None:
    rt.offline.configure(
        OfflineData.of({"answers": {f"id_{name}": v for name, v in lines.items()}, "agents": {name: f"id_{name}" for name in lines}})
    )
    rt.llm.configure(default_model="m")


def test_an_agent_with_answers_takes_them_and_the_others_echo(rt):
    _agents(rt, {"Writer": ["first draft", "!error: RateLimitError: busy"]})
    assert isinstance(rt.llm.client(), ScriptedClient)

    async def go() -> list[Any]:
        first = await call_llm("Writer", "Write.", None)
        other = await call_llm("Reviewer", "Review it.", None)
        with pytest.raises(Exception) as failed:
            await call_llm("Writer", "Write.", None)
        return [first, other, type(failed.value).__name__]

    assert asyncio.run(go()) == ["first draft", "[Reviewer] Review it.", "RateLimitError"]


def test_a_structured_answer_is_a_json_object_or_the_first_field(rt):
    verdict = {"type": "object", "properties": {"label": {"type": "string", "default": ""}, "score": {"type": "integer", "default": 0}}}

    _agents(rt, {"Judge": ['{"score": 9}', "burning"]})

    async def go() -> list[Any]:
        return [await call_llm_structured("Judge", "Judge.", None, verdict), await call_llm_structured("Judge", "Judge.", None, verdict)]

    assert asyncio.run(go()) == [{"label": "", "score": 9}, {"label": "burning", "score": 0}]


def test_a_calls_line_runs_the_tools_then_answers(rt):
    seen: list[str] = []

    @tool
    def search(q: str) -> str:
        """Searches."""
        seen.append(q)
        return "3 hits"

    _agents(rt, {"Researcher": ['!calls [{"name": "search", "args": {"q": "bees"}}] => bees found', "done"]})

    async def go() -> list[str]:
        return [
            await call_llm_with_tools("Researcher", "Find.", None, [search]),
            await call_llm_with_tools("Researcher", "Find.", None, [search]),
        ]

    assert asyncio.run(go()) == ["bees found", "done"]
    assert seen == ["bees"]
    assert rt.offline.uses == {"id_Researcher": 2}  # a turn is one use, however many rounds it takes


def test_an_agent_with_tools_and_pins_structures_its_turns_own_answer(rt):
    """The export's turn of an agent with tools and output pins: the tool loop's draft, then a structured pass that
    fills the pins from it. Offline both take the turn's one line (as the IDE's dry run always did)."""
    pins = {
        "type": "object",
        "properties": {"reply": {"type": "string", "default": ""}, "spawn": {"type": "array", "items": {"type": "string"}, "default": []}},
    }

    @tool
    def search(q: str) -> str:
        """Searches."""
        return "3 hits"

    _agents(
        rt,
        {
            "Main": [
                '!calls [{"name": "search", "args": {"q": "x"}}] => {"reply": "", "spawn": ["a", "b"]}',
                '{"reply": "Friday", "spawn": []}',
            ]
        },
    )

    async def turn() -> dict[str, Any]:
        draft = await call_llm_with_tools("Main", "Help.", None, [search])
        return await call_llm_structured("Main", "Help.", None, pins, draft=draft)

    assert asyncio.run(turn()) == {"reply": "", "spawn": ["a", "b"]}
    assert asyncio.run(turn()) == {"reply": "Friday", "spawn": []}
    assert rt.offline.uses == {"id_Main": 2}


# --- replies per model call (`llm_calls`) ---------------------------------------------------------------------------


def _scripts(rt: Runtime, data: dict[str, Any]) -> None:
    rt.offline.configure(OfflineData.of(data))
    rt.llm.configure(default_model="m")


def _search(seen: list[str]) -> Any:
    @tool
    def search(q: str) -> str:
        """Searches."""
        seen.append(q)
        return "3 hits"

    return search


def test_a_line_compiles_to_the_replies_of_its_turn():
    assert offline.compile_line("plain ") == (offline.Entry(text="plain "),)
    assert offline.compile_line("!error: tool: x") == (offline.Entry(error="!error: tool: x"),)
    assert offline.compile_line('!calls [{"name": "s", "args": {"q": 1}}] => done') == (
        offline.Entry(calls=(("s", {"q": 1}),)),
        offline.Entry(text="done"),
    )
    assert offline.compile_line("!calls [] => just") == (offline.Entry(text="just"),)
    assert offline.compile_line("!calls nope") == (offline.Entry(text="!calls nope"),)
    turns = offline.compile_entries(["a", {"tool_calls": [{"name": "s"}]}, {"text": "b"}, {"error": {"kind": "tool", "message": "m"}}])
    assert [len(t) for t in turns] == [1, 2, 1]
    assert turns[2][0].failure() is not None


def test_llm_calls_and_the_equal_lines_script_the_same_events_and_state(rt: Runtime) -> None:
    """A step with replies and no `agents` entry takes them; entries and the `!calls` line give the same turns."""
    line = '!calls [{"name": "search", "args": {"q": "bees"}}] => bees found'
    entries = [{"tool_calls": [{"name": "search", "args": {"q": "bees"}}]}, "bees found"]
    runs = []
    for data in ({"answers": {"n_ask": [line, "done"]}}, {"llm_calls": {"n_ask": [*entries, "done"]}}):
        seen: list[str] = []
        events: list[dict[str, Any]] = []
        rt.events.add_sink(events.append)
        _scripts(rt, data)
        assert isinstance(rt.llm.client(), ScriptedClient)

        async def go(seen: list[str] = seen) -> list[str]:
            return [await call_llm_with_tools("Ask", "Find.", None, [_search(seen)], node_id="n_ask") for _ in range(3)]

        got = asyncio.run(go())
        runs.append((got, seen, [(e["type"], e.get("node"), e.get("line"), e.get("uses")) for e in events if e["type"] == "answered"]))
    assert runs[0] == runs[1]
    assert runs[0][0] == ["bees found", "done", "done"] and runs[0][1] == ["bees"]


def test_replies_run_tool_rounds_fail_and_the_last_turn_repeats(rt: Runtime) -> None:
    seen: list[str] = []
    _scripts(
        rt,
        {
            "llm_calls": {
                "n_ask": [
                    {"tool_calls": [{"name": "search", "args": {"q": "a"}}]},
                    {"text": "thinking", "tool_calls": [{"name": "search", "args": {"q": "b"}}]},
                    "two rounds",
                    {"error": {"kind": "RateLimitError", "message": "busy"}},
                    "last",
                ]
            }
        },
    )

    async def go() -> list[Any]:
        out: list[Any] = [await call_llm_with_tools("Ask", "Find.", None, [_search(seen)], node_id="n_ask")]
        with pytest.raises(Exception) as failed:
            await call_llm_with_tools("Ask", "Find.", None, [_search(seen)], node_id="n_ask")
        out.append(type(failed.value).__name__)
        out += [await call_llm("Ask", "Find.", None, node_id="n_ask") for _ in range(2)]
        return out

    assert asyncio.run(go()) == ["two rounds", "RateLimitError", "last", "last"]
    assert seen == ["a", "b"]
    assert rt.offline.uses == {"n_ask": 4}


def test_a_step_without_replies_echoes_as_before_and_other_answers_change_nothing(rt: Runtime) -> None:
    """A model with code-step or tool answers but none for a model call: the same echo, and the client still works."""
    _scripts(rt, {"answers": {"code_1": ["x"], "t1": ["y"]}, "steps": {"code_1": None}})
    assert isinstance(rt.llm.client(), ScriptedClient)

    async def go() -> list[str]:
        return [await call_llm("Writer", "Write.", None, node_id="n_w"), await call_llm("Writer", "Write.", None)]

    assert asyncio.run(go()) == ["[Writer] Write.", "[Writer] Write."]
    assert rt.offline.uses == {}


# --- MCP offline --------------------------------------------------------------------------------------------------


def test_mcp_offline_answers_from_the_modelled_primitives_else_stubs(rt):
    rt.offline.configure(
        OfflineData.of(
            {
                "answers": {"r1": ["the notes"], "t1": ['{"ok": true}'], "p1": ["a prompt"]},
                "servers": {
                    "docs": {
                        "tools": {"lookup": "t1", "plain": None},
                        "resources": [["notes://{topic}", "r1"]],
                        "prompts": {"review": "p1"},
                    }
                },
            }
        )
    )

    async def go() -> list[Any]:
        tools = await load_mcp_tools(["docs", "elsewhere"])
        return [
            await mcp_read_resource("docs", "notes://bees"),
            await mcp_read_resource("docs", "other://x"),
            await mcp_call_tool("docs", "lookup", {}),
            await mcp_call_tool("docs", "plain", {}),
            await mcp_get_prompt("docs", "review", {"code": "x"}),
            await mcp_get_prompt("docs", "missing", {"code": "x"}),
            [(t.name, t.metadata["mbse_server"]) for t in tools],
            await tools[1].ainvoke({}),
        ]

    assert asyncio.run(go()) == [
        "the notes",
        "[read other://x]",
        '{"ok": true}',
        "[call plain]",
        "a prompt",
        "[prompt missing(code = x)]",  # text, as from a server
        [("lookup", "docs"), ("plain", "docs")],
        "[call plain]",
    ]


# --- scripted user code -------------------------------------------------------------------------------------------


TRAP = "raise RuntimeError('user code was imported')\n"
USER_CODE = {"score": TRAP + "def score(x):\n    return {'score': 1}\n"}
CAPABILITIES = {"notes": TRAP, "search": TRAP}


def _package(root: Path, name: str, answers: dict[str, Any]) -> None:
    """A package whose user modules and hooks fail when imported: a scripted run must never import them."""
    steps = [
        code_step("s1", "score", title="Score", inputs=[{"name": "x", "value": {"kind": "lit", "value": 1}}], outputs=[("score", "score")]),
        read_step("res", "read", "cap_notes", "notes://{topic}", "notes", bindings={"topic": {"kind": "lit", "value": "bees"}}),
        agent_step(
            "a1",
            "Agent",
            instructions="prompts/main/agent.md",
            tools=[{"kind": "capability", "id": "cap_search"}],
            output={"mode": "plain", "key": "reply"},
        ),
        code_step(
            "s2",
            "again",
            title="Again",
            module="score",
            function="score",
            inputs=[{"name": "x", "value": {"kind": "lit", "value": 2}}],
            outputs=[("again", "again")],
        ),
    ]
    model = tiny_model(name, steps, [("s1", "res"), ("res", "a1"), ("a1", "s2")], ("score", "notes", "reply", "again"), default_model="m")
    model["capabilities"] = [
        capability(
            "cap_notes",
            "resource",
            "notes",
            uri="notes://{topic}",
            answers=answers.get("resource"),
            parameters={"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]},
        ),
        capability(
            "cap_search",
            "tool",
            "search",
            description="Searches.",
            answers="tool",
            parameters={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
        ),
    ]
    model["capabilities"][0] = {k: v for k, v in model["capabilities"][0].items() if v is not None}
    write_package(
        root, name, model, USER_CODE, answers["offline"], capabilities=CAPABILITIES, hooks=TRAP, prompts={"main/agent.md": "Answer."}
    )


@pytest.fixture
def package(tmp_path, monkeypatch, request):
    name = "scripted_" + request.node.name.replace("[", "_").replace("]", "_").lower()[:40]
    monkeypatch.syspath_prepend(str(tmp_path))
    yield name, tmp_path
    for module in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        del sys.modules[module]


OFFLINE = {
    "answers": {
        "s1": ['{"score": 7}'],
        "s2": ["!error: tool: the disk is full"],
        "notes_lines": ["notes about bees"],
        "a1": ['!calls [{"name": "search", "args": {"q": "x"}}] => found it'],
        "tool": ["3 hits"],
    },
    "agents": {"Agent": "a1"},
    "steps": {"s1": {"outputs": [["score", 0, False]]}, "s2": {"outputs": [["again", 0, False]]}},
}


def _loaded(root: Path, name: str, offline_json: dict[str, Any], resource: str | None = "notes_lines"):
    _package(root, name, {"offline": offline_json, "resource": resource})
    return ir_load(name, scripted=True)


def test_a_scripted_program_imports_none_of_the_user_code(package, monkeypatch):
    name, root = package
    manifest = _loaded(root, name, OFFLINE)
    assert not any(m.startswith(f"{name}.steps") or m.startswith(f"{name}.capabilities") for m in sys.modules)
    monkeypatch.setenv("MBSE_CODE", "scripted")
    rt = Runtime(RuntimeConfig(environ=dict(__import__("os").environ)))
    with pytest.raises(Exception) as failed:
        asyncio.run(rt.run_program(manifest))
    # the first step gave its score, the Again step failed as its line says: a tool failure
    assert str(failed.value) == "the disk is full"
    assert rt.offline.uses == {"s1": 1, "notes_lines": 1, "a1": 1, "tool": 1, "s2": 1}, rt.offline.uses
    assert not any(m.startswith(f"{name}.steps") or m.startswith(f"{name}.capabilities") for m in sys.modules)


def test_scripted_steps_tools_and_resources_answer_from_the_answers(package):
    name, root = package
    data = json.loads(json.dumps(OFFLINE))
    data["answers"]["s2"] = ["5"]
    manifest = _loaded(root, name, data)
    rt = Runtime(RuntimeConfig(environ={}, code="scripted"))
    states = asyncio.run(rt.run_program(manifest))
    assert states["Main"] == {"score": 7, "notes": "notes about bees", "reply": "found it", "again": 5}


def test_without_answers_a_scripted_step_changes_nothing_and_capabilities_stub(package):
    name, root = package
    manifest = _loaded(root, name, {"agents": {"Agent": "a1"}}, resource=None)
    rt = Runtime(RuntimeConfig(environ={}, code="scripted"))
    states = asyncio.run(rt.run_program(manifest))
    assert states["Main"]["score"] is None and states["Main"]["again"] is None
    assert states["Main"]["notes"] == "[read notes://bees]"
    assert states["Main"]["reply"].startswith("[Agent]")


def test_a_node_outside_the_steps_table_gets_the_stub(rt):
    token = NODE.set(NodeInfo(name="x", title="X", id="nobody", state={}))
    try:
        assert offline.ScriptedCode("pkg.steps.x", "x")() is None
    finally:
        NODE.reset(token)


def test_each_use_of_an_answer_is_an_event(rt):
    seen: list[dict[str, Any]] = []
    rt.events.add_sink(lambda e: seen.append(e) if e["type"] == "answered" else None)
    rt.offline.configure(OfflineData.of({"answers": {"n1": ["one", "two"]}}))
    for _ in range(3):
        rt.offline.next_line("n1")
    assert [(e["node"], e["line"], e["lines"], e["uses"]) for e in seen] == [("n1", 1, 2, 1), ("n1", 2, 2, 2), ("n1", 2, 2, 3)]


def test_a_server_error_line_is_the_reply_a_live_server_marks_as_an_error(rt: Runtime) -> None:
    failure = failure_of("!error: server: no such ticket: 7")

    assert isinstance(failure, McpToolError)
    assert type(failure).__name__ == "McpToolError" and getattr(failure, "mbse_category", None) == "tool"
    assert (failure.text, str(failure)) == ("no such ticket: 7", "no such ticket: 7")
    plain = failure_of("!error: connection lost")
    assert not isinstance(plain, McpToolError)


def test_a_servers_stub_tool_answers_with_the_line_as_text_and_tells_a_model_its_error(rt: Runtime) -> None:
    rt.offline.configure(
        OfflineData.of(
            {"answers": {"t1": ['{"ok": true}', "!error: server: the disk is full"]}, "servers": {"docs": {"tools": {"lookup": "t1"}}}}
        )
    )

    async def go() -> list[Any]:
        tool = (await load_mcp_tools(["docs"]))[0]
        return [await tool_call.invoke(rt, "step", tool, {}), await tool_call.call_tool(rt, "step", {"lookup": tool}, "lookup", {})]

    first, second = asyncio.run(go())
    assert first == '{"ok": true}'
    assert "the disk is full" in str(second)

    with pytest.raises(McpToolError, match=r"^MCP server 'docs': tool 'lookup' reported an error: the disk is full$") as direct:
        asyncio.run(mcp_call_tool("docs", "lookup", {}))
    assert direct.value.text == "the disk is full"  # what a step shows names the server, as live; a model reads the reply


def _in_step(step: str, used: str | None, *, place: Place | None = None) -> Any:
    """One use of `used` by the step `step`, as its handler makes it."""
    node = NODE.set(NodeInfo(name=step, title=step, id=step, state={}))
    placed = PLACE.set(place)
    try:
        with offline.step_script(step):
            return context.runtime().offline.answer(used, "stubbed", text=True)
    finally:
        PLACE.reset(placed)
        NODE.reset(node)


def test_a_steps_own_lines_win_over_the_primitives_which_win_over_the_stub(rt: Runtime) -> None:
    rt.offline.configure(OfflineData.of({"answers": {"read": ["one", "two"], "res": ["primitive"]}}))

    assert [_in_step("read", "res") for _ in range(3)] == ["one", "two", "two"]
    assert _in_step("other", "res") == "primitive"
    assert _in_step("other", None) == "stubbed"


def test_in_a_for_each_item_i_starts_at_line_i_plus_one_and_a_further_use_takes_the_next(rt: Runtime) -> None:
    rt.offline.configure(OfflineData.of({"answers": {"read": ["a", "b", "c"]}}))
    second = Place(("each[1]",), item=1)

    assert _in_step("read", None, place=Place(("each[0]",), item=0)) == "a"
    assert _in_step("read", None, place=second) == "b"
    assert _in_step("read", None, place=second) == "c"  # a retry, or a later round, within the item
    assert _in_step("read", None, place=Place(("each[9]",), item=9)) == "c"
    assert _in_step("read", None, place=Place(("outer[2]", "inner[0]"), item=0)) == "a"  # the innermost item's index


def test_a_step_reports_which_answer_it_used(rt: Runtime, monkeypatch: pytest.MonkeyPatch) -> None:
    said: list[Any] = []
    monkeypatch.setattr(stepio, "note", lambda **facts: said.append(facts["scripted_answer"]))
    rt.offline.configure(OfflineData.of({"answers": {"read": ["one"], "res": ["p"]}}))

    _in_step("read", "res")
    _in_step("other", "res")
    _in_step("other", None)

    assert said == [{"from": "read", "line": 1, "of": 1}, {"from": "res", "line": 1, "of": 1}, {"from": "stub"}]


def test_a_read_step_of_a_package_answers_from_its_own_lines(package: tuple[str, Path]) -> None:
    name, root = package
    data = json.loads(json.dumps(OFFLINE))
    data["answers"]["s2"] = ["5"]
    data["answers"]["res"] = ["the step's own line"]  # "res" is the read step
    manifest = _loaded(root, name, data)
    rt = Runtime(RuntimeConfig(environ={}, code="scripted"))

    states = asyncio.run(rt.run_program(manifest))

    assert states["Main"]["notes"] == "the step's own line"
    assert "notes_lines" not in rt.offline.uses
