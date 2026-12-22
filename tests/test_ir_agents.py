# SPDX-License-Identifier: Apache-2.0
"""The «agent» handler (`handlers/agent.py`), structured answers as JSON Schema, the LLM tables by node id
and the agent context by source in `llm_usage`.

Hand-written IR fragments cover every variant; the golden `fixtures/ir/milestone_committer` agents are built from its
model.json and asked with a recording client and with their dry-run answers. The explicit context list (it applies to
every agent) is asserted on its own (`test_context_*`).
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from llm_support import clean, in_run, real_settings, tool_spec

from mbse_runtime.context import runtime as current
from mbse_runtime.handlers import HANDLERS, LoadContext, agent, toolset
from mbse_runtime.ir.load import _askers, llm_tables
from mbse_runtime.keys import Key, table
from mbse_runtime.llm import schema as answers
from mbse_runtime.llm.offline import EchoClient, ScriptedClient
from mbse_runtime.llm.protocol import Reply, ToolCall
from mbse_runtime.offline import OfflineData
from mbse_runtime.text import UnfilledPlaceholder

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "fixtures" / "ir" / "milestone_committer"
GOLDEN_PACKAGE = GOLDEN / "milestone_committer"


@pytest.fixture(autouse=True)
def events(monkeypatch):
    return clean(monkeypatch)


def run(coro):
    return asyncio.run(coro)


# --- building IR fragments -------------------------------------------------------------------------------------------


class Provider:
    """A stand-in for the code provider: capability tools, resources and prompts by id."""

    def __init__(self, tools=None, resources=None, prompts=None):
        self.tools, self.resources, self.prompts = tools or {}, resources or {}, prompts or {}

    def function(self, ref):
        raise AssertionError(f"no user function expected here: {ref}")

    def tool(self, capability):
        return copy.copy(self.tools[capability["id"]])

    def resource(self, capability):
        return self.resources[capability["id"]]

    def prompt(self, capability):
        return self.prompts[capability["id"]]


class Exprs:
    @staticmethod
    def e_1(s):
        return s.get("brief")

    @staticmethod
    def e_2(s):
        return s.get("which")

    @staticmethod
    def e_3(s):
        return s.get("topic") + "!"


def config(**fields: Any) -> dict[str, Any]:
    base = {
        "instructions": "prompts/act/a.md",
        "instructions_from": None,
        "persona": {"role": "", "goal": "", "backstory": ""},
        "model": None,
        "model_from": None,
        "fallbacks": None,
        "context": [
            {"kind": "persona", "role": "system"},
            {"kind": "instructions", "role": "system"},
            {"kind": "data", "role": "user", "keys": ["topic"]},
        ],
        "tools": [],
        "mcp_servers": [],
        "output": {"mode": "plain", "key": "answer"},
    }
    base.update(fields)
    return base


def loader(keys=None, *, prompts=None, model=None, provider=None, activities=None) -> LoadContext:
    keys = keys if keys is not None else [Key("topic", ""), Key("answer", ""), Key("notes", [], reducer="append"), Key("brief", "")]
    texts = {"prompts/act/a.md": "Write about {{topic}}.", **(prompts or {})}
    return LoadContext(
        package="p",
        root=".",
        model=model or {"capabilities": [], "blocks": [], "mcp": {}},
        activity={},
        keys=table(keys),
        expressions=Exprs,
        code=provider or Provider(),
        prompts=texts.__getitem__,
        activities=activities if activities is not None else {},
    )


def step(cfg, load=None, *, title="Writer", node_id="n_writer"):
    return agent.turn(cfg, load or loader(), title=title, node_id=node_id)


class Recorder(EchoClient):
    """Records every model call (what the model reads, the tools it gets, the structured answer's fields) and answers
    deterministically: plain text names the agent, a structured answer fills its text fields."""

    def __init__(self, tool_turns=None):
        self.calls: list[tuple[Any, ...]] = []
        self.tool_turns = list(tool_turns or [])

    async def complete(self, node, model, system, messages, tools=None, *, prompt=None, node_id=""):
        self.calls.append(
            ("complete", node, model, system, copy.deepcopy(messages), None if tools is None else [t.name for t in tools], prompt)
        )
        if tools and self.tool_turns:  # one scripted tool call per round while there are any
            return Reply(tool_calls=[ToolCall("c1", *self.tool_turns.pop(0))], stop_reason="tool_calls")
        return Reply(text=f"answer of {node}")

    async def complete_structured(self, node, model, system, messages, schema, *, prompt=None, node_id=""):
        fields = answers.fields(schema)
        self.calls.append(("structured", node, model, system, copy.deepcopy(messages), fields, answers.first_is_text(schema), prompt))
        return {name: f"{name} of {node}" if isinstance(value, str) else value for name, value in fields.items()}


def recording() -> Recorder:
    client = Recorder()
    current().llm.set_client(client)
    return client


def turn_in_run(fn, state, *, node_id="n_writer", title="Writer"):
    """Runs a step function as the scheduler would (in a run, as the node), with its output for the requirements."""

    async def go():
        with in_run(state, node_id=node_id, title=title) as node:
            update = await fn(copy.deepcopy(state))
            return update, node.output  # what pipeline.set_output handed the requirement layer

    return run(go())


# --- the turn: each call variant -------------------------------------------------------------------------------------


def test_a_plain_agent_fills_its_instructions_hands_its_data_and_writes_its_key(events):
    client = recording()
    update, output = turn_in_run(step(config()), {"topic": "bees", "answer": "", "notes": [], "brief": ""})
    assert update == {"answer": "answer of Writer"} and output == "answer of Writer"
    ((kind, node, _model, system, messages, tools, prompt),) = client.calls
    assert (kind, node, system, tools, prompt) == ("complete", "Writer", "Write about bees.", None, "Write about bees.")
    assert messages == [{"role": "user", "content": 'Data store:\n{\n  "topic": "bees"\n}'}]


def test_a_plain_answer_to_an_append_key_is_one_item_and_no_key_stores_nothing():
    recording()
    assert turn_in_run(step(config(output={"mode": "plain", "key": "notes"})), {"topic": "x"})[0] == {"notes": ["answer of Writer"]}
    update, output = turn_in_run(step(config(output={"mode": "plain", "key": None})), {"topic": "x"})
    assert update == {} and output == "answer of Writer"


SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "WriterOutput",
    "type": "object",
    "properties": {
        "title": {"type": "string", "default": ""},
        "tags": {"type": "array", "items": {"type": "string"}, "default": []},
        "score": {"type": "integer", "default": 0},
        "lost": {"type": "string", "default": ""},
    },
}
STRUCTURED = {
    "mode": "structured",
    "key": None,
    "schema": SCHEMA,
    "pins": [{"pin": "title", "key": "answer"}, {"pin": "tags", "key": "notes"}, {"pin": "lost", "key": "gone"}],
}


def test_a_structured_agent_fills_its_schema_and_writes_each_pin_to_its_key():
    client = recording()
    update, output = turn_in_run(step(config(output=STRUCTURED)), {"topic": "bees"})
    # an append key gets one item; a pin whose key the activity does not have is not written
    assert update == {"answer": "title of Writer", "notes": [[]]}
    assert output == "title of Writer"  # the first field: what its requirements read as `output`
    ((kind, _node, _, system, _messages, fields, first_is_text, _),) = client.calls
    assert (kind, system, first_is_text) == ("structured", "Write about bees.", True)
    assert fields == {"title": "", "tags": [], "score": 0, "lost": ""}


def test_an_agent_with_tools_and_pins_answers_with_tools_then_structures_its_draft(events):
    client = recording()
    calls: list[Any] = []
    load = loader(
        model={"capabilities": [{"id": "cap_search", "kind": "tool", "name": "search", "code": {}}], "blocks": [], "mcp": {}},
        provider=Provider(tools={"cap_search": tool_spec("search", calls=calls)}),
    )
    client.tool_turns = [("search", {"q": "bees"})]
    fn = step(config(output=STRUCTURED, tools=[{"kind": "capability", "id": "cap_search"}]), load)
    update, output = turn_in_run(fn, {"topic": "bees"})
    assert calls == [("search", {"q": "bees"})]
    assert [c[0] for c in client.calls] == ["complete", "complete", "structured"]
    assert client.calls[0][5] == ["search"]
    draft = client.calls[2][4][0]["content"]
    assert draft.endswith("Draft answer (structure it into the fields):\nanswer of Writer")
    assert output == "answer of Writer"  # with tools: the draft, as the generated turn checked it
    assert update == {"answer": "title of Writer", "notes": [[]]}
    usage = [e for e in events if e["type"] == "llm_usage"]
    assert usage[-1]["context"][-1] == {
        "role": "user",
        "source": "draft",
        "text": "Draft answer (structure it into the fields):\nanswer of Writer",
    }


def test_mcp_tools_come_after_the_agents_own_tools_and_the_tools_get_the_approval_key(monkeypatch):
    client = recording()
    current().offline.configure(OfflineData.of({"servers": {"exec": {"tools": {"git": None, "ls": None}}}}))
    load = loader(
        model={"capabilities": [{"id": "cap_search", "kind": "tool", "name": "search", "code": {}}], "blocks": [], "mcp": {}},
        provider=Provider(tools={"cap_search": tool_spec("search")}),
    )
    seen: list[Any] = []

    async def gate(rt: Any, node_name: Any, tool: Any, args: Any, server: Any = None, *, tool_id: Any = None, covered_by: Any = None):
        seen.append((node_name, tool, server, tool_id))
        return "free"

    monkeypatch.setattr("mbse_runtime.llm.tool_call.tool_verdict", gate)
    client.tool_turns = [("search", {}), ("git", {})]
    fn = step(config(tools=[{"kind": "capability", "id": "cap_search"}], mcp_servers=["exec"]), load)
    turn_in_run(fn, {"topic": "x"})
    turn_in_run(fn, {"topic": "x"})
    assert client.calls[0][5] == ["search", "git", "ls"]
    assert seen == [("Writer", "search", None, "cap_search"), ("Writer", "git", "exec", None)]


# --- the context ---------------------------------------------------------------------------------------------


def test_the_context_splits_at_the_data_and_labels_each_part_by_source(events):
    client = recording()
    current().offline.configure(OfflineData.of({}))
    read: list[str] = []

    def guide(topic=""):
        read.append(f"guide({topic})")
        return f"Guide for {topic}"

    def review(code="", level=""):
        read.append(f"review({code}, {level})")
        return ""  # an empty part leaves no gap

    model = {
        "capabilities": [
            {"id": "cap_guide", "kind": "resource", "name": "guide", "code": {}, "uri": "docs://guide/{topic}"},
            {
                "id": "cap_review",
                "kind": "prompt",
                "name": "review",
                "code": {},
                "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "level": {"type": "string"}}},
            },
        ],
        "blocks": [],
        "mcp": {},
    }
    load = loader(model=model, provider=Provider(resources={"cap_guide": guide}, prompts={"cap_review": review}))
    cfg = config(
        persona={"role": " Writer ", "goal": "", "backstory": "Old hand"},
        context=[
            {"kind": "persona", "role": "system"},
            {
                "kind": "resource",
                "role": "system",
                "source": {"capability": "cap_guide"},
                "args": {"topic": {"kind": "key", "key": "topic"}},
            },
            {"kind": "instructions", "role": "system"},
            {"kind": "prompt", "role": "user", "source": {"capability": "cap_review"}, "args": {"code": {"kind": "lit", "value": 7}}},
            {
                "kind": "resource",
                "role": "user",
                "source": {"server": "docs"},
                "uri": "docs://{topic}/{other}/{brief}",
                "args": {
                    "topic": {"kind": "expr", "id": "e_3", "source": "topic + '!'"},
                    "other": {"kind": "lit", "value": "a/b"},
                    "brief": {"kind": "lit", "value": False},
                },
            },
            {"kind": "data", "role": "user", "keys": ["topic", "brief"]},
            {"kind": "instructions", "role": "user"},
        ],
    )
    turn_in_run(step(cfg, load), {"topic": "bees", "brief": None})
    ((_, _, _, system, messages, _, _),) = client.calls
    assert system == "Role: Writer\nBackstory: Old hand\n\n# Resource docs://guide/{topic}\nGuide for bees\n\nWrite about bees."
    assert messages[0]["content"] == (
        "# Resource docs://{topic}/{other}/{brief}\n[read docs://bees%21/a%2Fb/false]\n\n"
        'Data store:\n{\n  "topic": "bees",\n  "brief": null\n}\n\nWrite about bees.'
    )
    assert read == ["guide(bees)", "review(7, )"]  # an unbound argument is ""
    (usage,) = [e for e in events if e["type"] == "llm_usage"]
    assert [(p["role"], p.get("source")) for p in usage["context"]] == [
        ("system", "persona"),
        ("system", "«resource» docs://guide/{topic} (topic = topic)"),
        ("system", "instructions"),
        ("user", "«resource» docs://{topic}/{other}/{brief} (topic = topic + '!', other = \"a/b\", brief = false) via docs (user)"),
        ("user", "Input data: topic, brief"),
        ("user", "instructions (user)"),
    ]


def test_several_mcp_fetches_are_gathered_before_any_local_function_and_one_is_fetched_in_place(monkeypatch):
    recording()
    order: list[str] = []

    async def read(server, uri):
        order.append(f"start {uri}")
        await asyncio.sleep(0)
        order.append(f"end {uri}")
        return uri.upper()

    monkeypatch.setattr("mbse_runtime.mcp.mcp_read_resource", read)

    def local(**_):
        order.append("local")
        return "L"

    model = {"capabilities": [{"id": "cap_l", "kind": "resource", "name": "l", "code": {}, "uri": "l://x"}], "blocks": [], "mcp": {}}
    load = loader(model=model, provider=Provider(resources={"cap_l": local}))
    local_entry = {"kind": "resource", "role": "system", "source": {"capability": "cap_l"}}

    def remote(uri, role="system"):
        return {"kind": "resource", "role": role, "source": {"server": "s"}, "uri": uri}

    turn_in_run(step(config(context=[local_entry, remote("a://1"), remote("b://2", "user")]), load), {"topic": ""})
    assert order == ["start a://1", "start b://2", "end a://1", "end b://2", "local"]
    order.clear()
    turn_in_run(step(config(context=[remote("a://1"), local_entry]), load), {"topic": ""})
    assert order == ["start a://1", "end a://1", "local"]


def test_a_context_placeholder_nothing_fills_fails_the_turn_before_anything_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    client = recording()
    got: list[str] = []

    async def read_resource(server: str, uri: str) -> str:
        got.append(uri)
        return "TEXT"

    monkeypatch.setattr("mbse_runtime.mcp.mcp_read_resource", read_resource)

    def part(uri: str, **args: Any) -> dict[str, Any]:
        return {"kind": "resource", "role": "system", "source": {"server": "docs"}, "uri": uri, "args": args}

    cfg = config(context=[part("docs://h/a"), part("docs://h/{userId}", user_id={"kind": "key", "key": "topic"}), part("docs://h/{page}")])
    with pytest.raises(UnfilledPlaceholder, match="page"):
        turn_in_run(step(cfg), {"topic": "u1"})
    assert got == [] and client.calls == []


def test_a_server_prompt_gets_its_arguments_as_text(monkeypatch):
    recording()
    got: list[Any] = []

    async def get_prompt(server, name, arguments):
        got.append((server, name, arguments))
        return "PROMPT"

    monkeypatch.setattr("mbse_runtime.mcp.mcp_get_prompt", get_prompt)
    cfg = config(
        context=[
            {
                "kind": "prompt",
                "role": "system",
                "source": {"server": "docs"},
                "name": "review",
                "args": {"code": {"kind": "key", "key": "topic"}, "n": {"kind": "lit", "value": 3}},
            }
        ]
    )
    turn_in_run(step(cfg), {"topic": None})
    assert got == [("docs", "review", {"code": "null", "n": "3"})]


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        ([], None),  # no data entry: no data section at all
        ([{"kind": "data", "role": "user", "keys": []}], "Data store:\n{}"),
        ([{"kind": "data", "role": "user"}], 'Data store:\n{\n  "topic": "t",\n  "extra": 1\n}'),  # every key
        (
            [{"kind": "data", "role": "user", "keys": ["topic"]}, {"kind": "data", "role": "user", "keys": ["brief", "topic"]}],
            'Data store:\n{\n  "topic": "t",\n  "brief": null\n}',
        ),
    ],
)
def test_the_data_section(entries, expected):
    client = recording()
    turn_in_run(step(config(context=[*entries])), {"topic": "t", "extra": 1})
    content = client.calls[0][4][0]["content"]
    assert content == (expected or "(no input)")


def test_context_a_former_legacy_agent_gets_what_its_context_list_says():
    """The context list's intended differences from the legacy (implicit) order: a prompt / resource argument with no binding is
    passed as "" by the IR (the compiler binds same-named keys), wired prompts are no longer prepended in reverse, an
    empty prompt leaves no blank paragraph, and the persona is a part like any other ("Role: x" then a blank line, as
    before). Legacy `state` and `dict(state)` read the same."""
    client = recording()
    model = {
        "capabilities": [
            {"id": "cap_p", "kind": "prompt", "name": "p", "code": {}},
            {"id": "cap_q", "kind": "prompt", "name": "q", "code": {}},
        ],
        "blocks": [],
        "mcp": {},
    }
    load = loader(model=model, provider=Provider(prompts={"cap_p": lambda: "", "cap_q": lambda: "Q"}))
    cfg = config(
        persona={"role": "Compactor", "goal": "", "backstory": ""},
        context=[
            {"kind": "persona", "role": "system"},
            {"kind": "prompt", "role": "system", "source": {"capability": "cap_p"}},
            {"kind": "prompt", "role": "system", "source": {"capability": "cap_q"}},
            {"kind": "instructions", "role": "system"},
            {"kind": "data", "role": "user"},
        ],
    )
    turn_in_run(step(cfg, load), {"topic": "t"})
    # legacy: "Role: Compactor\n\n" + "Q" + "\n\n" + "" + "\n\n" + prompt (last wired first, empty ones kept)
    assert client.calls[0][3] == "Role: Compactor\n\nQ\n\nWrite about t."


# --- instructions, blocks, models from data --------------------------------------------------------------------------


def test_block_tokens_take_the_blocks_values_as_python_text_after_the_keys():
    client = recording()
    model = {
        "capabilities": [],
        "mcp": {},
        "blocks": [{"id": "b1", "name": "Openclaw Json", "fields": {"max_spawn_depth": 5, "ratio": 1200.0, "strict": True, "tags": ["a"]}}],
    }
    prompt = (
        "{{topic}}: {{ openclaw json . max_spawn_depth }} {{Openclaw Json.ratio}} {{Openclaw Json.strict}} "
        "{{Openclaw Json.tags}} {{Openclaw Json.nope}} {{Other.x}}"
    )
    load = loader(model=model, prompts={"prompts/act/a.md": prompt})
    turn_in_run(step(config(blocks=["b1"]), load), {"topic": "T"})
    assert client.calls[0][3] == "T: 5 1200.0 True ['a'] {{Openclaw Json.nope}} {{Other.x}}"


def test_block_tokens_of_blocks_not_allocated_to_the_agent_stay_literal():
    client = recording()
    model = {"capabilities": [], "mcp": {}, "blocks": [{"id": "b1", "name": "Spec", "fields": {"limit": 3}}]}
    load = loader(model=model, prompts={"prompts/act/a.md": "{{Spec.limit}}"})
    turn_in_run(step(config(), load), {"topic": "T"})
    assert client.calls[0][3] == "{{Spec.limit}}"


def test_instructions_from_data_replace_the_own_ones_unless_blank_and_get_every_key_filled():
    client = recording()
    fn = step(config(instructions_from={"kind": "expr", "id": "e_1"}))
    turn_in_run(fn, {"topic": "bees", "brief": "Brief on {{topic}} and {{ answer }} and {{nope}}", "answer": 1})
    turn_in_run(fn, {"topic": "bees", "brief": "   "})
    assert [c[3] for c in client.calls] == ["Brief on bees and 1 and {{nope}}", "Write about bees."]


def test_a_model_from_data_is_bound_by_node_id_for_the_step_only():
    client = recording()
    current().llm.configure(titles={"n_writer": "Writer"}, agent_models={"n_writer": "own/model"})
    fn = step(config(model_from={"kind": "expr", "id": "e_2"}))
    turn_in_run(fn, {"topic": "x", "which": " data/model "})
    turn_in_run(fn, {"topic": "x", "which": None})
    assert [c[2] for c in client.calls] == ["data/model", "own/model"]


def test_instructions_for_a_team_lead_are_the_filled_instructions_then_the_persona():
    text = agent.instructions(config(persona={"role": "Announce", "goal": "Pass it on", "backstory": ""}), loader(), title="Lead")
    assert text({"topic": "bees"}) == "Write about bees.\n\nRole: Announce\nGoal: Pass it on"
    assert agent.instructions(config(instructions=None), loader(), title="Lead")({}) == ""
    lone = agent.instructions(config(instructions=None, persona={"role": "Announce", "goal": "", "backstory": ""}), loader(), title="Lead")
    assert lone({}) == "Role: Announce"


def test_the_registry_builds_agent_steps():
    assert HANDLERS["agent"] is agent.build
    node = {"kind": "agent", "id": "n_x", "name": "x", "title": "X", "category": "llm", "guard": True, "agent": config()}
    client = recording()
    turn_in_run(agent.build(node, loader()), {"topic": "a"}, node_id="n_x", title="X")
    assert client.calls[0][1] == "X"


# --- activities as tools ---------------------------------------------------------------------------------------------


def test_an_activity_tool_calls_the_activity_on_the_run_state_and_answers_its_outputs(monkeypatch):
    from mbse_runtime import compose

    called: list[Any] = []

    async def call(activity, state, *, args=None, max_depth=0, recursive=False, as_tool=False):
        called.append((activity(), dict(state), args, max_depth, recursive, as_tool))
        return {}, {"verdict": "ok", "score": 3}

    monkeypatch.setattr(compose, "call", call)
    entry = {
        "kind": "activity",
        "name": "review",
        "activity": "act_review",
        "description": "Reviews.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}, "level": {"type": "integer", "default": 2}},
            "required": ["code"],
        },
        "inputs": ["code", "level"],
        "outputs": ["verdict"],
        "max_depth": 3,
        "recursive": True,
    }
    load = loader(activities={"act_review": "<the Review activity>"})
    one = toolset.activity_tool(entry, load)
    both = toolset.activity_tool({**entry, "outputs": ["verdict", "score"], "max_depth": 0, "recursive": False}, load)
    assert (one.name, one.description, one.parameters) == ("review", "Reviews.", entry["parameters"])

    async def go():
        with in_run({"topic": "t"}):
            return [await one.ainvoke({"code": "x"}), await both.ainvoke({"code": "y", "level": 5})]

    assert run(go()) == ["ok", '{"verdict": "ok", "score": 3}']
    assert called == [
        ("<the Review activity>", {"topic": "t"}, {"code": "x", "level": 2}, 3, True, True),
        ("<the Review activity>", {"topic": "t"}, {"code": "y", "level": 5}, 0, False, True),
    ]
    with pytest.raises(Exception, match="'code' is a required property"):
        run(one.ainvoke({}))


# --- structured answers as JSON Schema -----------------------------------------------------------------------


NESTED = {
    "type": "object",
    "properties": {
        "packet": {"$ref": "#/$defs/Packet"},
        "packets": {"type": "array", "items": {"$ref": "#/$defs/Packet"}, "default": []},
        "ratio": {"type": "number", "default": 1},
        "maybe": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "anything": {},
    },
    "$defs": {
        "Packet": {
            "type": "object",
            "properties": {"altitude": {"type": "number", "default": 120}, "label": {"type": "string", "default": "x"}},
        }
    },
}


def test_fields_take_defaults_and_the_empty_value_of_their_type():
    assert answers.fields(NESTED) == {
        "packet": {"altitude": 120.0, "label": "x"},
        "packets": [],
        "ratio": 1.0,
        "maybe": None,
        "anything": None,
    }
    fields = answers.fields(NESTED)
    fields["packets"].append(1)
    assert answers.fields(NESTED)["packets"] == []  # copied
    assert answers.first_is_text(SCHEMA) and not answers.first_is_text(NESTED) and not answers.first_is_text({})


def test_an_answer_is_checked_filled_and_cut_to_the_schema():
    import jsonschema

    assert answers.answer(NESTED, {"packets": [{"altitude": 3}], "extra": 1}) == {
        "packet": {"altitude": 120.0, "label": "x"},
        "packets": [{"altitude": 3, "label": "x"}],
        "ratio": 1.0,
        "maybe": None,
        "anything": None,
    }
    with pytest.raises(jsonschema.ValidationError):
        answers.answer(NESTED, {"ratio": "3"})  # no coercion
    with pytest.raises(jsonschema.ValidationError):
        answers.answer(NESTED, ["x"])


def test_the_echo_and_the_scripted_client_answer_from_the_schema():
    from mbse_runtime.llm import call_llm_structured

    current().offline.configure(OfflineData.of({"answers": {"n_judge": ["burning", '{"score": 2}']}}))
    current().llm.set_client(ScriptedClient(current().offline))

    async def go():
        return [
            await call_llm_structured("Judge", "Judge.", None, SCHEMA, node_id="n_judge"),
            await call_llm_structured("Judge", "Judge.", None, SCHEMA, node_id="n_judge"),
            await call_llm_structured("Other", "Echo.", None, NESTED, node_id="n_other"),
        ]

    first, second, echoed = run(go())
    assert first == {"title": "burning", "tags": [], "score": 0, "lost": ""}
    assert second == {"title": "", "tags": [], "score": 2, "lost": ""}
    assert echoed == {"packet": {"altitude": 120.0, "label": "x"}, "packets": [], "ratio": 1.0, "maybe": None, "anything": None}


# --- the tables by node id ------------------------------------------------------------------------------------


def agent_node(node_id, title, **cfg):
    return {"kind": "agent", "id": node_id, "name": node_id, "title": title, "category": "llm", "guard": True, "agent": config(**cfg)}


def test_llm_tables_key_agents_tools_and_servers_by_id():
    team = {
        "kind": "team",
        "id": "n_lead",
        "title": "Lead",
        "lead": config(model="lead/m"),
        "workers": [
            {"kind": "agent", "id": "n_w", "title": "Worker", "agent": config(model="w/m")},
            {"kind": "call", "id": "n_c", "title": "Call"},
            {
                "kind": "team",
                "id": "n_inner",
                "title": "Inner",
                "lead": config(model="in/m"),
                "workers": [
                    {
                        "kind": "agent",
                        "id": "n_iw",
                        "title": "Inner worker",
                        "agent": config(tools=[{"kind": "capability", "id": "cap_git"}]),
                    }
                ],
            },
        ],
    }
    model = {
        "default_model": "d/m",
        "capabilities": [
            {"id": "cap_git", "approval": {"mode": "unknown", "allow": ["git status*"], "memory_key": "allowed"}, "fails_step": True},
            {"id": "cap_free", "approval": None},
        ],
        "mcp": {"exec": {"transport": "stdio", "approval": {"mode": "always", "allow": [], "memory_key": None}}},
        "activities": [
            {
                "keys": [{"name": "allowed", "reducer": "append"}],
                "nodes": [
                    agent_node("n_a", "Twin", model="a/m", fallbacks={"models": ["f/1"], "on": ["rate-limit"]}),
                    agent_node("n_b", "Twin"),
                    team,
                ],
            }
        ],
    }
    assert llm_tables(model) == {
        "default_model": "d/m",
        "titles": {"n_a": "Twin", "n_b": "Twin", "n_lead": "Lead", "n_w": "Worker", "n_inner": "Inner", "n_iw": "Inner worker"},
        "agent_models": {"n_a": "a/m", "n_inner": "in/m", "n_lead": "lead/m", "n_w": "w/m"},
        "fallbacks": {"n_a": (("f/1",), ("rate-limit",))},
        "tool_approvals": {"cap_git": ("unknown", ("git status*",), "allowed")},
        "server_approvals": {"exec": ("always", (), "")},
        "failing_tools": ("cap_git",),
        "memory_keys": {"allowed": True},
    }
    assert llm_tables({**model, "default_model": None}) is None
    assert _askers(model) == ("n_iw",)  # a nested team's worker whose tool asks


def test_two_agents_with_one_title_keep_their_own_models_and_answers():
    client = recording()
    current().llm.configure(titles={"n_a": "Twin", "n_b": "Twin"}, agent_models={"n_a": "a/model"})
    turn_in_run(step(config(), node_id="n_a", title="Twin"), {"topic": "x"}, node_id="n_a")
    turn_in_run(step(config(), node_id="n_b", title="Twin"), {"topic": "x"}, node_id="n_b")
    assert [c[2] for c in client.calls] == ["a/model", "openai/gpt-4o-mini"]

    current().offline.configure(OfflineData.of({"answers": {"n_a": ["from a"], "n_b": ["from b"]}, "agents": {"Twin": "n_a"}}))
    current().llm.set_client(ScriptedClient(current().offline))
    first = turn_in_run(step(config(), node_id="n_a", title="Twin"), {"topic": "x"}, node_id="n_a")[0]
    second = turn_in_run(step(config(), node_id="n_b", title="Twin"), {"topic": "x"}, node_id="n_b")[0]
    assert (first, second) == ({"answer": "from a"}, {"answer": "from b"})


def test_mbse_toml_names_agents_by_title_and_warns_when_a_title_is_shared(tmp_path, caplog):
    real_settings()
    path = tmp_path / "mbse.toml"
    path.write_text('[models.agents]\n"Twin" = "toml/model"\n[models.fallbacks]\n"Solo" = ["toml/fallback"]\n', encoding="utf-8")
    current().settings.reload(str(path))
    layer = current().llm
    layer.configure(default_model="d/m", titles={"n_a": "Twin", "n_b": "Twin", "n_s": "Solo"}, agent_models={"n_s": "own/s"})
    with caplog.at_level(logging.WARNING, logger="mbse_runtime.llm"):
        layer.read_settings()
    assert "'Twin', a title 2 agents share (n_a, n_b)" in caplog.text
    assert [layer.model_chain(a) for a in ("n_a", "n_b", "n_s")] == [["toml/model"], ["toml/model"], ["own/s", "toml/fallback"]]
    assert layer.model_chain("Twin") == ["toml/model"]  # generated code still asks by title


def test_the_gate_and_failing_tools_go_by_the_capability_id(monkeypatch):
    from mbse_runtime.llm import call_llm_with_tools

    current().llm.configure(tool_approvals={"cap_rm": ("always", (), "")}, failing_tools=("cap_boom",))
    asked: list[Any] = []

    async def ask(**kwargs):
        asked.append(kwargs["question"])
        return "deny"

    monkeypatch.setattr(current().approvals, "ask", ask)
    rm = tool_spec("rm", mbse_tool="cap_rm")
    free_rm = tool_spec("rm2")  # its name is not the rule's key
    boom = tool_spec("boom", RuntimeError("bang"), mbse_tool="cap_boom")
    client = Recorder(tool_turns=[("rm", {"path": "/"}), ("rm2", {}), ("boom", {})])
    current().llm.set_client(client)

    async def go():
        with in_run({}):
            await call_llm_with_tools("Cleaner", "Clean.", None, [rm, free_rm, boom], node_id="n_c")

    with pytest.raises(RuntimeError, match="bang"):
        run(go())
    assert asked == ["Cleaner wants to call rm path=/. Allow once, allow always or deny?"]
    tool_results = [m["content"] for m in client.calls[2][4] if m["role"] == "tool"]
    assert tool_results == ["Tool 'rm': the call was denied by a person.", "ok"]


# --- an agent's server resources offline ------------------------------------------------------------------------------


def test_an_agents_server_resources_answer_from_offline_json_in_context_order(events):
    """The dry-run path of an agent reading its workspace files: each resource gives its node's answer, in context order."""
    client = recording()
    current().offline.configure(
        OfflineData.of(
            {
                "answers": {"r_soul": ["I am the agent."], "r_user": ["Ann, who likes bees."]},
                "servers": {"workspace": {"resources": [["workspace://SOUL.md", "r_soul"], ["workspace://USER.md", "r_user"]]}},
            }
        )
    )
    workspace = [
        {"kind": "resource", "role": "system", "source": {"server": "workspace"}, "uri": f"workspace://{f}.md"}
        for f in ("SOUL", "USER", "TOOLS")
    ]
    turn_in_run(step(config(context=[*workspace, {"kind": "instructions", "role": "system"}])), {"topic": "bees"})
    assert client.calls[0][3] == (
        "# Resource workspace://SOUL.md\nI am the agent.\n\n# Resource workspace://USER.md\n"
        "Ann, who likes bees.\n\n# Resource workspace://TOOLS.md\n[read workspace://TOOLS.md]\n\n"
        "Write about bees."
    )  # a resource without answers reads the stub
    assert [e["node"] for e in events if e["type"] == "answered"] == ["r_soul", "r_user"]


# --- the golden committer's agents -------------------------------------------------------------------------------------


def golden_node(name):
    model = json.loads((GOLDEN_PACKAGE / "model.json").read_text(encoding="utf-8"))
    (activity,) = model["activities"]
    node = next(n for n in activity["nodes"] if n["name"] == name)
    keys = table(Key(k["name"], k["default"], reducer=k["reducer"]) for k in activity["keys"])
    texts = {
        p: (GOLDEN_PACKAGE / p).read_text(encoding="utf-8")
        for p in (f"prompts/main/{n}.md" for n in ("milestone_matcher", "warn_about_open_items", "commit_writer"))
    }
    load = LoadContext(
        package="milestone_committer", root=".", model=model, activity=activity, keys=keys, code=Provider(), prompts=texts.__getitem__
    )
    return node, load


COMMITTER_STATE = {
    "changed_files": [" M TODO.md"],
    "diff_summary": " TODO.md | 2 +-",
    "repo_root": ".",
    "todo_content": "## Milestone Two",
    "milestone": "Milestone Two",
    "done_items": ["Design note"],
    "open_items": ["Prototype"],
    "warning": "",
    "commit_message": "",
    "approval": "",
    "commit_sha": "",
}


def test_the_golden_committers_agents_ask_with_their_filled_prompts_and_their_data_keys():
    asked = {}
    for name in ("milestone_matcher", "warn_about_open_items", "commit_writer"):
        node, load = golden_node(name)
        client = recording()
        update, output = turn_in_run(HANDLERS["agent"](node, load), COMMITTER_STATE, node_id=node["id"], title=node["title"])
        ((kind, agent_name, _, system, messages, *rest),) = client.calls
        data = json.loads(messages[0]["content"].removeprefix("Data store:\n"))
        asked[name] = (kind, agent_name, system, list(data), update, output, rest[0] if kind == "structured" else None)
    kind, title, system, data, update, output, fields = asked["milestone_matcher"]
    assert (kind, title, fields) == ("structured", "Milestone matcher", {"milestone": "", "done_items": [], "open_items": []})
    assert system == (GOLDEN_PACKAGE / "prompts" / "main" / "milestone_matcher.md").read_text(encoding="utf-8")  # no placeholders
    assert data == ["changed_files", "diff_summary", "todo_content"]
    assert update == {"milestone": "milestone of Milestone matcher", "done_items": [], "open_items": []}
    assert output == "milestone of Milestone matcher"  # the first field
    kind, title, system, data, update, output, _ = asked["warn_about_open_items"]
    assert (kind, title, data) == ("complete", "Warn about open items", ["milestone", "done_items", "open_items"])
    assert system.startswith("The changes are for Milestone Two, but these of its items are still open: ['Prototype']. ")
    assert update == {"warning": "answer of Warn about open items"}
    kind, title, system, data, update, output, _ = asked["commit_writer"]
    assert (kind, title, data) == ("complete", "Commit writer", ["diff_summary", "milestone", "done_items"])
    assert system.startswith(
        "Write a git commit message for Milestone Two. The changes complete: ['Design note'].\nDiff summary:\n TODO.md | 2 +-\n\nFormat: "
    )
    assert update == {"commit_message": "answer of Commit writer"}


def test_the_golden_committer_runs_its_dry_run_answers_by_node_id():
    """offline.json's answers are found by the agent's id."""
    for name, expected in (
        (
            "milestone_matcher",
            {"milestone": "Milestone Two: Data Store redesign", "done_items": ["Design note", "Paper prototype"], "open_items": []},
        ),
        ("commit_writer", {"commit_message": "Milestone Two: Data Store redesign - design note and paper prototype"}),
    ):
        node, load = golden_node(name)
        current().offline.configure(OfflineData.read(str(GOLDEN_PACKAGE / "offline.json")))
        current().llm.set_client(ScriptedClient(current().offline))
        assert turn_in_run(HANDLERS["agent"](node, load), COMMITTER_STATE, node_id=node["id"], title=node["title"])[0] == expected
