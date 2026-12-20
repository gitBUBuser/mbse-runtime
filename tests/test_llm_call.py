# SPDX-License-Identifier: Apache-2.0
"""The `llm_call` step (`handlers/llm_call.py`): messages from data, the options it sends, the model it picks, the
outputs it writes and what it reports; the live request it makes, which for the same content is the request an agent's
turn makes (LiteLLM mocked).

Each call runs as the only step of an activity ("Main", step `ask`, node id `n_ask`) on the test's runtime; the
conftest checks every event against events.schema.json.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
import types
from pathlib import Path
from typing import Any

import litellm
import pytest
from core_support import undescribed
from llm_support import clean, in_run, message, with_settings

from mbse_runtime import Runtime, RuntimeConfig, llm, scheduler
from mbse_runtime.context import runtime as current
from mbse_runtime.errors import LlmError
from mbse_runtime.graph import Activity, Node
from mbse_runtime.handlers import HANDLERS, LoadContext
from mbse_runtime.ir.load import IrError, llm_tables
from mbse_runtime.keys import Key, table
from mbse_runtime.llm import schema as answers
from mbse_runtime.llm.protocol import in_flight

KEYS = table(
    [
        Key("messages", [], reducer="append"),
        Key("model", None),
        Key("reply", None),
        Key("text", None),
        Key("calls", None),
        Key("stop", None),
        Key("fields", None),
        Key("usage", None),
        Key("used", None),
        Key("reasoning", None),
    ]
)
ASK = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Name a bee."}]
ALL = [("reply", "reply"), ("text", "text"), ("calls", "tool_calls"), ("stop", "stop_reason"), ("usage", "usage"), ("used", "model_used")]


@pytest.fixture(autouse=True)
def events(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    return clean(monkeypatch)


def key(name: str) -> dict[str, Any]:
    return {"kind": "key", "key": name}


def lit(value: Any) -> dict[str, Any]:
    return {"kind": "lit", "value": value}


def llm_call(results: list[tuple[str, str]] = ALL, **fields: Any) -> dict[str, Any]:
    return {
        "kind": "llm_call",
        "id": "n_ask",
        "name": "ask",
        "title": "Ask",
        "category": "llm",
        "guard": True,
        "messages": key("messages"),
        "results": [{"key": k, "param": p} for k, p in results],
        **fields,
    }


def loader() -> LoadContext:
    return LoadContext(package="p", root=".", model={"capabilities": [], "blocks": [], "mcp": {}}, activity={}, keys=KEYS)


def play(node: dict[str, Any], messages: list[Any] | None = None, **inputs: Any) -> dict[str, Any]:
    fn = HANDLERS["llm_call"](node, loader())
    act = Activity("Main", KEYS, [Node("ask", fn, title="Ask", kind="llm", id="n_ask")], entries=("ask",))
    return asyncio.run(scheduler.run_activity(current(), act, {"messages": ASK if messages is None else messages, **inputs}))


class Recording:
    """The model: the given replies in turn (the last one again), each call's arguments and options kept."""

    def __init__(self, *replies: llm.Reply | Exception) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self, node: Any, model: Any, system: Any, messages: Any, tools: Any = None, *, prompt: Any = None, node_id: str = ""
    ):
        self.calls.append(
            {"node": node, "model": model, "system": system, "messages": messages, "tools": tools, "id": node_id, "call": in_flight()}
        )
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def complete_structured(
        self, node: Any, model: Any, system: Any, messages: Any, schema: Any, *, prompt: Any = None, node_id: str = ""
    ):
        self.calls.append({"node": node, "model": model, "schema": schema, "id": node_id, "call": in_flight()})
        return {name: f"{name}!" if isinstance(value, str) else value for name, value in answers.fields(schema).items()}


# --- outputs and events ----------------------------------------------------------------------------------------------


def test_a_call_writes_its_outputs_and_reports_its_reply(events: list[dict[str, Any]]):
    client = Recording(llm.Reply("A bumblebee.", usage=llm.Usage(12, 3, 2, 0.5)))
    current().llm.set_client(client)
    messages = [
        {"role": "system", "parts": [{"kind": "text", "text": "Be brief.", "source": "instructions"}]},
        {"role": "user", "parts": [{"kind": "text", "text": "Name a bee."}, {"kind": "text", "text": ""}]},
    ]
    final = play(llm_call([*ALL, ("messages", "reply")]), messages)
    assert final["reply"] == {"role": "assistant", "parts": [{"kind": "text", "text": "A bumblebee."}]}
    assert (final["text"], final["calls"], final["stop"], final["used"]) == ("A bumblebee.", [], "end", "openai/gpt-4o-mini")
    assert final["usage"] == {"input_tokens": 12, "output_tokens": 3, "cached_tokens": 2, "cost": 0.5}
    assert final["messages"][-1] == final["reply"]  # an append key gets one item
    (call,) = client.calls
    assert (call["node"], call["id"], call["system"], call["tools"]) == ("Ask", "n_ask", "Be brief.", None)
    assert call["messages"] == [{"role": "user", "content": "Name a bee."}]
    (usage,) = [e for e in events if e["type"] == "llm_usage"]
    assert (usage["node"], usage["step"], usage["model"], "frame" in usage) == ("n_ask", "Ask", "openai/gpt-4o-mini", False)
    assert usage["context"] == [
        {"role": "system", "source": "instructions", "text": "Be brief."},
        {"role": "user", "text": "Name a bee."},
    ]
    (ended,) = [e for e in events if e["type"] == "node_finished"]
    assert (ended["text"], ended["tool_calls"], ended["stop_reason"], ended["keys"]) == (
        "A bumblebee.",
        [],
        "end",
        ["calls", "messages", "reply", "stop", "text", "usage", "used"],
    )


def test_a_reply_with_tool_calls_continues_the_conversation(events: list[dict[str, Any]]):
    asked = llm.Reply("", [llm.ToolCall("c1", "search", {"q": "bees"})], stop_reason="tool_calls")
    client = Recording(asked)
    current().llm.set_client(client)
    history = [
        *ASK,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "count", "arguments": "{}"}}],
        },
    ]
    history.append({"role": "tool", "tool_call_id": "c0", "content": "3"})
    final = play(llm_call(), history)
    assert final["calls"] == [{"id": "c1", "name": "search", "args": {"q": "bees"}}]
    assert final["reply"]["tool_calls"] == final["calls"] and final["stop"] == "tool_calls"
    sent = client.calls[0]["messages"]
    assert sent[1:] == [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "count", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c0", "content": "3"},
    ]
    (usage,) = [e for e in events if e["type"] == "llm_usage"]
    assert usage["context"][-2:] == [{"role": "assistant", "text": "(calls count)"}, {"role": "tool", "text": "3"}]
    assert [e["tool_calls"] for e in events if e["type"] == "node_finished"] == [["search"]]


@pytest.mark.parametrize(
    "reply, stop",
    [
        (llm.Reply("x", stop_reason="stop"), "end"),
        (llm.Reply("x", stop_reason="end_turn"), "end"),
        (llm.Reply("x", stop_reason="length"), "max_tokens"),
        (llm.Reply("x", stop_reason="max_tokens"), "max_tokens"),
        (llm.Reply("", [llm.ToolCall("c", "t", {})], stop_reason="tool_calls"), "tool_calls"),
    ],
)
def test_the_stop_reason_is_end_tool_calls_or_max_tokens(reply: llm.Reply, stop: str):
    current().llm.set_client(Recording(reply))
    assert play(llm_call())["stop"] == stop


def test_a_structured_call_gives_its_fields_as_structured_and_as_text(events: list[dict[str, Any]]):
    client = Recording(llm.Reply("unused"))
    current().llm.set_client(client)
    schema = {"type": "object", "properties": {"name": {"type": "string", "default": ""}, "legs": {"type": "integer", "default": 6}}}
    node = llm_call([("fields", "structured"), ("text", "text"), ("reply", "reply"), ("stop", "stop_reason"), ("calls", "tool_calls")])
    final = play({**node, "response_format": {"schema": schema}, "strict": lit(True)})
    assert final["fields"] == {"name": "name!", "legs": 6}
    assert final["text"] == '{"name": "name!", "legs": 6}'
    assert final["reply"] == {"role": "assistant", "parts": [{"kind": "text", "text": final["text"]}]}
    assert (final["stop"], final["calls"]) == ("end", [])
    assert client.calls[0]["schema"] == schema and client.calls[0]["call"].strict is True
    (ended,) = [e for e in events if e["type"] == "node_finished"]
    assert (ended["fields"], ended["stop_reason"], "text" in ended) == ({"name": "name!", "legs": 6}, "end", False)


def test_a_result_path_writes_one_field_of_an_output_and_a_field_it_lacks_fails_the_step():
    current().llm.set_client(Recording(llm.Reply("unused")))
    schema = {"type": "object", "properties": {"name": {"type": "string", "default": ""}, "legs": {"type": "integer", "default": 6}}}
    node = {**llm_call(), "response_format": {"schema": schema}}
    node["results"] = [{"key": "text", "param": "structured", "path": ["name"]}, {"key": "fields", "param": "structured"}]
    assert {name: play(node)[name] for name in ("text", "fields")} == {"text": "name!", "fields": {"name": "name!", "legs": 6}}
    node["results"] = [{"key": "text", "param": "structured", "path": ["name", 0, "x"]}]
    with pytest.raises(
        ValueError, match=r"Ask: result 'text' reads structured\['name'\]\[0\]\['x'\], which the step's output does not have"
    ):
        play(node)


def test_bad_messages_and_options_fail_the_step_and_name_it():
    current().llm.set_client(Recording(llm.Reply("x")))
    with pytest.raises(ValueError, match=r"Ask: messages\[0\]: the role is one of"):
        play(llm_call(), [{"role": "robot", "content": "hi"}])
    with pytest.raises(ValueError, match=r"Ask: messages\[0\]: a message has parts or content, not both"):
        play(llm_call(), [{"role": "user", "content": "hi", "parts": [{"kind": "text", "text": "hi"}]}])
    with pytest.raises(ValueError, match=r"Ask: messages\[2\]: a tool message needs the tool_call_id"):
        play(llm_call(), [*ASK, {"role": "tool", "content": "3"}])
    with pytest.raises(ValueError, match=r"Ask: messages\[0\]\.parts\[0\]: only text parts are supported"):
        play(llm_call(), [{"role": "user", "parts": [{"kind": "image", "text": ""}]}])
    with pytest.raises(ValueError, match="Ask: messages holds no message besides the system's"):
        play(llm_call(), ASK[:1])
    with pytest.raises(ValueError, match=r"Ask: max_tokens must be a whole number of 1 or more \(got 0\)"):
        play({**llm_call(), "max_tokens": lit(0)})
    with pytest.raises(IrError, match="Ask: a call with tools has no response_format"):
        play({**llm_call(), "tools": key("calls"), "response_format": {"schema": {"type": "object", "properties": {}}}})
    with pytest.raises(IrError, match="Ask: tool_choice and parallel_tool_calls need tools"):
        play({**llm_call(), "tool_choice": lit("auto")})
    with pytest.raises(IrError, match="Ask: writes the key 'text' twice"):
        play(llm_call([("text", "text"), ("text", "reply")]))
    with pytest.raises(IrError, match="Ask: fallback_models is a constant list"):
        play({**llm_call(), "fallback_models": key("calls")})


# --- the model ---------------------------------------------------------------------------------------------------------


def model_json(**fields: Any) -> dict[str, Any]:
    """A model whose only step is the call: what `llm_tables` reads."""
    return {"default_model": None, "capabilities": [], "mcp": {}, "activities": [{"keys": [], "nodes": [{**llm_call(), **fields}]}]}


@pytest.mark.parametrize(
    "fields, toml, data, chosen",
    [
        ({}, {}, None, "openai/gpt-4o-mini"),
        ({"model": lit("own-model")}, {}, None, "own-model"),
        ({"model": lit("own-model")}, {"models.agents.Ask": "toml-model"}, None, "toml-model"),
        ({"model": key("model")}, {"models.agents.Ask": "toml-model"}, "data-model", "data-model"),
        ({"model": key("model")}, {"models.agents.Ask": "toml-model"}, "", "toml-model"),
    ],
)
def test_the_model_is_from_data_then_mbse_toml_then_the_steps_own_then_the_default(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any], toml: dict[str, Any], data: Any, chosen: str
):
    with_settings(monkeypatch, toml)
    current().llm.configure(**(llm_tables(model_json(**fields)) or {}))
    current().llm.set_client(Recording(llm.Reply("x")))
    assert play(llm_call(**fields), model=data)["used"] == chosen


def test_fallback_models_are_tried_in_turn_and_count_as_one_call(events: list[dict[str, Any]]):
    fields: dict[str, Any] = {"model": lit("first"), "fallback_models": lit(["second"])}
    tables = llm_tables(model_json(**fields)) or {}
    assert tables["fallbacks"] == {"n_ask": (("second",), ("rate-limit", "overloaded", "server-error", "timeout"))}
    current().llm.configure(**tables)
    client = Recording(TimeoutError("slow"), llm.Reply("from the second"))
    current().llm.set_client(client)
    final = play(llm_call(**fields))
    assert (final["text"], final["used"]) == ("from the second", "second")
    assert [c["model"] for c in client.calls] == ["first", "second"]
    (usage,) = [e for e in events if e["type"] == "llm_usage"]
    assert (usage["calls"], usage["model"]) == (1, "second")


def test_the_options_reach_the_client_as_the_call_in_flight():
    client = Recording(llm.Reply("x"))
    current().llm.set_client(client)
    options = {
        "temperature": lit(0.2),
        "max_tokens": lit(50),
        "timeout": lit(9),
        "reasoning_effort": lit("low"),
        "provider_options": lit({"seed": 1}),
    }
    play({**llm_call(), **options})
    call = client.calls[0]["call"]
    assert (call.temperature, call.max_tokens, call.timeout, call.reasoning_effort, call.provider_options) == (
        0.2,
        50,
        9,
        "low",
        {"seed": 1},
    )
    assert (call.tool_choice, call.parallel_tool_calls, call.strict, call.system_cache) == (None, None, None, None)


# --- the live request (litellm.acompletion mocked) ---------------------------------------------------------------------


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Live mode with LiteLLM mocked: the arguments of every call; each answers "ok"."""
    monkeypatch.setenv("MBSE_LLM", "live")
    current().llm.set_client(None)
    monkeypatch.setattr(litellm, "completion_cost", lambda **kwargs: 0.0)
    calls: list[dict[str, Any]] = []

    async def acompletion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return message("ok", finish="length")

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    return calls


def test_live_options_are_sent_only_when_set_and_provider_options_win(sent: list[dict[str, Any]]):
    play(llm_call())
    play(
        {
            **llm_call(),
            "temperature": lit(0.2),
            "reasoning_effort": lit("low"),
            "max_tokens": lit(50),
            "timeout": lit(9.5),
            "provider_options": lit({"temperature": 1, "seed": 7}),
        }
    )
    plain, tuned = sent
    assert {k: v for k, v in plain.items() if k != "messages"} == {"model": "openai/gpt-4o-mini", "max_tokens": 16000, "timeout": 120.0}
    assert {k: v for k, v in tuned.items() if k != "messages"} == {
        "model": "openai/gpt-4o-mini",
        "max_tokens": 50,
        "timeout": 9.5,
        "temperature": 1,
        "reasoning_effort": "low",
        "seed": 7,
    }


def test_live_an_llm_call_sends_what_an_agent_turn_sends_for_the_same_content(sent: list[dict[str, Any]]):
    async def agent_turn() -> str:
        with in_run(node_id="n_ask", title="Ask"):
            return await llm.call_llm("Ask", "Be brief.\n\nRole: Bee", {"k": 1}, "Name a bee.", "Thanks.")

    asyncio.run(agent_turn())
    data = 'Data store:\n{\n  "k": 1\n}'
    messages = [
        {
            "role": "system",
            "parts": [
                {"kind": "text", "text": "Be brief.", "source": "instructions"},
                {"kind": "text", "text": "Role: Bee", "source": "persona"},
            ],
        },
        {
            "role": "user",
            "parts": [
                {"kind": "text", "text": "Name a bee."},
                {"kind": "text", "text": data},
                {"kind": "text", "text": ""},
                {"kind": "text", "text": "Thanks."},
            ],
        },
    ]
    final = play(llm_call([("stop", "stop_reason")]), messages)
    agent, call = sent
    assert call == agent  # byte for byte: model, messages, max_tokens, timeout
    assert final["stop"] == "max_tokens"  # an answer cut at its output tokens is an answer


def test_live_cache_markers_send_text_blocks_that_read_the_same(sent: list[dict[str, Any]]):
    messages = [
        {"role": "system", "parts": [{"kind": "text", "text": "Be brief.", "cache_control": "ephemeral"}]},
        {
            "role": "user",
            "parts": [{"kind": "text", "text": "Long context.", "cache_control": "ephemeral"}, {"kind": "text", "text": "Name a bee."}],
        },
    ]
    play(llm_call(), messages)
    system, user = sent[0]["messages"]
    assert system == {"role": "system", "content": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}]}
    assert user["content"] == [
        {"type": "text", "text": "Long context.\n\n", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "Name a bee."},
    ]
    assert "".join(block["text"] for block in user["content"]) == "Long context.\n\nName a bee."


def test_live_a_refusal_fails_the_step(monkeypatch: pytest.MonkeyPatch, sent: list[dict[str, Any]]):
    refused = types.SimpleNamespace(content="", tool_calls=None, refusal="I cannot.")
    response = types.SimpleNamespace(choices=[types.SimpleNamespace(message=refused, finish_reason="stop")], usage=None)

    async def acompletion(**kwargs: Any) -> Any:
        return response

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    with pytest.raises(LlmError, match="Ask: openai/gpt-4o-mini refused to answer"):
        play(llm_call())


# --- a hand-written model.json in a scripted dry run -------------------------------------------------------------------


def test_a_model_lists_its_tools_asks_calls_the_tool_and_answers_in_a_scripted_dry_run(monkeypatch: pytest.MonkeyPatch):
    """`fixtures/ir/tool_calls`: list_tools -> llm_call -> call_tool -> llm_call, through the loader, with the dry run's
    answers: the first call's `!calls ... => answer` line asks for the tool, the second call gets the answer."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent / "fixtures" / "ir" / "tool_calls"))
    try:
        manifest = importlib.import_module("mbse_runtime.ir.load").load("tool_calls", scripted=True)
        rt = Runtime(RuntimeConfig(environ={}, code="scripted"))
        seen: list[dict[str, Any]] = []
        rt.events.add_sink(seen.append)
        final = asyncio.run(rt.run_program(manifest))["Main"]
    finally:
        for name in [m for m in sys.modules if m == "tool_calls" or m.startswith("tool_calls.")]:
            del sys.modules[name]
    call = {"id": "scripted:1:0", "name": "search", "args": {"q": "bees"}}
    assert final["calls"] == [call]
    assert (final["found"], final["answer"]) == ("2 hits: honey bee, mason bee", "Honey bees and mason bees.")
    assert final["messages"][2:] == [
        {"role": "assistant", "parts": [{"kind": "text", "text": ""}], "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "scripted:1:0", "parts": [{"kind": "text", "text": "2 hits: honey bee, mason bee"}]},
        {"role": "assistant", "parts": [{"kind": "text", "text": "Honey bees and mason bees."}]},
    ]
    ended = {e["node"]: e for e in seen if e["type"] == "node_finished"}
    assert ended["n_list"]["tools"] == ["search"]
    assert (ended["n_ask"]["tool_calls"], ended["n_ask"]["stop_reason"]) == (["search"], "tool_calls")
    assert (ended["n_run"]["tool"], ended["n_run"]["result"], ended["n_run"]["approval"]) == ("search", final["found"], "free")
    assert (ended["n_answer"]["text"], ended["n_answer"]["stop_reason"]) == (final["answer"], "end")
    assert [(e["node"], e["step"], "frame" in e) for e in seen if e["type"] == "llm_usage"] == [
        ("n_ask", "Ask", False),
        ("n_answer", "Answer", False),
    ]
    assert [problem for event in seen for problem in undescribed(event)] == []


def test_a_call_reports_its_messages_options_and_what_the_model_answered(events: list[dict[str, Any]]):
    current().llm.set_client(Recording(llm.Reply("Bombus")))
    fn = HANDLERS["llm_call"](llm_call(temperature=lit(0.2)), loader())
    act = Activity("Main", KEYS, [Node("ask", fn, title="Ask", kind="llm", id="n_ask", effect="read")], entries=("ask",))
    asyncio.run(scheduler.run_activity(current(), act, {"messages": ASK}))
    reported = next(e["io"] for e in events if e["type"] == "node_finished")
    assert reported["effect"] == "read"
    assert [m["role"] for m in reported["inputs"]["messages"]] == ["system", "user"] and reported["inputs"]["options"] == {
        "temperature": 0.2
    }
    assert (
        reported["outputs"]["text"] == "Bombus" and reported["outputs"]["tool_calls"] == [] and reported["outputs"]["stop_reason"] == "end"
    )
