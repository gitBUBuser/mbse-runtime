# SPDX-License-Identifier: Apache-2.0
"""The live client, with `litellm.acompletion` mocked: the call it makes, what it reads back, and how it fails."""

from __future__ import annotations

import asyncio
import os
import types
from typing import Any

import litellm
import pytest
from core_support import main_with
from llm_support import clean, message, real_settings, tool_spec, with_settings

from mbse_runtime import llm
from mbse_runtime.context import runtime as current
from mbse_runtime.errors import LlmError
from mbse_runtime.llm import engine
from mbse_runtime.llm import schema as llm_schema
from mbse_runtime.llm.protocol import LlmCall

OUT = {  # a structured answer is a JSON Schema
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Out",
    "type": "object",
    "properties": {"reply": {"type": "string", "default": ""}, "count": {"type": "integer", "default": 0}},
}


@pytest.fixture(autouse=True)
def _live(monkeypatch):
    collected = clean(monkeypatch)
    monkeypatch.setenv("MBSE_LLM", "live")
    current().llm.set_client(None)
    monkeypatch.setattr(litellm, "completion_cost", lambda **kwargs: 0.0125)
    return collected


class Mock:
    """A stand-in for litellm.acompletion: answers (or raises) in turn, keeps every call's arguments."""

    def __init__(self, monkeypatch, *answers: Any) -> None:
        self.answers = list(answers)
        self.calls: list[dict[str, Any]] = []
        monkeypatch.setattr(litellm, "acompletion", self)

    async def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, BaseException):
            raise answer
        return answer


def run(coro):
    return asyncio.run(coro)


def test_a_plain_call_passes_model_system_and_messages(monkeypatch):
    mock = Mock(monkeypatch, message("Hello"))
    assert run(llm.call_llm("Agent", "Be brief.", {"k": 1}, "hi")) == "Hello"
    (call,) = mock.calls
    assert call["model"] == "openai/gpt-4o-mini"  # the default of an empty default model
    assert call["max_tokens"] == 16000
    assert call["messages"][0] == {"role": "system", "content": "Be brief."}
    assert call["messages"][1]["role"] == "user" and call["messages"][1]["content"].startswith("hi\n\nData store:")
    assert "tools" not in call and "tool_choice" not in call and "fallbacks" not in call


def test_no_system_message_without_instructions(monkeypatch):
    mock = Mock(monkeypatch, message("x"))
    run(llm.call_llm("Agent", "", {}))
    assert [m["role"] for m in mock.calls[0]["messages"]] == ["user"]


@pytest.mark.parametrize(
    "given, sent",
    [
        ("claude-sonnet-5-5", "anthropic/claude-sonnet-5-5"),
        ("openai/gpt-5", "openai/gpt-5"),
        ("gpt-5", "gpt-5"),
    ],
)
def test_model_names_are_read_in_litellm_form(monkeypatch, given, sent):
    mock = Mock(monkeypatch, message("x"))
    current().llm.configure(default_model=given)
    run(llm.call_llm("Agent", "p", {}))
    assert mock.calls[0]["model"] == sent


def test_the_agents_own_model_the_data_binding_and_the_settings(monkeypatch):
    mock = Mock(monkeypatch, message("x"))
    current().llm.configure(default_model="claude-a", agent_models={"Agent": "claude-own"})
    run(llm.call_llm("Agent", "p", {}))
    run(llm.call_llm("Other", "p", {}))
    llm.bind_model("Agent", "openai/from-data")
    run(llm.call_llm("Agent", "p", {}))
    llm.bind_model("Agent", "")
    with_settings(monkeypatch, {"models.agents.Agent": "openai/from-toml", "models.default": "openai/default-toml"})
    run(llm.call_llm("Agent", "p", {}))
    run(llm.call_llm("Other", "p", {}))
    assert [c["model"] for c in mock.calls] == [
        "anthropic/claude-own",
        "anthropic/claude-a",
        "openai/from-data",
        "openai/from-toml",
        "openai/default-toml",
    ]


def test_mbse_default_model_wins_over_the_models_default(monkeypatch):
    seen: list[str] = []

    def setting(name, *, env=None, model=None, parse=str):
        seen.append(name)
        return os.environ[env] if env and os.environ.get(env) else model

    monkeypatch.setattr(current().settings, "setting", setting)
    monkeypatch.setenv("MBSE_DEFAULT_MODEL", "openai/gpt-5")
    mock = Mock(monkeypatch, message("x"))
    current().llm.configure(default_model="claude-a")
    run(llm.call_llm("Agent", "p", {}))
    assert mock.calls[0]["model"] == "openai/gpt-5"
    assert "models.default" in seen


def test_the_agents_extra_options_pass_through_unchanged(monkeypatch):
    mock = Mock(monkeypatch, message("x"))
    current().llm.configure(agent_extra={"Agent": {"temperature": 0.2, "max_tokens": 100, "thinking": {"type": "enabled"}}})
    run(llm.call_llm("Agent", "p", {}))
    run(llm.call_llm("Other", "p", {}))
    assert mock.calls[0]["temperature"] == 0.2 and mock.calls[0]["max_tokens"] == 100
    assert mock.calls[0]["thinking"] == {"type": "enabled"}
    assert "temperature" not in mock.calls[1]


def test_max_tokens_and_timeout_precedence(monkeypatch: pytest.MonkeyPatch):
    mock = Mock(monkeypatch, message("x"))
    run(llm.call_llm("Agent", "p", {}, node_id="n_none"))
    assert (mock.calls[0]["max_tokens"], mock.calls[0]["timeout"]) == (16000, 120.0)
    monkeypatch.setenv("MBSE_LLM_TIMEOUT", "30")
    run(llm.call_llm("Agent", "p", {}, node_id="n_env"))
    assert mock.calls[1]["timeout"] == 30.0  # no timeout of its own: MBSE_LLM_TIMEOUT
    current().llm.configure(
        agent_max_tokens={"n_own": 500, "n_both": 700},
        agent_timeout={"n_own": 9.5, "n_both": 9.5},
        agent_extra={"n_both": {"timeout": 3, "max_tokens": 1}},
    )
    run(llm.call_llm("Agent", "p", {}, node_id="n_own"))
    run(llm.call_llm("Agent", "p", {}, node_id="n_both"))
    assert (mock.calls[2]["max_tokens"], mock.calls[2]["timeout"]) == (500, 9.5)  # the agent's own beats the environment
    assert (mock.calls[3]["max_tokens"], mock.calls[3]["timeout"]) == (1, 3)  # provider options beat both


def test_a_model_call_inside_a_frame_takes_the_acting_steps_options_and_settings_under_its_own(monkeypatch: pytest.MonkeyPatch):
    """Inside an activity that acts as one step the call's own id is the model-call step's: the acting step's provider
    options and settings apply where the step sets none of its own (field by field)."""
    mock = Mock(monkeypatch, message("x"), message('{"reply": "a", "count": 1}'))
    current().llm.configure(
        agent_extra={"n_agent": {"seed": 1, "top_p": 0.5}, "llm_tools": {"seed": 2}},
        agent_max_tokens={"n_agent": 500},
        agent_timeout={"n_agent": 9.5, "llm_tools": 4.0},
        agent_strict={"n_agent": True},
    )
    asked = [{"role": "user", "content": "q"}]
    run(engine.call(current(), LlmCall("Writer", "", "p", asked, node_id="llm_tools", acting_id="n_agent")))
    run(engine.call(current(), LlmCall("Writer", "", "p", asked, schema=OUT, node_id="llm_schema", acting_id="n_agent")))
    plain, structured = mock.calls
    assert (plain["seed"], plain["top_p"], plain["max_tokens"], plain["timeout"]) == (2, 0.5, 500, 4.0)
    assert (structured["seed"], structured["max_tokens"], structured["timeout"]) == (1, 500, 9.5)
    assert structured["response_format"]["json_schema"]["strict"] is True


def test_the_agents_strict_flag_reaches_the_response_format(monkeypatch: pytest.MonkeyPatch):
    mock = Mock(monkeypatch, message('{"reply": "a", "count": 1}'), message('{"reply": "a", "count": 1}'))
    current().llm.configure(agent_strict={"n_s": True})
    run(llm.call_llm_structured("Agent", "p", {}, OUT, node_id="n_s"))
    run(llm.call_llm_structured("Agent", "p", {}, OUT, node_id="n_o"))
    assert mock.calls[0]["response_format"]["json_schema"]["strict"] is True
    assert mock.calls[1]["response_format"]["json_schema"]["strict"] is False
    strict_sent = mock.calls[0]["response_format"]["json_schema"]["schema"]
    assert strict_sent["required"] == ["reply", "count"]
    assert strict_sent["additionalProperties"] is False
    assert all("default" not in field for field in strict_sent["properties"].values())
    assert mock.calls[1]["response_format"]["json_schema"]["schema"]["properties"] == OUT["properties"]  # unchanged without strict


def test_the_strict_shape_reaches_nested_records_and_keeps_names_and_values():
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "default": {"type": "string", "default": ""},  # a field may be called "default"
            "note": {"$ref": "#/$defs/Note"},
            "notes": {"type": "array", "items": {"$ref": "#/$defs/Note"}, "default": []},
            "tags": {"type": "object", "additionalProperties": {"type": "string"}},  # a dict stays as it is
            "level": {"enum": [{"default": 1}], "default": {"default": 1}},
        },
        "$defs": {"Note": {"type": "object", "properties": {"text": {"type": "string", "default": ""}}}},
    }
    shaped = llm_schema.strict(schema)
    assert shaped["required"] == ["default", "note", "notes", "tags", "level"]
    assert shaped["properties"]["default"] == {"type": "string"}
    assert shaped["$defs"]["Note"] == {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    }
    assert shaped["properties"]["tags"] == {"type": "object", "additionalProperties": {"type": "string"}}
    assert shaped["properties"]["level"] == {"enum": [{"default": 1}]}
    assert "default" in schema["properties"]["notes"]  # the original is unchanged


def test_tools_go_out_openai_shaped_and_tool_calls_are_parsed(monkeypatch):
    first = message("", [("call_1", "search", '{"query": "x", "limit": 2}')], usage={"prompt_tokens": 100, "completion_tokens": 20})
    mock = Mock(monkeypatch, first, message("The answer"))
    seen: list = []
    tool = tool_spec("search", "found", seen)
    tool.parameters = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
    assert run(llm.call_llm_with_tools("Agent", "p", {}, [tool])) == "The answer"
    assert mock.calls[0]["tools"] == [
        {"type": "function", "function": {"name": "search", "description": "The search tool", "parameters": tool.parameters}}
    ]
    assert "tool_choice" not in mock.calls[0]
    assert seen == [("search", {"query": "x", "limit": 2})]
    followup = mock.calls[1]["messages"]
    assert followup[-2]["tool_calls"][0]["function"] == {"name": "search", "arguments": '{"query": "x", "limit": 2}'}
    assert followup[-1] == {"role": "tool", "tool_call_id": "call_1", "content": "found"}


def test_unparsable_tool_arguments_are_reported_to_the_model(monkeypatch):
    mock = Mock(monkeypatch, message("", [("c1", "t", "{not json")]), message("recovered"))
    assert run(llm.call_llm_with_tools("Agent", "p", {}, [tool_spec("t")])) == "recovered"
    assert mock.calls[1]["messages"][-1]["content"].startswith("Tool 't': its arguments were not a JSON object")


def test_usage_cached_tokens_and_cost_are_reported_and_emitted(monkeypatch, _live):
    usage = {"prompt_tokens": 120, "completion_tokens": 30, "prompt_tokens_details": types.SimpleNamespace(cached_tokens=80)}
    Mock(monkeypatch, message("a", usage=usage))
    run(llm.call_llm("Agent", "p", {}))
    run(llm.call_llm("Agent", "p", {}))
    events = [e for e in _live if e["type"] == "llm_usage"]
    last = events[-1]
    assert {name: last[name] for name in ("type", "node", "step", "calls", "input_tokens", "output_tokens", "cached_tokens", "cost")} == {
        "type": "llm_usage",
        "node": "Agent",
        "step": "Agent",
        "calls": 2,
        "input_tokens": 240,
        "output_tokens": 60,
        "cached_tokens": 160,
        "cost": 0.025,
    }  # node: the running step's id (none runs here: the agent's name)
    assert last["call"] == {"input_tokens": 120, "output_tokens": 30, "cached_tokens": 80, "cost": 0.0125}  # this call's own
    assert last["model"] and last["context"][0] == {"role": "system", "text": "p"}
    assert list(events[0])[:9] == ["type", "seq", "run_path", "node", "step", "calls", "input_tokens", "output_tokens", "cached_tokens"]


def test_anthropic_cache_read_tokens_count_as_cached(monkeypatch):
    Mock(monkeypatch, message("a", usage={"prompt_tokens": 10, "completion_tokens": 1, "cache_read_input_tokens": 7}))
    result = run(llm.LiteLLMClient().complete("A", "claude-x", "", [{"role": "user", "content": "q"}]))
    assert result.usage.cached_tokens == 7


def test_a_model_without_a_price_costs_nothing(monkeypatch):
    def broken(**kwargs):
        raise ValueError("no price")

    monkeypatch.setattr(litellm, "completion_cost", broken)
    Mock(monkeypatch, message("a"))
    result = run(llm.LiteLLMClient().complete("A", "x/y", "", [{"role": "user", "content": "q"}]))
    assert result.usage.cost == 0.0 and result.usage.input_tokens == 10


@pytest.mark.parametrize("finish", ["content_filter", "refusal"])
def test_a_refusal_or_a_content_filter_stop_is_an_error(monkeypatch, finish):
    Mock(monkeypatch, message("", finish=finish))
    with pytest.raises(LlmError, match="refused"):
        run(llm.call_llm("Agent", "p", {}))


def test_an_openai_refusal_field_is_an_error(monkeypatch):
    response = message("")
    response.choices[0].message.refusal = "I can't help with that"
    Mock(monkeypatch, response)
    with pytest.raises(LlmError):
        run(llm.call_llm_with_tools("Agent", "p", {}, []))


def test_an_anthropic_refusal_stop_reason_is_an_error(monkeypatch):
    response = message("")
    response.choices[0].message.provider_specific_fields = {"stop_reason": "refusal"}
    Mock(monkeypatch, response)
    with pytest.raises(LlmError):
        run(llm.call_llm("Agent", "p", {}))


def test_no_choice_is_an_error(monkeypatch):
    Mock(monkeypatch, types.SimpleNamespace(choices=[], usage=None))
    with pytest.raises(LlmError):
        run(llm.call_llm("Agent", "p", {}))


def test_structured_output_asks_for_the_json_schema_and_validates(monkeypatch, _live):
    mock = Mock(monkeypatch, message('{"reply": "hi", "count": 4}', usage={"prompt_tokens": 50, "completion_tokens": 9}))
    result = run(llm.call_llm_structured("Agent", "Fill in.", {"d": 1}, OUT, "ask", draft="a draft"))
    assert result == {"reply": "hi", "count": 4}
    (call,) = mock.calls
    assert call["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "Out", "schema": {k: v for k, v in OUT.items() if k != "$schema"}, "strict": False},
    }
    assert "tool_choice" not in call and "tools" not in call and "fallbacks" not in call
    assert call["messages"][1]["content"].endswith("Draft answer (structure it into the fields):\na draft")
    usage = [e for e in _live if e["type"] == "llm_usage"]
    assert (usage[0]["input_tokens"], usage[0]["output_tokens"], usage[0]["cost"]) == (50, 9, 0.0125)


def test_a_fenced_json_answer_is_accepted(monkeypatch):
    Mock(monkeypatch, message('```json\n{"reply": "x"}\n```'))
    assert run(llm.call_llm_structured("Agent", "p", {}, OUT)) == {"reply": "x", "count": 0}


@pytest.mark.parametrize("answer", ["", "not json", '{"reply": 5, "count": "many"}', '["x"]', '{"count": "3"}'])
def test_an_unparsable_structured_answer_is_an_error_not_the_defaults(monkeypatch, answer):
    Mock(monkeypatch, message(answer))
    with pytest.raises(LlmError, match="Out"):  # a type mismatch too: no coercion
        run(llm.call_llm_structured("Agent", "p", {}, OUT))


def test_a_structured_answer_fills_missing_fields_and_drops_unknown_ones(monkeypatch):
    Mock(monkeypatch, message('{"count": 2, "extra": true}'))
    assert run(llm.call_llm_structured("Agent", "p", {}, OUT)) == {"reply": "", "count": 2}


def test_a_structured_refusal_is_an_error(monkeypatch):
    Mock(monkeypatch, message("", finish="content_filter"))
    with pytest.raises(LlmError):
        run(llm.call_llm_structured("Agent", "p", {}, OUT))


def test_a_rate_limit_falls_back_to_the_next_model_and_says_so(monkeypatch, capsys):
    error = litellm.RateLimitError("slow down", "anthropic", "claude-a")
    mock = Mock(monkeypatch, error, message("from b"))
    current().llm.configure(default_model="claude-a", fallbacks={"Agent": (("openai/b",), ("rate-limit", "timeout"))})
    assert run(llm.call_llm("Agent", "p", {})) == "from b"
    assert [c["model"] for c in mock.calls] == ["anthropic/claude-a", "openai/b"]
    err = capsys.readouterr().err
    assert err.startswith("[Agent] claude-a failed (rate-limit): ") and err.endswith("- falling back to openai/b\n")
    assert "fallbacks" not in mock.calls[0]


def test_a_failure_the_agent_does_not_fall_back_on_propagates(monkeypatch):
    Mock(monkeypatch, litellm.RateLimitError("slow down", "anthropic", "claude-a"))
    current().llm.configure(default_model="claude-a", fallbacks={"Agent": (("b",), ("timeout",))})
    with pytest.raises(litellm.RateLimitError):
        run(llm.call_llm("Agent", "p", {}))


def test_no_fallback_models_means_the_error_propagates(monkeypatch):
    Mock(monkeypatch, litellm.RateLimitError("slow down", "anthropic", "claude-a"))
    with pytest.raises(litellm.RateLimitError):
        run(llm.call_llm("Agent", "p", {}))


def test_the_last_model_failing_raises(monkeypatch):
    Mock(monkeypatch, litellm.RateLimitError("one", "p", "m"), litellm.RateLimitError("two", "p", "m"))
    current().llm.configure(fallbacks={"Agent": (("b",), ("any",))})
    with pytest.raises(litellm.RateLimitError, match="two"):
        run(llm.call_llm("Agent", "p", {}))


@pytest.mark.parametrize(
    "error, trigger",
    [
        (litellm.RateLimitError("x", "p", "m"), "rate-limit"),
        (litellm.InternalServerError("x", "p", "m"), "server-error"),
        (litellm.ServiceUnavailableError("x", "p", "m"), "server-error"),
        (litellm.Timeout("x", "m", "p"), "timeout"),
        (litellm.APIConnectionError("x", "p", "m"), "timeout"),
        (asyncio.TimeoutError(), "timeout"),
        (litellm.BadRequestError("x", "m", "p"), None),
        (litellm.AuthenticationError("x", "p", "m"), None),
        (ValueError("x"), None),
    ],
)
def test_triggers_come_from_litellms_exception_classes(error, trigger):
    from mbse_runtime.llm import fallbacks

    assert fallbacks.trigger(error) == trigger


def test_status_codes_decide_overloaded_and_server_errors():
    from mbse_runtime.llm import fallbacks

    def with_status(code):
        error = Exception("x")
        error.status_code = code
        return error

    assert fallbacks.trigger(with_status(429)) == "rate-limit"
    assert fallbacks.trigger(with_status(529)) == "overloaded"
    assert fallbacks.trigger(with_status(503)) == "server-error"
    assert fallbacks.trigger(with_status(400)) is None


def _auth_error(model="gpt-4o-mini"):
    return litellm.AuthenticationError("bad key", "openai", model)


def _unset(monkeypatch, *names):
    for name in names:
        monkeypatch.delenv(name, raising=False)


def test_a_missing_key_is_named_on_the_error_and_the_error_stays_as_it_was(monkeypatch):
    _unset(monkeypatch, "OPENAI_API_KEY")
    Mock(monkeypatch, _auth_error())
    current().llm.configure(default_model="openai/gpt-4o-mini")
    with pytest.raises(litellm.AuthenticationError) as caught:  # still LiteLLM's class: a handler by name still catches it
        run(llm.call_llm("Agent", "p", {}))
    assert caught.value.mbse_missing_key == "mbse_runtime: OPENAI_API_KEY is not set; the model openai/gpt-4o-mini needs it"
    assert "sk-" not in caught.value.mbse_missing_key


def test_a_wrong_key_that_is_set_is_left_alone(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    Mock(monkeypatch, _auth_error())
    current().llm.configure(default_model="openai/gpt-4o-mini")
    with pytest.raises(litellm.AuthenticationError) as caught:
        run(llm.call_llm("Agent", "p", {}))
    assert not hasattr(caught.value, "mbse_missing_key")


def test_main_prints_one_line_for_a_missing_key_and_exits_1(monkeypatch, capsys):
    _unset(monkeypatch, "OPENAI_API_KEY")
    mock = Mock(monkeypatch, _auth_error())
    current().llm.configure(default_model="openai/gpt-4o-mini")

    async def program():
        return {"Main": {"out": await llm.call_llm("Agent", "p", {})}}

    with pytest.raises(SystemExit) as stop:
        main_with(monkeypatch, program)
    assert stop.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == "mbse_runtime: OPENAI_API_KEY is not set; the model openai/gpt-4o-mini needs it\n"
    assert captured.out == "" and len(mock.calls) == 1


def test_main_still_raises_other_errors(monkeypatch):
    async def program():
        raise ValueError("boom")

    with pytest.raises(ValueError):
        main_with(monkeypatch, program)


def test_a_fallback_takes_over_and_a_missing_key_of_the_fallback_is_named(monkeypatch, capsys):
    _unset(monkeypatch, "OPENAI_API_KEY")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "set")
    Mock(monkeypatch, litellm.RateLimitError("slow", "anthropic", "claude-a"), message("from b"))
    current().llm.configure(default_model="claude-a", fallbacks={"Agent": (("openai/b",), ("rate-limit",))})
    assert run(llm.call_llm("Agent", "p", {})) == "from b"  # the chain is untouched
    Mock(monkeypatch, litellm.RateLimitError("slow", "anthropic", "claude-a"), _auth_error("b"))
    with pytest.raises(litellm.AuthenticationError) as caught:
        run(llm.call_llm("Agent", "p", {}))
    assert "OPENAI_API_KEY is not set; the model openai/b needs it" in caught.value.mbse_missing_key


def _toml(tmp_path, monkeypatch, text: str) -> None:
    """A real mbse.toml, read by the runtime's real settings (the `clean` fixture puts a stand-in there)."""
    real_settings()
    path = tmp_path / "mbse.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("MBSE_CONFIG", str(path))
    current().settings.reload()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('[models]\nfallbacks = ["openai/b"]\n', ["anthropic/claude-a", "openai/b"]),  # the list: every agent
        ('[models.fallbacks]\n"Agent" = ["openai/c"]\n', ["anthropic/claude-a", "openai/c"]),  # the table: by title
        ('[models.fallbacks]\n"Other" = ["openai/c"]\n', ["anthropic/claude-a"]),  # another agent's: none for this one
    ],
)
def test_mbse_toml_fallbacks_fire_for_an_agent_without_fallbacks_in_the_model(monkeypatch, tmp_path, text, expected):
    _toml(tmp_path, monkeypatch, text)
    errors = [litellm.RateLimitError("slow down", "anthropic", "claude-a")]
    mock = Mock(monkeypatch, *errors, message("from the fallback"))
    current().llm.configure(default_model="claude-a")
    if len(expected) == 1:
        with pytest.raises(litellm.RateLimitError):
            run(llm.call_llm("Agent", "p", {}))
    else:
        assert run(llm.call_llm("Agent", "p", {})) == "from the fallback"
    assert [c["model"] for c in mock.calls] == expected


def test_the_mbse_toml_list_replaces_the_models_fallbacks_but_keeps_its_triggers(monkeypatch, tmp_path):
    _toml(tmp_path, monkeypatch, '[models]\nfallbacks = ["openai/b"]\n')
    mock = Mock(monkeypatch, litellm.RateLimitError("slow down", "anthropic", "claude-a"))
    current().llm.configure(default_model="claude-a", fallbacks={"Agent": (("openai/own",), ("timeout",))})
    with pytest.raises(litellm.RateLimitError):  # the model says: only timeouts fall back
        run(llm.call_llm("Agent", "p", {}))
    assert [c["model"] for c in mock.calls] == ["anthropic/claude-a"]


def test_a_model_bound_from_data_stays_in_its_own_task(monkeypatch):
    mock = Mock(monkeypatch, message("x"), message("y"))
    current().llm.configure(default_model="claude-a")

    async def bound() -> None:
        llm.bind_model("Agent", "openai/from-data")
        await asyncio.sleep(0)
        await llm.call_llm("Agent", "p", {})

    async def plain() -> None:
        await asyncio.sleep(0)  # runs after the other task bound its model
        await llm.call_llm("Agent", "p", {})

    async def both() -> None:
        await asyncio.gather(bound(), plain())

    run(both())
    assert sorted(c["model"] for c in mock.calls) == ["anthropic/claude-a", "openai/from-data"]


def test_litellm_client_fast_paths_once_litellm_is_already_imported(monkeypatch: pytest.MonkeyPatch) -> None:
    Mock(monkeypatch, message("fast"))

    async def fail_to_thread(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("asyncio.to_thread should not be called when litellm is already imported")

    monkeypatch.setattr(asyncio, "to_thread", fail_to_thread)
    assert run(llm.call_llm("Agent", "p", {})) == "fast"
