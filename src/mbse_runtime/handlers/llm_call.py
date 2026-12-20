# SPDX-License-Identifier: Apache-2.0
"""`llm_call`: one model call, its inputs from data and its outputs written to keys.

    {"kind": "llm_call", "messages": {"kind": "key", "key": "messages"}, "model": {"kind": "lit", "value": "openai/gpt-5"},
     "tools": {"kind": "key", "key": "tools"}, "response_format": {"schema": {...}},
     "results": [{"key": "messages", "param": "reply"}, {"key": "calls", "param": "tool_calls"}], ...}

Inputs (ValueRefs; `response_format` is static): `messages` (llm/messages.py: the state's shape or OpenAI's), `model`,
`fallback_models` and `fallback_on` (constants), `tools` (tool handles a `list_tools` step made: llm/handles.py),
`tool_choice` ("auto", "none", "required"), `parallel_tool_calls`, `strict`, `max_tokens`, `timeout`, `temperature`,
`reasoning_effort` and `provider_options`. An option that is absent or null is not set: the defaults apply
(llm/defaults.py), and `tool_choice`, `parallel_tool_calls`, `temperature` and `reasoning_effort` are not sent.

The model: a model from data (`model` a key or an expression) wins over mbse.toml `models.agents."<title>"`, which
wins over a constant `model`, which wins over the default (`model_choice` decides which a `model` is). Fallback models
(mbse.toml `models.fallbacks` wins over the step's) are tried as for an agent: the call counts once.

Outputs (`results`): `reply` (the assistant message), `text`, `tool_calls` (`{"id", "name", "args"}` each, for a
`call_tool` step), `stop_reason` ("end", "tool_calls" or "max_tokens": an answer cut at its output tokens is an
answer), `structured` (the fields of a call with `response_format`; null otherwise), `usage` (this call's tokens and
cost), `model_used` (the model of the chain that answered) and `reasoning` (the provider's reasoning text, or null). A
structured call's `text` is its fields as JSON, its `reply` that text, its `tool_calls` empty. A refusal, a filtered
answer or a structured answer that does not match its schema fails the step (category `llm`).

The step's model calls are keyed by the acting step (`context.acting_step()`: this step, or the step an enclosing
activity that acts as one step acts as), as an agent's are by its node: its title (mbse.toml), bound model, budgets and
the `llm_usage` event. Its own model, fallbacks and dry-run replies are keyed by its own id. Offline, the echo is
"[<title>] " followed by the system text and the last user message (an agent's echo leaves its data out); the dry-run
replies of the step's own id are taken from offline.json (its `llm_calls` entries, else its `answers` lines), else those
of the nearest enclosing step that has some.

Inside such an activity a `model` that is one of its keys is the calling step's own model when the caller gave a constant
(mbse.toml wins over it) and a model from data otherwise (`model_choice` decides, from `ActingFrame.origins`).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any, NamedTuple

from mbse_runtime import context, pipeline, stepio
from mbse_runtime.handlers import LoadContext, StepFunction, reads_only
from mbse_runtime.handlers.outputs import ir_error, results, write
from mbse_runtime.ir.text import bound_text
from mbse_runtime.ir.values import Value, compile_value
from mbse_runtime.llm import engine, handles
from mbse_runtime.llm.config import bind_model
from mbse_runtime.llm.messages import from_reply, message, normalize, part, tool_call_value, usage_context, wire
from mbse_runtime.llm.protocol import LlmCall, Reply

OUTPUTS = ("reply", "text", "tool_calls", "stop_reason", "structured", "usage", "model_used", "reasoning")
OPTIONS = ("tool_choice", "parallel_tool_calls", "strict", "max_tokens", "timeout", "temperature", "reasoning_effort", "provider_options")
TOOL_CHOICES = ("auto", "none", "required")
TRIGGERS = ("rate-limit", "overloaded", "server-error", "timeout", "any")


class ModelChoice(NamedTuple):
    """Where an `llm_call` step's model comes from: its own (a constant: the model tables hold it, mbse.toml wins over
    it), bound from data (a key or an expression: bound for the call, it wins over mbse.toml), or passed (a key of an
    activity that acts as one step, which its caller gave as a constant of its own step: it is that step's own model,
    so mbse.toml wins over it)."""

    own: str | None
    bound: Mapping[str, Any] | None
    passed: Mapping[str, Any] | None = None


def origin_of(ref: Mapping[str, Any] | None, origins: Mapping[str, str] | None = None) -> str:
    """Where a value comes from at a call boundary: "own" (a constant, or a key that itself holds a constant its caller
    gave: `origins`) or "data" (anything else)."""
    if ref is None or ref.get("kind") == "lit":
        return "own"
    if ref.get("kind") == "key" and not ref.get("path") and origins is not None and origins.get(str(ref.get("key"))) == "own":
        return "own"
    return "data"


def model_choice(ref: Mapping[str, Any] | None, origins: Mapping[str, str] | None = None) -> ModelChoice:
    """The one place that decides whether a `model` input is the step's own model or a model from data. `origins`: inside
    a frame, where each key of the activity came from at the call boundary (`ActingFrame.origins`)."""
    if ref is None:
        return ModelChoice(None, None)
    if ref.get("kind") == "lit":
        value = ref.get("value")
        return ModelChoice(value.strip() or None if isinstance(value, str) else None, None)
    if origin_of(ref, origins) == "own":
        return ModelChoice(None, None, ref)
    return ModelChoice(None, ref)


def fallbacks(node: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...] | None] | None:
    """The step's constant fallback models and their triggers (None: no fallback models; triggers None: the provider
    failures). Fallbacks from data are not supported yet: the loader refuses them."""
    title = node["title"]
    models, on = node.get("fallback_models"), node.get("fallback_on")
    for name, ref in (("fallback_models", models), ("fallback_on", on)):
        if ref is not None and ref.get("kind") != "lit":
            raise ir_error(f"{title}: {name} is a constant list (a value from data is not supported)")
        value = ref.get("value") if ref is not None else []
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ir_error(f"{title}: {name} is a list of texts")
    listed = tuple((models or {}).get("value") or ())
    triggers = tuple(on["value"]) if on is not None else None
    if triggers is not None and any(trigger not in TRIGGERS for trigger in triggers):
        raise ir_error(f"{title}: fallback_on lists {', '.join(TRIGGERS)} (got {', '.join(triggers)})")
    return (listed, triggers) if listed else None


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    title, node_id = node["title"], node["id"]

    def compiled(name: str) -> Value | None:
        ref = node.get(name)
        return compile_value(ref, load.expressions, where=f"{title}: {name}") if ref is not None else None

    schema = (node.get("response_format") or {}).get("schema")
    if node.get("tools") is not None and schema is not None:
        raise ir_error(f"{title}: a call with tools has no response_format (structure the answer in a call after it)")
    if node.get("tools") is None and any(node.get(name) is not None for name in ("tool_choice", "parallel_tool_calls")):
        raise ir_error(f"{title}: tool_choice and parallel_tool_calls need tools")
    if node.get("model") is not None and node["model"].get("kind") == "lit" and not isinstance(node["model"].get("value"), str):
        raise ir_error(f"{title}: model is a model name")
    fallbacks(node)
    messages = compile_value(node["messages"], load.expressions, where=f"{title}: messages")
    model_ref = node.get("model")
    from_data = model_ref if model_ref is not None and model_ref.get("kind") != "lit" else None  # bound, or passed in a frame
    model = compile_value(from_data, load.expressions, where=f"{title}: model") if from_data is not None else None
    tools = compiled("tools")
    options = {name: value for name in OPTIONS if (value := compiled(name)) is not None}
    bound_results = results(node, load.keys, OUTPUTS)
    keys = load.keys

    @reads_only
    async def llm_call(state: Mapping[str, Any]) -> dict[str, Any]:
        acting = context.acting_step()
        actor_id, actor = (acting.id, acting.title) if acting is not None else (node_id, title)
        frame = context.current_frame()
        passed: str | None = None
        chosen_model: str | None = None
        if model is not None:
            chosen = (bound_text(model(state)) or "").strip()
            chosen_model = chosen or None
            choice = model_choice(model_ref, frame.origins if frame is not None else None)
            if choice.passed is not None:
                passed = chosen or None
            else:
                bind_model(actor_id, chosen)
        conversation = normalize(messages(state), f"{title}: messages")
        if not any(m["role"] != "system" for m in conversation):
            raise ValueError(f"{title}: messages holds no message besides the system's")
        offered = list(handles.offered(tools(state), f"{title}: tools").values()) if tools is not None else None
        settings = _settings(title, copy.deepcopy({name: value(state) for name, value in options.items()}), has_tools=bool(offered))
        sent = wire(conversation)
        stepio.inputs(model=chosen_model if model is not None else _constant_model(model_ref), messages=conversation)
        if offered is not None:
            stepio.inputs(tools=[spec.name for spec in offered])
        if settings:
            stepio.inputs(options=settings)
        if schema is not None:
            stepio.inputs(response_schema=schema)
        # inside a frame the call acts for the step the frame acts as (its title, bound model, mbse.toml, budgets), while
        # its own id stays `node_id`: its own model, fallbacks and dry-run replies
        template = LlmCall(
            actor,
            "",
            sent.system,
            sent.messages,
            offered,
            schema,
            None,
            node_id,
            **settings,
            system_cache=sent.system_cache,
            acting_id=actor_id if actor_id != node_id else "",
        )
        answer = await engine.call(context.runtime(), template, context=usage_context(conversation), own_model=passed)
        values = _outputs(answer)
        stepio.outputs(_reported(values, schema is not None))
        if schema is None:
            pipeline.report(
                text=values["text"], tool_calls=[call["name"] for call in values["tool_calls"]], stop_reason=values["stop_reason"]
            )
        else:
            pipeline.report(fields=values["structured"], stop_reason=values["stop_reason"])
        pipeline.set_output(values["structured"] if schema is not None else values["text"])
        return write(title, keys, bound_results, values)

    return llm_call


def _constant_model(ref: Mapping[str, Any] | None) -> str | None:
    """The model a step names as a constant (None: none, or one from data)."""
    value = ref.get("value") if ref is not None and ref.get("kind") == "lit" else None
    return value.strip() or None if isinstance(value, str) else None


def _reported(values: Mapping[str, Any], structured: bool) -> dict[str, Any]:
    """What the model call produced, as the step reports it: the answer, the tool calls it asked for (name and
    arguments), why it ended, the model that answered, its usage and reasoning (when it gave any)."""
    reported: dict[str, Any] = {"fields": values["structured"]} if structured else {"text": values["text"]}
    if not structured:
        reported["tool_calls"] = [{"name": call["name"], "args": call["args"]} for call in values["tool_calls"]]
    reported.update(stop_reason=values["stop_reason"], model_used=values["model_used"], usage=values["usage"])
    if values["reasoning"] is not None:
        reported["reasoning"] = values["reasoning"]
    return reported


def _settings(title: str, given: dict[str, Any], *, has_tools: bool) -> dict[str, Any]:
    """The options that are set (null = not set), each checked."""
    settings = {name: value for name, value in given.items() if value is not None}
    checks: dict[str, tuple[Any, str]] = {
        "tool_choice": (lambda v: v in TOOL_CHOICES, "auto, none or required"),
        "parallel_tool_calls": (lambda v: isinstance(v, bool), "true or false"),
        "strict": (lambda v: isinstance(v, bool), "true or false"),
        "max_tokens": (lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1, "a whole number of 1 or more"),
        "timeout": (lambda v: _number(v) and v > 0, "a number of seconds above 0"),
        "temperature": (_number, "a number"),
        "reasoning_effort": (lambda v: isinstance(v, str), "a text"),
        "provider_options": (lambda v: isinstance(v, dict), "an object"),
    }
    for name, value in settings.items():
        holds, what = checks[name]
        if not holds(value):
            raise ValueError(f"{title}: {name} must be {what} (got {value!r})")
    if settings.get("tool_choice") == "required" and not has_tools:
        raise ValueError(f"{title}: tool_choice is required, but no tools are offered")
    return settings


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _outputs(answer: engine.Answer) -> dict[str, Any]:
    usage = answer.usage
    common = {
        "usage": {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cached_tokens": usage.cached_tokens,
            "cost": usage.cost,
        },
        "model_used": answer.model,
        "reasoning": answer.reasoning,
    }
    result = answer.result
    if isinstance(result, Reply):
        calls = [tool_call_value(call) for call in result.tool_calls]
        return {
            **common,
            "reply": from_reply(result),
            "text": result.text,
            "tool_calls": calls,
            "stop_reason": result.ended(),
            "structured": None,
        }
    text = json.dumps(result, ensure_ascii=False)
    return {
        **common,
        "reply": message("assistant", [part(text)]),
        "text": text,
        "tool_calls": [],
        "stop_reason": "end",
        "structured": result,
    }
