# SPDX-License-Identifier: Apache-2.0
"""The live client: any provider through LiteLLM (`provider/model` names, provider environment variables).

`litellm` is imported on first use only. Call rules:
- never `fallbacks=` (LiteLLM reads that name for its own feature; the runtime's chain is in `fallbacks.py`);
- `tool_choice` and `parallel_tool_calls` only when an `llm_call` step sets them and tools are sent (a forced
  `tool_choice` is the step's own choice: several current models answer 400);
- `temperature` and `reasoning_effort` only when an `llm_call` step sets them;
- structured output through `response_format` with the agent's JSON Schema, the answer checked with
  `jsonschema` and its missing fields filled with their defaults (`llm.schema.answer`; no coercion);
- a refusal, a content-filter stop or a structured answer that does not parse or match its schema raises `LlmError`;
- the agent's `extra` options (`LlmLayer.extra_for`) and then the call's `provider_options` go to the call unchanged
  and win over everything below; inside a frame (an activity that acts as one step) the agent's options and settings
  are the model-call step's own over those of the step the frame acts as (`LlmCall.acting_id`);
- `max_tokens` is the call's, else the agent's own, else 16000; `timeout` is the call's, else the agent's own, else
  `MBSE_LLM_TIMEOUT`, else 120 seconds; a structured answer's schema is sent with the call's `strict`, else the
  agent's (default false), and with `strict` in the shape strict mode needs (`llm.schema.strict`: every field
  required, no other fields, no defaults);
- a system text with a cache marker (`LlmCall.system_cache`) is sent as one text block that carries it.
The call's options come from `protocol.in_flight()` (all None for an agent's calls). `LiteLLMClient._call` builds the
arguments in one place.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import re
import sys
from collections.abc import Callable
from typing import Any

from mbse_runtime import context, failures
from mbse_runtime.errors import LlmError
from mbse_runtime.llm import defaults
from mbse_runtime.llm import schema as answers
from mbse_runtime.llm.config import CallSettings, normalize_model
from mbse_runtime.llm.protocol import LlmCall, Reply, ToolCall, Usage, in_flight, report_reasoning, report_usage
from mbse_runtime.toolspec import ToolSpec

log = logging.getLogger("mbse_runtime.llm")

# Seconds per live LLM call (the defaults table's; MBSE_LLM_TIMEOUT, the agent's or the call's timeout and the provider
# options override it).
DEFAULT_TIMEOUT = defaults.TIMEOUT_S


def _litellm() -> Any:
    import litellm

    return litellm


async def _get_litellm() -> Any:
    """Returns `litellm` directly once imported and initialized, avoiding a thread bounce per call."""
    loaded = sys.modules.get("litellm")
    if loaded is not None and hasattr(loaded, "acompletion"):
        return loaded
    return await asyncio.to_thread(_litellm)  # the first import takes seconds: never on the event loop


def _note_missing_key(litellm: Any, error: BaseException, model: str) -> None:
    """When a model call fails to authenticate because the provider's key is not set, marks the error with the one line
    `main` prints instead of a traceback (`mbse_missing_key`). The error itself is unchanged: its class and category
    stay as they are, so a handler or the fallback chain sees what it saw before. Never reads a key's value."""
    try:
        missing = litellm.validate_environment(model=model).get("missing_keys") or []
    except (KeyError, ValueError, TypeError, AttributeError, LookupError, RuntimeError):  # a model LiteLLM cannot name the keys of
        return
    if missing:
        names = " and ".join(missing)
        failures.attach(
            error,
            mbse_missing_key=f"mbse_runtime: {names} {'is' if len(missing) == 1 else 'are'} not set; the model {model} needs it",
        )


def preload() -> None:
    """Imports LiteLLM now, for a program to call before its event loop runs, and takes that large, permanent heap out
    of later garbage collections (each full one would pause the loop for over 100 ms)."""
    _litellm()
    gc.collect()
    gc.freeze()


async def preload_async() -> None:
    """`preload` on a running event loop: imports LiteLLM in a worker thread, then freezes the heap."""
    await _get_litellm()
    gc.collect()
    gc.freeze()


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """An attribute or a key (LiteLLM's response objects offer both; tests pass plain dicts)."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def tool_schemas(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """The OpenAI-shaped tool list LiteLLM takes (and translates for each provider)."""
    return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}} for t in tools]


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(_get(b, "text", "") or "" for b in content if _get(b, "type") == "text")


def _usage(response: Any) -> Usage:
    raw = _get(response, "usage")
    cached = _get(_get(raw, "prompt_tokens_details"), "cached_tokens", 0) or _get(raw, "cache_read_input_tokens", 0) or 0
    usage = Usage(int(_get(raw, "prompt_tokens", 0) or 0), int(_get(raw, "completion_tokens", 0) or 0), int(cached))
    try:
        usage.cost = float(_litellm().completion_cost(completion_response=response) or 0.0)
    except (KeyError, ValueError, TypeError, AttributeError, LookupError, RuntimeError):  # a model LiteLLM has no price for
        usage.cost = 0.0
    return usage


def _first_choice(response: Any) -> Any:
    choices = _get(response, "choices")
    return choices[0] if choices else None


def _check(choice: Any, node: str, model: str) -> None:
    """Fail closed: a refusal or a filtered answer is an error, not an empty answer."""
    message = _get(choice, "message")
    finish = _get(choice, "finish_reason")
    fields = _get(message, "provider_specific_fields") or {}
    if finish in ("content_filter", "refusal") or _get(message, "refusal") or _get(fields, "stop_reason") == "refusal":
        raise LlmError(f"{node}: {model} refused to answer or the answer was filtered (stop reason {finish!r})")


def _sent_options(call: LlmCall | None, tools_sent: bool) -> dict[str, Any]:
    """The options of an `llm_call` step that are set: the tool options only when tools are sent."""
    if call is None:
        return {}
    options = {"temperature": call.temperature, "reasoning_effort": call.reasoning_effort}
    if tools_sent:
        options |= {"tool_choice": call.tool_choice, "parallel_tool_calls": call.parallel_tool_calls}
    return {name: value for name, value in options.items() if value is not None}


def _acting() -> str:
    """The step the call in flight acts for when that is not the model-call step itself (inside a frame), else ""."""
    call = in_flight()
    return call.acting_id if call is not None else ""


def _system(system: str, cache: str | None) -> dict[str, Any]:
    if cache is None:
        return {"role": "system", "content": system}
    return {"role": "system", "content": [{"type": "text", "text": system, "cache_control": {"type": cache}}]}


class LiteLLMClient:
    """Calls `litellm.acompletion` (asynchronous: nothing else in the process waits on a model). `extra_for(agent,
    acting)`: the provider options of an agent, passed to its calls unchanged (the runtime's `LlmLayer.extra_for`);
    `settings_for(agent, acting)`: its output tokens, timeout and strictness (`LlmLayer.call_settings`)."""

    def __init__(
        self,
        extra_for: Callable[[str, str], dict[str, Any]] | None = None,
        settings_for: Callable[[str, str], CallSettings] | None = None,
    ) -> None:
        self._extra_for = extra_for
        self._settings_for = settings_for

    def _settings(self, agent: str) -> CallSettings:
        return self._settings_for(agent, _acting()) if self._settings_for is not None else CallSettings()

    async def _call(self, node: str, model: str, system: str, messages: list[dict[str, Any]], node_id: str = "", **options: Any) -> Any:
        litellm = await _get_litellm()
        call = in_flight()
        full = ([_system(system, call.system_cache if call is not None else None)] if system else []) + list(messages)
        extra = self._extra_for(node_id or node, _acting()) if self._extra_for is not None else {}
        settings = self._settings(node_id or node)
        current = context.CURRENT.get()
        default_timeout = current.config.llm_timeout if current is not None else DEFAULT_TIMEOUT
        timeout = settings.timeout if settings.timeout is not None else default_timeout
        max_tokens = settings.max_tokens
        provider: dict[str, Any] = {}
        if call is not None:
            max_tokens = call.max_tokens if call.max_tokens is not None else max_tokens
            timeout = call.timeout if call.timeout is not None else timeout
            provider = dict(call.provider_options or {})
        sent = _sent_options(call, "tools" in options)
        arguments: dict[str, Any] = {"max_tokens": max_tokens, "timeout": timeout, **sent, **extra, **provider, **options}
        name = normalize_model(model)
        try:
            return await litellm.acompletion(model=name, messages=full, **arguments)
        except Exception as error:
            if "AuthenticationError" in {cls.__name__ for cls in type(error).__mro__}:
                _note_missing_key(litellm, error, name)
            raise

    async def complete(
        self,
        node: str,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec] | None = None,
        *,
        prompt: str | None = None,
        node_id: str = "",
    ) -> Reply:
        options = {"tools": tool_schemas(tools)} if tools else {}
        response = await self._call(node, model, system, messages, node_id, **options)
        choice = _first_choice(response)
        if choice is None:
            raise LlmError(f"{node}: {model} returned no answer")
        _check(choice, node, model)
        message = _get(choice, "message")
        calls: list[ToolCall] = []
        for index, call in enumerate(_get(message, "tool_calls") or []):
            function = _get(call, "function")
            raw = _get(function, "arguments") or "{}"
            identifier = _get(call, "id") or f"call_{index}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw)
                if not isinstance(args, dict):
                    raise ValueError("not an object")
                calls.append(ToolCall(identifier, _get(function, "name"), args))
            except ValueError as error:
                calls.append(ToolCall(identifier, _get(function, "name"), {}, error=f"its arguments were not a JSON object ({error})"))
        stop = _get(choice, "finish_reason") or "stop"
        reasoning = _get(message, "reasoning_content") or None
        return Reply(_text(_get(message, "content")), calls, _usage(response), "tool_calls" if calls else stop, reasoning)

    async def complete_structured(
        self,
        node: str,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        *,
        prompt: str | None = None,
        node_id: str = "",
    ) -> dict[str, Any]:
        title = answers.title_of(schema)
        name = re.sub(r"[^A-Za-z0-9_-]", "_", title)[:64] or "answer"
        call = in_flight()
        strict = call.strict if call is not None and call.strict is not None else self._settings(node_id or node).strict
        shaped = answers.strict(schema) if strict else schema  # strict mode: every field required, no others, no defaults
        sent = {key: value for key, value in shaped.items() if key != "$schema"}  # without its `$schema` dialect line
        response_format = {"type": "json_schema", "json_schema": {"name": name, "schema": sent, "strict": strict}}
        response = await self._call(node, model, system, messages, node_id, response_format=response_format)
        report_usage(_usage(response))
        choice = _first_choice(response)
        if choice is None:
            raise LlmError(f"{node}: {model} returned no answer")
        _check(choice, node, model)
        report_reasoning(_get(_get(choice, "message"), "reasoning_content") or None)
        text = _text(_get(_get(choice, "message"), "content")).strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)  # some providers fence JSON
        import jsonschema

        try:
            return answers.answer(schema, json.loads(text))
        except (ValueError, jsonschema.ValidationError) as error:  # not JSON, or not the structure
            detail = error.message if isinstance(error, jsonschema.ValidationError) else str(error)
            raise LlmError(f"{node}: {model} did not answer with the structure asked for ({title}): {detail}") from error
