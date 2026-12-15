# SPDX-License-Identifier: Apache-2.0
"""One model call as the helpers make it: the budgets, the hooks, the concurrency limit, the fallback chain and the
usage event around `client().complete` / `complete_structured`. The usage event (`llm_usage`) also carries what the
agent was given (`context`): the parts of its context by source when the IR's agent handler names them (`parts`), else
the system message and the messages of the call.

`node` is the agent's title (budget messages, the event's `step`, hooks, the echo); `node_id` its model id, which keys
its models, fallbacks and dry-run answers. Without one (older generated code) the title
keys them, as before. A model call inside a frame (an activity that acts as one step) is the acting step's: `node` is
its title, `acting_id` its id (the bound model, mbse.toml's title and the budgets key on it) and `node_id` the call
step's own id (its own model, fallbacks and dry-run replies).

`call` takes the whole call as an `LlmCall` (an `llm_call` step's options included) and returns an `Answer`: the
result, the model that gave it, its usage and the provider's reasoning text. `invoke` is the agent helpers' form.
While a client works on a call, the call (after the `before_llm` hook) is `protocol.in_flight()`."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mbse_runtime.llm import trace
from mbse_runtime.llm.fallbacks import falls_back
from mbse_runtime.llm.protocol import IN_FLIGHT, STRUCTURED_USAGE, InFlight, LlmCall, Reply, Usage
from mbse_runtime.toolspec import ToolSpec

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime


@dataclass
class Answer:
    """One model call's outcome: `result` (a `Reply`, or the dict of a structured call), the model of the chain that
    gave it (as written), what it used and the provider's reasoning text (None: it gave none)."""

    result: Any
    model: str
    usage: Usage
    reasoning: str | None = None


async def _attempt(rt: Runtime, call: LlmCall) -> tuple[Any, Usage, str | None]:
    changed = await rt.hooks.call("before_llm", call)
    if isinstance(changed, LlmCall):
        call = changed
    flight = InFlight(call)
    current = IN_FLIGHT.set(flight)
    try:
        async with rt.llm.budget.limiter():
            model_client = rt.llm.client()
            if call.schema is None:
                reply = await model_client.complete(
                    call.node, call.model, call.system, call.messages, call.tools, prompt=call.prompt, node_id=call.node_id
                )
                result: Any = reply
                usage = reply.usage
            else:  # complete_structured returns only the dict; the client reports what it used into this holder
                holder = Usage()
                token = STRUCTURED_USAGE.set(holder)
                try:
                    result = await model_client.complete_structured(
                        call.node,
                        call.model,
                        call.system,
                        call.messages,
                        call.schema,
                        prompt=call.prompt,
                        node_id=call.node_id,
                    )
                finally:
                    STRUCTURED_USAGE.reset(token)
                usage = holder
    finally:
        IN_FLIGHT.reset(current)
    await rt.hooks.call("after_llm", call, result)
    reasoning = result.reasoning if isinstance(result, Reply) else flight.reasoning
    return result, usage, reasoning


async def call(
    rt: Runtime,
    template: LlmCall,
    *,
    parts: Sequence[Mapping[str, str]] | None = None,
    context: Any = None,
    own_model: str | None = None,
) -> Answer:
    """One model call through the model chain of `template.acting_id` / `node_id` (else its title): each model in turn
    gets the template with its `model`, until one answers or a failure does not fall back. It counts once against the
    budgets, however many models it tries. The `llm_usage` event's `context` is `context` when given, else built from the
    template's messages and the agent's `parts` (`agent_context`). `own_model`: a model the call got as a constant of
    the step it acts for (mbse.toml wins over it)."""
    node = template.node
    agent = template.acting_id or template.node_id or node
    own = template.node_id or agent
    if not template.path:
        template = dataclasses.replace(template, path=trace.inner_path())
    rt.llm.budget.starting(node)
    chain = rt.llm.model_chain(agent, own, own_model)
    for attempt, model in enumerate(chain):
        try:
            result, usage, reasoning = await _attempt(rt, dataclasses.replace(template, model=model))
        except Exception as error:
            if not falls_back(rt.llm.fallback_triggers(agent, own), node, chain, error, attempt):
                raise
        else:
            shown = context if context is not None else agent_context(template.system, template.messages, parts)
            rt.llm.budget.done(node, usage, model=model, context=shown)
            return Answer(result, model, usage, reasoning)
    raise RuntimeError(f"no model configured for {agent}")


async def invoke(
    rt: Runtime,
    node: str,
    system: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[ToolSpec] | None = None,
    schema: Any = None,
    prompt: str | None = None,
    node_id: str | None = None,
    parts: Sequence[Mapping[str, str]] | None = None,
) -> Any:
    """One model call (a `Reply`, or the dict of a structured call) through the agent's model chain (`call`)."""
    template = LlmCall(node, "", system, messages, tools, schema, prompt, node_id or "")
    return (await call(rt, template, parts=parts)).result


def agent_context(system: str, messages: list[dict[str, Any]], parts: Sequence[Mapping[str, str]] | None = None) -> list[dict[str, str]]:
    """What the model was given: `{"role", "text"}` message by message (a tool call's names stand in for the empty text
    of an assistant message that only calls tools). With the agent's `parts` (`{"role", "source", "text"}`, the context
    by source), they stand for the system message and the first user message, each labelled by where it
    came from (`instructions`, `«resource» uri`, `in: a, b`, ...); empty parts are left out, as from the messages."""
    if parts is not None:
        shown = [{"role": str(p["role"]), "source": str(p.get("source", "")), "text": str(p["text"])} for p in parts if p.get("text")]
        if not any(p["role"] == "user" for p in shown) and messages:  # an empty request: the model read "(no input)"
            shown.append({"role": "user", "text": str(messages[0].get("content", ""))})
        return [*shown, *_messages(messages[1:])]
    return ([{"role": "system", "text": system}] if system else []) + _messages(messages)


def _messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    parts = []
    for message in messages:
        text = message.get("content")
        if not text and message.get("tool_calls"):
            names = [str((call.get("function") or {}).get("name") or call.get("name") or "?") for call in message["tool_calls"]]
            text = "(calls " + ", ".join(names) + ")"
        parts.append({"role": str(message.get("role", "")), "text": text if isinstance(text, str) else str(text or "")})
    return parts
