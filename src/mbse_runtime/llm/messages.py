# SPDX-License-Identifier: Apache-2.0
"""Messages as data: the conversation an `llm_call` step reads from the state and writes back, and how it goes to a
model.

A message in the state (what `llm_call` writes, and what it reads best):

    {"role": "system" | "user" | "assistant" | "tool",
     "parts": [{"kind": "text", "text": "...", "source": "instructions", "cache_control": "ephemeral"}, ...],
     "tool_call_id": "call_1",                                  a tool message only (required there)
     "tool_calls": [{"id": "call_1", "name": "search", "args": {...}, "error": "..."}]}   an assistant message only

`parts` holds one part or more; a part's `kind` is always written (only "text" exists), `source` (where the part came
from: the `llm_usage` event's context names it) and `cache_control` (a provider cache marker) only when set. A tool
call's `error` is set when the model's arguments were not a JSON object.

`normalize` also reads the OpenAI shape (`content` as a text or text blocks, `tool_calls` with a `function`,
`tool_call_id`), so a conversation from elsewhere needs no conversion; anything else (an unknown role or field, a part
that is not text, both `parts` and `content`) fails, naming the step and the message.

On the wire (`wire`) a message's non-empty parts join with a blank line into one `content` text; every system message
becomes the system text (joined the same way, in order). A part with a cache marker makes its message's content a list
of text blocks instead, one per non-empty part, each but the last ending with the blank line: the text the model reads
is the same, the marker changes only caching. A system part's marker is the system text's (`Wire.system_cache`).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mbse_runtime.llm.protocol import Reply, ToolCall

ROLES = ("system", "user", "assistant", "tool")
SEPARATOR = "\n\n"

_MESSAGE_FIELDS = frozenset({"role", "parts", "content", "tool_call_id", "tool_calls"})
_PART_FIELDS = frozenset({"kind", "text", "source", "cache_control"})
_BLOCK_FIELDS = frozenset({"type", "text", "cache_control"})


class MessageError(ValueError):
    """A value that is not a list of messages (`normalize`)."""


# --- making messages -------------------------------------------------------------------------------------------------


def part(text: str, *, source: str | None = None, cache_control: str | None = None) -> dict[str, Any]:
    """A text part; `source` and `cache_control` only when set."""
    made: dict[str, Any] = {"kind": "text", "text": text}
    if source is not None:
        made["source"] = source
    if cache_control is not None:
        made["cache_control"] = cache_control
    return made


def message(
    role: str,
    parts: Sequence[Mapping[str, Any]],
    *,
    tool_call_id: str | None = None,
    tool_calls: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """A message of these parts (at least one; an empty text part when none is given)."""
    made: dict[str, Any] = {"role": role, "parts": [dict(p) for p in parts] or [part("")]}
    if tool_call_id is not None:
        made["tool_call_id"] = tool_call_id
    if tool_calls:
        made["tool_calls"] = [dict(c) for c in tool_calls]
    return made


def tool_call_value(call: ToolCall) -> dict[str, Any]:
    """A tool call as data: `{"id", "name", "args"}`, and `error` when its arguments were not an object."""
    value: dict[str, Any] = {"id": call.id, "name": call.name, "args": copy.deepcopy(dict(call.args))}
    if call.error is not None:
        value["error"] = call.error
    return value


def from_reply(reply: Reply) -> dict[str, Any]:
    """A model's reply as the assistant message that continues the conversation."""
    return message("assistant", [part(reply.text)], tool_calls=[tool_call_value(c) for c in reply.tool_calls])


def tool_message(call_id: str | None, text: str) -> dict[str, Any]:
    """What a tool call gave back, as the model is told it (a tool message needs the id of the call it answers)."""
    return message("tool", [part(text)], tool_call_id=call_id)


def text_of(value: Mapping[str, Any]) -> str:
    """A message's text: its non-empty parts joined with a blank line."""
    return SEPARATOR.join(p["text"] for p in value["parts"] if p["text"])


# --- reading messages ------------------------------------------------------------------------------------------------


def normalize(value: Any, where: str) -> list[dict[str, Any]]:
    """`value` (a list of messages, in the state's shape or OpenAI's) in the state's shape. `where` names the step
    and the input in a failure."""
    if not isinstance(value, list):
        raise MessageError(f"{where}: expected a list of messages, got {type(value).__name__}")
    return [_message(item, f"{where}[{index}]") for index, item in enumerate(value)]


def _message(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise MessageError(f"{where}: a message is an object, got {type(value).__name__}")
    unknown = sorted(set(value) - _MESSAGE_FIELDS)
    if unknown:
        raise MessageError(f"{where}: a message has no field {', '.join(unknown)}")
    role = value.get("role")
    if role not in ROLES:
        raise MessageError(f"{where}: the role is one of {', '.join(ROLES)} (got {role!r})")
    if "parts" in value and "content" in value:
        raise MessageError(f"{where}: a message has parts or content, not both")
    parts = _parts(value["parts"], where) if "parts" in value else _content(value.get("content"), where)
    call_id = value.get("tool_call_id")
    if role == "tool":
        if not isinstance(call_id, str) or not call_id:
            raise MessageError(f"{where}: a tool message needs the tool_call_id of the call it answers")
    elif call_id is not None:
        raise MessageError(f"{where}: only a tool message has a tool_call_id")
    calls = value.get("tool_calls")
    if calls and role != "assistant":
        raise MessageError(f"{where}: only an assistant message has tool_calls")
    return message(role, parts, tool_call_id=call_id, tool_calls=_calls(calls, where) if calls else None)


def _parts(value: Any, where: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise MessageError(f"{where}: parts is a list of one part or more")
    found: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        at = f"{where}.parts[{index}]"
        if not isinstance(item, Mapping):
            raise MessageError(f"{at}: a part is an object")
        unknown = sorted(set(item) - _PART_FIELDS)
        if unknown:
            raise MessageError(f"{at}: a part has no field {', '.join(unknown)}")
        if item.get("kind", "text") != "text":
            raise MessageError(f"{at}: only text parts are supported (got kind {item.get('kind')!r})")
        found.append(
            part(_text(item.get("text"), at), source=_optional(item, "source", at), cache_control=_optional(item, "cache_control", at))
        )
    return found


def _content(value: Any, where: str) -> list[dict[str, Any]]:
    """OpenAI's `content`: a text (None: empty), or a list of text blocks."""
    if value is None or isinstance(value, str):
        return [part(value or "")]
    if not isinstance(value, list) or not value:
        raise MessageError(f"{where}: content is a text or a list of text blocks")
    found: list[dict[str, Any]] = []
    for index, block in enumerate(value):
        at = f"{where}.content[{index}]"
        if not isinstance(block, Mapping) or block.get("type") != "text" or set(block) - _BLOCK_FIELDS:
            raise MessageError(f"{at}: only text blocks are supported")
        cache = block.get("cache_control")
        marker = cache.get("type") if isinstance(cache, Mapping) else cache
        found.append(part(_text(block.get("text"), at), cache_control=str(marker) if marker is not None else None))
    return found


def _calls(value: Any, where: str) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise MessageError(f"{where}: tool_calls is a list")
    return [tool_call_value(tool_call_from(item, f"{where}.tool_calls[{index}]")) for index, item in enumerate(value)]


def tool_call_from(value: Any, where: str) -> ToolCall:
    """A tool call from data: `{"id", "name", "args"}` (and `error`), or OpenAI's `{"id", "function": {"name",
    "arguments"}}` with the arguments as JSON text or an object."""
    if not isinstance(value, Mapping):
        raise MessageError(f"{where}: a tool call is an object")
    call_id = value.get("id")
    function = value.get("function")
    if isinstance(function, Mapping):
        name, raw, error = function.get("name"), function.get("arguments"), None
        if isinstance(raw, str):
            try:
                raw = json.loads(raw or "{}")
            except ValueError as problem:
                raw, error = {}, f"its arguments were not a JSON object ({problem})"
    else:
        name, raw, error = value.get("name"), value.get("args", {}), value.get("error")
    if not isinstance(call_id, str) or not isinstance(name, str) or not name:
        raise MessageError(f"{where}: a tool call has an id and a name")
    if not isinstance(raw, Mapping):
        raw, error = {}, error or "its arguments were not a JSON object"
    return ToolCall(
        call_id,
        name,
        copy.deepcopy(dict(raw)),  # its own arguments: the hooks and the client may change them
        str(error) if error is not None else None,
    )


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise MessageError(f"{where}: text is a string")
    return value


def _optional(item: Mapping[str, Any], name: str, where: str) -> str | None:
    value = item.get(name)
    if value is not None and not isinstance(value, str):
        raise MessageError(f"{where}: {name} is a string")
    return value


# --- to the model ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Wire:
    """Messages as a client takes them: the system text apart (its cache marker too), the rest OpenAI-shaped."""

    system: str
    system_cache: str | None
    messages: list[dict[str, Any]]


def wire(messages: Sequence[Mapping[str, Any]]) -> Wire:
    """Messages in the state's shape (`normalize`d) as they go to a client (see the module docstring)."""
    system: list[str] = []
    cache: str | None = None
    sent: list[dict[str, Any]] = []
    for item in messages:
        if item["role"] == "system":
            system += [p["text"] for p in item["parts"] if p["text"]]
            cache = cache or next((p["cache_control"] for p in item["parts"] if p.get("cache_control")), None)
            continue
        out: dict[str, Any] = {"role": item["role"]}
        if item["role"] == "tool":
            out["tool_call_id"] = item["tool_call_id"]
        out["content"] = _wire_content(item["parts"])
        if item.get("tool_calls"):
            out["tool_calls"] = [tool_call_from(c, "").wire() for c in item["tool_calls"]]
        sent.append(out)
    return Wire(SEPARATOR.join(system), cache, sent)


def _wire_content(parts: Sequence[Mapping[str, Any]]) -> str | list[dict[str, Any]]:
    texts = [p for p in parts if p["text"]]
    if not any(p.get("cache_control") for p in texts):
        return SEPARATOR.join(p["text"] for p in texts)
    blocks: list[dict[str, Any]] = []
    for index, p in enumerate(texts):
        block: dict[str, Any] = {"type": "text", "text": p["text"] + (SEPARATOR if index < len(texts) - 1 else "")}
        if p.get("cache_control"):
            block["cache_control"] = {"type": p["cache_control"]}
        blocks.append(block)
    return blocks


def usage_context(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """What the model was given, for the `llm_usage` event: one entry per non-empty part (`{role, source, text}`, or
    `{role, text}` for a part without a source); a message with no text is one `{role, text}` entry, the names of its
    tool calls standing in for an assistant message's ("(calls a, b)")."""
    shown: list[dict[str, str]] = []
    for item in messages:
        role = str(item["role"])
        texts = [p for p in item["parts"] if p["text"]]
        for p in texts:
            shown.append({"role": role, "source": p["source"], "text": p["text"]} if p.get("source") else {"role": role, "text": p["text"]})
        if not texts:
            calls = item.get("tool_calls") or []
            shown.append({"role": role, "text": "(calls " + ", ".join(str(c["name"]) for c in calls) + ")" if calls else ""})
    return shown
