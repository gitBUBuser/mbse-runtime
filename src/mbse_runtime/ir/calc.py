# SPDX-License-Identifier: Apache-2.0
"""Pure calculations (`{"kind": "calc", "name": ..., "inputs": {...}}` ValueRefs): evaluated where a value is read.

A calculation reads only its inputs (each one a ValueRef), does no I/O and gives the same result for the same inputs. It
is no step: it emits no events, writes no state and is never scheduled.

    template          `text` with its `{{name}}` / `{{Block.prop}}` tokens filled once (`ir.text.expand`) from `values`
                      (a mapping) and `blocks` (a mapping of block name -> {property: value})
    compose_messages  the messages of one model call, from ordered `entries`, a `history` and a `draft`, laid out by a
                      `layout` (below); the messages are in the shape of `llm.messages`

The default layout reproduces the request an agent step sends: one system message of the system entries, the history,
then one user message of the user entries (the data section where the `data` entry stands), the draft last; text parts
join with a blank line on the wire, and a user message without any text says `(no input)`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from mbse_runtime.ir.text import expand
from mbse_runtime.ir.values import ValueRefError
from mbse_runtime.llm import messages

State = Mapping[str, Any]
Value = Callable[[State], Any]
Compile = Callable[[Mapping[str, Any], str], Value]

DEFAULT_LAYOUT: dict[str, Any] = {
    "data": "Data store:\n{{json}}",
    "indent": 2,
    "draft": "Draft answer (structure it into the fields):\n{{draft}}",
    "empty": "(no input)",
}
"""The message layout (`layout` input): `data` the data section (`{{json}}` = the data as JSON of `indent` spaces),
`draft` the draft section (`{{draft}}` = the draft text), `empty` the user message when nothing else says anything."""


class CalcError(ValueRefError):
    """A calculation that cannot be compiled (an unknown name, a bad layout) or evaluated (an input of the wrong type)."""


def compile_calc(ref: Mapping[str, Any], compile_input: Compile, *, where: str) -> Value:
    """`ref` (a `calc` ValueRef) as a callable `value(state)`. `compile_input(ref, where)` compiles an input ValueRef."""
    name = ref.get("name")
    inputs: Mapping[str, Any] = ref.get("inputs") or {}
    label = f"{where or 'a value'}: {name}"
    if name == "template":
        return _template(inputs, compile_input, label)
    if name == "compose_messages":
        return _compose(inputs, compile_input, label)
    raise CalcError(f"{label}: unknown calculation {name!r}")


def _optional(inputs: Mapping[str, Any], name: str, compile_input: Compile, label: str) -> Value | None:
    return compile_input(inputs[name], f"{label}.{name}") if name in inputs else None


def _text(value: Any, what: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise CalcError(f"{what} is {_kind(value)}, not text")
    return value


def _mapping(value: Any, what: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise CalcError(f"{what} is {_kind(value)}, not a mapping")
    return cast(Mapping[str, Any], value)


def _kind(value: Any) -> str:
    for names, label in (((bool,), "a boolean"), ((int, float), "a number"), ((list,), "a list"), ((dict,), "a mapping")):
        if isinstance(value, names):
            return label
    return "a " + type(cast(object, value)).__name__


# --- template --------------------------------------------------------------------------------------------------------


def _template(inputs: Mapping[str, Any], compile_input: Compile, label: str) -> Value:
    text = compile_input(inputs["text"], f"{label}.text")
    values = _optional(inputs, "values", compile_input, label)
    blocks = _optional(inputs, "blocks", compile_input, label)

    def template(state: State) -> str:
        given: Mapping[str, Any] = _mapping(values(state), f"{label}: values") if values is not None else {}
        named = _mapping(blocks(state), f"{label}: blocks") if blocks is not None else None
        return expand(_text(text(state), f"{label}: text"), given, blocks=cast("Mapping[str, Mapping[str, Any]] | None", named))

    return template


# --- compose_messages ------------------------------------------------------------------------------------------------


def _layout(layout: Any, label: str) -> dict[str, Any]:
    if not isinstance(layout, Mapping):
        raise CalcError(f"{label}: layout is {_kind(layout)}, not a mapping")
    merged = {**DEFAULT_LAYOUT, **cast(Mapping[str, Any], layout)}
    for field in ("data", "draft", "empty"):
        if not isinstance(merged[field], str):
            raise CalcError(f"{label}: layout {field} must be text")
    if not isinstance(merged["indent"], int) or isinstance(merged["indent"], bool) or merged["indent"] < 0:
        raise CalcError(f"{label}: layout indent must be a whole number of spaces")
    return merged


def _compose(inputs: Mapping[str, Any], compile_input: Compile, label: str) -> Value:
    entries: list[tuple[Mapping[str, Any], Value]] = []
    for index, entry in enumerate(inputs["entries"]):
        slot = "text" if entry["kind"] == "text" else "data"
        entries.append((entry, compile_input(entry[slot], f"{label}.entries[{index}]")))
    history = _optional(inputs, "history", compile_input, label)
    draft = _optional(inputs, "draft", compile_input, label)
    layout_ref = inputs.get("layout")
    layout = _optional(inputs, "layout", compile_input, label)
    fixed = _layout(layout_ref["value"], label) if layout_ref is not None and layout_ref.get("kind") == "lit" else None

    def compose(state: State) -> list[dict[str, Any]]:
        lay = fixed
        if lay is None:
            lay = _layout(_mapping(layout(state), f"{label}: layout"), label) if layout is not None else DEFAULT_LAYOUT
        system, user = _parts(entries, state, lay, label)
        drafted = _text(draft(state), f"{label}: draft") if draft is not None else ""
        if drafted:
            user.append(messages.part(expand(lay["draft"], {"draft": drafted}), source="draft"))
        past = messages.normalize(history(state), f"{label}: history") if history is not None else []
        return [
            *([messages.message("system", system)] if system else []),
            *past,
            messages.message("user", user or [messages.part(lay["empty"])]),
        ]

    return compose


def _parts(
    entries: Sequence[tuple[Mapping[str, Any], Value]], state: State, layout: Mapping[str, Any], label: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The system parts and the user parts of the entries, in order; the first `data` entry holds the data's place."""
    system: list[dict[str, Any]] = []
    user: list[dict[str, Any]] = []
    seen_data = False
    for index, (entry, value) in enumerate(entries):
        source = entry.get("source") or None
        if entry["kind"] == "data":
            if seen_data:
                continue
            seen_data = True
            data = value(state)
            if data is not None and not isinstance(data, Mapping):
                raise CalcError(f"{label}: entries[{index}] data is {_kind(data)}, not a mapping")
            if data is not None:
                shown = json.dumps(data, indent=layout["indent"], default=str)
                user.append(messages.part(expand(layout["data"], {"json": shown}), source=source))
            continue
        text = _text(value(state), f"{label}: entries[{index}] text")
        if text:
            target = system if entry["role"] == "system" else user
            target.append(messages.part(text, source=source, cache_control=entry.get("cache_control")))
    return system, user
