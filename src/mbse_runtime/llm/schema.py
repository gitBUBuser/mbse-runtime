# SPDX-License-Identifier: Apache-2.0
"""Structured answers as JSON Schema: what an agent's output pins (or a team lead's
answer) look like, as the IR carries it - `{"type": "object", "title": ..., "properties": {pin: {..., "default": ...}},
"$defs": ...}`, one property per pin in pin order, used as it is (no classes are built from it).

- `fields(schema)`: the answer's fields in order with their defaults - what the offline clients answer with;
- `first_is_text(schema)`: whether the first field is a plain `str` (an offline line fills it as text);
- `answer(schema, value)`: a model's answer checked with `jsonschema`, its missing fields filled with their defaults
  and the fields the schema does not name dropped (raises `jsonschema.ValidationError`; no coercion).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

_EMPTY = {"string": "", "integer": 0, "number": 0.0, "boolean": False, "array": [], "null": None}


def title_of(schema: Mapping[str, Any]) -> str:
    return str(schema.get("title") or "answer")


def _resolve(node: Any, root: Mapping[str, Any]) -> Any:
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str) and node["$ref"].startswith("#/"):
        ref = node["$ref"]
        if ref in seen:
            raise ValueError(f"cyclic schema $ref: {ref}")
        seen.add(ref)
        target: Any = root
        for part in ref[2:].split("/"):
            target = target.get(part, {}) if isinstance(target, Mapping) else {}
        node = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
    return node


def default_of(node: Any, root: Mapping[str, Any], _seen: frozenset[str] = frozenset()) -> Any:
    """A field's default: its `default`, else the empty value of its type (a «dataType» object: its fields' defaults),
    as an IR producer writes them."""
    ref = node.get("$ref") if isinstance(node, Mapping) and isinstance(node.get("$ref"), str) else None
    if ref is not None:
        if ref in _seen:
            raise ValueError(f"cyclic schema $ref: {ref}")
        _seen = _seen | {ref}
    node = _resolve(node, root)
    if not isinstance(node, Mapping):
        return None
    kind = node.get("type")
    if "default" in node:
        value = copy.deepcopy(node["default"])
        return float(value) if kind == "number" and isinstance(value, int) and not isinstance(value, bool) else value
    if kind == "object":
        return {name: default_of(sub, root, _seen) for name, sub in (node.get("properties") or {}).items()}
    return copy.deepcopy(_EMPTY.get(kind)) if isinstance(kind, str) else None


def fields(schema: Mapping[str, Any]) -> dict[str, Any]:
    """The answer's fields in order, each with its default."""
    return {name: default_of(node, schema) for name, node in (schema.get("properties") or {}).items()}


def first_is_text(schema: Mapping[str, Any]) -> bool:
    properties = schema.get("properties") or {}
    if not properties:
        return False
    first = _resolve(next(iter(properties.values())), schema)
    return isinstance(first, Mapping) and first.get("type") == "string"


def _filled(value: Any, node: Any, root: Mapping[str, Any]) -> Any:
    node = _resolve(node, root)
    if not isinstance(node, Mapping):
        return value
    if isinstance(value, dict) and node.get("properties"):
        return {
            name: _filled(value[name], sub, root) if name in value else default_of(sub, root) for name, sub in node["properties"].items()
        }
    if isinstance(value, list) and node.get("items") is not None:
        return [_filled(item, node["items"], root) for item in value]
    return value


def answer(schema: Mapping[str, Any], value: Any) -> dict[str, Any]:
    """A model's answer as the agent's fields: checked against `schema`, defaults filled in, unknown fields dropped."""
    import jsonschema

    jsonschema.validate(value, schema, cls=jsonschema.Draft202012Validator)
    if not isinstance(value, dict):
        raise jsonschema.ValidationError(f"{value!r} is not an object")
    return _filled(value, schema, schema)
