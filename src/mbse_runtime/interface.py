# SPDX-License-Identifier: Apache-2.0
"""The stored interface of an MCP server: what a person reviewed of its tools, prompts and resources.

A server's description may carry an `interface` (`{"tools": [...], "prompts": [...], "resources": [...],
"resource_templates": [...]}`, see `ir/schema.json`). With it the model is offered exactly the stored tools with the
stored descriptions and schemas, and every call's arguments are checked against the stored schema before the call
(`llm.tool_call.invoke`), without coercion. An empty `tools` list offers none. Without an `interface` the server's own
listing is used, as before.

Its content comes from outside the package, so it is data: `check` limits its size and nesting and refuses a schema that
refers to anything but itself (a `$ref` must start with `#` and resolve inside the schema; nothing is ever fetched).
A listing a live server gives that differs from the stored interface is reported by `drift`, never applied.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Any
from urllib.parse import unquote

from mbse_runtime.toolspec import schema_problem

MAX_TOOLS = 1000
MAX_PROMPTS = 500
MAX_RESOURCES = 2000
MAX_TEMPLATES = 500
MAX_NAME = 128
MAX_URI = 2048
MAX_DESCRIPTION = 16 * 1024
MAX_SCHEMA_CHARS = 64 * 1024
MAX_SCHEMA_DEPTH = 32
MAX_TOTAL_CHARS = 4 * 1024 * 1024
_REFERENCES = ("$ref", "$dynamicRef", "$recursiveRef")
_DATA = ("enum", "const", "default", "examples", "example")  # keywords whose value is data, not a schema
_BY_NAME = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies")  # {name: schema}
_NAMED = 5  # names a drift warning lists per kind


class InterfaceError(ValueError):
    """A stored interface breaks a limit, or a schema in it is invalid or refers outside itself."""


def canonical(schema: Any) -> str:
    """A schema as text with its keys in order, so two schemas that mean the same compare equal."""
    return json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _depth(value: Any, level: int = 1) -> int:
    if level > MAX_SCHEMA_DEPTH:
        return level
    children: Sequence[Any] = list(value.values()) if isinstance(value, Mapping) else value if isinstance(value, list) else []
    return max((_depth(child, level + 1) for child in children), default=level)


def _references(value: Any) -> Iterator[tuple[str, Any]]:
    """Every `$ref`-like keyword in a schema with its value: not a property that has such a name, nor text in data."""
    if isinstance(value, Mapping):
        for name, item in value.items():
            if name in _DATA:
                continue
            if name in _REFERENCES:
                yield name, item
            elif name in _BY_NAME and isinstance(item, Mapping):
                for schema in item.values():
                    yield from _references(schema)
            else:
                yield from _references(item)
    elif isinstance(value, list):
        for item in value:
            yield from _references(item)


def _resolves(schema: Any, pointer: str) -> bool:
    """Whether a `#/a/b` pointer names something inside `schema` (`#` alone is the schema itself)."""
    if pointer == "#":
        return True
    if not pointer.startswith("#/"):
        return False
    node = schema
    for raw in unquote(pointer[2:]).split("/"):
        part = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return False
    return True


def check_schema(schema: Any, where: str) -> None:
    """A schema is an object schema within the limits, valid, and refers only to itself."""
    if not isinstance(schema, Mapping):
        raise InterfaceError(f"{where}: the schema must be an object")
    if len(canonical(schema)) > MAX_SCHEMA_CHARS:
        raise InterfaceError(f"{where}: the schema is larger than {MAX_SCHEMA_CHARS} characters")
    if _depth(schema) > MAX_SCHEMA_DEPTH:
        raise InterfaceError(f"{where}: the schema is nested deeper than {MAX_SCHEMA_DEPTH} levels")
    for keyword, target in _references(schema):
        if not isinstance(target, str) or not target.startswith("#"):
            raise InterfaceError(f"{where}: {keyword} refers outside the schema (only references starting with # are allowed)")
        if not _resolves(schema, target):
            raise InterfaceError(f"{where}: {keyword} {target!r} names nothing inside the schema")
    if (problem := schema_problem(schema)) is not None:
        raise InterfaceError(f"{where}: the schema is not valid JSON Schema: {problem}")


def check(key: str, spec: Mapping[str, Any]) -> None:
    """Rejects a server description whose `interface` breaks the limits or holds a schema that is invalid or refers
    outside itself; the message names the server and the entry."""
    stored = spec.get("interface")
    if stored is None:
        return
    where = f"MCP server {key!r} interface"
    if not isinstance(stored, Mapping):
        raise InterfaceError(f"{where} must be an object")
    for field, limit in (
        ("tools", MAX_TOOLS),
        ("prompts", MAX_PROMPTS),
        ("resources", MAX_RESOURCES),
        ("resource_templates", MAX_TEMPLATES),
    ):
        if len(stored.get(field) or ()) > limit:
            raise InterfaceError(f"{where} has more than {limit} {field.replace('_', ' ')}")
    if len(canonical(stored)) > MAX_TOTAL_CHARS:
        raise InterfaceError(f"{where} is larger than {MAX_TOTAL_CHARS} characters")
    seen: set[str] = set()
    for tool in stored.get("tools") or ():
        name = str(tool.get("name", ""))
        if name in seen:
            raise InterfaceError(f"{where}: tool {name!r} is listed twice")
        seen.add(name)
        check_schema(tool.get("parameters"), f"{where}: tool {name!r} parameters")
        if tool.get("output_schema") is not None:
            check_schema(tool["output_schema"], f"{where}: tool {name!r} output_schema")


class Interface:
    """A server's stored interface, read for the runtime: its tools by name, in the order they were stored."""

    def __init__(self, stored: Mapping[str, Any]) -> None:
        self.tools: dict[str, Mapping[str, Any]] = {str(tool["name"]): tool for tool in stored.get("tools") or ()}

    @classmethod
    def of(cls, connection: Mapping[str, Any]) -> Interface | None:
        """The interface of a connection, None when its description has none (the server's own listing is used)."""
        stored = connection.get("interface")
        return cls(stored) if isinstance(stored, Mapping) else None

    def parameters(self, tool: str) -> dict[str, Any]:
        return dict(self.tools[tool].get("parameters") or {"type": "object", "properties": {}})

    def description(self, tool: str) -> str:
        return str(self.tools[tool].get("description") or "")

    def annotations(self, tool: str) -> dict[str, Any]:
        """The tool's annotations; a name the runtime tags a tool with (`mbse_server`, ...) is never one of them."""
        given = self.tools[tool].get("annotations") or {}
        return {name: value for name, value in given.items() if not name.startswith("mbse_")}

    def drift(self, listed: Mapping[str, Any]) -> str | None:
        """The one warning a live listing earns: tools the interface does not have (not offered), stored tools the server
        no longer lists, and tools whose schema differs (the stored one is used). `listed` maps a live tool's name to its
        input schema. None when the listing matches."""
        unlisted = [name for name in listed if name not in self.tools]
        gone = [name for name in self.tools if name not in listed]
        changed = [
            name for name in self.tools if name in listed and canonical(dict(listed[name] or {})) != canonical(self.parameters(name))
        ]
        parts: list[str] = []
        if unlisted:
            parts.append(f"{_count(unlisted, 'live tool')} not in its stored interface and not offered ({_names(unlisted)})")
        if gone:
            parts.append(f"{_count(gone, 'stored tool')} no longer listed by the server ({_names(gone)})")
        if changed:
            parts.append(f"the schema of {_names(changed)} differs from the stored one (the stored schema is used)")
        return "; ".join(parts) if parts else None


def _count(names: list[str], noun: str) -> str:
    return f"{len(names)} {noun}{'' if len(names) == 1 else 's'}" + (" is" if len(names) == 1 else " are")


def _names(names: list[str]) -> str:
    shown = ", ".join(names[:_NAMED])
    return shown + (f" and {len(names) - _NAMED} more" if len(names) > _NAMED else "")
