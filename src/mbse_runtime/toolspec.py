# SPDX-License-Identifier: Apache-2.0
"""What an agent's tool loop sees of a tool: the shape shared by `@tool` functions, MCP server tools and
activities called as tools. LLM clients turn `parameters` into the provider's tool schema."""

from __future__ import annotations

import importlib
import re
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any


class ToolErrorReply(RuntimeError):
    """A tool that answered with an error result it means the model to read (an MCP tool's `isError` reply). `text` is
    what the model is told; the message is the failure a step shows when the step fails instead. The tool loop
    returns `text` unless the failure fails the step (`failing_tools`, `fail_step`)."""

    mbse_category = "tool"

    def __init__(self, message: str, text: str | None = None) -> None:
        super().__init__(message)
        self.text = message if text is None else text


def error_report(server: str, text: str, tool: str | None = None) -> str:
    """The failure a step shows when an MCP server answered it with an error, live or as a dry-run answer."""
    return f"MCP server {server!r}: " + (f"tool {tool!r} reported an error: {text}" if tool is not None else text)


class ToolBlocked(RuntimeError):
    """A call the `before_tool` hook stopped: nothing ran. A failure of category `tool`; a retry cannot change a policy."""

    mbse_category = "tool"
    mbse_retry = False

    def __init__(self, tool: str) -> None:
        super().__init__(f"Tool {tool!r}: the call was blocked by a policy.")


class ToolDenied(RuntimeError):
    """A call a person denied (or the question's default did): nothing ran. A failure of category `tool`; a retry must
    not ask the person again."""

    mbse_category = "tool"
    mbse_retry = False

    def __init__(self, tool: str) -> None:
        super().__init__(f"Tool {tool!r}: the call was denied by a person.")


class ToolNotReviewed(RuntimeError):
    """A direct call of a tool the server's stored interface does not list: nothing ran. A failure of category `tool`; a
    retry cannot change what was reviewed."""

    mbse_category = "tool"
    mbse_retry = False

    def __init__(self, tool: str, server: str) -> None:
        super().__init__(
            f"Tool {tool!r} is not in the stored interface of MCP server {server!r}: review it with Fetch from server, or remove the step."
        )


@dataclass
class ToolSpec:
    """One tool.

    name: the name the model sees and calls.
    description: what it does (the model reads it).
    parameters: a JSON Schema object of its arguments (`{"type": "object", "properties": ..., "required": [...]}`).
    run: called with the model's arguments (a dict); its result goes back to the model as text.
    metadata: runtime tags, e.g. {"mbse_server": "exec"} on an MCP server's tool (tool approvals read it);
        {"mbse_args": "unchecked"} on a tool whose arguments cannot be checked (a name only, no schema).
    """

    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[dict[str, Any]], Awaitable[Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    async def ainvoke(self, args: dict[str, Any]) -> Any:
        return await self.run(args)


def check_arguments(args: dict[str, Any] | None, parameters: Mapping[str, Any]) -> dict[str, Any]:
    """A model's arguments to a tool, checked against the tool's `parameters` with `jsonschema` (in the dialect the schema
    names, `dialect`; no coercion) - the one check of `@tool` functions, MCP tools and activities called as tools. A
    mismatch raises `jsonschema.ValidationError`; the tool loop reports it back to the model as the tool's failure. A
    schema that is no JSON Schema raises `jsonschema.SchemaError`. Returns a copy."""
    given = dict(args or {})
    schema = dict(parameters)
    validator = dialect(schema)
    validator.check_schema(schema, format_checker=None)
    best_match = importlib.import_module("jsonschema.exceptions").best_match
    error: Exception | None = best_match(validator(schema, registry=registry()).iter_errors(given))
    if error is not None:
        raise error
    return given


def schema_problem(schema: Mapping[str, Any]) -> str | None:
    """Why `schema` is not valid JSON Schema in its dialect; None when it is."""
    import jsonschema

    try:
        dialect(schema).check_schema(dict(schema), format_checker=None)
    except jsonschema.SchemaError as error:
        return str(error.message)
    return None


def dialect(schema: Mapping[str, Any]) -> Any:
    """The validator class for the JSON Schema dialect `$schema` names, from draft 4 on. A schema that names none is Draft
    2020-12, as MCP says; so is one that names a dialect not known here."""
    validators: Any = importlib.import_module("jsonschema.validators")
    default = validators.Draft202012Validator
    found = validators.validator_for(schema, default=default) if isinstance(schema.get("$schema"), str) else default
    return _lenient(default if found is validators.Draft3Validator else found)


def registry() -> Any:
    """Where a validator finds what a `$ref` names: in the schema itself and in the JSON Schema drafts, nowhere else. A
    tool's schema is outside data, and `jsonschema` left to its default fetches any address it names, a local file too."""
    return importlib.import_module("referencing").Registry()


_BY_PATTERN = ("pattern", "patternProperties", "additionalProperties", "unevaluatedProperties")  # the rules that match patterns
_BY_REFERENCE = ("$ref", "$dynamicRef", "$recursiveRef", "unevaluatedItems")  # the rules that follow a reference


@lru_cache(maxsize=8)
def _lenient(validator: Any) -> Any:
    """`validator` without the rules this host cannot read; the server that wrote them checks them. That is a pattern that is
    no Python one (JSON Schema patterns are ECMA-262 regular expressions: `\\p{L}` is valid there), and a reference to
    something outside the schema (`registry`)."""
    unreadable = (re.error, importlib.import_module("referencing.exceptions").Unresolvable)

    def lenient(rule: Any) -> Any:
        def check(given: Any, value: Any, instance: Any, schema: Any) -> Iterator[Any]:
            try:
                yield from rule(given, value, instance, schema) or ()
            except unreadable:
                return

        return check

    validators: Any = importlib.import_module("jsonschema.validators")
    rules = {name: validator.VALIDATORS[name] for name in (*_BY_PATTERN, *_BY_REFERENCE) if name in validator.VALIDATORS}
    return validators.extend(validator, {name: lenient(rule) for name, rule in rules.items()})
