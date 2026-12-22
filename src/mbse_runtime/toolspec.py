# SPDX-License-Identifier: Apache-2.0
"""What an agent's tool loop sees of a tool: the shape shared by `@tool` functions, MCP server tools and
activities called as tools. LLM clients turn `parameters` into the provider's tool schema."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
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


def check_arguments(args: dict[str, Any] | None, parameters: dict[str, Any]) -> dict[str, Any]:
    """A model's arguments to a tool, checked against the tool's `parameters` with `jsonschema` (Draft 2020-12, no
    coercion) - the one check of `@tool` functions and activities called as tools. A mismatch raises
    `jsonschema.ValidationError`; the tool loop reports it back to the model as the tool's failure. Returns a copy."""
    import jsonschema

    given = dict(args or {})
    jsonschema.validate(given, parameters, cls=jsonschema.Draft202012Validator)
    return given
