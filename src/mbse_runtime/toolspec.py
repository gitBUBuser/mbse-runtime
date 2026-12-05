# SPDX-License-Identifier: Apache-2.0
"""What an agent's tool loop sees of a tool: the shape shared by `@tool` functions, MCP server tools and
activities called as tools. LLM clients turn `parameters` into the provider's tool schema."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolSpec:
    """One tool.

    name: the name the model sees and calls.
    description: what it does (the model reads it).
    parameters: a JSON Schema object of its arguments (`{"type": "object", "properties": ..., "required": [...]}`).
    run: called with the model's arguments (a dict); its result goes back to the model as text.
    metadata: runtime tags, e.g. {"mbse_server": "exec"} on an MCP server's tool (tool approvals read it).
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
