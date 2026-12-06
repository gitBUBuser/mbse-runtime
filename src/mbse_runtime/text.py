# SPDX-License-Identifier: Apache-2.0
"""Leaf text helpers shared across offline stubs, handlers, and IR loading: URI `{param}` templates and data-bound text."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

URI_PARAMETER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def bound_text(value: Any) -> str | None:
    """A definition from data: its text, or None (fall back to the step's own) for None or whitespace-only text."""
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    return text if text.strip() else None


def fill_uri(template: str, values: Mapping[str, Any]) -> str:
    """A URI template with its `{name}` parts filled from `values` (unbound `{name}` stays literal)."""
    return URI_PARAMETER.sub(lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), template)


def uri_filler(
    uri: str,
    bindings: Mapping[str, Callable[[Mapping[str, Any]], Any]],
    *,
    normalize: Callable[[str], str] | None = None,
) -> Callable[[Mapping[str, Any]], str]:
    """Compiles a URI template once into literal segments and bound value getters (unbound `{name}` stays literal)."""
    parts: list[str | Callable[[Mapping[str, Any]], Any]] = []
    last = 0
    for match in URI_PARAMETER.finditer(uri):
        raw = match.group(1)
        name = raw if raw in bindings else (normalize(raw) if normalize is not None else raw)
        if name in bindings:
            if match.start() > last:
                parts.append(uri[last : match.start()])
            parts.append(bindings[name])
            last = match.end()
    if last < len(uri) or not parts:
        parts.append(uri[last:])
    if len(parts) == 1 and isinstance(parts[0], str):
        literal = parts[0]
        return lambda _state: literal

    def fill(state: Mapping[str, Any]) -> str:
        return "".join(part if isinstance(part, str) else str(part(state)) for part in parts)

    return fill


def uri_pattern(uri: str) -> re.Pattern[str]:
    """Regex matching concrete URIs against a `{param}` URI template."""
    literals: list[str] = []
    last = 0
    for match in URI_PARAMETER.finditer(uri):
        literals.append(uri[last : match.start()])
        last = match.end()
    literals.append(uri[last:])
    return re.compile(".+?".join(re.escape(part) for part in literals), re.DOTALL)
