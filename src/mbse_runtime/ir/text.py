# SPDX-License-Identifier: Apache-2.0
"""Placeholders in model text: one implementation for agent instructions, approval questions
and team leads, compiled once at load.

`{{key}}` (spaces allowed inside the braces) reads a value by name; `{{Block.prop}}` reads a SysML block's property.
`expand` replaces every token in ONE pass over the text: a filled value is never scanned again, so a value (a model's
answer, a user's text) that happens to contain `{{...}}` reaches the model as typed. A name that is not known, and a
block or property that does not exist, stay as typed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from typing import Any

from mbse_runtime.text import (
    URI_PARAMETER,
    UnfilledPlaceholder,
    bound_text,
    fill_uri,
    placeholders_of,
    resolve,
    snake,
    uri_filler,
    uri_pattern,
    value_text,
)

__all__ = [
    "BLOCK_TOKEN",
    "PLACEHOLDER",
    "URI_PARAMETER",
    "UnfilledPlaceholder",
    "block_references",
    "bound_text",
    "expand",
    "fill_uri",
    "filler",
    "placeholders",
    "placeholders_of",
    "resolve",
    "snake",
    "uri_filler",
    "uri_pattern",
    "value_text",
]

PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
BLOCK_TOKEN = re.compile(r"\{\{\s*([^{}.]+?)\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


def placeholders(text: str, keys: Collection[str]) -> list[tuple[str, str]]:
    """The distinct (token, key) pairs of `text` whose key is in `keys`, in order of first appearance."""
    pairs = dict.fromkeys((m.group(0), m.group(1)) for m in PLACEHOLDER.finditer(text))
    return [(token, key) for token, key in pairs if key in keys]


_TOKEN = re.compile(PLACEHOLDER.pattern + "|" + BLOCK_TOKEN.pattern)


def expand(
    text: str,
    values: Mapping[str, Any],
    *,
    known: Collection[str] | None = None,
    blocks: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """`text` with every `{{name}}` and `{{Block.prop}}` token replaced once, in one pass.

    `{{name}}` is filled with `str(values.get(name, ""))` when the name is known (`known`, else the keys of `values`),
    else left as typed. `{{Block.prop}}` is filled with `str()` of the property of the block of that name (else the
    one whose name matches ignoring case) in `blocks`; an unknown block or property is left as typed."""
    if "{{" not in text:
        return text
    names = values if known is None else known

    def fill(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            name = match.group(1)
            return str(values.get(name, "")) if name in names else match.group(0)
        fields = _block(blocks, match.group(2).strip()) if blocks else None
        return str(fields[match.group(3)]) if fields is not None and match.group(3) in fields else match.group(0)

    return _TOKEN.sub(fill, text)


def _block(blocks: Mapping[str, Mapping[str, Any]], name: str) -> Mapping[str, Any] | None:
    if name in blocks:
        return blocks[name]
    folded = name.casefold()
    return next((fields for key, fields in blocks.items() if key.casefold() == folded), None)


def filler(text: str, keys: Collection[str]) -> Callable[[Mapping[str, Any]], str]:
    """`text` with its `{{key}}` placeholders filled from a state (`expand`): compiled once, called per run."""
    if not placeholders(text, keys):
        return lambda _state: text
    return lambda state: expand(text, state, known=keys)


def block_references(text: str) -> list[tuple[str, str, str]]:
    """Every {{Block.prop}} token: (exact token, block name, property key), in order."""
    return [(m.group(0), m.group(1).strip(), m.group(2)) for m in BLOCK_TOKEN.finditer(text)]
