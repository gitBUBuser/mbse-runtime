# SPDX-License-Identifier: Apache-2.0
"""Placeholders in model text: one implementation for agent instructions, approval questions
and team leads, compiled once at load.

`{{key}}` (spaces allowed inside the braces) reads a state key; the exact token spelling is what gets replaced. Each
distinct (token, key) pair, in order of first appearance and only for keys of the activity, is replaced one after the
other by `str(state.get(key, ""))`, as the generated code did, so a value that itself contains a later token is
replaced again. `{{Block.prop}}` reads a SysML block's property (`block_references`).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from typing import Any

from mbse_runtime.text import URI_PARAMETER, bound_text, fill_uri, uri_filler, uri_pattern

__all__ = [
    "BLOCK_TOKEN",
    "PLACEHOLDER",
    "URI_PARAMETER",
    "block_references",
    "bound_text",
    "fill_uri",
    "filler",
    "placeholders",
    "uri_filler",
    "uri_pattern",
]

PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
BLOCK_TOKEN = re.compile(r"\{\{\s*([^{}.]+?)\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


def placeholders(text: str, keys: Collection[str]) -> list[tuple[str, str]]:
    """The distinct (token, key) pairs of `text` whose key is in `keys`, in order of first appearance."""
    pairs = dict.fromkeys((m.group(0), m.group(1)) for m in PLACEHOLDER.finditer(text))
    return [(token, key) for token, key in pairs if key in keys]


def filler(text: str, keys: Collection[str]) -> Callable[[Mapping[str, Any]], str]:
    """`text` with its placeholders filled from a state: compiled once, called per run."""
    pairs = placeholders(text, keys)
    if not pairs:
        return lambda _state: text

    def fill(state: Mapping[str, Any]) -> str:
        result = text
        for token, key in pairs:
            result = result.replace(token, str(state.get(key, "")))
        return result

    return fill


def block_references(text: str) -> list[tuple[str, str, str]]:
    """Every {{Block.prop}} token: (exact token, block name, property key), in order."""
    return [(m.group(0), m.group(1).strip(), m.group(2)) for m in BLOCK_TOKEN.finditer(text)]
