# SPDX-License-Identifier: Apache-2.0
"""Leaf text helpers shared across offline stubs, handlers, and IR loading: URI `{param}` templates and data-bound text.

One rule fills a URI template, wherever it is filled:

- `resolve`: the name of a `{placeholder}` wins; else the legacy snake_case alias (`{userId}` takes `user_id`), only when
  no other placeholder is named that or wants it too;
- `value_text`: a string is itself, anything else compact JSON;
- only the filled text is percent-encoded, once, as UTF-8: `:` and `@` stay readable except in the host part, and a
  placeholder that opens the template (it holds the scheme) is inserted as written;
- a placeholder nothing fills raises `UnfilledPlaceholder`, before anything is requested; so does a value that would
  turn its part of the address into "." or "..", which URL libraries collapse however it is encoded (not checked
  when the template opens with a placeholder).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Mapping
from typing import Any
from urllib.parse import quote

URI_PARAMETER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def bound_text(value: Any) -> str | None:
    """A definition from data: its text, or None (fall back to the step's own) for None or whitespace-only text."""
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    return text if text.strip() else None


class UnfilledPlaceholder(RuntimeError):
    """A `{placeholder}` of a resource URI has no usable value: nothing was requested. A failure of category `tool`; a
    retry cannot give it one."""

    mbse_category = "tool"
    mbse_retry = False

    def __init__(self, uri: str, problem: str) -> None:
        super().__init__(f"Resource {uri!r}: {problem}, so nothing was read.")


def snake(name: str) -> str:
    """Convert camelCase and separator-delimited names to snake_case."""
    out: list[str] = []
    separated = True
    for i, c in enumerate(name):
        if c.isascii() and c.isalnum():
            if c.isupper() and i > 0 and name[i - 1].islower() and not separated:
                out.append("_")
            out.append(c.lower())
            separated = False
        elif not separated:
            out.append("_")
            separated = True
    return "".join(out).strip("_")


def placeholders_of(uri: str) -> list[str]:
    """The distinct `{name}` parts of a URI template, in order."""
    return list(dict.fromkeys(m.group(1) for m in URI_PARAMETER.finditer(uri)))


def resolve(placeholders: Collection[str], names: Collection[str]) -> dict[str, str]:
    """Which of `names` fills each placeholder (the placeholders nothing fills are left out). The exact name wins; else
    the snake_case alias, if no placeholder has that very name and no other placeholder wants it too."""
    wanted = [snake(p) for p in placeholders if p not in names]
    found: dict[str, str] = {}
    for placeholder in placeholders:
        if placeholder in names:
            found[placeholder] = placeholder
            continue
        alias = snake(placeholder)
        if alias in names and alias not in placeholders and wanted.count(alias) == 1:
            found[placeholder] = alias
    return found


def value_text(value: Any) -> str:
    """A value as the text of a URI part, a prompt argument or a function parameter."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _safe(uri: str, at: int) -> str | None:
    """What stays unencoded in the value of the placeholder at `at`: None = all of it (it opens the template)."""
    if at == 0:
        return None
    scheme = uri.find("://")
    if scheme >= 0:
        start = scheme + 3
        end = next((i for i in range(start, len(uri)) if uri[i] in "/?#"), len(uri))
        if start <= at < end:
            return ""  # the host part: ":" and "@" separate the port and the login there
    return ":@"


def _unfilled(uri: str, placeholder: str, why: str) -> UnfilledPlaceholder:
    return UnfilledPlaceholder(uri, f"nothing fills {{{placeholder}}} ({why})")


def _check_dots(uri: str, filled: str) -> None:
    """Raises when a value made a part of the address "." or "..". Values never add a "/" (it is encoded), so the parts
    of the template and of the filled address pair up."""
    for part, made in zip(uri.split("/"), filled.split("/"), strict=True):
        found = URI_PARAMETER.search(re.split(r"[?#]", part)[0])
        shown = re.split(r"[?#]", made)[0]
        if found and shown in (".", ".."):
            raise UnfilledPlaceholder(uri, f"the value of {{{found.group(1)}}} would turn a part of the address into {shown!r}")


def uri_filler(
    uri: str,
    bindings: Mapping[str, Callable[[Mapping[str, Any]], Any]],
    *,
    keys: Mapping[str, str] | None = None,
) -> Callable[[Mapping[str, Any]], str]:
    """Compiles a URI template once into literal segments and value getters. `bindings`: the getter of each name that
    may fill a placeholder (`resolve`); `keys`: the state key a name reads, for the message of a value that is absent."""
    found = resolve(placeholders_of(uri), bindings)

    def part(placeholder: str, safe: str | None) -> Callable[[Mapping[str, Any]], str]:
        name = found.get(placeholder)

        def fill_one(state: Mapping[str, Any]) -> str:
            if name is None:
                alias = snake(placeholder)
                why = "more than one placeholder or name could be meant" if alias in bindings else "nothing is bound to it"
                raise _unfilled(uri, placeholder, why)
            absent = f"the key {keys[name]!r} has no value" if keys and name in keys else "its value is absent"
            try:
                value = bindings[name](state)
            except ValueError as error:
                if getattr(error, "mbse_missing", False):
                    raise _unfilled(uri, placeholder, absent) from None
                raise
            if value is None:
                raise _unfilled(uri, placeholder, absent)
            text = value_text(value)
            return text if safe is None else quote(text, safe=safe)

        return fill_one

    parts: list[str | Callable[[Mapping[str, Any]], str]] = []
    last = 0
    for match in URI_PARAMETER.finditer(uri):
        if match.start() > last:
            parts.append(uri[last : match.start()])
        parts.append(part(match.group(1), _safe(uri, match.start())))
        last = match.end()
    if last < len(uri) or not parts:
        parts.append(uri[last:])

    def fill(state: Mapping[str, Any]) -> str:
        filled = "".join(p if isinstance(p, str) else p(state) for p in parts)
        if not URI_PARAMETER.match(uri):  # an opening placeholder is inserted as written: it may hold "/"
            _check_dots(uri, filled)
        return filled

    return fill


def fill_uri(template: str, values: Mapping[str, Any]) -> str:
    """A URI template filled from `values` by name (`uri_filler`)."""
    getters = {name: lambda _state, value=value: value for name, value in values.items()}
    return uri_filler(template, getters)({})


def uri_pattern(uri: str) -> re.Pattern[str]:
    """Regex matching concrete URIs against a `{param}` URI template: a placeholder stands for one part (no "/"), one
    that opens the template for anything."""
    out: list[str] = []
    last = 0
    for match in URI_PARAMETER.finditer(uri):
        out.append(re.escape(uri[last : match.start()]))
        out.append(".+?" if match.start() == 0 else "[^/]+")
        last = match.end()
    out.append(re.escape(uri[last:]))
    return re.compile("".join(out), re.DOTALL)
