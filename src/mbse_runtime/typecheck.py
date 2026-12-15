# SPDX-License-Identifier: Apache-2.0
"""Type checks at the boundary of a «callActivity»: the values a call passes in and takes back, against the types the
called activity declares for its keys (`Key.type` in the IR, a type written as text).

    str | int | float | bool | list | list[T] | dict | dict[str, T] | Any | T | None | <data type name>
    markdown and code are str; a name the model's `data_types` defines is a dict.

A key with no type, an `Any` type, text that is not a type, or a name nothing defines is never checked. An `int` takes
an int (not a bool) or a float with a whole value; a `float` takes an int or a float; `None` fits only `T | None` and
`Any`. A list or dict is checked item by item. Setting `checks.call_types` (MBSE_CHECK_CALL_TYPES): `error` (default)
fails the call step with `CallTypeError`, `warn` logs a warning and goes on, `off` checks nothing.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mbse_runtime.errors import CallTypeError

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.typecheck")

MODES = ("error", "warn", "off")
_TEXT = ("str", "markdown", "code")
_PREVIEW = 40


@dataclass(frozen=True)
class _Type:
    """A parsed type: kind is str, int, float, bool, list, dict, named, optional or any; inner = item / value / base type."""

    kind: str
    inner: _Type | None = None


def call_type_mode(rt: Runtime) -> str:
    """Setting checks.call_types (MBSE_CHECK_CALL_TYPES): error (default), warn or off; anything else is reported and ignored."""
    mode = str(rt.settings.setting("checks.call_types", env="MBSE_CHECK_CALL_TYPES", model="error")).strip().lower()
    if mode not in MODES:
        log.warning("checks.call_types ignored: %r is not one of %s", mode, ", ".join(MODES))
        return "error"
    return mode


def compile_type(text: str | None, data_types: Collection[str] = ()) -> Callable[[Any], str | None] | None:
    """The check of a declared type: `check(value)` returns None when the value fits, else what is wrong ("expects int,
    got str 'abc'"). None when the type is never checked (no type, Any, not a type, an undefined name)."""
    declared = (text or "").strip()
    parsed = _parse(declared, frozenset(data_types)) if declared else None
    if parsed is None or parsed.kind == "any":
        return None

    def check(value: Any) -> str | None:
        problem = _problem(parsed, value, "")
        if problem is None:
            return None
        path, found = problem
        return f"expects {declared}, got {found}" + (f" at {path}" if path else "")

    return check


def _parse(text: str, names: frozenset[str]) -> _Type | None:
    if not text:
        return None
    parts = _split(text, "|")
    if len(parts) == 2 and sum(part == "None" for part in parts) == 1:
        base = _parse(next(part for part in parts if part != "None"), names)
        return None if base is None else _Type("optional", base)
    if len(parts) != 1:
        return None
    if text in _TEXT:
        return _Type("str")
    if text in ("int", "float", "bool", "Any"):
        return _Type("any" if text == "Any" else text)
    if text in ("list", "dict"):
        return _Type(text)
    for head in ("list", "dict"):
        if text.startswith(head + "[") and text.endswith("]"):
            inner = text[len(head) + 1 : -1]
            if head == "dict":
                key, _, inner = inner.partition(",")
                if key.strip() != "str":
                    return None
            item = _parse(inner.strip(), names)
            return None if item is None else _Type(head, item)
    return _Type("named") if text in names else None


def _split(text: str, separator: str) -> list[str]:
    parts: list[str] = []
    depth, start = 0, 0
    for index, char in enumerate(text):
        depth += (char == "[") - (char == "]")
        if char == separator and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    parts.append(text[start:].strip())
    return parts


def _problem(kind: _Type, value: Any, path: str) -> tuple[str, str] | None:
    """None when `value` fits; else (the path of the item inside the value, what was found)."""
    if kind.kind == "optional":
        return None if value is None or kind.inner is None else _problem(kind.inner, value, path)
    if not _fits(kind.kind, value):
        return path, _describe(value)
    if kind.inner is None or kind.kind not in ("list", "dict"):
        return None
    pairs = enumerate(value) if kind.kind == "list" else value.items()
    for index, item in pairs:
        problem = _problem(kind.inner, item, f"{path}[{index!r}]")
        if problem is not None:
            return problem
    return None


def _fits(kind: str, value: Any) -> bool:
    if kind == "str":
        return isinstance(value, str)
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "int":
        return (isinstance(value, int) and not isinstance(value, bool)) or (isinstance(value, float) and value.is_integer())
    if kind == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "list":
        return isinstance(value, list)
    return isinstance(value, dict)  # dict, named


def _describe(value: Any) -> str:
    text = repr(value)
    return f"{type(value).__name__} {text if len(text) <= _PREVIEW else text[: _PREVIEW - 1] + '…'}"


def report(rt: Runtime, mode: str, error: CallTypeError) -> None:
    """A mismatch under `warn`: logged and sent as a `log` event; under `error` it is raised."""
    if mode == "error":
        raise error
    log.warning("%s", error)
    from mbse_runtime.context import RUN

    run = RUN.get()
    rt.events.emit("log", run_path=run.path if run is not None else "", level="warning", message=str(error))


def check_boundary(
    rt: Runtime, step: str, role: str, param: str, key: str, callee: str, check: Callable[[Any], str | None], value: Any
) -> None:
    """One value at a call boundary: `role` is "argument" or "result"; `param` the callee's key, `key` the caller's key
    a result is written to (unused for an argument)."""
    mode = call_type_mode(rt)
    if mode == "off":
        return
    problem = check(value)
    if problem is not None:
        where = f"argument {param!r} of" if role == "argument" else f"result {param!r} of"
        into = f" (written to key {key!r})" if role == "result" else ""
        report(rt, mode, CallTypeError(f"call step {step!r}: {where} «activity» {callee!r}{into} {problem}"))
