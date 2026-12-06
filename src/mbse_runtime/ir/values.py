# SPDX-License-Identifier: Apache-2.0
"""Value sources (ValueRef): where a binding slot of the IR gets its value.

Every slot that reads a value - a call's arguments, a «code» step's inputs, a signal's payload, a team's inputs, a
tool step's arguments - holds one `kind`-tagged ValueRef (`ir/schema.json` `#/$defs/ValueRef`):

    {"kind": "key", "key": "subtask", "path": ["customer", "email"], "optional": true}   a state read
    {"kind": "lit", "value": 3}                                                            a JSON constant
    {"kind": "expr", "id": "e_01", "reads": ["session"], "source": "session + ':sub'"}    a function in expressions.py

A ValueRef is compiled once, when the model is loaded, into a plain callable `value(state) -> Any`, so a step pays
no dispatch per read. `reads` and `source` are metadata (static analysis, readable diffs); the runtime ignores them.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import Any

Value = Callable[[Mapping[str, Any]], Any]
PathStep = str | int

_MISSING = object()


class ValueRefError(ValueError):
    """A ValueRef that cannot be compiled (an unknown kind or expression) or read (a missing key or path)."""


def compile_value(ref: Mapping[str, Any], expressions: Any = None, *, where: str = "") -> Value:
    """`ref` as a callable `value(state)`. `expressions`: the package's `expressions` module (or any object whose
    attributes are the expression functions); `where` names the slot in error messages ("Run the approved command:
    arguments.command")."""
    kind = ref.get("kind")
    if kind == "key":
        return _key(str(ref["key"]), tuple(ref.get("path") or ()), bool(ref.get("optional", False)), where)
    if kind == "lit":
        return _literal(ref.get("value"))
    if kind == "expr":
        name = str(ref["id"])
        if name.startswith("_") or not name.isidentifier():
            raise ValueRefError(f"{where or 'a value'}: invalid expression identifier {name!r}")
        function = getattr(expressions, name, None) if expressions is not None else None
        if function is None or not callable(function):
            raise ValueRefError(f"{where or 'a value'}: expressions.py has no function {name}")
        return function
    raise ValueRefError(f"{where or 'a value'}: unknown value kind {kind!r}")


def compile_values(
    refs: Mapping[str, Mapping[str, Any]], expressions: Any = None, *, where: str = ""
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """A mapping of slot name -> ValueRef as one callable `values(state) -> {name: value}`, in the mapping's order."""
    compiled = [(name, compile_value(ref, expressions, where=f"{where}.{name}" if where else name)) for name, ref in refs.items()]

    def values(state: Mapping[str, Any]) -> dict[str, Any]:
        return {name: value(state) for name, value in compiled}

    return values


def _key(key: str, path: tuple[PathStep, ...], optional: bool, where: str) -> Value:
    if not path:
        if optional:
            return lambda state: state.get(key)

        def read(state: Mapping[str, Any]) -> Any:
            # Every declared key of an activity is in its state, and the loader checks that `key` is declared, so
            # this only fails for a state built by hand (a test, an embedding) that lacks the key.
            try:
                return state[key]
            except KeyError:
                raise ValueRefError(f"{where or key}: the state has no key {key!r}") from None

        return read

    def walk(state: Mapping[str, Any]) -> Any:
        value: Any = state.get(key, _MISSING)
        for step in path:
            if value is _MISSING:
                break
            try:
                value = value[step]
            except (KeyError, IndexError, TypeError):
                value = _MISSING
        if value is _MISSING:
            if optional:
                return None
            raise ValueRefError(f"{where or key}: {key}{''.join(f'[{step!r}]' for step in path)} is missing")
        return value

    return walk


def _literal(value: Any) -> Value:
    is_mutable = isinstance(value, (dict, list))
    if is_mutable:
        # copied on every read: a run (or a warm process reusing the model) must never mutate the loaded model
        return lambda _state: copy.deepcopy(value)
    return lambda _state: value
