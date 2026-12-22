# SPDX-License-Identifier: Apache-2.0
"""Value sources (ValueRef): where a binding slot of the IR gets its value.

Every slot that reads a value - a call's arguments, a «code» step's inputs, a signal's payload, a team's inputs, a
tool step's arguments - holds one `kind`-tagged ValueRef (`ir/schema.json` `#/$defs/ValueRef`):

    {"kind": "key", "key": "subtask", "path": ["customer", "email"], "optional": true}   a state read
    {"kind": "lit", "value": 3}                                                            a JSON constant
    {"kind": "expr", "id": "e_01", "reads": ["session"], "source": "session + ':sub'"}    a function in expressions.py
    {"kind": "calc", "name": "template", "inputs": {...}}                                  a pure calculation (ir/calc.py)
    {"kind": "prompt_file", "path": "prompts/main/a.md"}                                   a prompt file (read once at load)
    {"kind": "record_from_keys", "keys": [{"kind": "key", "key": "topic"}]}                a dict of state keys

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


class MissingValueError(ValueRefError):
    """The value of a key, or of a path into it, is not there."""

    mbse_missing = True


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
    if kind == "calc":
        return _calc(ref, expressions, where)
    if kind == "record_from_keys":
        return _record(ref, where)
    if kind == "prompt_file":
        raise ValueRefError(f"{where or 'a value'}: prompt file {ref.get('path')!r} was not read (the loader reads prompt files)")
    raise ValueRefError(f"{where or 'a value'}: unknown value kind {kind!r}")


def _calc(ref: Mapping[str, Any], expressions: Any, where: str) -> Value:
    from mbse_runtime.ir.calc import compile_calc

    return compile_calc(ref, lambda inner, label: compile_value(inner, expressions, where=label), where=where)


def _record(ref: Mapping[str, Any], where: str) -> Value:
    """A dict of whole state keys: `keys` (each read as `state.get`, a key the state lacks gives null) or `all`."""
    if ref.get("all"):
        return dict
    if "keys" not in ref:
        raise ValueRefError(f"{where or 'a value'}: record_from_keys names its keys, or all data")
    names = list(dict.fromkeys(str(k["key"]) for k in ref["keys"]))
    if any(k.get("path") for k in ref["keys"]):
        raise ValueRefError(f"{where or 'a value'}: record_from_keys reads whole keys, not a path into one")
    return lambda state: {name: state.get(name) for name in names}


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
                raise MissingValueError(f"{where or key}: the state has no key {key!r}") from None

        return read

    def walk(state: Mapping[str, Any]) -> Any:
        value = read_path(state.get(key, _MISSING), path)
        if value is _MISSING:
            if optional:
                return None
            raise MissingValueError(f"{where or key}: {key}{''.join(f'[{step!r}]' for step in path)} is missing")
        return value

    return walk


def read_path(value: Any, path: tuple[PathStep, ...] | list[PathStep]) -> Any:
    """`value` walked along `path` (dict keys, list indexes); `MISSING` when a step is not there."""
    for step in path:
        if value is _MISSING:
            break
        try:
            value = value[step]
        except (KeyError, IndexError, TypeError):
            value = _MISSING
    return value


MISSING = _MISSING


def _literal(value: Any) -> Value:
    is_mutable = isinstance(value, (dict, list))
    if is_mutable:
        # copied on every read: a run (or a warm process reusing the model) must never mutate the loaded model
        return lambda _state: copy.deepcopy(value)
    return lambda _state: value
