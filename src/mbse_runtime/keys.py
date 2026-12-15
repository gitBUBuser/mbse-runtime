# SPDX-License-Identifier: Apache-2.0
"""The key table: one declaration per state key of an activity (its shared keys plus its locals and parameters).

A value reaches a key in two ways, and an append key treats them differently: a node's write (`apply_write`) is a
list of new items, a trigger's payload (`apply_payload`) is one item.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

Reducer = Literal["last", "append", "merge"]
REDUCERS: tuple[Reducer, ...] = ("last", "append", "merge")


@dataclass(frozen=True)
class Key:
    """One state key.

    reducer: "last" (the last write wins; two writes in parallel branches raise ParallelWriteError), "append" (a node
    writes a list of new items, concatenated), "merge" (a node writes a dict merged in).
    window: an append key keeps only its newest `window` items (0 = all).
    per_run: reset to its default when a run starts, from the second run of a runner on.
    shared: a shared key (the project's data store) rather than a local variable or parameter of the activity.
    read_only: an `in` parameter of the activity: the caller's input stays as it was passed, so a step's write to it
    raises `ReadOnlyKeyError`. A trigger's payload and a call's arguments (the callee's input) still set it.
    initial: the key's initial value (SysML `:=`), computed from the state once when a run or a call of the activity
    starts, after its arguments are bound (`start`); None = the key starts at its default. Only on a local key.
    """

    name: str
    default: Any = None
    reducer: str = "last"
    window: int = 0
    per_run: bool = False
    shared: bool = True
    read_only: bool = False
    initial: Callable[[Mapping[str, Any]], Any] | None = None


def table(keys: Iterable[Key]) -> dict[str, Key]:
    """Keys by name (a later declaration of a name replaces an earlier one)."""
    return {key.name: key for key in keys}


def initial(keys: Mapping[str, Key]) -> dict[str, Any]:
    """Every key at a deep copy of its default, so no two runs share a mutable default."""
    return {name: copy.deepcopy(key.default) for name, key in keys.items()}


def start(keys: Mapping[str, Key], values: dict[str, Any]) -> dict[str, Any]:
    """A run's starting state with each key's initial value (`Key.initial`) computed, in key order: each sees the state
    with its arguments bound and the initial values before it. It changes `values` and returns it."""
    for name, key in keys.items():
        if key.initial is not None:
            values[name] = copy.deepcopy(key.initial(copy.deepcopy(values)))
    return values


def apply_write(key: Key | None, current: Any, value: Any) -> Any:
    """A node's write to a key, through the key's reducer (an unknown key: the value replaces)."""
    if key is None or key.reducer == "last":
        return value
    if key.reducer == "append":
        items = list(current or []) + list(value or [])
        return items[-key.window :] if key.window > 0 else items
    if key.reducer == "merge":
        merged: dict[str, Any] = {**(current or {}), **(value or {})}
        return merged
    raise ValueError(f"unknown reducer {key.reducer!r} of key {key.name!r}")


def apply_payload(key: Key | None, current: Any, value: Any) -> Any:
    """A trigger's payload written to a key when a run starts: an append key gets it as one item, a merge key
    merges a dict, any other key takes it."""
    if key is not None and key.reducer == "append":
        items: list[Any] = [*(current or []), value]
        return items[-key.window :] if key.window > 0 else items
    if key is not None and key.reducer == "merge" and isinstance(value, dict):
        merged: dict[str, Any] = {**(current or {}), **value}
        return merged
    return value


def is_append(keys: Mapping[str, Key], name: str | None) -> bool:
    """True when `name` is a declared append key in `keys`."""
    if name is None:
        return False
    found = keys.get(name)
    return found is not None and found.reducer == "append"


def wrap_write(keys: Mapping[str, Key], name: str, value: Any) -> Any:
    """Wraps `value` in a one-item list when `name` is an append key, otherwise returns `value` unchanged."""
    return [value] if is_append(keys, name) else value


def write_entry(keys: Mapping[str, Key], name: str | None, value: Any) -> dict[str, Any]:
    """Single-key step update dict (`{}` when `name` is None, wrapping append-key writes in a list)."""
    if name is None:
        return {}
    return {name: wrap_write(keys, name, value)}
