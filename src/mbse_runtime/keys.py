# SPDX-License-Identifier: Apache-2.0
"""The key table: one declaration per state key of an activity (its shared keys plus its locals and parameters).

A value reaches a key in two ways, and an append key treats them differently: a node's write (`apply_write`) is a
list of new items, a trigger's payload (`apply_payload`) is one item.
"""

from __future__ import annotations

import copy
import heapq
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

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


def initial_reads(ref: Any, *, all_keys: Collection[str] = ()) -> set[str]:
    """Static key reads of an IR ValueRef (for ordering key initializers)."""
    if not isinstance(ref, Mapping):
        return set()
    mapping = cast(Mapping[str, Any], ref)
    kind = mapping.get("kind")
    if kind == "key":
        name = mapping.get("key")
        return {name} if isinstance(name, str) else set()
    if kind in ("lit", "prompt_file"):
        return set()
    if kind == "expr":
        reads = mapping.get("reads")
        if isinstance(reads, Sequence) and not isinstance(reads, str):
            return {name for name in cast(Sequence[Any], reads) if isinstance(name, str)}
        return set()
    if kind == "record_from_keys":
        if mapping.get("all"):
            return set(all_keys)
        items = mapping.get("keys")
        if isinstance(items, Sequence):
            return {
                cast(Mapping[str, Any], entry)["key"]
                for entry in cast(Sequence[Any], items)
                if isinstance(entry, Mapping) and isinstance(cast(Mapping[str, Any], entry).get("key"), str)
            }
        return set()
    if kind == "calc":
        return _calc_reads(mapping.get("inputs"), all_keys)
    return set()


def _calc_reads(inputs: Any, all_keys: Collection[str]) -> set[str]:
    if not isinstance(inputs, Mapping):
        return set()
    found: set[str] = set()
    for slot, value in cast(Mapping[str, Any], inputs).items():
        if slot == "entries" and isinstance(value, Sequence):
            for entry in cast(Sequence[Any], value):
                if isinstance(entry, Mapping):
                    item = cast(Mapping[str, Any], entry)
                    for field in ("text", "data"):
                        if field in item:
                            found |= initial_reads(item[field], all_keys=all_keys)
        else:
            found |= initial_reads(value, all_keys=all_keys)
    return found


def init_order(entries: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """Evaluation order of keys with `initial`: topological dependency order, preserving declaration order on ties.
    Raises ValueError naming the exact cycle on a self-reference or dependency cycle."""
    by_name: dict[str, Mapping[str, Any]] = {str(entry["name"]): entry for entry in entries}
    initialized = [name for name, entry in by_name.items() if entry.get("initial") is not None]
    if not initialized:
        return ()
    index = {name: pos for pos, name in enumerate(initialized)}
    init_set = set(initialized)
    deps: dict[str, list[str]] = {}
    dependents: dict[str, list[str]] = {name: [] for name in initialized}
    indegree: dict[str, int] = {}
    for name in initialized:
        others = [other for other in initialized if other != name]
        reads = initial_reads(by_name[name].get("initial"), all_keys=others)
        if name in reads:
            raise ValueError(f"initial value cycle: {name} -> {name}")
        needed = sorted(reads & init_set, key=index.__getitem__)
        deps[name] = needed
        indegree[name] = len(needed)
        for dep in needed:
            dependents[dep].append(name)
    ready = [index[name] for name in initialized if indegree[name] == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        name = initialized[heapq.heappop(ready)]
        order.append(name)
        for dependent in dependents[name]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, index[dependent])
    if len(order) < len(initialized):
        cycle = _find_cycle([name for name in initialized if indegree[name] > 0], deps)
        raise ValueError(f"initial value cycle: {' -> '.join(cycle)}")
    return tuple(order)


def _find_cycle(remaining: Sequence[str], deps: Mapping[str, Sequence[str]]) -> list[str]:
    in_remaining = set(remaining)
    visited: set[str] = set()
    for start in remaining:
        if start in visited:
            continue
        stack: list[str] = []
        positions: dict[str, int] = {}
        node: str | None = start
        while node is not None:
            if node in positions:
                return [*stack[positions[node] :], node]
            if node in visited:
                break
            visited.add(node)
            positions[node] = len(stack)
            stack.append(node)
            node = next((dep for dep in deps[node] if dep in in_remaining), None)
    return list(remaining[:1]) * 2


def start(
    keys: Mapping[str, Key],
    values: dict[str, Any],
    *,
    order: Sequence[str] | None = None,
    skip: Collection[str] = (),
) -> dict[str, Any]:
    """A run's starting state with each key's initial value (`Key.initial`) computed, in `order` (or key order when
    empty): each sees the state with its arguments bound and the initial values before it. Keys in `skip` keep their
    existing values. It changes `values` and returns it."""
    names: Iterable[str] = order if order else keys
    for name in names:
        if name in skip:
            continue
        key = keys.get(name)
        if key is not None and key.initial is not None:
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
