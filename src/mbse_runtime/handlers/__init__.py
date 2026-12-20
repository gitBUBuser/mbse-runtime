# SPDX-License-Identifier: Apache-2.0
"""The node-handler registry: one module and one entry per IR node kind.

The IR loader (`mbse_runtime.ir.load`) builds each step of `model.json` into a `graph.Node` whose `fn` comes from
the loader's registry (`HandlerRegistry`; one per `Runtime`, `Runtime.handlers`). Every handler module exposes one builder with the same signature:

    def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction

`node` is the node's validated IR object (`ir/schema.json`); the builder compiles it once - ValueRefs into callables
(`ir.values`), prompts read from `prompts/`, user code resolved through the code provider - and returns the step
function: `fn(state) -> dict | None`, sync or async, exactly what `graph.Node.fn` takes. A handler only returns the
keys it writes; the scheduler, the pipeline's layers (step limit, debug, retry, catch, requirement check, commit,
events) and the token flow never change per kind.

A step whose function never changes, or hands to user code, a value it reads from the state can say so with
`@reads_only` on its step function: the pipeline then hands it the token's state without copying it (see `reads_only`).
A step whose `node_started` names more than the step (a tool call: the tool and its arguments) says what with
`@announces(fields)` (see `announced`).

Adding a node kind: one module here with `build`, one line in `builtin_kinds`, one `$defs` entry in
`ir/schema.json` (see CONTRIBUTING.md).
"""

from __future__ import annotations

import copy
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, TypeVar

StepFunction = Callable[[Mapping[str, Any]], dict[str, Any] | Awaitable[dict[str, Any] | None] | None]
Builder = Callable[[Mapping[str, Any], "LoadContext"], StepFunction]


@dataclass
class LoadContext:
    """What a builder may read while the model loads (never while it runs).

    package: the package's import name; root: the folder holding model.json; activity: the IR activity being built;
    keys: that activity's key table (`keys.Key` by name); expressions: the package's `expressions` module;
    code: the user-code provider (live imports or scripted answers); model: the whole validated model.json;
    prompts: reads `prompts/<path>` text; activities: built activities by IR id, filled as the loader goes (a call
    resolves its callee when it runs, so an activity may call itself or one built after it).
    """

    package: str
    root: str
    model: Mapping[str, Any]
    activity: Mapping[str, Any]
    keys: Mapping[str, Any]
    expressions: Any = None
    code: Any = None
    prompts: Callable[[str], str] = lambda path: ""
    activities: dict[str, Any] = field(default_factory=dict)


READS_ONLY = "reads_only"
_F = TypeVar("_F", bound=Callable[..., Any])


def reads_only(function: _F) -> _F:
    """Marks a step function as one that cannot change, or hand to user code, a value of the state it is given: its
    update never holds an object of the state (the pipeline copies it) and nothing it calls keeps or changes one. Such a
    step is run on the token's own state, not a copy of it - unless one of its ValueRefs is an expression, which is user
    code and gets the state itself (`ir.load`). Only for handlers that have been read for this; the contract test
    (`tests/test_reads_only.py`) runs every marked kind and compares the state before and after."""
    setattr(function, READS_ONLY, True)
    return function


def is_reads_only(function: Callable[..., Any]) -> bool:
    return getattr(function, READS_ONLY, False) is True


ANNOUNCES = "announces"


def announces(fields: Callable[[Mapping[str, Any]], Mapping[str, Any]]) -> Callable[[_F], _F]:
    """Marks a step function whose `node_started` carries more than the step: `fields(state)`, read as the step starts
    (`announced`)."""

    def mark(function: _F) -> _F:
        setattr(function, ANNOUNCES, fields)
        return function

    return mark


def announced(function: Callable[..., Any], state: Mapping[str, Any], *, copy_state: bool = False) -> dict[str, Any]:
    """The fields a step function announces on its `node_started` (`announces`), those that are set. Any exception while
    reading them leaves them all out so the step itself runs inside retry, catch and finished events and handles that
    error; `copy_state` isolates `state` when the step is not `reads_only`."""
    fields = getattr(function, ANNOUNCES, None)
    if fields is None:
        return {}
    try:
        given = dict(fields(copy.deepcopy(state) if copy_state else state))
    except Exception:
        return {}
    return {name: value for name, value in given.items() if value is not None}


def builtin_kinds() -> dict[str, Builder]:
    """kind -> builder: one line per step kind (control nodes have no handler: the scheduler moves their tokens)."""
    from mbse_runtime.handlers import (
        agent,
        approval,
        assign,
        call,
        capability,
        code,
        list_tools,
        llm_call,
        passthrough,
        raise_,
        signals,
        team,
    )

    return {
        "agent": agent.build,
        "router": passthrough.build,
        "pass": passthrough.build,
        "assign": assign.build,
        "code": code.build,
        "raise": raise_.build,
        "approval": approval.build,
        "read_resource": capability.build_read,
        "call_tool": capability.build_call,
        "get_prompt": capability.build_prompt,
        "send_signal": signals.build_send,
        "wait": signals.build_wait,
        "call": call.build,
        "team": team.build,
        "llm_call": llm_call.build,
        "list_tools": list_tools.build,
    }


HANDLERS: Mapping[str, Builder] = MappingProxyType(builtin_kinds())
"""The built-in kinds, read only: the table every `HandlerRegistry` starts from. Nothing registers into it."""

EFFECTS: Mapping[str, str] = MappingProxyType(
    {
        "pass": "pure",
        "router": "pure",
        "assign": "pure",
        "raise": "pure",
        "llm_call": "read",
        "list_tools": "read",
        "read_resource": "read",
        "get_prompt": "read",
        "code": "write",
        "call_tool": "write",
        "send_signal": "write",
        "approval": "wait",
        "wait": "wait",
    }
)
"""What each built-in kind that does one thing does outside the run (`graph.Node.effect`): "pure", "read", "write" or
"wait". The kinds that run other steps (`call`, `agent`, `team`) have none."""


class DuplicateKindError(ValueError):
    """A node kind registered twice on one registry."""


class HandlerRegistry(Mapping[str, Builder]):
    """The node kinds one runtime knows: kind -> builder. It starts with the built-in kinds; `register` adds a kind.
    The loader (`ir.load.load(handlers=...)`) builds each step with the builder registered for its kind."""

    def __init__(self) -> None:
        self._builders: dict[str, Builder] = dict(HANDLERS)
        self._effects: dict[str, str] = dict(EFFECTS)

    def register(self, kind: str, builder: Builder, effect: str | None = None) -> None:
        """Adds a kind. A kind that is already registered (a built-in too) is an error naming it. `effect`: what its
        steps do outside the run ("pure", "read", "write" or "wait"), reported on their `node_finished`."""
        if kind in self._builders:
            raise DuplicateKindError(f"node kind {kind!r} is already registered")
        self._builders[kind] = builder
        if effect is not None:
            self._effects[kind] = effect

    def effect_of(self, kind: str) -> str | None:
        """What the steps of `kind` do outside the run (None: not stated)."""
        return self._effects.get(kind)

    def builder_of(self, kind: str) -> Builder:
        try:
            return self._builders[kind]
        except KeyError:
            raise ValueError(f"no handler for node kind {kind!r} (known: {', '.join(sorted(self._builders))})") from None

    def __getitem__(self, kind: str) -> Builder:
        return self._builders[kind]

    def __iter__(self) -> Iterator[str]:
        return iter(self._builders)

    def __len__(self) -> int:
        return len(self._builders)


def builder_of(kind: str) -> Builder:
    """The built-in builder of a kind (a runtime's own kinds: `HandlerRegistry.builder_of`)."""
    try:
        return HANDLERS[kind]
    except KeyError:
        raise ValueError(f"no handler for node kind {kind!r} (known: {', '.join(sorted(HANDLERS))})") from None
