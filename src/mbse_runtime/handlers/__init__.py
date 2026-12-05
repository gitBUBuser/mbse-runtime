# SPDX-License-Identifier: Apache-2.0
"""The node-handler registry: one module and one entry per IR node kind.

The IR loader (`mbse_runtime.ir.load`) builds each step of `model.json` into a `graph.Node` whose `fn` comes from
`HANDLERS[node["kind"]]`. Every handler module exposes one builder with the same signature:

    def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction

`node` is the node's validated IR object (`ir/schema.json`); the builder compiles it once - ValueRefs into callables
(`ir.values`), prompts read from `prompts/`, user code resolved through the code provider - and returns the step
function: `fn(state) -> dict | None`, sync or async, exactly what `graph.Node.fn` takes. A handler only returns the
keys it writes; the scheduler, the pipeline's layers (step limit, debug, retry, catch, requirement check, commit,
events) and the token flow never change per kind.

Adding a node kind: one module here with `build`, one line in `_registry`, one `$defs` entry in
`ir/schema.json` (see CONTRIBUTING.md).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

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


def _registry() -> dict[str, Builder]:
    """kind -> builder: one line per step kind (control nodes have no handler: the scheduler moves their tokens)."""
    from mbse_runtime.handlers import agent, approval, assign, call, capability, code, passthrough, raise_, signals, team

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
    }


HANDLERS: dict[str, Builder] = _registry()


def builder_of(kind: str) -> Builder:
    try:
        return HANDLERS[kind]
    except KeyError:
        raise ValueError(f"no handler for node kind {kind!r} (known: {', '.join(sorted(HANDLERS))})") from None
