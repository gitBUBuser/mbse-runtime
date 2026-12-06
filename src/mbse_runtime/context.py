# SPDX-License-Identifier: Apache-2.0
"""Where code is running: one `Frame` record per context (asyncio tasks and step threads inherit it).

Everything a run position carries lives in one immutable `Frame` (the runtime, the run, the node,
the activity, the map item, the bound models, the structured usage), held by one context variable, `FRAME`. A new
per-run capability (a correlation id, a sandbox policy, a checkpoint cursor) is one more field. `CURRENT`, `RUN`,
`NODE`, `ACTIVITY` (scheduler), `ITEM` (compose), the bound models (llm.config) and `STRUCTURED_USAGE` (llm.protocol)
are `FrameField` views of it with the ContextVar interface (`get` / `set` / `reset`), so their callers did not change;
a field's `reset` restores only that field, whatever was set in between.

`CURRENT` is the one way to the `Runtime`: only the thin helpers step code calls (`call_llm`, `ask`, `call`,
`send_signal`, the MCP helpers ...) read it, through `runtime()`. Infrastructure (the runner, the scheduler, the
approval broker, the webhook server) is handed its runtime explicitly, because threads and HTTP callbacks do not
inherit context variables. The runtime sets `CURRENT` for the program it runs (`Runtime.activate`).

The scheduler sets the others; everything else only reads them. A nested run (a call, a map item) gets its own
`RunInfo` with a longer path but shares its top-level run's `RunResources`. A task copies the context when it is
created, so a value set inside a task (as `compose.map_items` does per item) stays in that task.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import inspect
import logging
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Generic, TypeVar

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime")

T = TypeVar("T")


@dataclass(frozen=True)
class Frame:
    """Where code is running: one record instead of a context variable per thing. Read through the `FrameField`
    views below; `run`, `node` and `activity` are set by the scheduler, `item` by a map item, `bound_models` by
    `llm.bind_model`, `structured_usage` by the LLM engine, `runtime` by `Runtime.activate`."""

    runtime: Any = None  # Runtime | None
    run: Any = None  # RunInfo | None
    node: Any = None  # NodeInfo | None
    activity: Any = None  # graph.Activity | None
    item: Any = None  # RunInfo | None: the map item whose worker runs
    # A factory, not a default: Python 3.11's dataclasses reject an unhashable default (mappingproxy is hashable only from 3.12).
    bound_models: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    structured_usage: Any = None  # llm.protocol.Usage | None


_EMPTY_FRAME = Frame()
FRAME: ContextVar[Frame] = ContextVar("mbse_frame", default=_EMPTY_FRAME)


class FrameField(Generic[T]):
    """One field of the current `Frame`, with the ContextVar interface. `set` returns a token that `reset` uses to
    put back that field's previous value (only that field)."""

    def __init__(self, name: str) -> None:
        self.name = name

    def get(self) -> T:
        return getattr(FRAME.get(), self.name)

    def set(self, value: T) -> tuple[str, Any]:
        frame = FRAME.get()
        FRAME.set(dataclasses.replace(frame, **{self.name: value}))
        return (self.name, getattr(frame, self.name))

    def reset(self, token: tuple[str, Any]) -> None:
        name, previous = token
        FRAME.set(dataclasses.replace(FRAME.get(), **{name: previous}))


CURRENT: FrameField[Runtime | None] = FrameField("runtime")


def runtime() -> Runtime:
    """The runtime the calling step runs in. Outside one there is none: run the program through `Runtime.run_program`
    (or `python -m <package>`), or wrap the call in `with Runtime().activate():`."""
    current = CURRENT.get()
    if current is None:
        raise RuntimeError(
            "no mbse_runtime Runtime is active here: run the activity through Runtime.run_program "
            "(python -m <package>), or inside `with Runtime().activate():`"
        )
    return current


class RunResources:
    """What one top-level run and all its nested calls and maps share, closed when the top-level run ends - failed
    runs included. Examples: MCP sessions (one per server per run), tool listings, budget counters."""

    def __init__(self) -> None:
        self.values: dict[Any, Any] = {}
        self._closers: list[Callable[[], Awaitable[None]]] = []
        self.closed = False

    def on_close(self, closer: Callable[[], Awaitable[None]]) -> None:
        """Registers a coroutine function to await when the run ends (run in reverse order of registration)."""
        self._closers.append(closer)

    async def aclose(self) -> None:
        """Closes everything registered; a closer that fails is logged and does not stop the others."""
        if self.closed:
            return
        self.closed = True
        while self._closers:
            closer = self._closers.pop()
            try:
                await closer()
            except Exception:  # cleanup must not hide the run's own outcome
                log.exception("closing a run resource failed")


@dataclass
class RunInfo:
    """One run of one activity.

    `path` names it uniquely and deterministically:
      - a top-level run: "<activity>#<run number>", e.g. "Gateway#7" (a run without a runner is "<activity>#1");
      - a call appends "/<call node name>": "Gateway#7/agent_loop";
      - a map item appends "/<team node name>[<item index>]/<worker node name>":
        "Gateway#7/agent_loop/sessions_spawn[2]/sub_agent_session".
    Approval requests are keyed by (path, node id, call number). The key is deterministic so that a checkpoint store
    could match a restarted run's question to the old one; nothing persists across a restart today.
    `calls`: the model ids of the call and team steps the run was started from, outermost first. A question asked
    inside a call names them, so the IDE can show it on every diagram on the way down.
    """

    path: str
    activity: str
    depth: int = 0
    resources: RunResources = field(default_factory=RunResources)
    calls: tuple[str, ...] = ()
    cancelled: list[str] = field(default_factory=list)  # the node ids an activity final dropped (set when the run ends)


@dataclass
class NodeInfo:
    """One node of a run while it runs (one attempt).

    `state` is a read-only view of the state the node was given (`run_state()` for tools; a team worker gets none
    unless its lead has a tool run, see `compose.Team`). `extra` holds updates
    that helpers add on the node's behalf (e.g. a tool approval's "allow always" written to its memory key); the
    scheduler merges them into the node's own update when it returns: `{**update, **extra}`, through the reducers.
    It is a plain dict on a shared object, which is why a helper in a sync step's worker thread can still add to it.
    """

    name: str
    title: str
    id: str
    state: Mapping[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)
    output: Any = None  # what the step produced besides its update (an agent's answer); `pipeline.set_output` sets it


RUN: FrameField[RunInfo | None] = FrameField("run")
NODE: FrameField[NodeInfo | None] = FrameField("node")
ITEM: FrameField[RunInfo | None] = FrameField("item")  # the map item whose worker runs (compose)

_EMPTY: Mapping[str, Any] = MappingProxyType({})


def current_run() -> RunInfo | None:
    return RUN.get()


def current_node() -> NodeInfo | None:
    return NODE.get()


def run_path() -> str:
    """The current run's path, "" outside a run."""
    run = RUN.get()
    return run.path if run is not None else ""


def run_state() -> Mapping[str, Any]:
    """A read-only view of the state the running node was given (tools read the run's data through it)."""
    node = NODE.get()
    return node.state if node is not None else _EMPTY


def resources() -> RunResources | None:
    """The current top-level run's shared resources, None outside a run."""
    run = RUN.get()
    return run.resources if run is not None else None


async def run_sync(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Runs the user's sync function in the runtime's step executor (`Runtime.step_executor`) with the current context
    copied, so it sees the run and node, and returns its result. The runtime's default executor stays free for asyncio
    and the runtime's own helpers. A sync function cannot be cancelled once it runs: a cancelled task stops waiting for
    it, but the thread finishes. The virtual clock does not jump while it works. Outside a runtime: the default executor."""
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()

    def work() -> Any:
        try:
            return ctx.run(fn, *args, **kwargs)
        except StopIteration as error:  # a future cannot carry it (the executor wraps it)
            raise RuntimeError from error

    rt = CURRENT.get()
    if rt is None:
        return await loop.run_in_executor(None, work)
    rt.clock.busy += 1
    try:
        return await loop.run_in_executor(rt.step_executor, work)
    finally:
        rt.clock.busy -= 1


def is_async(fn: Callable[..., Any]) -> bool:
    """True for an async function or a callable instance with an async `__call__`."""
    return inspect.iscoroutinefunction(fn) or (callable(fn) and inspect.iscoroutinefunction(fn.__call__))


async def call_fn(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Calls a user or step callable: awaits async callables on the loop, runs sync callables on `Runtime.step_executor`
    (`run_sync`) with context copied, and awaits any awaitable returned by a sync wrapper."""
    if is_async(fn):
        return await fn(*args, **kwargs)
    result = await run_sync(fn, *args, **kwargs)
    if inspect.isawaitable(result):
        result = await result
    return result
