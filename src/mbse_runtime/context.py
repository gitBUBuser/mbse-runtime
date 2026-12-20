# SPDX-License-Identifier: Apache-2.0
"""Where code is running: one `Frame` record per context (asyncio tasks and step threads inherit it).

Everything a run position carries lives in one immutable `Frame` (the runtime, the run, the node,
the activity, the map item, the bound models, the structured usage, the model call in flight, the inner step, the
place in the loop and for_each regions), held by one context variable, `FRAME`. A new per-run capability (a
correlation id, a sandbox policy, a checkpoint cursor) is one more field. `CURRENT`, `RUN`, `NODE`, `ACTIVITY`
(scheduler), `ITEM` (compose), `PLACE` (scheduler), the bound models (llm.config), `STRUCTURED_USAGE` and `IN_FLIGHT`
(llm.protocol) and `INNER_STEP` (llm.trace) are `FrameField` views of it with the ContextVar interface (`get` / `set` /
`reset`), so their callers did not change; a field's `reset` restores only that field, whatever was set in between.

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
    views below; `run`, `node`, `activity` and `place` are set by the scheduler, `item` by a map item, `bound_models`
    by `llm.bind_model`, `structured_usage` and `llm_call` by the LLM engine, `inner_step` by an agent turn's inner
    step (llm/trace.py), `runtime` by `Runtime.activate`."""

    runtime: Any = None  # Runtime | None
    run: Any = None  # RunInfo | None
    node: Any = None  # NodeInfo | None
    activity: Any = None  # graph.Activity | None
    item: Any = None  # RunInfo | None: the map item whose worker runs
    # A factory, not a default: Python 3.11's dataclasses reject an unhashable default (mappingproxy is hashable only from 3.12).
    bound_models: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    structured_usage: Any = None  # llm.protocol.Usage | None
    llm_call: Any = None  # llm.protocol.InFlight | None: the model call a client is making
    inner_step: Any = None  # llm.trace.InnerStep | None: the inner step of an agent turn that runs
    place: Any = None  # Place | None: the rounds and items around the running step (loops.py)


@dataclass(frozen=True)
class Place:
    """Where a step runs inside its run: the passes of the loop and for_each regions around it (loops.py).

    segments: one per region, outermost first: a loop's round k is "<loop>#k" (from 1), a for_each's item i is
        "<for_each>[i]" (from 0).
    round / rounds: the innermost loop's round and its round limit; item: the innermost for_each's item.
    Rounds and items are places in a run, not runs: nothing opens or closes them.
    """

    segments: tuple[str, ...]
    round: int | None = None
    rounds: int | None = None
    item: int | None = None

    def path(self, run_path: str) -> str:
        """The run path with the segments: "Main#1/loop#2/tool_calls[0]"."""
        return "/".join((run_path, *self.segments))

    def fields(self, run_path: str) -> dict[str, Any]:
        """What an event of a step at this place adds: `path`, and `round`, `rounds` and `item` as they apply."""
        found = {"path": self.path(run_path), "round": self.round, "rounds": self.rounds, "item": self.item}
        return {name: value for name, value in found.items() if value is not None}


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
        "Gateway#7/agent_loop/sessions_spawn[2]/sub_agent_session";
      - a run a step inside a loop or for_each region starts begins at the step's place (`Place`):
        "Gateway#7/loop#2/agent_loop".
    Approval requests are keyed by (path, node id, call number). The key is deterministic so that a checkpoint store
    could match a restarted run's question to the old one; nothing persists across a restart today.
    `calls`: the model ids of the call and team steps the run was started from, outermost first. A question asked
    inside a call names them, so clients can attribute waits along the entire call chain.
    `frame`: the frame of an activity that acts as one step of its caller (`graph.Activity.acts_as_one_step`). Such a run
    is not a nested run but a frame: its path is "<the calling step's place>/<the step's name>#<n>" (a place, as in
    `Place`), it sends no `run_started` / `run_finished`, and its steps report as inner steps of the acting step.
    """

    path: str
    activity: str
    depth: int = 0
    resources: RunResources = field(default_factory=RunResources)
    calls: tuple[str, ...] = ()
    cancelled: list[str] = field(default_factory=list)  # the node ids an activity final dropped (set when the run ends)
    frame: ActingFrame | None = None  # set when the run is the frame of an activity that acts as one step (not a nested run)


@dataclass
class NodeInfo:
    """One node of a run while it runs (one attempt).

    `state` is a read-only view of the state the node was given (`run_state()` for tools; a team worker gets none
    unless its lead has a tool run, see `compose.Team`). `extra` holds updates
    that helpers add on the node's behalf (e.g. a tool approval's "allow always" written to its memory key); the
    scheduler merges them into the node's own update when it returns: `{**update, **extra}`, through the reducers.
    It is a plain dict on a shared object, which is why a helper in a sync step's worker thread can still add to it.
    `report` holds what the step reports on its `node_finished` when it succeeds, besides its keys (`pipeline.report`:
    an `llm_call` step's reply text, a `call_tool` step's tool and verdict, ...). `io` holds the values the step read
    and produced (`stepio`), recorded only while something listens to the runtime's events.
    """

    name: str
    title: str
    id: str
    state: Mapping[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)
    output: Any = None  # what the step produced besides its update (an agent's answer); `pipeline.set_output` sets it
    report: dict[str, Any] = field(default_factory=dict)  # `pipeline.report` fills it
    io: dict[str, dict[str, Any]] | None = None  # what crossed the step's boundary (`stepio`); None = nobody listens


@dataclass(frozen=True)
class Acting:
    """The step a model call, a tool call, an approval or a wait acts for: a `NodeInfo` (its title, id, state and
    `extra`), the run path and place it runs at, and the call chain of that run (`RunInfo.calls`)."""

    node: NodeInfo
    run_path: str
    place: Place | None = None
    calls: tuple[str, ...] = ()

    def place_path(self) -> str:
        """The run path with the step's place ("Main#1/loop#2"); the run path outside loop and for_each regions."""
        return self.place.path(self.run_path) if self.place is not None else self.run_path

    def placed(self) -> dict[str, str]:
        """`{"path": place_path()}` for a step inside a loop or for_each region, else `{}`."""
        return {"path": self.place_path()} if self.place is not None else {}


@dataclass(frozen=True)
class ActingFrame:
    """What a frame run knows (`RunInfo.frame`): the step it acts as (`acting`: the nearest enclosing step whose
    activity does not act as one step), its own `path` and `activity`, where each of its `in` keys came from
    (`origins`: "own" = a constant of the calling step, "data" = bound from data), and the ids of the steps around it,
    innermost first (`enclosing`: the calling step, then the steps that started its run)."""

    acting: Acting
    path: str
    activity: str
    origins: Mapping[str, str] = field(default_factory=dict)
    enclosing: tuple[str, ...] = ()

    def fields(self) -> dict[str, str]:
        """The `frame` field of the events of its inner steps."""
        return {"run_path": self.acting.run_path, "node": self.acting.node.id, "path": self.path}


RUN: FrameField[RunInfo | None] = FrameField("run")
NODE: FrameField[NodeInfo | None] = FrameField("node")
ITEM: FrameField[RunInfo | None] = FrameField("item")  # the map item whose worker runs (compose)
PLACE: FrameField[Place | None] = FrameField("place")  # the running step's rounds and items; None outside regions

_EMPTY: Mapping[str, Any] = MappingProxyType({})


def current_run() -> RunInfo | None:
    return RUN.get()


def current_node() -> NodeInfo | None:
    return NODE.get()


def acting() -> Acting | None:
    """Who a model call or a tool call acts for: the nearest enclosing step whose activity does not act as one step.
    The running step itself, except inside a frame (`RunInfo.frame`), where it is the step the frame acts as. None
    outside a step. Every concern that keys on "the step" (titles, mbse.toml models, budgets, approvals, dry-run
    answers, the state tools read, the memory an "allow always" writes) goes through this one helper; what is truly
    per inner step (its own report, its own place) reads the running step (`current_node`)."""
    run = RUN.get()
    if run is not None and run.frame is not None:
        return run.frame.acting
    node = NODE.get()
    if node is None:
        return None
    if run is None:
        return Acting(node, "")
    return Acting(node, run.path, PLACE.get(), run.calls)


def acting_step() -> NodeInfo | None:
    """The `NodeInfo` of `acting()`: its title is the one a tool approval asks for, its id keys the model tables (its
    model, fallbacks and settings), and its update takes an "allow always" memory."""
    found = acting()
    return found.node if found is not None else None


def current_frame() -> ActingFrame | None:
    """The frame the running step belongs to (the current run is a frame), None in an ordinary run."""
    run = RUN.get()
    return run.frame if run is not None else None


def enclosing_steps() -> tuple[str, ...]:
    """The ids of the steps around the running one, innermost first: in a frame the calling step and the steps that
    started its run, else the steps the run was started from (`RunInfo.calls`, reversed). Dry-run answers of the
    nearest of them that has some serve a model call that has none of its own."""
    run = RUN.get()
    if run is None:
        return ()
    return run.frame.enclosing if run.frame is not None else tuple(reversed(run.calls))


def run_path() -> str:
    """The current run's path, "" outside a run. Inside a frame (not a run) the acting step's run path."""
    run = RUN.get()
    if run is None:
        return ""
    return run.frame.acting.run_path if run.frame is not None else run.path


def place_path() -> str:
    """The current run's path with the running step's place in it ("Main#1/loop#2/tool_calls[0]"): where a run or an
    agent turn the step starts is placed. The run's own path outside loop and for_each regions; "" outside a run."""
    run = RUN.get()
    if run is None:
        return ""
    place = PLACE.get()
    return place.path(run.path) if place is not None else run.path


def placed() -> dict[str, str]:
    """`{"path": <the acting step's place path>}` for an acting step inside a loop or for_each region, else `{}`."""
    run = RUN.get()
    if run is None:
        return {}
    if run.frame is not None:
        return run.frame.acting.placed()
    place = PLACE.get()
    return {"path": place.path(run.path)} if place is not None else {}


def run_state() -> Mapping[str, Any]:
    """A read-only view of the state the acting step was given (tools read the run's data through it; inside a frame,
    the state of the step the frame acts as)."""
    node = acting_step()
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
