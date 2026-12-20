# SPDX-License-Identifier: Apache-2.0
"""The inner steps of a frame, reported as events (protocol/PROTOCOL.md 3.2 and 3.5).

This module is the one place that builds the shape of an inner step's events (`inner_where`) and the one that opens a
frame (`open_frame`, `next_turn`). Two things report in it: the real frame of an activity that acts as one step
(`graph.Activity.acts_as_one_step`: the scheduler runs its body, and `scheduler._Run._emit` reports each step through
`inner_where`), and the synthesized frame of an agent turn (below), whose steps nothing schedules.

An agent's turn is one step of its activity, and inside it runs a body of steps of its own (the standard agent's): the
tool listing, the model calls and the tool calls. Each is reported as a `node_started` / `node_finished` pair whose
`node` names that step of the body (`list_tools`, `llm_text`, `llm_schema`, `llm_tools`, `call_tool`,
`llm_schema_draft`) and whose `frame` names the step the turn is: the acting step (`run_path` and `node`, its node id,
as its own events name it) and the frame's own `path`. The pairs are reported, not scheduled: no debug gate holds them,
no `on_node_start` / `on_node_end` hook sees them (an `on_event` sink does), they write no keys and have no `next`.
Only the agent handler's turns open a frame: a team lead's own model calls and older generated code report nothing.

Paths: the frame is "<the acting step's run path>/<its name>#<n>", n counting that step's turns at that run path from
1 (a retry or another pass is a new turn); a round of the tool loop adds "/loop#<k>" (from 1) and a tool call of that
round "/tool_calls[<i>]" (from 0, in the reply's order). No `run_started` / `run_finished` opens these paths. An acting
step inside a loop or for_each region adds its place to its run path (`context.place_path`: "Main#1/loop#2/agent#1"),
and its turns are counted per place.

When the tool loop used all its rounds and the last reply still asks for tools, those tools are not run (no model would
see their results): a `log` warning says so (`rounds_ran_out`, node `warn_rounds`, region `loop`).

While an inner step runs, `INNER_STEP` names it (the acting step's `NodeInfo`, the frame, the inner step's run path):
the budget tags the `llm_usage` event of a model call the inner step makes with `frame` and `path`. A model call of a
run nested inside it (an activity called as a tool) runs as another step and is not tagged.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mbse_runtime import context, failures, loops, stepio
from mbse_runtime.context import FrameField

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger(__name__)

BODY = "StandardAgent"
"""The `activity` of an inner step: the body whose steps they are."""


INNER_EFFECTS = {
    "list_tools": "read",
    "llm_text": "read",
    "llm_tools": "read",
    "llm_schema": "read",
    "llm_schema_draft": "read",
    "call_tool": "write",
}
"""What each inner step of an agent turn does outside the run (`graph.Node.effect`)."""


@dataclass(frozen=True)
class InnerStep:
    """The inner step that runs: the acting step it works for (`owner`, the running step's `NodeInfo`), its frame, its
    own run path and its node name (the body's step: `call_tool`, ...)."""

    owner: context.NodeInfo | None
    frame: Mapping[str, str]
    path: str
    node: str = ""
    notes: dict[str, Any] = field(default_factory=dict)  # facts a helper noted for the step (`stepio.note`)


INNER_STEP: FrameField[InnerStep | None] = FrameField("inner_step")  # a field of the Frame


def inner_where(
    frame: Mapping[str, str],
    activity: str,
    node: str | None,
    run_path: str,
    *,
    round_no: int | None = None,
    rounds: int | None = None,
    item: int | None = None,
) -> dict[str, Any]:
    """The fields every event of an inner step starts with, in this order: `run_path` (the inner step's place: the frame,
    a round of its loop, a tool call or item of that round), `activity` (the body), `node` (the step), `frame` (the step
    the frame acts as and its own path), then `round` / `rounds` (the innermost loop's) and `item` (the innermost
    for_each's) as they apply. The one builder of that shape, for real frames and synthesized ones alike."""
    where: dict[str, Any] = {"run_path": run_path, "activity": activity}
    if node is not None:
        where["node"] = node
    where["frame"] = dict(frame)
    if round_no is not None:
        where["round"] = round_no
        where["rounds"] = rounds
    if item is not None:
        where["item"] = item
    return where


def next_turn(base: str, node_id: str) -> int:
    """The turn of the running step's frame at place `base`, from 1: the step's turns there counted as one (a retry or
    another pass is a new turn). The counter is the top-level run's (`RunResources`), calls included."""
    run = context.current_run()
    if run is None:
        return 1
    turns = run.resources.values.setdefault("agent_turns", {})  # by (place, node id)
    key = (base, node_id)
    turns[key] = number = turns.get(key, 0) + 1
    return number


def open_frame(callee: str, origins: Mapping[str, str] | None = None, *, inner: InnerStep | None = None) -> context.RunInfo:
    """The frame of the running step calling the activity `callee` (an activity that acts as one step): a `RunInfo` whose
    path is "<the step's place>/<its name>#<n>" and whose `frame` names the step it acts as. It opens no run. The step
    it acts as is the running step, or the one an enclosing frame acts as; `origins`: where each `in` key of the
    callee came from ("own" or "data", `handlers.llm_call.origin_of`). `inner`: the synthesized inner step of an agent turn
    that makes the call (an activity tool): the frame is placed below it, named after that inner step."""
    run, step = context.current_run(), context.current_node()
    if run is None or step is None:
        raise RuntimeError("a frame is opened by a step of a run")
    acting = run.frame.acting if run.frame is not None else context.acting()
    if acting is None:
        raise RuntimeError("a frame is opened by a step of a run")
    base, name = (inner.path, inner.node) if inner is not None else (context.place_path(), step.name or step.id)
    path = f"{base}/{name}#{next_turn(base, step.id)}"
    frame = context.ActingFrame(acting, path, callee, dict(origins or {}), (step.id, *context.enclosing_steps()))
    calls = run.calls if run.frame is not None else (*run.calls, step.id)
    return context.RunInfo(path, callee, run.depth + 1, run.resources, calls, frame=frame)


def inner_path() -> str:
    """The inner step's run path while one runs (a synthesized inner step's, or the place of a step of a real frame), else ""."""
    inner = INNER_STEP.get()
    if inner is not None:
        return inner.path
    return context.place_path() if context.current_frame() is not None else ""


def inner_step_of(node: context.NodeInfo | None) -> InnerStep | None:
    """The inner step that runs for `node` (the running step), None when none does."""
    inner = INNER_STEP.get()
    return inner if inner is not None and node is not None and inner.owner is node else None


class Trace:
    """The frame of one agent turn: where and as what its inner steps are reported (see the module docstring)."""

    def __init__(
        self, rt: Runtime, title: str, run_path: str, node: str, path: str, *, structured: bool, owner: context.NodeInfo | None = None
    ) -> None:
        self._rt = rt
        self._owner = owner  # the acting step's NodeInfo: its model calls' usage is tagged with the inner step
        self.title = title
        self.path = path
        self.frame = {"run_path": run_path, "node": node, "path": path}
        self.structured = structured  # a structuring call follows the tool loop
        self.rounds = 0  # the tool loop's model calls at most, once it runs

    @classmethod
    def open(cls, title: str, node_id: str, *, structured: bool = False) -> Trace | None:
        """The frame of the running step's turn. `node_id`: the acting step (the «agent» step, or the team worker whose
        turn it is); None outside a run, where nothing would place the steps."""
        run, step = context.current_run(), context.current_node()
        if run is None or step is None:
            return None
        base = context.place_path()  # the run path, with the step's place inside loop and for_each regions
        path = f"{base}/{step.name or node_id}#{next_turn(base, node_id)}"
        return cls(context.runtime(), title, run.path, node_id, path, structured=structured, owner=step)

    def place(self, round_no: int | None = None, item: int | None = None) -> str:
        """The run path of an inner step: the frame, a round of its tool loop, or a tool call of that round."""
        path = self.path if round_no is None else f"{self.path}/loop#{round_no}"
        return path if item is None else f"{path}/tool_calls[{item}]"

    @asynccontextmanager
    async def step(
        self, node: str, *, round_no: int | None = None, item: int | None = None, tool: str | None = None, **started: Any
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Reports one inner step: `node_started` (with `started`) now, `node_finished` (with what the block put in the dict
        it gets; an "error" entry: a failure the turn goes on from) when the block ends. A failure is reported and raised
        again; a cancellation is not reported, as for any step. Fields that are None are left out."""
        where = inner_where(self.frame, BODY, node, self.place(round_no, item), round_no=round_no, rounds=self.rounds, item=item)
        if tool is not None:
            where["tool"] = tool
        self._rt.events.emit("node_started", **where, **_given(started))
        began = time.perf_counter()
        finished: dict[str, Any] = {}
        inner = InnerStep(self._owner, where["frame"], where["run_path"], node)
        running = INNER_STEP.set(inner)
        try:
            yield finished
        except asyncio.CancelledError:
            raise
        except BaseException as error:  # reported, then raised: the turn fails as before
            if getattr(error, "mbse_type", None) is None and getattr(error, "mbse_path", None) is None:
                with contextlib.suppress(AttributeError):  # the failure names the inner step's full path, as in a real frame
                    failures.attach(error, mbse_path=f"{where['run_path']}/{node}")
            finished.pop("error", None)
            duration = time.perf_counter() - began
            io = self._io(node, where, started, finished, inner)
            self._rt.events.emit("node_finished", **where, **_given(finished), keys=[], error=str(error), duration=duration, **io)
            raise
        finally:
            INNER_STEP.reset(running)
        io = self._io(node, where, started, finished, inner)
        error = finished.pop("error", None)
        self._rt.events.emit("node_finished", **where, **_given(finished), keys=[], error=error, duration=time.perf_counter() - began, **io)

    def _io(
        self, node: str, where: Mapping[str, Any], started: Mapping[str, Any], finished: Mapping[str, Any], inner: InnerStep
    ) -> dict[str, Any]:
        """The `io` field of an inner step's `node_finished` (`{}` when nobody listens), built from what the step
        announced and reported, and the facts its helpers noted."""
        if not self._rt.events.observed:
            return {}
        recorded = stepio.start()
        if node == "call_tool":
            recorded["inputs"] = {"tool": where.get("tool"), "arguments": stepio.snapshot(started.get("args"))}
            recorded["inputs"].update({name: started[name] for name in ("server", "tool_id") if started.get(name) is not None})
            names = ("result", "approval", "error")
        else:
            names = ("tools", "text", "tool_calls", "stop_reason", "fields")
        recorded["outputs"] = {name: stepio.snapshot(finished[name]) for name in names if finished.get(name) is not None}
        recorded["outputs"].update(inner.notes)
        io = stepio.finish(recorded, INNER_EFFECTS.get(node), self._rt)
        return {"io": io} if io is not None else {}

    def rounds_ran_out(self, asked: Sequence[str], text: str) -> None:
        """The tool loop used all its rounds and its last reply still asked for tools: a `log` warning (`loops.ran_out`).
        Those tools were not run, as no model would see their results; the answer (or the structuring call's draft) is
        that reply's text."""
        reply = "that reply's text" + ("" if text else " (empty)")
        then = f"The structuring call gets {reply} as its draft." if self.structured else f"The answer is {reply}."
        loops.ran_out(
            self._rt.events,
            run_path=self.path,
            title=self.title,
            rounds=self.rounds,
            noun="tool round",
            then=f"the tools the last reply asked for ({', '.join(asked)}) were not run, as no model would see their results. {then}",
            frame=self.frame,
            extra={"region": "loop"},  # the body's tool loop, as a loop region's warning names its region
            logger=log,
        )


def step(trace: Trace | None, node: str, **fields: Any) -> AbstractAsyncContextManager[dict[str, Any]]:
    """`trace.step(node, ...)`, or a block that reports nothing when the turn has no frame."""
    return trace.step(node, **fields) if trace is not None else _unreported()


@asynccontextmanager
async def _unreported() -> AsyncGenerator[dict[str, Any], None]:
    yield {}


def _given(fields: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in fields.items() if value is not None}
