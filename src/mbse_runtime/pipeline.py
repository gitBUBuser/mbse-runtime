# SPDX-License-Identifier: Apache-2.0
"""One step's execution as a pipeline of layers: the one choke point for cross-cutting behaviour.

The scheduler moves tokens (forks, joins, merges, finals, cancellation); it never knows how a step runs. For every step a
token reaches it calls `run_step(run, step)`, which passes the step through `LAYERS`, outermost first:

    step limit → debug gate → state event → hooks → node_finished / error_caught → catch → route → commit → retry → work
        → requirements

Each layer is `async def layer(run, step, inner)`: it does its part around `await inner()` (the layers inside it) and
reads or fills the `Step` record. A cross-cutting feature is one more layer in that list (a checkpoint after the commit,
tracing around everything, a cost cap before the work), and every node kind gets it. The requirement check is such a
layer (`requirements`): it runs after the step's work, inside its retry attempt, before the commit.

Rules the order encodes (checked by the pytest and contract suites):
- the step limit counts a step before its gate (every step that starts counts 1, a retry never);
- `node_finished` comes before the `on_node_end` hook, which comes before the step's `state` event;
- a stop (a budget, Ctrl+C) and a failure nobody catches are reported, then raised; a cancellation reports nothing;
- a step's `node_finished` carries what it reported (`report`) when it succeeds, after the fields every step has, and
  the values it read and produced (`io`, `stepio`) whether it succeeds or fails;
- the requirement check sees the step's raw writes and its output (`set_output`), a violation is the attempt's failure
  (a retry or clause naming `requirement-violated` takes it) and nothing of the attempt is committed;
- a route runs after the step's writes are committed, on the token's new state, and a failing route is a `routing`
  failure the step's clauses may catch but its retry never repeats.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mbse_runtime import context, failures, stepio
from mbse_runtime.context import NODE, NodeInfo
from mbse_runtime.handlers import announced
from mbse_runtime.requirements import holds

if TYPE_CHECKING:
    from mbse_runtime.graph import Catch, Node

log = logging.getLogger("mbse_runtime.scheduler")


@dataclass
class Step:
    """One step of one token, as the layers fill it in."""

    token: Any  # scheduler._Token
    node: Node
    started: float = 0.0
    info: NodeInfo | None = None  # the current attempt's (NODE while it runs)
    attempts: int = 0  # attempts made so far
    update: dict[str, Any] = field(default_factory=dict)  # the writes committed to the token
    targets: list[str] = field(default_factory=list)  # where the token goes on
    error: BaseException | None = None  # the failure a clause caught
    clause: Catch | None = None  # the clause that caught it


Inner = Callable[[], Awaitable[None]]
Layer = Callable[[Any, Step, Inner], Awaitable[None]]  # (run: scheduler._Run, step, inner)


async def run_step(run: Any, step: Step, layers: Sequence[Layer] | None = None) -> Step:
    """Passes `step` through `layers` (default `LAYERS`) and returns it, filled in."""
    chain = LAYERS if layers is None else layers

    async def at(index: int) -> None:
        if index < len(chain):
            await chain[index](run, step, lambda: at(index + 1))

    await at(0)
    return step


def _label(step: Step) -> str:
    return step.node.id or step.node.name


# --- the layers, outermost first -------------------------------------------------------------------------------------


async def step_limit(run: Any, step: Step, inner: Inner) -> None:
    """Every step that starts counts 1 against the run's own limit; exceeding it fails the run (no clause catches it)."""
    from mbse_runtime.errors import StepLimitError

    run.steps += 1
    activity = run.activity
    if run.steps > activity.max_steps:
        raise StepLimitError(
            f"«activity» {activity.name} reached its step limit ({activity.max_steps} steps; Max steps per run). "
            "Raise the limit, or check for a loop that never ends."
        )
    await inner()


async def debug_gate(run: Any, step: Step, inner: Inner) -> None:
    """The debug controller's gate: a step may be held here (a breakpoint, Step); it announces itself once it passed.
    Inside a frame (`RunInfo.frame`), decisions never hit the gate; other steps pass the gate so Step into and inner
    breakpoints can enter the frame while Step over and Pause during Play treat the frame as one step."""
    debug = run.rt.debug
    flight = None
    is_frame = run.run.frame is not None
    is_decision = is_frame and _label(step) in run.decisions
    if debug.active and not is_decision:
        frame = run.run.frame.fields() if is_frame else None
        place = context.PLACE.get() if is_frame else None
        flight = await debug.gate(run.run.path, run.activity.name, _label(step), step.node.name, frame=frame, place=place)
    run._emit("node_started", node=_label(step), **announced(step.node.fn, step.token.state, copy_state=not step.node.reads_only))
    debug.running += 1
    try:
        await inner()
    finally:
        debug.running -= 1
        debug.done(flight)


async def state_event(run: Any, step: Step, inner: Inner) -> None:
    """The keys the step wrote (or its clause's error key), with their values on the token, after everything else."""
    await inner()
    if step.update:
        run._emit_state(step.token.state, step.update)


async def hooks(run: Any, step: Step, inner: Inner) -> None:
    """`on_node_start` / `on_node_end` (hooks.py): the end sees the committed writes, and the failure when there was one."""
    step.started = time.perf_counter()
    step.info = node_info(step.node, step.token.state)
    if run.run.frame is not None and not run.hooks.inner_steps():
        await inner()  # the steps of a frame are seen by the hooks only when hooks.py opts in (`INNER_STEPS = True`)
        return
    await run.hooks.call("on_node_start", run.run, step.info)
    try:
        await inner()
    except asyncio.CancelledError:
        raise
    except BaseException as error:
        await run.hooks.call("on_node_end", run.run, step.info, None, error)
        raise
    await run.hooks.call("on_node_end", run.run, step.info, step.update, step.error)


async def finished_events(run: Any, step: Step, inner: Inner) -> None:
    """`node_finished` (keys, error, `next`) and, when a clause caught the failure, `error_caught`."""
    node = step.node
    try:
        await inner()
    except asyncio.CancelledError:  # a sibling failed, a region or an activity final cut it, or the run was cancelled
        raise
    except BaseException as error:  # uncaught, or a stop (a budget, Ctrl+C): reported, then raised
        run._finished(node, [], error, step.started, io=_io(run, step))
        raise
    reported = step.info.report if step.info is not None and step.error is None else None
    run._finished(node, sorted(step.update), step.error, step.started, after=step.targets, report=reported, io=_io(run, step))
    if step.clause is not None and step.error is not None:
        run._emit(
            "error_caught",
            node=_label(step),
            error=str(step.error),
            error_type=type(step.error).__name__,
            attempts=step.attempts,
            goto=[step.clause.goto],
            key=step.clause.key or None,
            region=step.clause.region or None,
        )


def _io(run: Any, step: Step) -> dict[str, Any] | None:
    """What the last attempt read and produced, and the step's effect (`stepio`): reported when the step failed too."""
    return stepio.finish(step.info.io if step.info is not None else None, step.node.effect, run.rt)


async def catch(run: Any, step: Step, inner: Inner) -> None:
    """The step's clauses, in order, after its last attempt (or a routing failure): the first that matches writes the
    error dict to its key and sends the token to its handler; none matches = the run's failure. Stops pass through."""
    try:
        await inner()
    except asyncio.CancelledError:
        raise
    except Exception as error:
        node = step.node
        clause = next((c for c in node.catch if failures.catches(error, node.kind, c.types)), None)
        if clause is None:
            raise
        step.update = run._error_update(node, clause, error, step.attempts)
        run._write(step.token, node.label, step.update, clause.goto)
        step.targets, step.error, step.clause = [clause.goto], error, clause


async def route(run: Any, step: Step, inner: Inner) -> None:
    """Where the token goes on: the step's edge, or its route's choice on the token's committed state."""
    await inner()
    current = NODE.set(step.info)
    try:
        step.targets = await run._route(step.node, step.token)
    except Exception as error:  # the route is part of the step but is never run again: no retry
        _tag(run, error, "routing", step.node)
        raise
    finally:
        NODE.reset(current)


async def commit(run: Any, step: Step, inner: Inner) -> None:
    """The step's writes become records on its token (through the reducers): what joins replay."""
    await inner()
    run._write(step.token, step.node.label, step.update)


async def retry(run: Any, step: Step, inner: Inner) -> None:
    """Attempts: a failure the step's retry names is tried again after its wait; the attempt runs as NODE."""
    node = step.node
    while True:
        step.attempts += 1
        if step.attempts > 1:
            remembered = step.info.extra if step.info is not None else {}
            step.info = node_info(node, step.token.state)
            step.info.extra.update(remembered)  # an "allow always" answered in an earlier attempt is not asked again
        current = NODE.set(step.info)
        try:
            await inner()
            return
        except Exception as error:
            policy = node.retry
            if policy is None or step.attempts >= policy.attempts or not failures.catches(error, node.kind, policy.on):
                raise
            if getattr(error, "mbse_retry", True) is False:  # a denied or blocked call: a retry cannot change that
                raise
            # the class name only: the message may quote a secret
            log.info("retrying %s after %s (attempt %d)", node.label, type(error).__name__, step.attempts)
            run._emit("step_retrying", node=_label(step), attempt=step.attempts, attempts=policy.attempts, error_type=type(error).__name__)
            await failures.wait_before_retry(run.rt.clock, policy.interval, policy.backoff, step.attempts)
        finally:
            NODE.reset(current)


async def work(run: Any, step: Step, inner: Inner) -> None:
    """The node's own work on a copy of its token's state (a `reads_only` step: on the state itself, and its update is
    copied instead, so nothing of the state reaches a record or an event by reference). A failure inside the function is tagged with the step's kind
    and title (`guard`); one in handling its result is not."""
    from mbse_runtime.scheduler import call_fn, normalize_update

    node = step.node
    try:
        if node.reads_only:
            result = await call_fn(node.fn, step.token.state)
            result = copy.deepcopy(result) if isinstance(result, dict) else result
        else:
            result = await call_fn(node.fn, copy.deepcopy(step.token.state))
    except Exception as error:
        if node.guard:
            _tag(run, error, node.kind, node)
        raise
    step.update = normalize_update(node, result, run.keys, step.info.extra if step.info is not None else {})
    await inner()


async def requirements(run: Any, step: Step, inner: Inner) -> None:
    """The <<requirement>>s the step satisfies (`Node.requirements`), after its work and before its writes are committed:
    each rule is evaluated on `{**state, **update, "output": the step's output}` (`set_output`: a code step's
    return value, an assign step's dict of the keys it assigned; None for a step with no output, e.g. a send-signal step);
    a rule that raises does not hold. A violation fails the attempt (`RequirementViolation`; with
    MBSE_REQUIREMENTS=warn only a strict check fails), tagged with the step like a failure of its own function."""
    await inner()
    node = step.node
    if not node.requirements:
        return
    if node.output_key is not None:
        output = _key_output(node.output_key, step.token.state, step.update, run.keys)
    else:
        output = step.info.output if step.info is not None else None
    scope = {**step.token.state, **step.update, "output": output}
    try:
        for check in node.requirements:
            run.rt.requirements.verify(check.id, check.text, holds(lambda check=check: check.rule(scope)), check.strict)
    except Exception as error:
        if node.guard:
            _tag(run, error, node.kind, node)
        raise


def _tag(run: Any, error: BaseException, kind: str, node: Node) -> None:
    """`failures.tag` for a failure of `node`. Inside a frame the step is the one the frame acts as (its title), and the
    failure also names the inner step's full path."""
    frame = run.run.frame
    if frame is None:
        failures.tag(error, kind, node.label)
        return
    failures.tag(error, kind, frame.acting.node.title, f"{context.place_path()}/{node.name}")


def _key_output(key: str, state: Any, update: Any, keys: Any) -> Any:
    """A rule's `output` for a step that writes `key`, by the key's reducer: the value after the step (last), the
    newest item (append), the merged dict (merge); None when the key is not one of the activity's."""
    spec = keys.get(key) if keys is not None else None
    if spec is None:
        return None
    if spec.reducer == "append":
        return (update.get(key) or state.get(key) or [None])[-1]
    if spec.reducer == "merge":
        return {**(state.get(key) or {}), **(update.get(key) or {})}
    return update[key] if key in update else state.get(key)


def set_output(value: Any) -> None:
    """Hands the running step's output to the requirement layer: what a rule reads as `output` (an agent's answer, the
    value a read / call / prompt / approval / signal step wrote). Call it from the step function; a step that never
    does has no output (None)."""
    info = NODE.get()
    if info is not None:
        info.output = value


def report(**fields: Any) -> None:
    """Adds fields to the running step's `node_finished` when it succeeds (fields that are None are left out): what
    the step did besides its writes, by the names its event schema gives them (an `llm_call` step's `text`, a
    `call_tool` step's `tool` and `approval`, ...). Call it from the step function."""
    info = NODE.get()
    if info is not None:
        info.report.update(fields)


def node_info(node: Node, state: Any) -> NodeInfo:
    from mbse_runtime.scheduler import node_info as make

    return make(node, state)


LAYERS: list[Layer] = [step_limit, debug_gate, state_event, hooks, finished_events, catch, route, commit, retry, work, requirements]
"""The pipeline, outermost first. Add a cross-cutting feature as one more layer here."""
