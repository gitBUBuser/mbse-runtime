# SPDX-License-Identifier: Apache-2.0
"""The activity runner: one run per trigger firing, state kept between runs in memory.

`ActivityRunner` (runs never overlap, MBSE_MAX_RUNS, per-run keys), the triggers `every` / `after` / `on_event`,
`supervise`, the signal bus and the `fire` command handlers in a live run (`fire_*`; commands are dispatched by `ide.command`).
Every piece is handed its runtime: a runner is `ActivityRunner(rt, ...)`, the bus is `rt.signals`.

A failure no clause catches ends the run, and then the program: `ActivityRunner.run` re-raises it, `supervise` too,
and `cli.main` exits 1 with the traceback. Only a per-run budget stop lets the other triggers carry on.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import json
import logging
import sys
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from mbse_runtime import context, scheduler, usercode
from mbse_runtime import keys as keys_mod
from mbse_runtime.context import RunInfo
from mbse_runtime.errors import AnswerRejected, RunBudgetExceeded
from mbse_runtime.graph import Activity, PatchBaseline

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.runner")

TRIGGER_QUEUE_MAX = 1024  # bounded trigger & signal queues so floods cannot exhaust memory


class ActivityRunner:
    """Runs one activity on the runtime `rt`: one run per trigger firing. `run` defaults to `scheduler.run_activity`.
    Live-event node ids come from the activity's own `Node.id`s; `breakpoints` (node names or ids) go to the runtime's
    debug controller (`rt.debug`), which holds the steps."""

    def __init__(
        self,
        rt: Runtime,
        name: str,
        activity: Activity,
        *,
        max_steps: int | None = None,
        run: Callable[..., Awaitable[dict[str, Any]]] | None = None,
        breakpoints: Iterable[str] = (),
        announce: bool = True,
    ) -> None:
        """announce=False: no "[name] run N started" line - the program of a workflow that runs once (no trigger)."""
        self.rt = rt
        self.name = name
        self.activity = activity if max_steps is None else dataclasses.replace(activity, max_steps=max_steps)
        self.max_steps = max_steps
        self._run = run
        self.announce = announce
        self.breakpoints = tuple(breakpoints)
        if self.breakpoints:
            rt.debug.set_breakpoints({*rt.debug.breakpoints, *self.breakpoints})
        self.keys = dict(activity.keys)
        self.state: dict[str, Any] = keys_mod.initial(self.keys)
        self._persisted: set[str] = set()
        self._baseline_store_key = f"{self.name}__baselines"
        self._saved_baselines: dict[str, str] = {}
        self.runs = 0
        self.lock = asyncio.Lock()  # runs of one activity share self.state, so they never overlap
        self.done = asyncio.Event()  # set once MBSE_MAX_RUNS runs are done
        self._ids = {node.name: node.id for node in activity.nodes if node.id}
        rt.runners.append(self)

    def node_id(self, name: str) -> str:
        return self._ids.get(name, name)

    def _persistent_baselines(self) -> dict[str, PatchBaseline]:
        return {
            name: baseline
            for name, baseline in self.activity.baselines.items()
            if (key := self.keys.get(name)) is not None and not key.per_run
        }

    @staticmethod
    def _normalize_baseline_value(baseline: PatchBaseline, value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        if baseline.kind == "code":
            return usercode.normalize_code(value)
        return value.replace("\r\n", "\n").replace("\r", "\n").strip()

    def _check_baseline_drift(self, kept: Mapping[str, Any]) -> None:
        baselines = self._persistent_baselines()
        if not baselines:
            return
        saved = self.rt.store.load_activity(self._baseline_store_key)
        self._saved_baselines = {str(k): str(v) for k, v in saved.items()} if isinstance(saved, Mapping) else {}
        for name, baseline in baselines.items():
            if name not in kept:
                continue
            normalized = self._normalize_baseline_value(baseline, kept[name])
            if normalized is None or normalized == baseline.text:
                continue
            recorded = self._saved_baselines.get(name)
            if recorded != baseline.sha256:  # a kept value with no recorded hash is as stale as one with another hash
                key = self.keys[name]
                self.state[name] = baseline.text if baseline.text else copy.deepcopy(key.default)
                self._saved_baselines.pop(name, None)
                self.rt.events.emit(
                    "log",
                    run_path="",
                    level="warning",
                    node=baseline.node_id,
                    patch_status="dropped_drift",
                    message=f"stale fix dropped for '{baseline.title}': model definition changed",
                )

    def _save_baselines(self) -> None:
        baselines = self._persistent_baselines()
        if not baselines:
            return
        current_hashes: dict[str, str] = {}
        for name, baseline in baselines.items():
            if name in self.state and self._normalize_baseline_value(baseline, self.state[name]) is not None:
                current_hashes[name] = baseline.sha256  # always: a value equal to today's text may be old text tomorrow
        if current_hashes != self._saved_baselines:
            self.rt.store.save_activity(self._baseline_store_key, current_hashes)
            self._saved_baselines = current_hashes

    def _keep(self) -> None:
        """Saves the state in the runtime's store (`Runtime.store`): what survives from one run to the next.
        Omits persistent keys with an initial value that have not completed a run yet so a failed first run cannot
        leave a placeholder None in the store."""
        snapshot = {
            name: value
            for name, value in self.state.items()
            if name in self._persisted or (key := self.keys.get(name)) is None or key.per_run or key.initial is None
        }
        self.rt.store.save_activity(self.name, snapshot)
        self._save_baselines()

    async def run(
        self,
        updates: Mapping[str, Any] | None = None,
        entry: Sequence[str] | None = None,
        trigger: str = "",
        delivery: Delivery | None = None,
    ) -> bool:
        """Starts one run (at the trigger's start nodes). Returns False once MBSE_MAX_RUNS runs are done. `delivery`: the
        signal that started it (its sender goes into `run_started`)."""
        rt = self.rt
        try:
            return await self._one_run(updates, entry, trigger, delivery)
        finally:
            rt.debug.settle(delivery)  # a run that never reached a gate: nothing waits for it any more

    def _prepare_run_state(self, updates: Mapping[str, Any] | None) -> None:
        if self.runs == 1:  # what an earlier process (or runner) left in the store, when the store keeps it
            kept = self.rt.store.load_activity(self.name)
            if kept is not None:
                self.state = {**self.state, **kept}
                for name, key in self.keys.items():
                    if key.per_run:
                        self.state[name] = copy.deepcopy(key.default)
                    elif name in kept:
                        self._persisted.add(name)
                self._check_baseline_drift(kept)
        elif self.runs > 1:
            for name, key in self.keys.items():
                if key.per_run and name in self.state:
                    self.state[name] = copy.deepcopy(key.default)
        for name, value in (updates or {}).items():
            self.state[name] = keys_mod.apply_payload(self.keys.get(name), self.state.get(name), value)
        self._keep()

    async def _one_run(
        self, updates: Mapping[str, Any] | None, entry: Sequence[str] | None, trigger: str, delivery: Delivery | None
    ) -> bool:
        rt = self.rt
        async with self.lock:
            limit = rt.config.max_runs
            if limit and self.runs >= limit:
                return False
            self.runs += 1
            self._prepare_run_state(updates)
            if self.announce:
                sys.stderr.write(f"[{self.name}] run {self.runs} started\n")
            rt.list_overrides(self)
            path = f"{self.name}#{self.runs}"
            info = RunInfo(path=path, activity=self.name)
            await rt.hooks.call("on_run_start", info)
            sender: dict[str, Any] = {}
            if delivery is not None:  # who sent it: the IDE follows a stepped-into Send Signal into this run
                sender = {
                    "signal": delivery.signal,
                    "sent_by": {"run_path": delivery.origin[0], "node": delivery.origin[1]} if delivery.origin else None,
                }
            rt.events.emit(
                "run_started", run_path=path, activity=self.name, run=self.runs, trigger=trigger, calls=[], state=dict(self.state), **sender
            )
            rt.debug.began(path, delivery)
            try:
                run = self._run or scheduler.run_activity
                top = RunInfo(path=path, activity=self.name)
                kwargs: dict[str, Any] = {"entry": entry, "path": path}
                if self._run is None:
                    kwargs["info"] = top  # its `cancelled` list reaches run_finished
                    if self._persisted:
                        kwargs["skip_initial"] = frozenset(self._persisted)
                try:
                    result = await run(rt, self.activity, dict(self.state), **kwargs)
                # A per-run budget ends this run only. self.state keeps its value from before the run, as after any
                # failed run: the run's own writes are lost.
                except RunBudgetExceeded as error:
                    sys.stderr.write(f"[{self.name}] run {self.runs} stopped: {error}\n")
                    rt.stopped_runs.append(f"{path}: {error}")
                    rt.events.emit(
                        "run_finished", run_path=path, activity=self.name, run=self.runs, state=dict(self.state), error=str(error)
                    )
                    await rt.hooks.call("on_run_end", info, dict(self.state), error)
                    if limit and self.runs >= limit:
                        self.done.set()
                        return False
                    return True
                except asyncio.CancelledError as stop:  # the program was stopped: the run's writes are lost, as after a failure
                    rt.events.emit(
                        "run_finished", run_path=path, activity=self.name, run=self.runs, state=dict(self.state), error="stopped"
                    )
                    await rt.hooks.call("on_run_end", info, dict(self.state), stop)
                    raise
                except BaseException as error:  # anything else ends the program (module docstring)
                    rt.events.emit(
                        "run_finished", run_path=path, activity=self.name, run=self.runs, state=dict(self.state), error=str(error)
                    )
                    await rt.hooks.call("on_run_end", info, dict(self.state), error)
                    raise
                self.state = dict(result)
                for name, key in self.keys.items():
                    if not key.per_run and key.initial is not None:
                        self._persisted.add(name)
                self._keep()
                dropped = {"cancelled": top.cancelled} if top.cancelled else {}
                rt.events.emit("run_finished", run_path=path, activity=self.name, run=self.runs, state=dict(result), error=None, **dropped)
                await rt.hooks.call("on_run_end", info, dict(self.state), None)
                if limit and self.runs >= limit:
                    self.done.set()
                    return False
                return True
            finally:
                rt.debug.ended(path)  # the focus on it moves on


# --- triggers ---------------------------------------------------------------------------------------------------


async def every(runner: ActivityRunner, seconds: float, payload_key: str | None, entry: Sequence[str] | None, trigger: str = "") -> None:
    """Time trigger 'every N': a run now, then one every N seconds (a slow run delays the next tick)."""
    loop = asyncio.get_running_loop()
    clock = runner.rt.clock
    tick = 0
    while True:
        started = loop.time()
        due = clock.now() + seconds
        tick += 1
        if not await runner.run({payload_key: tick} if payload_key else None, entry, trigger):
            return
        if clock.virtual:
            await clock.sleep(max(0.0, due - clock.now()))
        else:
            await asyncio.sleep(max(0.0, clock.scaled(seconds) - (loop.time() - started)))


async def after(runner: ActivityRunner, seconds: float, payload_key: str | None, entry: Sequence[str] | None, trigger: str = "") -> None:
    """Time trigger 'after N': a single run after N seconds."""
    await runner.rt.clock.sleep(seconds)
    await runner.run({payload_key: 1} if payload_key else None, entry, trigger)


async def on_event(
    runner: ActivityRunner, queue: asyncio.Queue[Any], payload_key: str | None, entry: Sequence[str] | None, skip: bool, trigger: str = ""
) -> None:
    """Event trigger: a run per event, in order; with skip, events that arrive during a run are dropped."""
    while True:
        item = await queue.get()
        delivery = item if isinstance(item, Delivery) else None  # a signal (with its sender), else the payload itself
        payload = item.payload if delivery is not None else item
        if skip and runner.lock.locked():
            runner.rt.debug.settle(delivery)
            continue
        if not await runner.run({payload_key: payload} if payload_key else None, entry, trigger, delivery):
            return
        while skip and not queue.empty():  # what arrived during the run
            runner.rt.debug.settle(_delivery(queue.get_nowait()))


async def supervise(runner: ActivityRunner, jobs: Sequence[Any]) -> None:
    """Runs an activity's trigger jobs until they end or the activity has done MBSE_MAX_RUNS runs."""
    tasks = [asyncio.ensure_future(job) for job in jobs]
    if not tasks:
        return
    everything = asyncio.ensure_future(scheduler.gather_or_cancel(tasks))
    finished = asyncio.ensure_future(runner.done.wait())
    ended_here = False
    try:
        await asyncio.wait([everything, finished], return_when=asyncio.FIRST_COMPLETED)
    finally:  # also when the program is stopped: the jobs end with it, their `finally` blocks run
        finished.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await finished
        if not everything.done():
            ended_here = True
            everything.cancel()  # e.g. listeners that would wait forever
            with contextlib.suppress(asyncio.CancelledError):
                await everything
    if not ended_here and (exc := everything.exception()) is not None:
        raise exc


# --- signals ----------------------------------------------------------------------------------------------------


@dataclasses.dataclass(eq=False)
class Delivery:
    """A signal on its way to a trigger: the payload, and the Send Signal step that sent it (run path, node id), None
    when a `fire` command or code outside a step sent it. `on_event` starts the listener's run with it."""

    signal: str
    payload: Any
    origin: tuple[str, str] | None = None


def _delivery(item: Any) -> Delivery | None:
    return item if isinstance(item, Delivery) else None


class SignalBus:
    """The signals of one runtime: Send Signal steps deliver to every trigger and wait listening right now."""

    def __init__(self, rt: Runtime) -> None:
        self._rt = rt
        self._listeners: dict[str, list[asyncio.Queue[Any]]] = {}
        self._triggers: set[int] = set()  # the queues of triggers (`listen(trigger=True)`): they get `Delivery` items

    def listen(self, signal: str, trigger: bool = False) -> asyncio.Queue[Any]:
        """Subscribes a trigger or wait to a signal; every send lands in the queue (a trigger's as a `Delivery`)."""
        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=TRIGGER_QUEUE_MAX)
        self._listeners.setdefault(signal, []).append(queue)
        if trigger:
            self._triggers.add(id(queue))
        return queue

    def listening(self, signal: str) -> int:
        """How many triggers and waits listen for the signal right now."""
        return len(self._listeners.get(signal, []))

    def unlisten(self, signal: str, queue: asyncio.Queue[Any]) -> None:
        listeners = self._listeners.get(signal, [])
        if queue in listeners:
            listeners.remove(queue)
        self._triggers.discard(id(queue))

    def send(self, signal: str, payload: Any = None) -> int:
        """Delivers the signal to every trigger and wait listening for it right now and returns how many listen. Nothing is
        buffered: a signal nobody listens for is lost."""
        sys.stderr.write(f"[signal] {signal} {json.dumps(payload, default=str)}\n")
        listeners = self._listeners.get(signal, [])
        node = context.current_node()
        sender = {"node": node.id} if node is not None else {}
        self._rt.events.emit("signal_sent", signal=signal, payload=payload, listeners=len(listeners), **sender)
        acting = context.acting()  # inside a frame: the step the frame acts as
        origin = (acting.run_path, acting.node.id or acting.node.name) if acting is not None and context.current_run() is not None else None
        for queue in listeners:
            if id(queue) in self._triggers:
                delivery = Delivery(signal, payload, origin)
                self._rt.debug.sent(delivery, origin)
                try:
                    queue.put_nowait(delivery)
                except asyncio.QueueFull:
                    self._rt.debug.settle(delivery)
                    log.warning("signal trigger queue full for %s; dropping delivery", signal)
            else:
                try:
                    queue.put_nowait(payload)
                except asyncio.QueueFull:
                    log.warning("signal wait queue full for %s; dropping payload", signal)
        return len(listeners)

    async def next(self, signal: str) -> Any:
        """A wait inside a flow: returns the payload of the next time the signal is sent."""
        queue = self.listen(signal)
        try:
            with self._rt.debug.waiting():
                return await queue.get()
        finally:
            self.unlisten(signal, queue)


def send_signal(signal: str, payload: Any = None) -> None:
    """Send Signal step: delivers the signal on the running step's runtime (see `SignalBus.send`)."""
    context.runtime().signals.send(signal, payload)


async def next_signal(signal: str) -> Any:
    """A wait inside a flow, on the running step's runtime: the payload of the next time the signal is sent."""
    return await context.runtime().signals.next(signal)


# --- `fire` command handlers in a live run ----------------------------------------------------------------------


def fire_signal(rt: Runtime, signal: str) -> Callable[[Any], None]:
    """A FIRE handler that sends `signal` (signal triggers and signal waits)."""

    def fire(payload: Any) -> None:
        rt.signals.send(signal, payload)

    return fire


def fire_approval(rt: Runtime, node_id: str) -> Callable[[Any], None]:
    """A FIRE handler that answers the oldest pending approval of `node_id` through the IDE channel (LookupError when
    there is none: the `fire` command's error)."""

    def fire(payload: Any) -> None:
        if not any(request.node == node_id for request in rt.approvals.pending()):
            raise LookupError(f"{node_id} has no pending approval")
        if not rt.approvals.answer_node(node_id, payload, channel="ide"):
            raise AnswerRejected(node_id, "rejected")

    return fire


def fire_timer(runner: ActivityRunner, payload_key: str | None, entry: Sequence[str] | None, trigger: str) -> Callable[[Any], Any]:
    """A FIRE handler for a time trigger: one extra run now (ended with the program)."""
    return lambda payload: runner.rt.spawn(runner.run({payload_key: payload} if payload_key else None, entry, trigger))
