# SPDX-License-Identifier: Apache-2.0
"""The event bus of one runtime: every run event goes to its sinks and to its wires (the IDE channel, the events file).

Every event is a dict `{"type": kind, "seq": n, "run_path": path, **data}` (protocol 1: protocol/PROTOCOL.md, and the
schema protocol/events.schema.json that the tests check every event against). `seq` counts the runtime's events from
1; `run_path` is the run the event belongs to ("Gateway#7", "Gateway#7/agent_loop",
"Gateway#7/agent_loop/sessions_spawn[2]/worker"), "" for the program's own events. It comes from the running code's
context unless the caller names it. A new event kind or field goes into both files (tests/test_protocol.py).

Two kinds of sinks:
- Internal sinks (`add_sink`: test recorders, the runtime's own taps) are called inline, in the caller's thread
  (usually the event loop's), so they must be quick. They are not user code.
- User sinks (`add_user_sink`: the `on_event` hook, and code that embeds a runtime) never run inside `emit`. Each has
  its own lane: events queue up and one worker drains them in emission order, so a slow sink never delays `emit` or
  another sink. A sync sink runs on the runtime's hook executor (`Runtime.hook_executor`) with the emitter's context
  copied; an async sink is awaited on the event loop (on the hook executor, in a loop of its own, while no loop runs).
  A failing sink is logged. `flush` waits for the lanes to empty, bounded; what is left is dropped with a warning
  (the runtime flushes when a program ends).

Wires never stall anything: each event is encoded once, as one JSON line (values that would
make it longer than `ide.MAX_MESSAGE` cut down, with a `log` warning), and put on each wire's bounded queue; a writer
task sends it (`ide.LineWriter`).

The module function `emit` is the thin helper step code calls (a wait step's `waiting` event); the runtime's own code
calls `rt.events.emit`.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

from mbse_runtime import context

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.events")

MAX_USER_SINK_PENDING = 10_000  # bounded per-sink backlog so a slow user sink cannot exhaust memory

Sink = Callable[[dict[str, Any]], Any]


class Wire(Protocol):
    """Where encoded events go: one JSON line each (`ide.LineWriter`)."""

    def put(self, line: str, essential: bool = False) -> bool: ...


class _UserSink:
    """One user sink's lane: a queue and at most one worker draining it, so the sink sees events in emission order."""

    def __init__(self, bus: EventBus, fn: Sink, *, on_idle: Callable[[], None], max_pending: int = MAX_USER_SINK_PENDING) -> None:
        self.bus = bus
        self.fn = fn
        self.on_idle = on_idle
        self.max_pending = max_pending
        self.is_async = context.is_async(fn)
        self.pending: deque[tuple[dict[str, Any], contextvars.Context]] = deque()
        self.busy = False  # a worker is draining (or about to)
        self.dropped = 0
        self.lock = threading.Lock()

    def idle(self) -> bool:
        with self.lock:
            return not self.pending and not self.busy

    def push(self, event: dict[str, Any], loop: asyncio.AbstractEventLoop | None) -> None:
        with self.lock:
            if len(self.pending) >= self.max_pending:
                self.dropped += 1
                return
            self.pending.append((event, contextvars.copy_context()))
            if self.busy:
                return
            self.busy = True
        try:
            if self.is_async and loop is not None:
                loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._drain_async()))
            else:
                self.bus.submit_sync(self._drain_sync)
        except RuntimeError:  # the loop or the executor is gone (the runtime closed): nothing will run it
            with self.lock:
                self.pending.clear()
                self.busy = False
            self.on_idle()

    def _next(self) -> tuple[dict[str, Any], contextvars.Context] | None:
        became_idle = False
        with self.lock:
            if not self.pending:
                self.busy = False
                became_idle = True
            else:
                return self.pending.popleft()
        if became_idle:
            self.on_idle()
        return None

    def _drain_sync(self) -> None:
        while (item := self._next()) is not None:
            event, ctx = item
            try:
                result = ctx.run(self.fn, event)
                if inspect.isawaitable(result):
                    asyncio.run(_finish(result))
            except Exception:
                log.exception("event sink failed on %s", event.get("type"))

    async def _drain_async(self) -> None:
        while (item := self._next()) is not None:
            event, ctx = item
            try:
                pending = self.fn(event)
                if inspect.isawaitable(pending):
                    await ctx.run(asyncio.ensure_future, pending)
            except Exception:
                log.exception("event sink failed on %s", event.get("type"))
            except asyncio.CancelledError:
                with self.lock:
                    self.pending.clear()
                    self.busy = False
                self.on_idle()
                raise

    def drop(self) -> int:
        with self.lock:
            dropped = len(self.pending) + self.dropped
            self.pending.clear()
            self.dropped = 0
        return dropped


async def _finish(awaitable: Any) -> None:
    await awaitable


class EventBus:
    """The sinks, user sinks and wires of one runtime."""

    def __init__(self, rt: Runtime) -> None:
        self._rt = rt
        self._sinks: list[Sink] = []
        self._user_sinks: list[_UserSink] = []
        self._loop: asyncio.AbstractEventLoop | None = None  # the event loop that last emitted (for async user sinks)
        self._wires: list[Wire] = []
        self._idle_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        self._lock = threading.Lock()  # sync steps run in threads, and their helpers emit too
        self.seq = 0

    @property
    def live(self) -> bool:
        """Whether the IDE is attached (`RuntimeConfig.events_live`): it shows the events and answers questions."""
        return self._rt.config.events_live

    @property
    def observed(self) -> bool:
        """Whether anything receives the events (a wire, a sink or a user sink): what a step records only for them is
        skipped when nobody would see it."""
        return bool(self._wires or self._sinks or self._user_sinks)

    def submit_sync(self, fn: Callable[[], None]) -> None:
        """Runs a synchronous user-sink worker on the runtime's hook executor."""
        self._rt.hook_executor.submit(fn)

    def emit(self, kind: str, /, **data: Any) -> dict[str, Any]:
        """Emits one event to every wire and every sink (a failing sink is logged) and returns it."""
        from mbse_runtime import ide  # the channel imports this module

        run_path = data.pop("run_path", None)
        cut = False
        with self._lock:
            self.seq += 1
            event = {"type": kind, "seq": self.seq, "run_path": context.run_path() if run_path is None else run_path, **data}
            self._rt.clock.stamp(event)
            if self._wires:
                line, cut = ide.encode(event)
                for wire in list(self._wires):
                    wire.put(line, essential=kind in ide.ESSENTIAL)
        for sink in list(self._sinks):
            try:
                sink(event)
            except Exception:
                log.exception("event sink failed on %s", kind)
        if self._user_sinks:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:  # a sync step's thread: the loop that emitted before, when it still runs
                if self._loop is not None and not self._loop.is_running():
                    self._loop = None
            for lane in list(self._user_sinks):
                lane.push(event, self._loop)
        if cut:
            limit = f"{ide.MAX_MESSAGE // (1024 * 1024)} MiB" if ide.MAX_MESSAGE >= 1024 * 1024 else f"{ide.MAX_MESSAGE} bytes"
            self.emit(
                "log",
                run_path="",
                level="warning",
                message=f"event {event['seq']} ({kind}) was over {limit}: its largest values were cut down",
            )
        return event

    def add_user_sink(self, sink: Sink) -> Callable[[], None]:
        """Adds a sink that is user code (see the module docstring): it gets its own lane and never runs inside `emit`.
        Returns a function that removes it again (events already queued for it are still delivered)."""
        lane = _UserSink(self, sink, on_idle=self._notify_idle)
        self._user_sinks.append(lane)

        def remove() -> None:
            if lane in self._user_sinks:
                self._user_sinks.remove(lane)

        return remove

    def sinks_idle(self) -> bool:
        """Whether every user sink has seen everything emitted so far."""
        return all(lane.idle() for lane in list(self._user_sinks))

    def _notify_idle(self) -> None:
        with self._lock:
            waiters = list(self._idle_waiters)
        for loop, ready in waiters:
            if not loop.is_closed():
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(ready.set)

    async def flush(self, timeout: float = 2.0) -> None:
        """Waits (at most `timeout` seconds) until every user sink has seen what was emitted; what is left after that is
        dropped with a warning."""
        if not self.sinks_idle():
            loop = asyncio.get_running_loop()
            ready = asyncio.Event()
            waiter = (loop, ready)
            with self._lock:
                self._idle_waiters.append(waiter)
            try:
                deadline = time.monotonic() + timeout
                while not self.sinks_idle():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    ready.clear()
                    if self.sinks_idle():
                        break
                    try:
                        await asyncio.wait_for(ready.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        break
            finally:
                with self._lock:
                    if waiter in self._idle_waiters:
                        self._idle_waiters.remove(waiter)
        self._drop_pending()

    def flush_blocking(self, timeout: float = 2.0) -> None:
        """`flush` for code with no event loop (never on the loop thread: async sinks need it)."""
        deadline = time.monotonic() + timeout
        while not self.sinks_idle() and time.monotonic() < deadline:
            time.sleep(0.005)
        self._drop_pending()

    def _drop_pending(self) -> None:
        dropped = sum(lane.drop() for lane in list(self._user_sinks))
        if dropped:
            log.warning("%d events were dropped: a user event sink was too slow to finish when the program ended", dropped)

    def add_sink(self, sink: Sink) -> Callable[[], None]:
        """Adds an internal sink (called inline in `emit`, so it must be quick); returns a function that removes it."""
        self._sinks.append(sink)

        def remove() -> None:
            if sink in self._sinks:
                self._sinks.remove(sink)

        return remove

    def add_wire(self, wire: Wire) -> Callable[[], None]:
        """Adds a wire (the IDE channel, the events file); returns a function that removes it again."""
        with self._lock:
            self._wires.append(wire)

        def remove() -> None:
            with self._lock:
                if wire in self._wires:
                    self._wires.remove(wire)

        return remove


def emit(kind: str, **data: Any) -> None:
    """Emits an event on the running step's runtime (the thin helper generated steps call)."""
    context.runtime().events.emit(kind, **data)


def live() -> bool:
    """Whether the running step's runtime has the IDE attached."""
    return context.runtime().events.live
