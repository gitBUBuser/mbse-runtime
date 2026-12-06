# SPDX-License-Identifier: Apache-2.0
"""The debug controller of one runtime (`Runtime.debug`): breakpoints, pause, Step and Step into, driven by the IDE's
commands (`ide.command`).

Every step passes a gate right before it starts (`scheduler`, nested runs included). The gate lets it through, or
holds it there:
- a step with a breakpoint is held (by node id or name; `set_breakpoints` replaces them, the manifest gives the first);
- while stepping - after `pause`, `step` or `step_into`, or from the start (`stepping=True`) - every step is held.

A held step waits until a command releases it:
- `resume` releases every held step and stops stepping (Play). Breakpoints still hold steps that reach them later.
- `step` releases the first held step, Step over: the runs it starts (a call, a team's workers) run through, unless
  one of their steps has a breakpoint (then the step counts as stepped into).
- `step_into` releases it too, but the runs it starts are stepped: their first step is held.
- `step` or `step_into` with nothing held keeps stepping: the next step to reach a gate is held.

`paused {node, reason, held}` announces a held step, once nothing that was released is still running (a released
step that waits for a person or a signal does not count, nor a stepped-into one whose run is held inside). So a
`step` is answered by the next `paused` (or a `waiting`, or the end of the program), never while it still runs.
`held` lists every held step, of every run: the IDE's run switcher.

Stepping follows one run, the focus: the run of the step released last,
or the one the IDE picked (`focus {run_path}`). The step announced is the focus's own held step, else one of a run it
started (a call, a team worker), else one of the run that called it (the call returned), else the first held. So Step on
a Send Signal stays on the sender until it ends or blocks, while the listener's run waits, held at its first step; Step
into on a Send Signal moves the focus to the first listener run it started (the sender stays held), and that step
counts as running until each signal it sent has started its run or was dropped. A signal is never run inline.

Holding a step, at a breakpoint or while stepping, never resets its run's step count.

`pace` (`resume {pace}`, `load {pace}`): real seconds every step waits at its gate before it starts while the program
plays, so the IDE's Play can be followed (the dry run's play speed). Model time does not pass meanwhile.

On the virtual clock (the dry run) a `step`, `step_into` or `resume` - and a program loaded stepping - is answered by a
stop the IDE can wait for: `paused`, a `waiting`, the end of a run or of the program, or else `idle` once the program is
quiet with nothing held, nothing running and no wait due (it waits for an event: ⚡ Fire, an answer, a webhook).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mbse_runtime import context
from mbse_runtime.clock import POLL

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.debug")


@dataclass(eq=False)
class Held:
    """A step held at its gate."""

    run_path: str
    activity: str
    node: str  # the model's node id (or the name when it has none)
    name: str  # the step's name in the code (nested run paths use it)
    reason: str  # "breakpoint" or "step"
    released: asyncio.Future[Flight | None] = field(repr=False)


@dataclass(eq=False)
class Flight:
    """A step a `step` or `step_into` released, until it ends."""

    run_path: str
    node: str
    name: str
    into: bool
    waits: int = 0  # how many waits for a person or a signal it is in right now
    deliveries: list[Any] = field(default_factory=list)  # stepped into: the signals it sent (`runner.Delivery`) still on the way
    ended: bool = False  # the step ended; a stepped-into one waits for its deliveries
    followed: bool = False  # stepped into a Send Signal: the focus went to the first listener run

    def holds(self, run_path: str) -> bool:
        """Whether a run with this path was started by this step (a call, a team worker's run)."""
        prefix = f"{self.run_path}/{self.name}"
        return run_path == prefix or run_path.startswith(prefix + "/") or run_path.startswith(prefix + "[")


class DebugController:
    """Breakpoints, pause and steps for one runtime (see the module docstring)."""

    def __init__(self, rt: Runtime) -> None:
        self._rt = rt
        self.breakpoints: set[str] = set()
        self.stepping = False
        self.held: list[Held] = []
        self.flights: list[Flight] = []
        self.pace = 0.0
        self.running = 0  # steps running now, everywhere (`scheduler`): `idle` needs none but those that wait
        self.waits = 0  # of them, those waiting for a person or a signal (`waiting`)
        self.focus: str | None = None  # the run stepping follows (module docstring)
        self.alive: set[str] = set()  # run paths of the runs going on (top-level and nested)
        self._blocked: dict[str, int] = {}  # run path -> its steps waiting for a person or a signal right now
        self._announced: Held | None = None
        self._announcements = 0
        self._watch: asyncio.Task[None] | None = None
        self._starting: dict[str, object] = {}  # run path -> its Delivery, until the run's first step reaches its gate

    # --- configuration --------------------------------------------------------------------------------------------

    def set_breakpoints(self, nodes: Iterable[str]) -> None:
        self.breakpoints = {str(node) for node in nodes}

    @property
    def active(self) -> bool:
        """Whether any step may be held (otherwise the gates are not even awaited)."""
        return self.stepping or bool(self.breakpoints) or bool(self.held) or self.pace > 0

    # --- the gate -------------------------------------------------------------------------------------------------

    async def gate(self, run_path: str, activity: str, node: str, name: str) -> Flight | None:
        """Called right before a step starts. Returns the flight to end (`done`) when a `step` / `step_into` released
        it, else None. Raises nothing of its own; a cancelled run stops waiting here."""
        reason = self._reason(run_path, node, name)
        delivery = self._starting.pop(run_path, None)
        if reason is None:
            if delivery is not None:
                self.settle(delivery)
            if self.pace > 0 and not any(f.holds(run_path) for f in self.flights):
                self.running += 1  # a step waiting for its turn at the IDE's speed is not idle
                try:
                    await asyncio.sleep(self.pace)  # playing at the IDE's speed
                finally:
                    self.running -= 1
            return None
        loop = asyncio.get_running_loop()
        held = Held(run_path, activity, node, name, reason, loop.create_future())
        self.held.append(held)
        if delivery is not None:
            self.settle(delivery)  # announces
        else:
            self._announce()
        try:
            flight = await held.released
        finally:
            if held in self.held:
                self.held.remove(held)
            if self._announced is held:
                self._announced = None
        return flight

    def _reason(self, run_path: str, node: str, name: str) -> str | None:
        over = [f for f in self.flights if not f.into and f.holds(run_path)]
        if node in self.breakpoints or name in self.breakpoints:
            for flight in over:  # a breakpoint inside a step stepped over: it is stepped into after all
                flight.into = True
            return "breakpoint"
        if not self.stepping or over:
            return None
        return "step"

    def done(self, flight: Flight | None) -> None:
        """A released step ended (its gate returned `flight`)."""
        if flight is None:
            return
        flight.ended = True
        if flight in self.flights and not flight.deliveries:
            self.flights.remove(flight)
        self._announce()

    # --- signals (a Send Signal stepped into) -----------------------------------------------------------------------

    def sent(self, delivery: object, origin: tuple[str, str] | None) -> None:
        """A Send Signal step (`origin`: its run path and node) delivered a signal to a listener trigger: a stepped-into
        one waits for the listener's run before the next step is announced."""
        if origin is None:
            return
        flight = next((f for f in self.flights if f.into and (f.run_path, f.node) == origin and not f.ended), None)
        if flight is not None:
            flight.deliveries.append(delivery)

    def began(self, run_path: str, delivery: object | None = None) -> None:
        """A run started (top-level or nested); `delivery`: the signal that started it. The focus goes to the first run a
        stepped-into Send Signal started."""
        self.alive.add(run_path)
        if delivery is None:
            return
        flight = next((f for f in self.flights if delivery in f.deliveries), None)
        if flight is None:
            return
        if not flight.followed:
            flight.followed = True
            self.focus = run_path
        self._starting[run_path] = delivery  # settled at its first gate (or at the run's end, `settle`)

    def ended(self, run_path: str) -> None:
        """A run ended: a focus on it moves on to the next held step."""
        self.alive.discard(run_path)
        self._blocked.pop(run_path, None)
        self._announce()

    def settle(self, delivery: object | None) -> None:
        """A delivery got its run's first step to the gate, or never started a run (dropped, the run limit, the end)."""
        if delivery is None:
            return
        for path in [p for p, d in self._starting.items() if d is delivery]:
            del self._starting[path]
        for flight in [f for f in self.flights if delivery in f.deliveries]:
            flight.deliveries.remove(delivery)
            if flight.ended and not flight.deliveries:
                self.flights.remove(flight)
        self._announce()

    @contextmanager
    def waiting(self) -> Generator[None, None, None]:
        """Around a wait for a person or a signal inside a step: while it waits, a step it was released by does not
        keep the next held step from being announced."""
        flight = self._flight_here()
        run = context.current_run()
        path = run.path if run is not None else ""
        self.waits += 1
        self._blocked[path] = self._blocked.get(path, 0) + 1
        if flight is not None:
            flight.waits += 1
        self._announce()  # a focused run that blocks lets another run's held step be announced
        try:
            yield
        finally:
            self.waits -= 1
            if path in self._blocked:
                self._blocked[path] -= 1
                if self._blocked[path] <= 0:
                    del self._blocked[path]
            if flight is not None:
                flight.waits -= 1

    def _flight_here(self) -> Flight | None:
        run = context.current_run()
        node = context.current_node()
        if run is None or node is None:
            return None
        return next((f for f in self.flights if f.run_path == run.path and f.node == node.id), None)

    def _running(self, flight: Flight) -> bool:
        if flight.deliveries:
            return True  # its signals' runs have not reached a gate yet
        if flight.ended:
            return False
        if flight.waits > 0:
            return False
        # stepped into: its run is held inside
        return not (flight.into and any(flight.holds(h.run_path) for h in self.held))

    def _rank(self, held: Held) -> int:
        """How close a held step is to the focus: its own run 0, a run it started 1, the run that called it 2, other 3."""
        focus = self.focus
        if not focus or held.run_path == focus:
            return 0
        if held.run_path.startswith(focus + "/"):
            return 1
        if focus.startswith(held.run_path + "/"):
            return 2
        return 3

    def _head(self) -> Held:
        """The held step to announce: the focus's own, a run it started, the run that called it, else the first."""
        return min(self.held, key=self._rank)  # the first of the best

    def _focus_busy(self) -> bool:
        """The focused run goes on between its steps (not ended, not waiting): its next step is about to be held."""
        focus = self.focus
        return focus is not None and focus in self.alive and not self._blocked.get(focus)

    def _announce(self, again: bool = False) -> None:
        if (self._announced is not None and not again) or not self.held or any(self._running(f) for f in self.flights):
            return
        head = self._head()
        if self._rank(head) == 3 and self._focus_busy() and not again:
            return  # only other runs' steps are held, and the focused run is about to reach its next one
        self._announced = head
        self._announcements += 1
        self._rt.events.emit(
            "paused",
            run_path=head.run_path,
            activity=head.activity,
            node=head.node,
            reason=head.reason,
            held=[{"run_path": h.run_path, "activity": h.activity, "node": h.node} for h in self.held],
        )

    # --- idle -------------------------------------------------------------------------------------------------------

    def expect_stop(self) -> None:
        """After a command the IDE waits on (virtual clock only): `idle` follows when nothing else will."""
        if not self._rt.clock.virtual:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._watch is not None and not self._watch.done():
            self._watch.cancel()
        self._watch = loop.create_task(self._idle(self._announcements), name="mbse-debug-idle")

    async def _idle(self, seen: int) -> None:
        clock = self._rt.clock
        calm = 0
        while True:
            await asyncio.sleep(POLL)  # a timer, not a yield: the virtual clock's own look for quiet is not disturbed
            if self._announcements != seen:
                return  # a step is held: `paused` said so
            moving = (
                self.held
                or self.running > self.waits
                or any(self._running(f) for f in self.flights)
                or (clock.pending() and clock.can_jump())
            )
            calm = 0 if moving or not clock.calm() else calm + 1
            if calm >= 3:
                self._rt.events.emit("idle", run_path="")
                return

    # --- commands -------------------------------------------------------------------------------------------------

    def pause(self) -> None:
        self.stepping = True
        self._announce()

    def resume(self, pace: float | None = None) -> None:
        if pace is not None:
            self.pace = max(0.0, pace)
        self.stepping = False
        self.focus = None  # Play: no run is followed
        held, self.held = list(self.held), []
        self._announced = None
        for item in held:
            if not item.released.done():
                item.released.set_result(None)
        self.expect_stop()

    def step(self, into: bool = False) -> str | None:
        """Releases the first held step (None: none is held; the next one to reach a gate will be). Returns its node."""
        self.stepping = True
        self.expect_stop()
        if not self.held:
            self._rt.clock.allow()  # the virtual clock may jump once: the next timer fires, a question's timeout passes
            return None
        head = self._announced if self._announced in self.held else self._head()
        self.held.remove(head)
        self._announced = None
        self.focus = head.run_path
        flight = Flight(head.run_path, head.node, head.name, into=into)
        self.flights.append(flight)  # at once: nothing is announced while it has not run yet
        if not head.released.done():
            head.released.set_result(flight)
        return head.node

    def focus_on(self, run_path: str) -> str:
        """The IDE picked a held run (its run switcher): stepping follows it, and its held step is announced. Returns the
        node; raises LookupError when nothing of that run is held."""
        if not any(h.run_path == run_path or h.run_path.startswith(run_path + "/") for h in self.held):
            raise LookupError(f"nothing of {run_path} is held")
        self.focus = run_path
        self._announce(again=True)
        return self._announced.node if self._announced is not None else ""

    def close(self) -> None:
        """Cancels the idle-watch task and any held futures synchronously."""
        watch = self._watch
        self._watch = None
        if watch is not None and not watch.done():
            watch.cancel()
        held, self.held = list(self.held), []
        self._announced = None
        for item in held:
            if not item.released.done():
                item.released.cancel()

    async def aclose(self) -> None:
        """Cancels and awaits the idle-watch task so no background task leaks."""
        watch = self._watch
        self.close()
        if watch is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await watch


__all__ = ["DebugController", "Flight", "Held"]
