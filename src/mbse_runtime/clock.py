# SPDX-License-Identifier: Apache-2.0
"""Time as runs see it: every wait (retries, timers, wait steps, approval timeouts) goes through the runtime's clock.

Real time (the default): a wait is scaled by the time scale (`RuntimeConfig.time_scale`, MBSE_TIME_SCALE: 1 = real
time, 0.1 = ten times faster, 0 = no waiting - tests).

Virtual time (`RuntimeConfig.clock_mode`, MBSE_CLOCK=virtual: the IDE's dry run): nothing waits for real. The clock
starts at 0 model seconds and jumps to the next due wait once nothing else can run - no task ready, no step running
in a thread (`busy`). It does not jump while the debug controller holds a step or is stepping, nor while a person is
asked: then only `allow()` lets it make one jump (the IDE's Step: a timer fires, a question's timeout passes) - except
to a wait of a step that is already running (`sleep(own=True)`: the pause before a retry), which is part of that step.
Events carry the virtual time (`clock`, model seconds).

`Clock` belongs to one runtime; the module functions are the thin helpers generated steps call (a timer wait).
"""

from __future__ import annotations

import asyncio
import contextlib
import heapq
import time
from typing import TYPE_CHECKING, Any

from mbse_runtime import context

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime


def poll_interval(seconds: float) -> float:
    """A poll's real wait: at least two ticks of the event loop's clock. On Windows before Python 3.13 that clock ticks
    every 15.6 ms and a shorter timer is due at once, so a poll would be a yield that keeps the loop busy for ever and
    the virtual clock (which jumps once the loop is quiet) would never jump."""
    return max(seconds, 2 * time.get_clock_info("monotonic").resolution)


QUIET_ROUNDS = 3  # event-loop rounds with nothing ready before the virtual clock jumps
POLL = poll_interval(0.005)  # real seconds between two looks of a poll that must leave the loop quiet in between
BLOCKED_POLL = poll_interval(0.01)  # real seconds between two looks while a jump is not allowed


class Clock:
    def __init__(self, rt: Runtime) -> None:
        self._rt = rt
        self._now = 0.0
        self._waiters: list[tuple[float, int, asyncio.Future[Any], bool]] = []  # (deadline, order, future, own)
        self._seq = 0
        self._jumper: asyncio.Task[None] | None = None
        self._allowed = 0
        self.busy = 0  # steps running in a worker thread right now (`scheduler.call_fn`)

    @property
    def scale(self) -> float:
        return self._rt.config.time_scale

    @property
    def virtual(self) -> bool:
        return self._rt.config.clock_mode == "virtual"

    def now(self) -> float:
        """The virtual time in model seconds (0 in real time)."""
        return self._now

    def scaled(self, seconds: float) -> float:
        """A model duration in real seconds (0 on the virtual clock: nothing waits for real)."""
        if self.virtual:
            return 0.0
        return max(0.0, seconds * self.scale)

    async def sleep(self, seconds: float, *, own: bool = False) -> None:
        """Waits a model duration: scaled in real time (scale 0 still yields to the event loop once); on the virtual
        clock until it has jumped that far. `own`: a wait inside a step that already runs (the pause before a retry):
        the clock jumps to it even while stepping, without a Step of its own."""
        if not self.virtual:
            await asyncio.sleep(max(0.0, seconds * self.scale))
            return
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        await self._until(self._now + seconds, own)

    async def wait(self, future: asyncio.Future[Any], seconds: float) -> bool:
        """Waits for `future` at most a model duration; returns whether it is done."""
        if not self.virtual:
            await asyncio.wait({future}, timeout=max(0.0, seconds * self.scale))
            return future.done()
        timer = asyncio.ensure_future(self.sleep(seconds))
        try:
            await asyncio.wait({future, timer}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            timer.cancel()
        return future.done()

    def pending(self) -> bool:
        """Whether some wait is due later on the virtual clock."""
        return bool(self._live())

    def can_jump(self) -> bool:
        """Whether the virtual clock may jump now, once things are quiet."""
        return not self._blocked() or self._allowed > 0

    def calm(self) -> bool:
        """Whether, right now, nothing is ready to run on the event loop and no step works in a thread (a look that
        does not itself make the loop busy, for a task that polls on a timer)."""
        if self.busy:
            return False
        ready = getattr(asyncio.get_running_loop(), "_ready", ())
        jumper = self._jumper  # its own look while blocked (a 10 ms poll) is not work: it must not keep `idle` away
        return all(jumper is not None and getattr(getattr(handle, "_callback", None), "__self__", None) is jumper for handle in ready)

    def allow(self) -> None:
        """Lets the virtual clock make one jump although a step is held, the program is stepping or a person is asked
        (the IDE's Step when nothing is held)."""
        self._allowed += 1

    # --- the virtual clock --------------------------------------------------------------------------------------------

    async def _until(self, deadline: float, own: bool = False) -> None:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self._seq += 1
        heapq.heappush(self._waiters, (deadline, self._seq, future, own))
        if self._jumper is None or self._jumper.done():
            self._jumper = loop.create_task(self._jump(), name="mbse-virtual-clock")
        try:
            await future
        finally:
            if not future.done():
                future.cancel()  # a cancelled wait: the jumper skips it

    def _live(self) -> list[tuple[float, int, asyncio.Future[Any], bool]]:
        self._waiters = [waiter for waiter in self._waiters if not waiter[2].done()]
        heapq.heapify(self._waiters)
        return self._waiters

    def _blocked(self) -> bool:
        debug = self._rt.debug
        return bool(debug.stepping or debug.held or self._rt.approvals.waiting())

    def _own_next(self) -> bool:
        """Whether the next due wait is a running step's own (a retry's pause): no Step is needed to reach it."""
        return bool(self._waiters) and self._waiters[0][3]

    async def _quiet(self) -> None:
        loop = asyncio.get_running_loop()
        rounds = 0
        while rounds < QUIET_ROUNDS:
            await asyncio.sleep(0)
            ready = getattr(loop, "_ready", ())
            if self.busy:
                rounds = 0
                await asyncio.sleep(0.001)  # a step works in its thread
            elif ready:
                rounds = 0
            else:
                rounds += 1

    async def _jump(self) -> None:
        while self._live():
            if self._blocked() and not self._allowed and not self._own_next():
                await asyncio.sleep(BLOCKED_POLL)  # on a timer: the loop stays quiet for whoever looks
                continue
            await self._quiet()
            if not self._live():
                break
            if self._blocked() and not self._own_next():
                if not self._allowed:
                    continue
                self._allowed -= 1
            deadline = self._waiters[0][0]
            self._now = max(self._now, deadline)
            while self._waiters and self._waiters[0][0] <= self._now:
                _, _, future, _ = heapq.heappop(self._waiters)
                if not future.done():
                    future.set_result(None)
        self._jumper = None

    def stamp(self, event: dict[str, Any]) -> None:
        """Adds the virtual time to an event (on the virtual clock only)."""
        if self.virtual:
            event["clock"] = self._now

    def close(self) -> None:
        """Cancels the virtual clock jumper and any pending waiters synchronously."""
        for _, _, future, _ in self._waiters:
            if not future.done():
                future.cancel()
        self._waiters.clear()
        if self._jumper is not None and not self._jumper.done():
            self._jumper.cancel()
        self._jumper = None

    async def aclose(self) -> None:
        """Cancels and awaits the virtual clock jumper task so no background task leaks."""
        jumper = self._jumper
        self.close()
        if jumper is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await jumper


def scaled(seconds: float) -> float:
    """A model duration in real seconds, on the running step's runtime."""
    return context.runtime().clock.scaled(seconds)


async def sleep(seconds: float) -> None:
    """Waits a model duration on the running step's runtime (a timer wait)."""
    await context.runtime().clock.sleep(seconds)
