# SPDX-License-Identifier: Apache-2.0
"""The virtual clock (MBSE_CLOCK=virtual, the dry run): time jumps to the next due wait once
nothing else can run, never while a step is held, the program is stepping or a person is asked - unless a Step allows
one jump."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from mbse_runtime import Runtime, RuntimeConfig, ide, scheduler
from mbse_runtime.clock import sleep
from mbse_runtime.graph import Activity, Node
from mbse_runtime.keys import Key, table
from mbse_runtime.program import ActivityPlan, After, Every, Manifest


def virtual(**environ: str) -> Runtime:
    return Runtime(RuntimeConfig(environ=environ, clock="virtual"))


def logging_step(name: str, rt_box: list[Runtime]) -> Node:
    async def step(state: dict[str, Any]) -> dict[str, Any]:
        return {"log": [f"{name}@{rt_box[0].clock.now():g}"]}

    return Node(name, step, id=name)


def program(act: Activity, *triggers: Any, start: bool = False) -> Manifest:
    return Manifest("p", (ActivityPlan("Main", act, start=start, triggers=triggers),))


def run(rt: Runtime, manifest: Manifest, timeout: float = 5.0) -> dict[str, Any]:
    async def go() -> dict[str, Any]:
        return await asyncio.wait_for(rt.run_program(manifest), timeout)

    return asyncio.run(go())


KEYS = table([Key("log", [], reducer="append")])


def test_timers_fire_at_once_in_model_time():
    rt = virtual(MBSE_MAX_RUNS="3")
    seen: list[dict[str, Any]] = []
    rt.events.add_sink(lambda e: seen.append(e) if e["type"] == "run_started" else None)
    act = Activity("Main", KEYS, [logging_step("tick", [rt])], entries=("tick",))
    started = time.perf_counter()
    states = run(rt, program(act, Every(1800, id="every")))
    assert time.perf_counter() - started < 3  # half an hour three times over, without waiting
    assert states["Main"]["log"] == ["tick@0", "tick@1800", "tick@3600"]
    assert [e["clock"] for e in seen] == [0, 1800, 3600]


def test_a_wait_step_and_an_after_trigger_move_the_clock():
    rt = virtual()
    box = [rt]

    async def wait(state: dict[str, Any]) -> dict[str, Any]:
        await sleep(600)
        return {}

    act = Activity("Main", KEYS, [Node("w", wait), logging_step("done", box)], edges=[("w", "done")], entries=("w",))
    assert run(rt, program(act, After(60)))["Main"]["log"] == ["done@660"]


def test_the_clock_does_not_jump_while_a_step_works_in_its_thread():
    rt = virtual()
    box = [rt]

    def slow(state: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.2)  # real work in a worker thread
        return {"log": [f"slow@{box[0].clock.now():g}"]}

    async def waits(state: dict[str, Any]) -> dict[str, Any]:
        await sleep(10)
        return {"log": [f"waited@{box[0].clock.now():g}"]}

    act = Activity("Main", KEYS, [Node("a", slow), Node("b", waits)], entries=("a", "b"))
    assert run(rt, program(act, start=True))["Main"]["log"] == ["slow@0", "waited@10"]


def test_stepping_stops_time_until_a_step_lets_the_next_timer_fire():
    rt = virtual(MBSE_MAX_RUNS="2")
    rt.debug.stepping = True
    seen: list[dict[str, Any]] = []
    act = Activity("Main", KEYS, [logging_step("tick", [rt])], entries=("tick",))

    async def go() -> dict[str, Any]:
        changed = asyncio.Event()

        def on_event(e: dict[str, Any]) -> None:
            if e["type"] in ("paused", "run_finished"):
                seen.append(e)
                changed.set()

        rt.events.add_sink(on_event)
        task = asyncio.ensure_future(rt.run_program(program(act, Every(3600, id="every"))))
        for expected in (1, 2):  # held at the first step of each run
            while sum(e["type"] == "paused" for e in seen) < expected:
                changed.clear()
                if sum(e["type"] == "paused" for e in seen) >= expected:
                    break
                await asyncio.wait_for(changed.wait(), 5)
            with rt.activate():
                ide.command(rt, "step", {})
            while sum(e["type"] == "run_finished" for e in seen) < expected:
                changed.clear()
                if sum(e["type"] == "run_finished" for e in seen) >= expected:
                    break
                await asyncio.wait_for(changed.wait(), 5)
            await asyncio.sleep(0.1)
            assert rt.clock.now() == 3600 * (expected - 1)  # nothing jumped by itself
            if expected == 1:
                with rt.activate():
                    assert ide.command(rt, "step", {})["node"] is None  # nothing held: one jump, the next run starts
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(go())["Main"]["log"] == ["tick@0", "tick@3600"]


def test_while_stepping_a_running_steps_retry_pause_needs_no_step_of_its_own():
    """The pause before a retry belongs to the step that runs (`sleep(own=True)`): one Step runs the step through its
    retries (a timer still waits for a Step: test_stepping_stops_time_until_a_step_lets_the_next_timer_fire)."""
    from mbse_runtime.graph import Retry

    rt = virtual()
    rt.debug.stepping = True
    tries: list[float] = []

    async def flaky(state: dict[str, Any]) -> dict[str, Any]:
        tries.append(rt.clock.now())
        if len(tries) < 3:
            raise TimeoutError("late")
        return {"log": [f"ok@{rt.clock.now():g}"]}

    act = Activity("Main", KEYS, [Node("flaky", flaky, id="flaky", retry=Retry(3, 60, 2, ("timeout",)))], entries=("flaky",))

    async def go() -> dict[str, Any]:
        paused = asyncio.Event()
        rt.events.add_sink(lambda e: paused.set() if e["type"] == "paused" else None)
        task = asyncio.ensure_future(rt.run_program(program(act, start=True)))
        await asyncio.wait_for(paused.wait(), 5)
        with rt.activate():
            ide.command(rt, "step", {})
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(go())["Main"]["log"] == ["ok@180"]  # waits of 60 and 120 model seconds, no Step between
    assert tries == [0, 60, 180]


@pytest.mark.parametrize("stepped", [False, True])
def test_a_question_waits_whatever_its_timeout_until_a_step_lets_it_pass(stepped):
    rt = virtual(MBSE_IDE="127.0.0.1:9")
    from mbse_runtime.approvals import ask

    async def asks(state: dict[str, Any]) -> dict[str, Any]:
        answer = await ask("q1", "Approve", "Go?", default="no", timeout=300)
        return {"log": [f"{answer}@{rt.clock.now():g}"]}

    act = Activity("Main", KEYS, [Node("ask", asks, id="q1")], entries=("ask",))

    async def go() -> dict[str, Any]:
        asked = asyncio.Event()
        rt.events.add_sink(lambda e: asked.set() if e["type"] == "approval_requested" else None)
        with rt.activate():  # no channel is opened: the IDE (MBSE_IDE) is the one that may answer
            task = asyncio.ensure_future(scheduler.run_activity(rt, act, {}))
        await asyncio.wait_for(asked.wait(), 5)
        await asyncio.sleep(0.1)
        assert rt.clock.now() == 0 and not task.done()  # Play: it waits for its answer
        with rt.activate():
            if stepped:
                ide.command(rt, "step", {})  # Step: its timeout passes
            else:
                request = next(iter(rt.approvals._pending))
                ide.command(rt, "answer", {"request": request, "answer": "yes"})
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(go())["log"] == (["no@300"] if stepped else ["yes@0"])


def test_play_while_a_question_waits_says_it_is_idle():
    """resume (Play) while a person is asked: nothing moves until the answer, so `idle` ends the IDE's wait - the
    clock's own poll while it is blocked does not count as work (it used to keep `idle` away for good)."""
    from mbse_runtime.approvals import ask

    rt = virtual(MBSE_IDE="127.0.0.1:9")
    seen: list[str] = []

    async def asks(state: dict[str, Any]) -> dict[str, Any]:
        return {"log": [await ask("q1", "Approve", "Go?", default="no", timeout=300)]}

    act = Activity("Main", KEYS, [Node("ask", asks, id="q1")], entries=("ask",))

    async def go() -> None:
        asked = asyncio.Event()
        idled = asyncio.Event()

        def on_event(e: dict[str, Any]) -> None:
            seen.append(e["type"])
            if e["type"] == "approval_requested":
                asked.set()
            elif e["type"] == "idle":
                idled.set()

        rt.events.add_sink(on_event)
        with rt.activate():
            task = asyncio.ensure_future(scheduler.run_activity(rt, act, {}))
        await asyncio.wait_for(asked.wait(), 5)
        with rt.activate():
            ide.command(rt, "resume", {})
        await asyncio.wait_for(idled.wait(), 5)
        task.cancel()

    asyncio.run(go())
    assert "idle" in seen and rt.clock.now() == 0


def test_a_stepped_program_that_waits_for_an_event_says_it_is_idle():
    rt = virtual(MBSE_IDE="127.0.0.1:9")
    seen: list[str] = []
    act = Activity("Main", KEYS, [logging_step("tick", [rt])], entries=("tick",))

    async def go() -> None:
        idled = asyncio.Event()
        paused = asyncio.Event()

        def on_event(e: dict[str, Any]) -> None:
            seen.append(e["type"])
            if e["type"] == "idle":
                idled.set()
            elif e["type"] == "paused":
                paused.set()

        rt.events.add_sink(on_event)
        queue: asyncio.Queue = asyncio.Queue()
        with rt.activate():
            from mbse_runtime import runner as runner_mod

            main = runner_mod.ActivityRunner(rt, "Main", act)
            task = asyncio.ensure_future(runner_mod.on_event(main, queue, None, None, False))
            rt.debug.stepping = True
            assert ide.command(rt, "step", {})["node"] is None  # nothing is held, nothing will be
            await asyncio.wait_for(idled.wait(), 5)
            queue.put_nowait("go")  # an event arrives: its run's first step is held
            await asyncio.wait_for(paused.wait(), 5)
            task.cancel()

    asyncio.run(go())
    assert seen.index("idle") < seen.index("paused")
