# SPDX-License-Identifier: Apache-2.0
"""The debug controller: breakpoints, pause, Step and Step into, held at each step's gate."""

from __future__ import annotations

import asyncio
from typing import Any

from core_support import activity, control, keys, record, writes

from mbse_runtime import compose, ide, scheduler
from mbse_runtime.clock import POLL
from mbse_runtime.context import runtime as current
from mbse_runtime.graph import Activity, Node


async def until(condition: Any, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not condition():
        if loop.time() > deadline:
            raise AssertionError("timed out")
        await asyncio.sleep(POLL)


def paused(seen: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    return [(e["run_path"], e["node"], e["reason"]) for e in seen if e["type"] == "paused"]


def ran(seen: list[dict[str, Any]]) -> list[str]:
    return [e["node"] for e in seen if e["type"] == "node_finished"]


async def step_until_done(task: asyncio.Task, seen: list[dict[str, Any]], command: str = "step", limit: int = 20) -> None:
    """Steps whenever a new step is held, until the run ends."""
    for _ in range(limit):
        count = len(paused(seen))
        await until(lambda count=count: task.done() or len(paused(seen)) > count)
        if task.done():
            return
        ide.command(current(), command, {})
    raise AssertionError("did not end")


def test_stepping_holds_every_step_and_announces_it_once_the_last_one_ended():
    seen = record("paused", "node_started", "node_finished")
    current().debug.stepping = True
    act = activity([writes("a"), writes("b"), writes("c")], ("a", "b"), ("b", "c"))

    async def go() -> None:
        task = asyncio.create_task(scheduler.run_activity(current(), act, {}))
        await until(lambda: paused(seen))
        assert ran(seen) == [] and paused(seen) == [("Main#1", "a", "step")]
        assert ide.command(current(), "step", {}) == {"node": "a", "seq": 1}  # seq: the last event before the step
        await until(lambda: len(paused(seen)) == 2)
        assert ran(seen) == ["a"] and paused(seen)[1] == ("Main#1", "b", "step")
        types = [e["type"] for e in seen]
        assert types.index("node_finished") < len(types) - 1 and types[-1] == "paused"  # a's end, then b announced
        ide.command(current(), "step", {})
        await until(lambda: len(paused(seen)) == 3)
        ide.command(current(), "resume", {})  # Play: the rest runs
        assert (await task)["log"] == ["a", "b", "c"]

    asyncio.run(go())
    assert ran(seen) == ["a", "b", "c"]
    started = [e["node"] for e in seen if e["type"] == "node_started"]
    assert started == ["a", "b", "c"]  # each step announces itself once it passed its gate


def test_parallel_steps_are_released_one_at_a_time_in_the_forks_branch_order():
    seen = record("paused", "node_finished")
    current().debug.stepping = True
    act = activity(
        [writes("a"), control("f", "fork"), writes("b"), writes("c"), control("j", "join"), writes("d")],
        ("a", "f"),
        ("f", "b"),
        ("f", "c"),
        ("b", "j"),
        ("c", "j"),
        ("j", "d"),
    )

    async def go() -> None:
        task = asyncio.create_task(scheduler.run_activity(current(), act, {}))
        await step_until_done(task, seen)
        assert (await task)["log"] == ["a", "b", "c", "d"]

    asyncio.run(go())
    assert [node for _, node, _ in paused(seen)] == ["a", "b", "c", "d"]
    assert ran(seen) == ["a", "b", "c", "d"]


def _called() -> tuple[Activity, Activity]:
    inner = activity([writes("i1"), writes("i2")], ("i1", "i2"), entries=("i1",))
    inner = Activity("Inner", inner.keys, inner.nodes, edges=[("i1", "i2")], entries=("i1",))

    async def calls(state: dict[str, Any]) -> dict[str, Any]:
        update, _ = await compose.call(inner, state)
        return update

    outer = activity([writes("before"), Node("sub", calls), writes("after")], ("before", "sub"), ("sub", "after"), entries=("before",))
    return inner, outer


def test_step_runs_a_call_in_one_go_and_step_into_holds_its_first_step():
    _, outer = _called()
    over = record("paused")
    current().debug.stepping = True

    async def go(command_at_call: str) -> dict[str, Any]:
        task = asyncio.create_task(scheduler.run_activity(current(), outer, {}))
        for _ in range(12):
            count = len(paused(over))
            await until(lambda count=count: task.done() or len(paused(over)) > count)
            if task.done():
                break
            ide.command(current(), command_at_call if paused(over)[-1][1] == "sub" else "step", {})
        return await task

    assert asyncio.run(go("step"))["log"] == ["before", "i1", "i2", "after"]
    assert paused(over) == [("Main#1", "before", "step"), ("Main#1", "sub", "step"), ("Main#1", "after", "step")]

    over.clear()
    assert asyncio.run(go("step_into"))["log"] == ["before", "i1", "i2", "after"]
    assert paused(over) == [
        ("Main#1", "before", "step"),
        ("Main#1", "sub", "step"),
        ("Main#1/sub", "i1", "step"),
        ("Main#1/sub", "i2", "step"),
        ("Main#1", "after", "step"),
    ]


def test_a_breakpoint_inside_a_call_stepped_over_holds_it_there():
    _, outer = _called()
    seen = record("paused")
    current().debug.stepping = True
    current().debug.set_breakpoints(["i2"])

    async def go() -> dict[str, Any]:
        task = asyncio.create_task(scheduler.run_activity(current(), outer, {}))
        await step_until_done(task, seen)
        return await task

    assert asyncio.run(go())["log"] == ["before", "i1", "i2", "after"]
    assert paused(seen) == [
        ("Main#1", "before", "step"),
        ("Main#1", "sub", "step"),
        ("Main#1/sub", "i2", "breakpoint"),
        ("Main#1", "after", "step"),
    ]


def test_a_breakpoint_holds_a_playing_run_and_resume_lets_it_go_on():
    seen = record("paused", "node_finished")
    current().debug.set_breakpoints(["b"])
    act = activity([writes("a"), writes("b"), writes("c")], ("a", "b"), ("b", "c"))

    async def go() -> None:
        task = asyncio.create_task(scheduler.run_activity(current(), act, {}))
        await until(lambda: paused(seen))
        assert ran(seen) == ["a"] and paused(seen) == [("Main#1", "b", "breakpoint")]
        ide.command(current(), "resume", {})
        assert (await task)["log"] == ["a", "b", "c"]

    asyncio.run(go())


def test_a_released_step_that_waits_lets_the_next_held_step_be_announced():
    seen = record("paused", "node_finished")
    current().debug.stepping = True

    async def wait(state: dict[str, Any]) -> dict[str, Any]:
        payload = await current().signals.next("go")
        return {"log": [f"waited {payload}"]}

    act = activity([writes("a"), control("f", "fork"), Node("w", wait), writes("b")], ("a", "f"), ("f", "w"), ("f", "b"))

    async def go() -> None:
        task = asyncio.create_task(scheduler.run_activity(current(), act, {}))
        await until(lambda: paused(seen))
        ide.command(current(), "step", {})  # a
        await until(lambda: len(paused(seen)) == 2)
        assert paused(seen)[1][1] == "w"  # the fork's first branch is held first
        ide.command(current(), "step", {})  # w waits for its signal...
        await until(lambda: len(paused(seen)) == 3)
        assert paused(seen)[2][1] == "b"  # ...and b is announced meanwhile
        ide.command(current(), "step", {})  # b
        await until(lambda: current().signals.listening("go"))
        current().signals.send("go", 7)  # ...which ends w
        assert (await task)["log"] == ["a", "waited 7", "b"]  # the end state replays the branches in the fork's order

    asyncio.run(go())


def test_without_a_breakpoint_or_stepping_no_gate_is_awaited_and_events_keep_their_order():
    seen = record("node_started", "node_finished")
    act = activity(
        [writes("a"), control("f", "fork"), writes("b"), writes("c")], ("a", "f"), ("f", "b"), ("f", "c"), entries=("a",), keys=keys()
    )
    asyncio.run(scheduler.run_activity(current(), act, {}))
    assert [(e["type"][5:], e["node"]) for e in seen] == [
        ("started", "a"),
        ("finished", "a"),
        ("started", "b"),
        ("finished", "b"),
        ("started", "c"),
        ("finished", "c"),
    ]


# --- signals while stepping: never inline, the focus follows ---------------------------------------------------------


def _producer_consumer(listeners: int = 1) -> Any:
    """Producer: send (Send Signal "go") → after. Consumer(s): log1 → log2, each on the signal "go"."""
    from mbse_runtime import ActivityPlan, Manifest, OnSignal
    from mbse_runtime.runner import send_signal

    async def send(state: dict[str, Any]) -> dict[str, Any]:
        send_signal("go", 1)
        return {"log": ["send"]}

    producer = Activity("Producer", keys(), [Node("send", send, id="send"), writes("after")], edges=[("send", "after")], entries=("send",))
    plans = [ActivityPlan("Producer", producer, start=True)]
    for index in range(listeners):
        name = "Consumer" if index == 0 else f"Consumer{index + 1}"
        consumer = Activity(name, keys(), [writes("log1"), writes("log2")], edges=[("log1", "log2")], entries=("log1",))
        plans.append(ActivityPlan(name, consumer, triggers=(OnSignal("go"),)))
    return Manifest("t", tuple(plans))


async def _step_through(program: asyncio.Task, seen: list[dict[str, Any]], commands: dict[tuple[str, str], str]) -> None:
    """Steps every announced step (`commands` names another command for some (run path, node)), until the end."""
    for _ in range(30):
        count = len(paused(seen))
        await until(lambda count=count: program.done() or len(paused(seen)) > count)
        if program.done():
            return
        run_path, node, _ = paused(seen)[-1]
        ide.command(current(), commands.get((run_path, node), "step"), {})
    raise AssertionError("did not end")


def _program(seen: list[dict[str, Any]], listeners: int, commands: dict[tuple[str, str], str]) -> None:
    async def go() -> None:
        program = asyncio.ensure_future(current().run_program(_producer_consumer(listeners)))
        await _step_through(program, seen, commands)
        await program

    asyncio.run(go())


def test_step_on_a_send_signal_stays_on_the_sender_and_the_listener_run_waits_held(monkeypatch):
    monkeypatch.setenv("MBSE_MAX_RUNS", "1")
    seen = record("paused", "run_started")
    current().debug.stepping = True

    _program(seen, 1, {})

    assert paused(seen) == [
        ("Producer#1", "send", "step"),
        ("Producer#1", "after", "step"),
        ("Consumer#1", "log1", "step"),
        ("Consumer#1", "log2", "step"),
    ]
    second = [e for e in seen if e["type"] == "paused"][1]
    assert {h["run_path"] for h in second["held"]} == {"Producer#1", "Consumer#1"}  # all held runs listed
    started = next(e for e in seen if e["type"] == "run_started" and e["run_path"] == "Consumer#1")
    assert (started["signal"], started["sent_by"]) == ("go", {"run_path": "Producer#1", "node": "send"})


def test_step_into_a_send_signal_goes_to_the_listener_and_the_sender_waits_held(monkeypatch):
    monkeypatch.setenv("MBSE_MAX_RUNS", "1")
    seen = record("paused")
    current().debug.stepping = True

    _program(seen, 1, {("Producer#1", "send"): "step_into"})

    assert paused(seen) == [
        ("Producer#1", "send", "step"),
        ("Consumer#1", "log1", "step"),
        ("Consumer#1", "log2", "step"),
        ("Producer#1", "after", "step"),
    ]


def test_a_broadcast_goes_to_the_first_listener_and_focus_picks_another(monkeypatch):
    monkeypatch.setenv("MBSE_MAX_RUNS", "1")
    seen = record("paused")
    current().debug.stepping = True

    async def go() -> None:
        program = asyncio.ensure_future(current().run_program(_producer_consumer(2)))
        await until(lambda: paused(seen))
        ide.command(current(), "step_into", {})  # the Send Signal: two listener runs start, both held
        await until(lambda: len(paused(seen)) == 2)
        held = {h["run_path"] for h in [e for e in seen if e["type"] == "paused"][-1]["held"]}
        assert {"Consumer#1", "Consumer2#1"} <= held  # the sender is about to be held at its next step too
        assert paused(seen)[-1][0] == "Consumer#1"  # the first listener
        assert ide.command(current(), "focus", {"run_path": "Consumer2#1"})["node"] == "log1"
        assert paused(seen)[-1] == ("Consumer2#1", "log1", "step")  # announced again: the IDE follows it
        try:
            ide.command(current(), "focus", {"run_path": "Nobody#1"})
        except ide.RpcError as error:
            assert error.code == ide.INVALID_PARAMS
        else:
            raise AssertionError("focus on a run with nothing held")
        ide.command(current(), "step", {})  # the picked run's step
        await _step_through(program, seen, {})
        await program

    asyncio.run(go())
    # the picked run is stepped to its end first, then the other listener, then the sender
    assert [path for path, _, _ in paused(seen)] == [
        "Producer#1",
        "Consumer#1",
        "Consumer2#1",
        "Consumer2#1",
        "Consumer#1",
        "Consumer#1",
        "Producer#1",
    ]


def test_focus_accepts_optional_path_to_pick_between_held_places_in_one_run():
    seen = record("paused")
    debug = current().debug

    async def go() -> None:
        loop = asyncio.get_running_loop()
        from mbse_runtime.debug import Held

        first = Held("Main#1", "Main", "work", "work", "step", loop.create_future(), path="Main#1/items[0]", item=0)
        second = Held("Main#1", "Main", "work", "work", "step", loop.create_future(), path="Main#1/items[1]", item=1)
        debug.held.extend([first, second])
        assert ide.command(current(), "focus", {"run_path": "Main#1", "path": "Main#1/items[1]"})["node"] == "work"
        assert seen[-1]["path"] == "Main#1/items[1]"
        assert seen[-1]["item"] == 1
        assert {h["path"] for h in seen[-1]["held"]} == {"Main#1/items[0]", "Main#1/items[1]"}
        try:
            ide.command(current(), "focus", {"run_path": "Main#1", "path": "Main#1/items[9]"})
        except ide.RpcError as error:
            assert error.code == ide.INVALID_PARAMS
        else:
            raise AssertionError("focus on a place with nothing held")
        debug.close()

    asyncio.run(go())


def test_parallel_for_each_step_into_focuses_child_over_sibling_item():
    seen = record("paused")
    debug = current().debug

    async def go() -> None:
        loop = asyncio.get_running_loop()
        from mbse_runtime.debug import Held

        item0 = Held("Main#1", "Main", "call", "call", "step", loop.create_future(), path="Main#1/items[0]", item=0)
        item1 = Held("Main#1", "Main", "call", "call", "step", loop.create_future(), path="Main#1/items[1]", item=1)
        debug.held.extend([item0, item1])
        # Step into item 0: focus moves to ("Main#1", "Main#1/items[0]")
        assert ide.command(current(), "step_into", {})["node"] == "call"
        assert (debug.focus, debug.focus_path) == ("Main#1", "Main#1/items[0]")
        # A child call/frame started below items[0] arrives while sibling items[1] is still held.
        child = Held("Main#1/items[0]/call#1", "Body", "inner", "inner", "step", loop.create_future())
        debug.held.append(child)
        debug.pause()
        assert seen[-1]["run_path"] == "Main#1/items[0]/call#1"
        assert seen[-1]["node"] == "inner"
        debug.close()

    asyncio.run(go())


def test_step_into_send_signal_from_region_focuses_listener_at_rank_0():
    seen = record("paused")
    debug = current().debug

    async def go() -> None:
        loop = asyncio.get_running_loop()
        from mbse_runtime.debug import Held

        sender = Held("Producer#1", "Producer", "send", "send", "step", loop.create_future(), path="Producer#1/items[0]", item=0)
        sibling = Held("Producer#1", "Producer", "send", "send", "step", loop.create_future(), path="Producer#1/items[1]", item=1)
        debug.held.extend([sender, sibling])
        ide.command(current(), "step_into", {})
        assert (debug.focus, debug.focus_path) == ("Producer#1", "Producer#1/items[0]")
        delivery = object()
        debug.sent(delivery, ("Producer#1", "send"))
        debug.began("Consumer#1", delivery)
        assert (debug.focus, debug.focus_path) == ("Consumer#1", None)
        listener = Held("Consumer#1", "Consumer", "log1", "log1", "step", loop.create_future())
        debug.held.append(listener)
        debug.settle(delivery)
        debug.done(sender.released.result())
        assert seen[-1]["run_path"] == "Consumer#1"
        assert seen[-1]["node"] == "log1"
        debug.close()

    asyncio.run(go())


def test_focus_distinguishes_bare_run_path_from_placed_sibling():
    seen = record("paused")
    debug = current().debug

    async def go() -> None:
        loop = asyncio.get_running_loop()
        from mbse_runtime.debug import Held

        placed = Held("Main#1", "Main", "work", "work", "step", loop.create_future(), path="Main#1/items[1]", item=1)
        bare = Held("Main#1", "Main", "after", "after", "step", loop.create_future(), path="")
        debug.held.extend([placed, bare])
        assert ide.command(current(), "focus", {"run_path": "Main#1", "path": "Main#1"})["node"] == "after"
        assert seen[-1]["node"] == "after"
        assert "path" not in seen[-1]
        assert debug.focus_path == "Main#1"
        # A child call started from the bare run ranks ahead of the placed sibling.
        child = Held("Main#1/sub", "Sub", "child_step", "child_step", "step", loop.create_future())
        debug.held.append(child)
        assert ide.command(current(), "step", {})["node"] == "after"
        assert (debug.focus, debug.focus_path) == ("Main#1", "Main#1")
        # Finish the released bare step: the child run is announced ahead of placed sibling Main#1/items[1].
        debug.done(bare.released.result())
        assert seen[-1]["run_path"] == "Main#1/sub"
        assert seen[-1]["node"] == "child_step"
        debug.close()

    asyncio.run(go())
