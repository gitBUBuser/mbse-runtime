# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import json
import time
import types
from typing import Any

import pytest
from core_support import IDE, main_with, wire, without_order

from mbse_runtime import ide, runner
from mbse_runtime.context import runtime as current
from mbse_runtime.errors import BudgetExceeded, RunBudgetExceeded
from mbse_runtime.graph import Activity, Node
from mbse_runtime.keys import Key, table


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setenv("MBSE_TIME_SCALE", "0")
    monkeypatch.delenv("MBSE_MAX_RUNS", raising=False)
    monkeypatch.delenv("MBSE_IDE", raising=False)
    yield


def activity(*keys: Key, nodes=()):
    return Activity("Main", table(keys), tuple(nodes))


def counting(calls=None, delay=0.0, active=None):
    async def run(rt, act, state, **kwargs):
        if calls is not None:
            calls.append((dict(state), kwargs))
        if active is not None:
            active.append(1)
            assert len(active) == 1
        await asyncio.sleep(delay)
        if active is not None:
            active.pop()
        out = dict(state)
        out["n"] = out.get("n", 0) + 1
        return out

    return run


def test_runs_never_overlap():
    active: list[int] = []
    r = runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=counting(delay=0.01, active=active))

    async def go():
        await asyncio.gather(r.run(), r.run(), r.run())

    asyncio.run(go())
    assert r.runs == 3 and r.state["n"] == 3


def test_per_run_keys_reset_from_second_run_and_path():
    calls: list = []
    act = activity(Key("n", 0), Key("tmp", [], per_run=True))
    r = runner.ActivityRunner(current(), "Main", act, run=counting(calls))
    r.state["tmp"] = ["x"]

    async def go():
        await r.run()
        r.state["tmp"] = ["y"]
        await r.run()

    asyncio.run(go())
    assert calls[0][0]["tmp"] == ["x"]  # the first run keeps what is there
    assert calls[1][0]["tmp"] == []
    assert [c[1]["path"] for c in calls] == ["Main#1", "Main#2"]
    assert calls[0][1]["entry"] is None and "pause" not in calls[0][1]


def test_payload_reducers():
    act = activity(Key("log", [], reducer="append", window=2), Key("cfg", {}, reducer="merge"), Key("last", None))
    calls: list = []
    r = runner.ActivityRunner(current(), "Main", act, run=counting(calls))

    async def go():
        for i in range(3):
            await r.run({"log": i})
        await r.run({"cfg": {"a": 1}})
        await r.run({"cfg": {"b": 2}, "last": 5})

    asyncio.run(go())
    assert calls[2][0]["log"] == [1, 2]
    assert r.state["cfg"] == {"a": 1, "b": 2} and r.state["last"] == 5


def test_max_runs_and_done(monkeypatch):
    monkeypatch.setenv("MBSE_MAX_RUNS", "2")
    r = runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=counting())

    async def go():
        return [await r.run(), await r.run(), await r.run()]

    assert asyncio.run(go()) == [True, False, False]
    assert r.runs == 2 and r.done.is_set()


def test_the_runs_end_state_is_kept_and_the_stderr_line_printed(capsys):
    act = activity(Key("n", 0))

    async def run(rt, act_, state, **kw):
        return {**state, "n": 1}

    r = runner.ActivityRunner(current(), "Main", act, run=run)
    asyncio.run(r.run())
    assert r.state["n"] == 1
    assert "[Main] run 1 started\n" in capsys.readouterr().err


def test_live_events(monkeypatch):
    monkeypatch.setenv("MBSE_IDE", IDE)
    got = wire()
    act = activity(Key("n", 0))

    async def run(rt, act_, state, **kw):
        return {**state, "n": 7}

    r = runner.ActivityRunner(current(), "Main", act, run=run)
    asyncio.run(r.run({"n": 3}, ("a",), "trig-1"))
    assert [e["type"] for e in got] == ["run_started", "run_finished"]  # `state` per superstep comes from the scheduler
    assert without_order(got[0]) == {
        "type": "run_started",
        "run_path": "Main#1",
        "activity": "Main",
        "run": 1,
        "trigger": "trig-1",
        "calls": [],
        "state": {"n": 3},
    }
    assert without_order(got[1]) == {
        "type": "run_finished",
        "run_path": "Main#1",
        "activity": "Main",
        "run": 1,
        "state": {"n": 7},
        "error": None,
    }
    assert r.state == {"n": 7}


def test_a_failed_run_finishes_with_its_error_before_the_program_ends(monkeypatch):
    got = wire("run_finished")

    async def run(rt, act_, state, **kw):
        raise ValueError("boom")

    r = runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=run)
    with pytest.raises(ValueError):
        asyncio.run(r.run({"n": 3}))
    assert [(e["error"], e["state"]) for e in got] == [("boom", {"n": 3})]


def test_overrides_logged_and_emitted_once(monkeypatch, caplog):
    monkeypatch.setenv("MBSE_IDE", IDE)
    seen = wire("overrides")
    monkeypatch.setattr(current().settings, "overrides", lambda: ["models.default = 'x' from MBSE_MODEL"])
    r = runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=counting())
    with caplog.at_level("INFO", logger="mbse_runtime.runner"):
        asyncio.run(r.run())
        asyncio.run(r.run())
    assert [without_order(e) for e in seen] == [{"type": "overrides", "run_path": "", "lines": ["models.default = 'x' from MBSE_MODEL"]}]
    assert "from MBSE_MODEL" in caplog.text


def test_hooks_called(monkeypatch):
    seen = []

    async def fake_call(name, *args, **kwargs):
        seen.append((name, args[0].path))

    monkeypatch.setattr(current().hooks, "call", fake_call)
    asyncio.run(runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=counting()).run())
    assert seen == [("on_run_start", "Main#1"), ("on_run_end", "Main#1")]


def test_every_subtracts_run_time(monkeypatch):
    monkeypatch.setenv("MBSE_TIME_SCALE", "1")
    monkeypatch.setenv("MBSE_MAX_RUNS", "4")
    t0 = time.perf_counter()
    now = t0
    starts: list[float] = []
    waits: list[float] = []
    durations = iter([0.08, 0.08, 0.15, 0.0])
    original_sleep = asyncio.sleep

    async def fake_sleep(delay: float, *args: object) -> None:
        nonlocal now
        waits.append(delay)
        now += delay
        await original_sleep(0)

    monkeypatch.setattr(time, "perf_counter", lambda: now)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    async def run(rt, act_, state, **kw):
        nonlocal now
        starts.append(now - t0)
        now += next(durations)
        await original_sleep(0)
        return dict(state)

    r = runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=run)
    asyncio.run(runner.supervise(r, [runner.every(r, 0.1, None, ())]))
    assert r.runs == 4
    assert waits == pytest.approx([0.02, 0.02, 0.0])
    assert starts == pytest.approx([0.0, 0.1, 0.2, 0.35])


def test_every_ignores_coarse_event_loop_clock_ticks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows Python <3.13 ticks loop.time() every 15.625 ms; crossing a tick edge before run() must not shorten the wait."""
    monkeypatch.setenv("MBSE_TIME_SCALE", "1")
    monkeypatch.setenv("MBSE_MAX_RUNS", "3")
    t0 = time.perf_counter()
    wall = t0 + 0.0155  # 0.125 ms before a 15.625 ms tick edge
    coarse = 1000.0
    starts: list[float] = []
    waits: list[float] = []
    original_sleep = asyncio.sleep

    def sync_coarse() -> None:
        nonlocal coarse
        coarse = 1000.0 + ((wall - t0) // 0.015625) * 0.015625

    async def fake_sleep(delay: float, *args: object) -> None:
        nonlocal wall
        waits.append(delay)
        wall += delay
        sync_coarse()
        await original_sleep(0)

    monkeypatch.setattr(time, "perf_counter", lambda: wall)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    async def run(rt: Any, act_: Any, state: dict[str, Any], **kw: Any) -> dict[str, Any]:
        nonlocal wall
        if not starts:
            wall = t0 + 0.0157  # crosses the 15.625 ms tick edge during pre-run setup
            sync_coarse()
        starts.append(wall - t0)
        wall += 0.0781
        sync_coarse()
        await original_sleep(0)
        return dict(state)

    async def go() -> None:
        monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: coarse)
        r = runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=run)
        await runner.supervise(r, [runner.every(r, 0.1, None, ())])
        assert r.runs == 3

    asyncio.run(go())
    assert waits == pytest.approx([0.0217, 0.0219])
    assert starts[1] - starts[0] == pytest.approx(0.0998)


def test_every_payload_ticks(monkeypatch):
    monkeypatch.setenv("MBSE_MAX_RUNS", "3")
    calls: list = []
    r = runner.ActivityRunner(current(), "Main", activity(Key("tick", 0)), run=counting(calls))
    asyncio.run(runner.supervise(r, [runner.every(r, 1, "tick", ())]))
    assert [c[0]["tick"] for c in calls] == [1, 2, 3]


def test_after_runs_once():
    r = runner.ActivityRunner(current(), "Main", activity(Key("k", 0)), run=counting())
    asyncio.run(runner.after(r, 5, "k", ("a",), "t"))
    assert r.runs == 1 and r.state["k"] == 1


def test_on_event_in_order_and_skip():
    async def go(skip):
        got = []

        async def run(rt, act_, state, **kw):
            got.append(state["p"])
            await asyncio.sleep(0.02)
            return dict(state)

        r = runner.ActivityRunner(current(), "Main", activity(Key("p", None)), run=run)
        q: asyncio.Queue = asyncio.Queue()
        job = asyncio.ensure_future(runner.on_event(r, q, "p", (), skip))
        for i in range(3):
            q.put_nowait(i)
        await asyncio.sleep(0.2)
        job.cancel()
        return got

    assert asyncio.run(go(False)) == [0, 1, 2]
    assert asyncio.run(go(True)) == [0]  # the events that arrived during the run are dropped


def test_supervise_stops_idle_listeners_when_done(monkeypatch):
    monkeypatch.setenv("MBSE_MAX_RUNS", "1")
    r = runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=counting())
    q: asyncio.Queue = asyncio.Queue()
    asyncio.run(runner.supervise(r, [r.run(), runner.on_event(r, q, None, (), False)]))
    assert r.done.is_set()


def test_supervise_raises_job_error():
    async def boom():
        raise ValueError("x")

    r = runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=counting())
    with pytest.raises(ValueError):
        asyncio.run(runner.supervise(r, [boom()]))


def test_signals(capsys):
    async def go():
        q = current().signals.listen("go")
        waiter = asyncio.ensure_future(runner.next_signal("go"))
        await asyncio.sleep(0)
        runner.send_signal("go", {"a": 1})
        return await q.get(), await waiter

    assert asyncio.run(go()) == ({"a": 1}, {"a": 1})
    assert capsys.readouterr().err == '[signal] go {"a": 1}\n'


def test_a_runners_breakpoints_hold_its_steps_until_resume(monkeypatch):
    monkeypatch.setenv("MBSE_IDE", IDE)
    seen = wire("paused")
    act = Activity("Main", table([Key("n", 0)]), (Node("step_a", lambda s: None, id="id-a"),), entries=("step_a",))
    r = runner.ActivityRunner(current(), "Main", act, breakpoints=["step_a"])
    assert current().debug.breakpoints == {"step_a"}  # the runtime's debug controller holds the steps

    async def go():
        task = asyncio.ensure_future(r.run())
        await asyncio.sleep(0.05)
        assert not task.done()
        ide.command(current(), "resume", {})
        await task

    asyncio.run(go())
    assert [without_order(e) for e in seen] == [
        {
            "type": "paused",
            "run_path": "Main#1",
            "activity": "Main",
            "node": "id-a",
            "reason": "breakpoint",
            "held": [{"run_path": "Main#1", "activity": "Main", "node": "id-a"}],
        }
    ]


def test_fire_handlers_of_a_live_run(monkeypatch):
    nodes = []
    pending = [types.SimpleNamespace(node="ap1")]
    monkeypatch.setattr(current().approvals, "pending", lambda: pending)
    monkeypatch.setattr(current().approvals, "answer_node", lambda node, value, **k: nodes.append((node, value, k)) or True)
    runner.fire_approval(current(), "ap1")("ok")
    assert nodes == [("ap1", "ok", {"channel": "ide"})]
    # an answer that did not count (approval_rejected says why): ANSWER_REJECTED, not "no pending approval"
    monkeypatch.setattr(current().approvals, "answer_node", lambda node, value, **k: False)
    current().fire["ap1"] = runner.fire_approval(current(), "ap1")
    with pytest.raises(ide.RpcError) as rejected:
        ide.command(current(), "fire", {"node": "ap1", "payload": "maybe"})
    assert rejected.value.code == ide.ANSWER_REJECTED
    pending.clear()
    with pytest.raises(ide.RpcError, match="ap1 has no pending approval") as refused:  # the fire command's error reply
        ide.command(current(), "fire", {"node": "ap1", "payload": "ok"})
    assert refused.value.code == ide.CANNOT_FIRE


def test_main_budget_exit_code(monkeypatch, capsys):
    async def run_runtime():
        raise BudgetExceeded("MBSE_MAX_LLM_CALLS=2 reached before agent")

    with pytest.raises(SystemExit) as exc:
        main_with(monkeypatch, run_runtime)
    assert exc.value.code == 3
    assert capsys.readouterr().err == "Stopped: MBSE_MAX_LLM_CALLS=2 reached before agent\n"


def stopping(calls):
    """A run function whose 2nd call is stopped by a per-run budget."""

    async def run(rt, act, state, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RunBudgetExceeded("LLM call budget of 1 per run reached before agent")
        return dict(state, n=state.get("n", 0) + 1)

    return run


def test_a_run_budget_stop_ends_the_run_not_the_runner(monkeypatch, capsys):
    monkeypatch.setenv("MBSE_IDE", IDE)
    seen = wire("run_finished")
    ended = []

    class Module:
        @staticmethod
        async def on_run_end(info, state, error):
            ended.append((info.path, dict(state), error))

    current().hooks.use(Module)
    r = runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=stopping([]))

    async def go():
        return [await r.run(), await r.run(), await r.run()]

    assert asyncio.run(go()) == [True, True, True]
    assert r.runs == 3 and r.state["n"] == 2 and not r.lock.locked()
    captured = capsys.readouterr()
    message = "LLM call budget of 1 per run reached before agent"
    assert f"[Main] run 2 stopped: {message}\n" in captured.err
    finished = seen
    assert [e.get("error") for e in finished] == [None, message, None]
    assert finished[1]["state"] == {"n": 1}
    assert [(path, type(error)) for path, _, error in ended] == [
        ("Main#1", type(None)),
        ("Main#2", RunBudgetExceeded),
        ("Main#3", type(None)),
    ]


def test_a_stopped_run_counts_toward_max_runs(monkeypatch):
    monkeypatch.setenv("MBSE_MAX_RUNS", "2")
    r = runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=stopping([1]))  # its first call is the stopped one

    async def go():
        return [await r.run(), await r.run(), await r.run()]

    assert asyncio.run(go()) == [True, False, False]
    assert r.done.is_set() and r.runs == 2


def test_the_process_budget_stops_the_whole_runner_at_once():
    async def run(rt, act, state, **kwargs):
        raise BudgetExceeded("MBSE_MAX_LLM_CALLS=2 reached before agent")

    r = runner.ActivityRunner(current(), "Main", activity(), run=run)
    with pytest.raises(BudgetExceeded) as stop:
        asyncio.run(r.run())
    assert not isinstance(stop.value, RunBudgetExceeded) and not r.lock.locked() and not current().stopped_runs


def test_main_exits_3_after_printing_when_a_run_was_stopped(monkeypatch, capsys):
    r = runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=stopping([1]))

    async def run_runtime():
        await r.run()
        return {"Main": dict(r.state)}

    with pytest.raises(SystemExit) as exc:
        main_with(monkeypatch, run_runtime)
    assert exc.value.code == 3
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"n": 0}
    assert "stopped: LLM call budget" in captured.err


def test_main_exits_normally_when_no_run_was_stopped(monkeypatch, capsys):
    r = runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=counting())

    async def run_runtime():
        await r.run()
        return {"Main": dict(r.state)}

    main_with(monkeypatch, run_runtime)
    assert json.loads(capsys.readouterr().out) == {"n": 1}


def test_main_keyboard_interrupt(monkeypatch, capsys):
    async def run_runtime():
        raise KeyboardInterrupt

    with pytest.raises(SystemExit) as exc:
        main_with(monkeypatch, run_runtime)
    assert exc.value.code == 0
    assert capsys.readouterr().err == "Stopped.\n"


def test_main_prints_state_and_requirements(monkeypatch, capsys):
    current().requirements.results["R1"] = True

    async def one():
        return {"Main": {"n": 1}}

    async def two():
        return {"A": {"n": 1}, "B": {"n": 2}}

    main_with(monkeypatch, one)
    out = capsys.readouterr()
    assert json.loads(out.out) == {"n": 1}
    assert out.err == 'Requirements: {\n  "R1": true\n}\n'
    main_with(monkeypatch, two, requirement_line=False)
    out = capsys.readouterr()
    assert json.loads(out.out) == {"A": {"n": 1}, "B": {"n": 2}} and out.err == ""


def test_the_default_model_override_is_listed_at_run_start(monkeypatch, capsys, caplog):
    monkeypatch.setenv("MBSE_IDE", IDE)
    seen = wire("overrides")
    monkeypatch.setenv("MBSE_DEFAULT_MODEL", "openai/gpt-cli")
    current().llm.configure(default_model="claude-a")
    r = runner.ActivityRunner(current(), "Main", activity(Key("n", 0)), run=counting())
    with caplog.at_level("INFO", logger="mbse_runtime.runner"):
        asyncio.run(r.run())
    line = "models.default = 'openai/gpt-cli' from MBSE_DEFAULT_MODEL"
    assert [e["lines"] for e in seen] == [[line]]
    assert line in caplog.text


def test_offline_the_overrides_in_force_are_printed_once_per_runtime(monkeypatch, capsys):
    from mbse_runtime import graph, keys

    monkeypatch.setenv("MBSE_DEFAULT_MODEL", "openai/other")
    current().llm.configure(default_model="openai/gpt-4o-mini")
    act = graph.Activity(
        "Main", keys=keys.table([keys.Key("x", 0)]), nodes=[graph.Node("a", lambda s: {"x": 1})], edges=[("a", graph.END)], entries=("a",)
    )
    asyncio.run(runner.ActivityRunner(current(), "Main", act).run())
    asyncio.run(runner.ActivityRunner(current(), "Other", act).run())
    err = capsys.readouterr().err
    assert err.count("[settings] models.default = 'openai/other' from MBSE_DEFAULT_MODEL\n") == 1
