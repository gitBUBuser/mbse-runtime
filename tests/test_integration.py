# SPDX-License-Identifier: Apache-2.0
"""The parts together: the real runner, scheduler, approval broker, LLM layer (echo / fake) and MCP client."""

from __future__ import annotations

import asyncio
import io
import sys
import textwrap
from itertools import pairwise

import pytest
from core_support import IDE, wire, without_order

from mbse_runtime import approvals, compose, context, ide, mcp, runner, tools
from mbse_runtime.clock import POLL
from mbse_runtime.compose import Team
from mbse_runtime.context import runtime as current
from mbse_runtime.errors import RunBudgetExceeded, StepLimitError
from mbse_runtime.graph import END, Activity, Catch, Node, Retry
from mbse_runtime.keys import Key, table
from mbse_runtime.llm import call_llm, call_llm_with_tools
from mbse_runtime.llm.offline import FakeClient
from mbse_runtime.requirements import with_requirements
from mbse_runtime.toolspec import ToolSpec

ANY = (Catch(("any",), "handled"),)


@pytest.fixture(autouse=True)
def _no_stopped_runs():
    current().stopped_runs.clear()
    current().runners.clear()
    yield


@pytest.fixture
def out(monkeypatch):
    """The events of an IDE run, as they go over the channel."""
    monkeypatch.setenv("MBSE_IDE", IDE)
    monkeypatch.setenv("MBSE_TIME_SCALE", "0")
    found = wire()

    def live_events(*kinds):
        return [event for event in found if not kinds or event["type"] in kinds]

    return live_events


async def until(condition):
    for _ in range(2000):
        if condition():
            return
        await asyncio.sleep(POLL)
    raise AssertionError("waited too long")


def main_keys(*more):
    return table(
        [
            Key("log", [], reducer="append"),
            Key("question", ""),
            Key("approval", ""),
            Key("error", {}),
            *more,
        ]
    )


def handled(state):
    return {"log": ["handled"]}


# --- live runs ----------------------------------------------------------------------------------------------------


def test_the_live_event_order_of_a_run_with_an_approval(out):
    async def load(state):
        return {"log": [await mcp.mcp_read_resource("docs", "docs://note")]}

    async def agent(state):
        return {"question": await call_llm("Agent", "Say hi", state)}

    async def approve(state):
        return {"approval": await approvals.ask("node_ok", "Approve", "Go on?")}

    nodes = [
        Node("load", load, "Load", "tool", id="node_load"),
        Node("agent", agent, "Agent", "llm", id="node_agent"),
        Node("approve", approve, "Approve", id="node_ok"),
        Node("route", lambda state: {}, "Route", id="node_route", guard=False),
    ]
    act = Activity("Main", main_keys(), nodes, edges=[("load", "agent"), ("agent", "approve"), ("approve", "route")], entries=("load",))

    async def go():
        main = runner.ActivityRunner(current(), "Main", act)
        task = asyncio.create_task(main.run(trigger="node_timer"))
        await until(lambda: out("waiting"))
        assert not task.done()
        ide.command(current(), "answer", {"request": out("waiting")[0]["request"], "answer": "yes"})
        await task
        return main.state

    state = asyncio.run(go())
    assert state["log"] == ["[read docs://note]"]  # the MCP stub
    assert state["question"] == "[Agent] Say hi"  # the echo client
    assert state["approval"] == "yes"

    kinds = ("run_started", "state", "node_started", "node_finished", "llm_usage", "waiting", "run_finished")
    got = [(event["type"], event.get("node")) for event in out(*kinds)]
    assert got == [
        ("run_started", None),
        ("state", None),
        ("node_started", "node_load"),
        ("node_finished", "node_load"),
        ("state", None),
        ("node_started", "node_agent"),
        ("llm_usage", "node_agent"),
        ("node_finished", "node_agent"),
        ("state", None),
        ("node_started", "node_ok"),
        ("waiting", "node_ok"),
        ("node_finished", "node_ok"),
        ("state", None),
        ("node_started", "node_route"),
        ("node_finished", "node_route"),  # it wrote nothing: no state
        ("run_finished", None),  # and no second state after the run
    ]
    assert all(event["activity"] == "Main" for event in out("state", "node_started", "node_finished"))
    assert {event["run_path"] for event in out()} == {"Main#1"}
    assert [event["seq"] for event in out()] == sorted(event["seq"] for event in out())
    rebuilt = dict(out("run_started")[0]["state"])  # the state events carry only the keys written
    for event in out("state"):
        rebuilt.update(event["values"])
    assert rebuilt == out("run_finished")[0]["state"] == state
    context_of_agent = out("llm_usage")[0]["context"]  # what the agent was given: its instructions, then the data
    assert [part["role"] for part in context_of_agent] == ["system", "user"] and context_of_agent[0]["text"] == "Say hi"
    assert out("llm_usage")[0]["model"] and out("llm_usage")[0]["call"]["input_tokens"] >= 0


def test_a_breakpoint_pauses_until_the_ide_resumes(out):
    ran = []

    def step(name):
        return Node(name, lambda state: ran.append(name) or {"log": [name]}, id=f"node_{name}")

    act = Activity("Main", main_keys(), [step("first"), step("second")], edges=[("first", "second")], entries=("first",))

    async def go():
        main = runner.ActivityRunner(current(), "Main", act, breakpoints=["second"])
        task = asyncio.create_task(main.run())
        await until(lambda: out("paused"))
        await asyncio.sleep(0.02)
        assert ran == ["first"] and not task.done()
        ide.command(current(), "resume", {})
        await task

    asyncio.run(go())
    assert ran == ["first", "second"]
    paused_event = {
        "type": "paused",
        "run_path": "Main#1",
        "activity": "Main",
        "node": "node_second",
        "reason": "breakpoint",
        "held": [{"run_path": "Main#1", "activity": "Main", "node": "node_second"}],
    }
    assert [without_order(e) for e in out("paused")] == [paused_event]
    order = [event["type"] for event in out()]
    paused = order.index("paused")
    assert order[paused - 1 : paused + 2] == ["state", "paused", "node_started"]  # nothing changed while it paused: no state


def test_the_runners_max_steps_is_the_runs_step_limit():
    nodes = [Node("loop", lambda state: {"log": ["x"]})]
    act = Activity("Main", main_keys(), nodes, edges=[("loop", "loop")], entries=("loop",))
    with pytest.raises(StepLimitError, match=r"step limit \(3 steps"):
        asyncio.run(runner.ActivityRunner(current(), "Main", act, max_steps=3).run())


def test_every_run_starts_with_its_keys_windows_applied(out):
    keys = main_keys(Key("recent", [], reducer="append", window=2))
    catch = (Catch(("any",), END, None),)
    seen = []

    def step(state):
        seen.append(list(state["recent"]))
        raise ValueError("bad")

    act = Activity("Main", keys, [Node("a", step, catch=catch)], entries=("a",))

    async def go():
        main = runner.ActivityRunner(current(), "Main", act)
        await main.run({"recent": 1})
        await main.run({"recent": 2})
        await main.run({"recent": 3})

    asyncio.run(go())
    assert seen == [[1], [1, 2], [2, 3]]


# --- approvals inside maps ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
@pytest.mark.parametrize("by", ["request", "fire"])
def test_two_map_items_wait_at_one_approval_node_and_nothing_runs_twice(out, order, by):
    ran = []
    inner_keys = main_keys(Key("task", "", shared=False), Key("done", "", shared=False))

    async def prepare(state):
        ran.append(("prepare", state["task"]))
        return {}

    async def approve(state):
        ran.append(("ask", state["task"]))
        return {"done": await approvals.ask("node_exec", "Exec approval", f"Run {state['task']}?")}

    async def finish(state):
        ran.append(("finish", state["task"]))
        return {}

    inner = Activity(
        "Sub",
        inner_keys,
        [Node("prepare", prepare), Node("approve", approve, id="node_exec"), Node("finish", finish)],
        edges=[("prepare", "approve"), ("approve", "finish")],
        entries=("prepare",),
    )

    async def worker(state):
        _, final = await compose.call(inner, state, args={"task": state["question"]})
        return {"team_results": [{"node": "sub", "worker": "Sub", "item": state["team_item"], "output": final["done"]}]}

    def aggregate(state):
        return {"team_updates": [{"log": [result["output"] for result in state["team_results"]]}]}

    team = Team("crew", "map", workers=[Node("sub", worker)], aggregate=aggregate, over="tasks", item_key="question")

    async def crew(state):
        final = await compose.run_team(team, state)
        return compose.merge_updates(final["team_updates"])

    act = Activity("Main", main_keys(Key("tasks", ["t0", "t1"])), [Node("crew", crew)], entries=("crew",))

    async def go():
        current().fire["node_exec"] = runner.fire_approval(current(), "node_exec")
        main = runner.ActivityRunner(current(), "Main", act)
        task = asyncio.create_task(main.run())
        await until(lambda: len(approvals.pending()) == 2)
        requests = sorted(approvals.pending(), key=lambda request: request.key)
        assert [request.key for request in requests] == [(f"Main#1/crew[{i}]/sub", "node_exec", 1) for i in range(2)]
        if by == "request":
            ide.command(current(), "answer", {"request": requests[order[0]].id, "answer": f"yes {order[0]}"})
            await until(lambda: ("finish", f"t{order[0]}") in ran)
            assert not task.done() and len(approvals.pending()) == 1
            ide.command(current(), "answer", {"request": requests[order[1]].id, "answer": f"yes {order[1]}"})
        else:  # ⚡ Fire answers the oldest request of the node
            oldest = [int(request.key[0].rpartition("[")[2][0]) for request in approvals.pending()]
            ide.command(current(), "fire", {"node": "node_exec", "payload": f"yes {oldest[0]}"})
            await until(lambda: len(approvals.pending()) == 1)
            ide.command(current(), "fire", {"node": "node_exec", "payload": f"yes {oldest[1]}"})
        await asyncio.wait_for(task, 10)
        return main.state

    assert asyncio.run(go())["log"] == ["yes 0", "yes 1"]  # by item, whoever was answered first
    assert sorted(ran) == sorted((step, task) for step in ("prepare", "ask", "finish") for task in ("t0", "t1"))


def test_a_failure_withdraws_the_questions_of_the_steps_it_cancels(out):
    async def approve(state):
        await approvals.ask("node_ok", "Approve", "Go on?")

    async def broken(state):
        await until(lambda: approvals.pending())
        raise RuntimeError("broke")

    act = Activity("Main", main_keys(), [Node("approve", approve), Node("broken", broken)], entries=("approve", "broken"))
    with pytest.raises(RuntimeError, match="broke"):
        asyncio.run(runner.ActivityRunner(current(), "Main", act).run())
    assert approvals.pending() == []


# --- the tool gate ------------------------------------------------------------------------------------------------


@tools.tool
def shell(cmd: str) -> str:
    """Runs a command.

    Args:
        cmd: The command
    """
    SHELL.append(cmd)
    return "ok"


SHELL: list[str] = []


def gated_agent(memory_reducer, turns=2, first=("git status", "git status"), max_steps=50):
    SHELL.clear()
    is_append = memory_reducer == "append"
    current().llm.configure(tool_approvals={"shell": ("unknown", (), "allowed")}, memory_keys={"allowed": is_append})
    calls = [{"name": "shell", "args": {"cmd": cmd}} for cmd in first]
    current().llm.set_client(FakeClient({"Agent": [{"tool_calls": calls, "answer": "done"}]}))

    async def agent(state):
        return {"question": await call_llm_with_tools("Agent", "Work", state, [shell])}

    keys = main_keys(Key("allowed", ["kept"], reducer=memory_reducer))
    names = [f"agent{number}" for number in range(turns)]
    nodes = [Node(name, agent, "Agent", "llm", id=f"node_{name}") for name in names]
    return Activity("Main", keys, nodes, edges=list(pairwise(names)), entries=(names[0],), max_steps=max_steps)


@pytest.mark.parametrize("reducer", ["append", "last"])
def test_allow_always_reaches_the_memory_key_and_is_not_asked_again(out, reducer):
    act = gated_agent(reducer)

    async def go():
        main = runner.ActivityRunner(current(), "Main", act)
        task = asyncio.create_task(main.run())
        await until(lambda: approvals.pending())
        [request] = approvals.pending()
        assert request.key == ("Main#1", "node_agent0", 1)
        ide.command(current(), "answer", {"request": request.id, "answer": "allow always"})
        await asyncio.wait_for(task, 10)
        return main.state

    state = asyncio.run(go())
    assert state["allowed"] == ["kept", "shell cmd=git status"]
    assert len(out("waiting")) == 1  # asked once: not again in the turn, nor by the next step
    assert SHELL == ["git status"] * 4
    assert out("node_finished")[0]["keys"] == ["allowed", "question"]


@pytest.mark.parametrize(("limit", "fails"), [(3, False), (2, True)])
def test_a_tool_gate_that_asks_does_not_restart_the_step_count(out, limit, fails):
    act = gated_agent("append", turns=3, first=("make",), max_steps=limit)

    async def go():
        task = asyncio.create_task(runner.ActivityRunner(current(), "Main", act).run())
        await until(lambda: approvals.pending())
        approvals.answer(approvals.pending()[0].id, "allow always", channel="ide")
        await asyncio.wait_for(task, 10)

    if fails:
        with pytest.raises(StepLimitError):
            asyncio.run(go())
    else:
        asyncio.run(go())


@pytest.mark.parametrize("limit", [3, 2])
def test_a_tool_gate_answered_by_mbse_approval_does_not_restart_the_step_count(monkeypatch, limit):
    monkeypatch.setenv("MBSE_APPROVAL", "allow once")  # through approvals.ask
    act = gated_agent("append", turns=3, first=("make",), max_steps=limit)
    if limit < 3:
        with pytest.raises(StepLimitError):
            asyncio.run(runner.ActivityRunner(current(), "Main", act).run())
    else:
        asyncio.run(runner.ActivityRunner(current(), "Main", act).run())


@pytest.mark.parametrize(("env", "timeout"), [("yes", None), (None, None), (None, 5)])
def test_an_approval_step_is_one_step_however_it_is_answered(monkeypatch, env, timeout):
    """MBSE_APPROVAL, nobody to ask (the default at once) and expiry: the wait is a step like any, it restarts nothing."""
    monkeypatch.setenv("MBSE_TIME_SCALE", "0")
    if env:
        monkeypatch.setenv("MBSE_APPROVAL", env)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    async def approve(state):
        return {"approval": await approvals.ask("node_ok", "Approve", "Go on?", default="no", timeout=timeout)}

    nodes = [Node("a", approve), Node("b", handled), Node("c", handled)]
    act = Activity("Main", main_keys(), nodes, edges=[("a", "b"), ("b", "c")], entries=("a",), max_steps=3)
    main = runner.ActivityRunner(current(), "Main", act)
    asyncio.run(main.run())
    assert main.state["approval"] == (env or "no")


# --- failures and resources ---------------------------------------------------------------------------------------


def test_a_budget_stop_passes_every_handler(monkeypatch, tmp_path):
    config = tmp_path / "mbse.toml"
    config.write_text("[budgets]\nllm_calls_per_run = 2\n", encoding="utf-8")
    monkeypatch.setenv("MBSE_CONFIG", str(config))
    monkeypatch.setenv("MBSE_TIME_SCALE", "0")
    current().settings.reload()
    closed = []
    entered = []

    async def talk(state):
        entered.append(1)

        async def close():
            closed.append(context.run_path())

        context.resources().on_close(close)
        for _ in range(3):
            await call_llm("Agent", "Say hi", state)

    inner = Activity(
        "Inner",
        main_keys(),
        [Node("talk", talk, kind="llm", retry=Retry(3, 1), catch=ANY), Node("handled", handled)],
        entries=("talk",),
    )

    async def worker(state):
        await compose.call(inner, state)
        return {}

    team = Team("crew", "map", workers=[Node("sub", worker)], aggregate=lambda state: {}, over="items", item_key="question")

    async def crew(state):
        await compose.run_team(team, state)

    act = Activity(
        "Main",
        main_keys(Key("items", ["one"])),
        [Node("crew", crew, retry=Retry(2, 1), catch=ANY), Node("handled", handled)],
        entries=("crew",),
    )
    main = runner.ActivityRunner(current(), "Main", act)
    asyncio.run(main.run())  # the per-run budget ends this run only: the runner returns, no handler ran
    assert len(entered) == 1 and len(closed) == 1
    assert main.state["log"] == []
    assert current().stopped_runs == ["Main#1: LLM call budget of 2 per run reached before Agent"]


def test_a_violated_requirement_reaches_the_steps_handler(monkeypatch):
    def check(state, update):
        from mbse_runtime.requirements import verify_requirement

        verify_requirement("REQ-1", "never empty", bool(update.get("question")), strict=True)

    step = with_requirements(lambda state: {"question": ""}, check)
    nodes = [Node("a", step, "Ask", catch=(Catch(("requirement-violated",), "handled"),)), Node("handled", handled)]
    main = runner.ActivityRunner(current(), "Main", Activity("Main", main_keys(), nodes, entries=("a",)))
    asyncio.run(main.run())
    assert main.state["error"]["type"] == "requirement-violated" and main.state["error"]["step"] == "Ask"


def test_a_failed_run_closes_the_mcp_session_its_nested_runs_shared(monkeypatch, tmp_path):
    script = tmp_path / "server.py"
    starts = tmp_path / "starts.txt"
    script.write_text(
        textwrap.dedent(f"""
        from mcp.server.fastmcp import FastMCP

        with open({str(starts)!r}, "a") as found:
            found.write("start\\n")

        app = FastMCP("demo")

        @app.tool()
        def echo(text: str) -> str:
            return text

        app.run("stdio")
    """),
        encoding="utf-8",
    )
    monkeypatch.setenv("MBSE_MCP", "live")
    current().mcp.configure({"demo": {"transport": "stdio", "command": sys.executable, "args": [str(script)]}})
    resources = []
    echoed = []

    async def use(state):
        resources.append(context.resources())
        echoed.append(await mcp.mcp_call_tool("demo", "echo", {"text": state["question"]}))

    inner = Activity("Inner", main_keys(), [Node("use", use)], entries=("use",))

    async def worker(state):
        await compose.call(inner, state)
        return {}

    team = Team("crew", "map", workers=[Node("sub", worker)], aggregate=lambda state: {}, over="items", item_key="question")

    async def crew(state):
        await compose.run_team(team, state)

    def broken(state):
        raise RuntimeError("the run fails")

    nodes = [Node("crew", crew), Node("broken", broken)]
    act = Activity("Main", main_keys(Key("items", ["a", "b"])), nodes, edges=[("crew", "broken")], entries=("crew",))

    async def go():
        with pytest.raises(RuntimeError, match="the run fails"):
            await runner.ActivityRunner(current(), "Main", act).run()
        return [task for task in asyncio.all_tasks() if task.get_name().startswith("mcp-")]

    assert asyncio.run(go()) == []  # the session's owner task ended with the run
    assert sorted(echoed) == ["a", "b"]
    assert starts.read_text().count("start") == 1
    assert resources[0] is resources[1] and resources[0].closed


# --- a per-run budget ends only its run ----------------------------------------------------------------------


def run_budget(monkeypatch, tmp_path, calls=2):
    config = tmp_path / "mbse.toml"
    config.write_text(f"[budgets]\nllm_calls_per_run = {calls}\n", encoding="utf-8")
    monkeypatch.setenv("MBSE_CONFIG", str(config))
    monkeypatch.setenv("MBSE_TIME_SCALE", "0")
    current().settings.reload()


def talking():
    """A step that asks the model as often as the state's `want` says and records that it finished."""

    async def talk(state):
        for _ in range(state.get("want", 0)):
            await call_llm("Agent", "Say hi", state)
        return {"log": [f"finished {state.get('want', 0)}"]}

    return talk


def talking_always():
    async def talk(state):
        await call_llm("Agent", "Say hi", state)
        await call_llm("Agent", "Say hi", state)
        return {}

    return talk


def talker(name="Main"):
    return Activity(name, main_keys(Key("want", 0)), [Node("talk", talking())], entries=("talk",))


def test_a_runner_with_three_firings_loses_only_the_one_over_budget(monkeypatch, tmp_path, capsys):
    run_budget(monkeypatch, tmp_path)
    monkeypatch.setenv("MBSE_IDE", IDE)
    monkeypatch.setenv("MBSE_MAX_RUNS", "3")
    found = wire()
    main = runner.ActivityRunner(current(), "Main", talker())

    async def go():
        queue = asyncio.Queue()
        for want in (1, 3, 1):
            queue.put_nowait(want)
        await runner.supervise(main, [runner.on_event(main, queue, "want", ["talk"], False)])

    asyncio.run(go())
    assert main.runs == 3
    assert main.state["log"] == ["finished 1", "finished 1"] and main.state["want"] == 1
    captured = capsys.readouterr()
    finished = [e for e in found if e["type"] == "run_finished"]
    message = "LLM call budget of 2 per run reached before Agent"
    assert [e["run"] for e in finished] == [1, 2, 3]
    assert [e.get("error") for e in finished] == [None, message, None]
    assert finished[1]["state"]["want"] == 3 and finished[1]["state"]["log"] == ["finished 1"]
    assert f"[Main] run 2 stopped: {message}" in captured.err
    assert current().stopped_runs == [f"Main#2: {message}"]


def test_every_run_gets_a_fresh_per_run_budget(monkeypatch, tmp_path):
    run_budget(monkeypatch, tmp_path)
    main = runner.ActivityRunner(current(), "Main", talker())

    async def go():
        for want in (2, 3, 2, 2):
            await main.run({"want": want})

    asyncio.run(go())
    assert main.state["log"] == ["finished 2"] * 3  # the 2nd run stopped, the others had two calls each
    assert not main.lock.locked()


def test_one_runners_stop_does_not_touch_the_other(monkeypatch, tmp_path, out):
    run_budget(monkeypatch, tmp_path)
    over = runner.ActivityRunner(current(), "Over", talker("Over"))
    fine = runner.ActivityRunner(current(), "Fine", talker("Fine"))

    async def go():
        return await asyncio.gather(over.run({"want": 3}), fine.run({"want": 2}), fine.run({"want": 2}))

    assert asyncio.run(go()) == [True, True, True]
    assert fine.state["log"] == ["finished 2"] * 2 and over.state["log"] == []
    errors = {e["activity"]: e.get("error") for e in out("run_finished")}
    assert errors["Fine"] is None and "per run" in errors["Over"]


def test_the_stop_inside_a_map_ends_the_run_once_without_warnings(monkeypatch, tmp_path):
    run_budget(monkeypatch, tmp_path, calls=2)
    inner = Activity("Inner", main_keys(), [Node("talk", talking_always())], entries=("talk",))

    async def worker(state):
        await compose.call(inner, state)
        return {}

    team = Team("crew", "map", workers=[Node("sub", worker)], aggregate=lambda state: {}, over="items", item_key="question")

    async def crew(state):
        await compose.run_team(team, state)

    nodes = [Node("crew", crew, retry=Retry(2, 1), catch=ANY), Node("handled", handled)]
    act = Activity("Main", main_keys(Key("items", ["a", "b", "c", "d"])), nodes, entries=("crew",))
    main = runner.ActivityRunner(current(), "Main", act)
    unraisable = []

    async def go():
        asyncio.get_running_loop().set_exception_handler(lambda loop, context: unraisable.append(context))
        await main.run()
        await asyncio.sleep(0.05)

    asyncio.run(go())
    assert unraisable == [] and len(current().stopped_runs) == 1 and main.state["log"] == []


def test_a_stop_inside_an_activity_used_as_a_tool_ends_the_run(monkeypatch, tmp_path):
    run_budget(monkeypatch, tmp_path, calls=2)
    inner = Activity("Inner", main_keys(), [Node("talk", talking_always())], entries=("talk",))

    async def run_inner(args):
        await compose.call(inner, {}, as_tool=True)
        return "done"

    inner_tool = ToolSpec("inner", "The inner activity", {"type": "object", "properties": {}}, run_inner, {})
    current().llm.set_client(FakeClient({"Agent": [{"tool_calls": [{"name": "inner", "args": {}}], "answer": "all done"}]}))

    async def agent(state):
        return {"question": await call_llm_with_tools("Agent", "Work", state, [inner_tool])}

    nodes = [Node("agent", agent, "Agent", "llm", catch=ANY, retry=Retry(2, 1)), Node("handled", handled)]
    main = runner.ActivityRunner(current(), "Main", Activity("Main", main_keys(), nodes, entries=("agent",)))
    asyncio.run(main.run())
    assert main.state["question"] == "" and main.state["log"] == []
    assert len(current().stopped_runs) == 1


def test_a_run_without_a_runner_lets_the_stop_propagate(monkeypatch, tmp_path):
    from mbse_runtime import run_activity

    run_budget(monkeypatch, tmp_path)
    with pytest.raises(RunBudgetExceeded, match="2 per run"):
        asyncio.run(run_activity(current(), talker(), {"want": 3}))
