# SPDX-License-Identifier: Apache-2.0
"""The Personal Agent port against the dry run's log (fixtures/personal_agent_dry_run.json), and the
hardest path - team map -> recursive Agent Loop -> Exec approval - through the real approval broker.

All twelve scenarios equal the dry run, step for step and key for key; nothing is pinned, skipped or expected to fail.

The fixture was recorded from an earlier, separate implementation of the dry run. Now the dry run
is this runtime, so nothing regenerates it: it is a frozen golden, edited by hand only with a reason in the commit.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import pathlib
import sys

import personal_agent_port as port
import pytest

from mbse_runtime import approvals, context, scheduler
from mbse_runtime.clock import POLL
from mbse_runtime.context import runtime as current
from mbse_runtime.errors import StepLimitError

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "personal_agent_dry_run.json"
SCENARIOS = {scenario["name"]: scenario for scenario in json.loads(FIXTURE.read_text(encoding="utf-8"))["scenarios"]}


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setenv("MBSE_TIME_SCALE", "0")


def replay(monkeypatch, scenario, activity=None):
    """One scenario on the port: the real scheduler, llm helpers and approval broker (MBSE_APPROVAL, as its auto-answer)."""
    answers = port.Answers(scenario["answers"])
    answers.install(monkeypatch)
    current().llm.set_client(port.AnsweringClient(answers))
    monkeypatch.setenv("MBSE_APPROVAL", scenario["approval"])
    started = []
    ids = {node.id: node.label for node in port.AGENT_LOOP.nodes if node.id}

    def see(event):  # the agent loop's own steps, as the dry run logs them (not those of its calls and team workers)
        if event["type"] == "node_started" and "/" not in event["run_path"] and "team" not in event:
            started.append(ids.get(event["node"]) or port.TITLES[event["node"]])

    remove = current().events.add_sink(see)
    try:
        final = asyncio.run(scheduler.run_activity(current(), activity or port.AGENT_LOOP, dict(scenario["inputs"])))
    finally:
        remove()
    return {"status": "finished", "steps": started, "state": dict(final)}


def dry_run(scenario):
    expected = copy.deepcopy(scenario["expected"])
    expected["state"] = port.expand(expected["state"])
    return expected


def test_the_fixture_has_the_twelve_scenarios():
    assert len(SCENARIOS) == 12


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_the_port_matches_the_dry_runs_log(monkeypatch, name):
    assert replay(monkeypatch, SCENARIOS[name]) == dry_run(SCENARIOS[name])


def test_a_wait_for_a_person_does_not_restart_the_step_count(monkeypatch):
    scenario = SCENARIOS["approvals until the round cap"]
    limited = dataclasses.replace(port.AGENT_LOOP, max_steps=50)
    assert limited.max_steps == 50 < len(scenario["expected"]["steps"])
    with pytest.raises(StepLimitError, match="reached its step limit"):
        replay(monkeypatch, scenario, limited)


async def _wait_for_pending(count: int):
    for _ in range(1000):
        if len(approvals.pending()) == count:
            return approvals.pending()
        await asyncio.sleep(POLL)
    raise AssertionError(f"{len(approvals.pending())} requests wait, expected {count}")


async def _wait_for_commands(commands: list[str], expected: int) -> None:
    for _ in range(1000):  # this sub-agent finishes while its siblings still wait
        if len(commands) == expected:
            return
        await asyncio.sleep(POLL)


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
def test_sub_agents_wait_at_exec_approval_together_and_are_answered_in_any_order(monkeypatch, order):
    tasks = ["first task", "second task", "third task"]
    turns = []

    class Client(port.AnsweringClient):
        async def complete_structured(self, node, model, system, messages, schema, *, prompt=None, node_id=""):
            path = context.run_path()
            turns.append((node, path))
            count = turns.count((node, path))
            if node == "Main agent":
                return {"reply": "all done" if count > 1 else "", "spawn": tasks if count == 1 else [], "elevated": ""}
            item = int(path.rpartition("[")[2].partition("]")[0])
            if count == 1:
                return {"reply": "", "spawn": [], "elevated": f"command {item}"}
            return {"reply": f"result of {tasks[item]}", "spawn": [], "elevated": ""}

    answers = port.Answers({})
    answers.install(monkeypatch)
    current().llm.set_client(Client(answers))
    monkeypatch.setenv("MBSE_IDE", "127.0.0.1:9")  # the IDE channel: every request waits for `answer`
    monkeypatch.setattr(sys.stdout, "write", len)
    results = []
    commands = []

    def aggregate(state):
        results.extend(state["team_results"])
        return {"team_updates": [{"announcements": "\n".join(r["output"] for r in state["team_results"])}]}

    async def command(server, tool, arguments):
        if tool == "run_approved":
            commands.append(arguments["command"])
        return "ok"

    monkeypatch.setattr(port, "SESSIONS_SPAWN_TEAM", dataclasses.replace(port.SESSIONS_SPAWN_TEAM, aggregate=aggregate))
    monkeypatch.setattr(port.mcp, "mcp_call_tool", command)

    async def go():
        inputs = {"message": "big job", "session": "main"}
        run = asyncio.create_task(scheduler.run_activity(current(), port.AGENT_LOOP, inputs, path="Agent Loop#1"))
        requests = sorted(await _wait_for_pending(3), key=lambda request: request.key)
        assert [request.key for request in requests] == [
            (f"Agent Loop#1/sessions_spawn[{item}]/sub_agent_session", port.EXEC_APPROVAL, 1) for item in range(3)
        ]
        for left, item in zip((2, 1, 0), order, strict=True):
            assert approvals.answer(requests[item].id, "allow-once", channel="ide") == "answered"
            if left:
                await _wait_for_pending(left)
                await _wait_for_commands(commands, 3 - left)
                assert not run.done()
        return await asyncio.wait_for(run, 20)

    final = asyncio.run(go())
    assert final["result"] == "all done"
    assert [result["item"] for result in results] == [0, 1, 2]
    assert final["announcements"] == "\n".join(f"result of {task}" for task in tasks)
    assert commands == [f"command {item}" for item in order]  # each once, in the order they were answered
    for item in range(3):  # two turns each: nothing before or after the question ran again
        assert turns.count(("Sub-agent", f"Agent Loop#1/sessions_spawn[{item}]/sub_agent_session")) == 2
    assert turns.count(("Main agent", "Agent Loop#1")) == 2
