# SPDX-License-Identifier: Apache-2.0
"""What the IDE sees of a live run: questions by request id (with the call steps on the way), answers over the
control channel, settlements from anywhere, and the overrides in force when a run starts."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from core_support import IDE, activity, keys, run, wire, without_order

from mbse_runtime import approvals, compose, context, errors, ide, runner
from mbse_runtime.clock import POLL
from mbse_runtime.compose import Team
from mbse_runtime.context import runtime as current
from mbse_runtime.graph import Activity, Node
from mbse_runtime.keys import Key, table


async def until(condition, limit: int = 500) -> None:
    for _ in range(limit):
        if condition():
            return
        await asyncio.sleep(POLL)
    raise AssertionError("condition not reached")


@pytest.fixture
def live(monkeypatch):
    """An IDE run: the ide channel is the default approval channel; the events as they go over the wire."""
    monkeypatch.setenv("MBSE_IDE", IDE)
    return wire()


def of(seen: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [event for event in seen if event["type"] == kind]


# --- the call steps on the way ------------------------------------------------------------------------------------

INNER = keys(Key("answer", "", shared=False))


def asking(node_id: str = "approve"):
    async def step(state):
        return {"answer": await approvals.ask(node_id, "Approve", "go?")}

    return Node("approve", step, title="Approve", id=node_id)


def test_a_question_inside_calls_names_the_call_steps_from_the_outside_in(live):
    inner = Activity("Inner", INNER, [asking()], entries=("approve",))

    async def middle_step(state):
        await compose.call(inner, state)
        return {}

    middle = Activity("Middle", keys(), [Node("call_inner", middle_step, id="call-inner")], entries=("call_inner",))

    async def outer_step(state):
        await compose.call(middle, state)
        return {}

    async def scenario():
        task = asyncio.create_task(scheduler_run(activity([Node("a", outer_step, id="call-middle")]), "Main#1"))
        await until(lambda: approvals.pending())
        request = approvals.pending()[0]
        assert request.calls == ("call-middle", "call-inner")
        assert request.key[0] == "Main#1/a/call_inner"
        ide.command(current(), "answer", {"request": request.id, "answer": "yes"})
        await task

    asyncio.run(scenario())
    waiting = of(live, "waiting")[0]
    assert waiting["node"] == "approve" and waiting["calls"] == ["call-middle", "call-inner"]


def test_a_top_level_question_names_no_calls(live):
    async def scenario():
        task = asyncio.create_task(scheduler_run(activity([asking()], entries=("approve",)), "Main#1"))
        await until(lambda: approvals.pending())
        ide.command(current(), "answer", {"request": approvals.pending()[0].id, "answer": "ok"})
        await task

    asyncio.run(scenario())
    assert of(live, "waiting")[0]["calls"] == []


def test_a_map_item_names_its_team_step_and_a_call_worker_adds_nothing(live):
    seen: list[tuple[str, ...]] = []

    async def look(state):
        seen.append(context.current_run().calls)
        return {}

    inner = Activity("Inner", keys(), [Node("i", look)], entries=("i",))

    async def worker(state):
        await compose.call(inner, state)
        return {}

    team = Team(
        "crew",
        "map",
        workers=(Node("sub", worker, id="sub-id"),),
        over="items",
        item_key="item",
        aggregate=lambda state: {"team_updates": []},
    )

    async def step(state):
        final = await compose.run_team(team, state)
        return compose.merge_updates(final.get("team_updates", []))

    team_keys = table(
        [
            Key("items", []),
            Key("item", None),
            Key("team_item", 0),
            Key("team_results", [], reducer="append"),
            Key("team_updates", [], reducer="append"),
        ]
    )
    run(activity([Node("crew", step, id="crew-id")], entries=("crew",), keys=team_keys), {"items": ["p", "q"]}, path="Main#1")
    assert seen == [("crew-id",), ("crew-id",)]


async def scheduler_run(act: Activity, path: str) -> dict[str, Any]:
    from mbse_runtime import scheduler

    return await scheduler.run_activity(current(), act, {}, path=path)


# --- answers by request id ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("first", [0, 1])
def test_two_questions_at_one_node_are_answered_by_id_in_either_order_and_nothing_runs_twice(live, first):
    ran: list[str] = []

    async def ask_in(path: str) -> Any:
        context.RUN.set(context.RunInfo(path, "Main", calls=("spawn",)))
        ran.append(path)  # what comes before the question runs once
        return await approvals.ask("exec", "Exec approval", f"run {path}?", options=["allow once", "deny"])

    async def scenario():
        tasks = [asyncio.create_task(ask_in(p)) for p in ("Main#1/spawn[0]/sub", "Main#1/spawn[1]/sub")]
        await until(lambda: len(of(live, "waiting")) == 2)
        waiting = {e["question"]: e["request"] for e in of(live, "waiting")}
        order = ["run Main#1/spawn[0]/sub?", "run Main#1/spawn[1]/sub?"]
        answers = {order[0]: "allow once", order[1]: "deny"}
        for question in (order[first], order[1 - first]):
            ide.command(current(), "answer", {"request": waiting[question], "answer": answers[question]})
            await until(lambda q=question: any(e["request"] == waiting[q] for e in of(live, "approval_settled")))
        return await asyncio.gather(*tasks)

    assert asyncio.run(scenario()) == ["allow once", "deny"]
    assert sorted(ran) == ["Main#1/spawn[0]/sub", "Main#1/spawn[1]/sub"]
    assert all(e["options"] == ["allow once", "deny"] for e in of(live, "waiting"))
    settled = of(live, "approval_settled")
    assert [e["state"] for e in settled] == ["answered", "answered"] and {e["channel"] for e in settled} == {"ide"}


def test_a_stale_answer_is_rejected_with_an_event_and_answers_nothing(live):
    async def scenario():
        context.RUN.set(context.RunInfo("Main#1", "Main"))
        task = asyncio.create_task(approvals.ask("n", "N", "q?"))
        await until(lambda: approvals.pending())
        request_id = approvals.pending()[0].id
        assert ide.command(current(), "answer", {"request": request_id, "answer": "first"}) == {"outcome": "answered"}
        with pytest.raises(ide.RpcError) as refused:  # the error reply
            ide.command(current(), "answer", {"request": request_id, "answer": "second"})
        assert refused.value.code == ide.ANSWER_REJECTED and refused.value.data == {"outcome": "settled"}
        return await task

    assert asyncio.run(scenario()) == "first"
    rejected = of(live, "approval_rejected")
    assert len(rejected) == 1 and rejected[0]["reason"] == "settled" and rejected[0]["channel"] == "ide"
    assert len(of(live, "approval_settled")) == 1


def test_an_answer_from_another_channel_settles_the_ides_question(live):
    async def scenario():
        context.RUN.set(context.RunInfo("Main#1", "Main"))
        task = asyncio.create_task(approvals.ask("n", "N", "q?"))
        await until(lambda: approvals.pending())
        request_id = approvals.pending()[0].id
        assert approvals.answer(request_id, "yes", channel="webhook", by="ann") == "answered"
        return await task, request_id

    answer, request_id = asyncio.run(scenario())
    assert answer == "yes"
    settled = of(live, "approval_settled")
    assert [without_order(e) for e in settled] == [
        {
            "type": "approval_settled",
            "run_path": "Main#1",
            "request": request_id,
            "node": "n",
            "state": "answered",
            "answer": "yes",
            "by": "ann",
            "channel": "webhook",
        }
    ]


def test_an_expired_question_is_settled_for_the_ide(live, monkeypatch):
    monkeypatch.setenv("MBSE_TIME_SCALE", "0.001")

    async def scenario():
        context.RUN.set(context.RunInfo("Main#1", "Main"))
        return await approvals.ask("n", "N", "q?", timeout=5, default="no")

    assert asyncio.run(scenario()) == "no"
    assert [(e["state"], e["then"], e["default"]) for e in of(live, "approval_settled")] == [("expired", "default", "no")]


def test_an_expired_question_that_fails_says_so(live, monkeypatch):
    monkeypatch.setenv("MBSE_TIME_SCALE", "0.001")

    async def scenario():
        context.RUN.set(context.RunInfo("Main#1", "Main"))
        with pytest.raises(errors.ApprovalTimeout):
            await approvals.ask("n", "N", "q?", timeout=5, default="no", fail_on_timeout=True)

    asyncio.run(scenario())
    settled = of(live, "approval_settled")
    assert [(e["state"], e["then"]) for e in settled] == [("expired", "fail")]
    assert "default" not in settled[0]


# --- overrides when a run starts ------------------------------------------------------------------------------------


def test_the_overrides_event_names_the_models_budgets_and_approvals_in_force(live, monkeypatch, tmp_path):
    path = tmp_path / "mbse.toml"
    path.write_text(
        '[models]\ndefault = "openai/gpt-4o-mini"\n\n[models.agents]\nWriter = "anthropic/claude-haiku-5-5"\n\n'
        '[budgets]\nllm_calls_per_run = 7\n\n[approvals]\ntimeout = "30m"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("MBSE_CONFIG", str(path))
    monkeypatch.setenv("MBSE_MAP_CONCURRENCY", "2")
    current().settings.reload()
    current().llm.configure(default_model="claude-opus-5-5")
    r = runner.ActivityRunner(current(), "Main", activity([Node("a", lambda state: {})]))

    asyncio.run(r.run())

    lines = of(live, "overrides")[0]["lines"]
    assert set(lines) == {
        "models.default = 'openai/gpt-4o-mini' from mbse.toml",
        "models.agents.Writer = 'anthropic/claude-haiku-5-5' from mbse.toml",
        "budgets.llm_calls_per_run = 7 from mbse.toml",
        "approvals.timeout = '30m' from mbse.toml",
        "limits.map_concurrency = 2 from MBSE_MAP_CONCURRENCY",
    }
    assert [e["type"] for e in live][:2] == ["overrides", "run_started"]  # before the run, so the IDE shows them first
    assert live[0]["run_path"] == ""  # the program's, not the run's


def test_a_program_without_agents_names_no_model(live, monkeypatch):
    monkeypatch.setenv("MBSE_DEFAULT_MODEL", "openai/gpt-4o-mini")
    r = runner.ActivityRunner(current(), "Main", activity([Node("a", lambda state: {})]))

    asyncio.run(r.run())

    assert of(live, "overrides") == []


def test_the_default_model_from_the_environment_is_reported(live, monkeypatch):
    monkeypatch.setenv("MBSE_DEFAULT_MODEL", "openai/gpt-4o-mini")
    current().llm.configure(default_model="claude-opus-5-5")
    r = runner.ActivityRunner(current(), "Main", activity([Node("a", lambda state: {})]))

    asyncio.run(r.run())

    assert of(live, "overrides")[0]["lines"] == ["models.default = 'openai/gpt-4o-mini' from MBSE_DEFAULT_MODEL"]
