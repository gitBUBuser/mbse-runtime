# SPDX-License-Identifier: Apache-2.0
"""Budgets, the concurrency limit and the LLM hooks."""

from __future__ import annotations

import asyncio

import pytest
from llm_support import clean, in_run, with_hooks, with_settings

from mbse_runtime import context, llm
from mbse_runtime.clock import POLL
from mbse_runtime.context import runtime as current
from mbse_runtime.errors import BudgetExceeded, RunBudgetExceeded

OUT = {"type": "object", "title": "Out", "properties": {"reply": {"type": "string", "default": ""}}}  # a JSON Schema


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    return clean(monkeypatch)


def run(coro):
    return asyncio.run(coro)


class Slow(llm.EchoClient):
    """Records how many calls are in flight at once."""

    def __init__(self) -> None:
        self.now = 0
        self.peak = 0

    async def complete(self, node, model, system, messages, tools=None, *, prompt=None, node_id=""):
        self.now += 1
        self.peak = max(self.peak, self.now)
        await asyncio.sleep(POLL)
        self.now -= 1
        return llm.Reply("x")


def test_every_offline_call_counts_and_emits_usage(_clean):
    run(llm.call_llm("A", "p", {}))
    run(llm.call_llm_with_tools("A", "p", {}, []))
    run(llm.call_llm_structured("B", "p", {}, OUT))
    assert [e["calls"] for e in _clean if e["type"] == "llm_usage"] == [1, 2, 3]
    first = {name: value for name, value in _clean[0].items() if name not in ("seq", "model", "context")}
    assert first == {
        "type": "llm_usage",
        "run_path": "",
        "node": "A",
        "step": "A",
        "calls": 1,
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "cost": 0.0,
        "call": {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "cost": 0.0},
    }
    assert _clean[0]["context"][0] == {"role": "system", "text": "p"}


def test_the_process_budget_stops_before_the_call_that_would_exceed_it(monkeypatch, _clean):
    monkeypatch.setenv("MBSE_MAX_LLM_CALLS", "2")
    run(llm.call_llm("A", "p", {}))
    run(llm.call_llm("A", "p", {}))
    with pytest.raises(BudgetExceeded, match=r"MBSE_MAX_LLM_CALLS=2 reached before Third"):
        run(llm.call_llm("Third", "p", {}))
    assert {"type": "error", "run_path": "", "message": "LLM call budget of 2 reached before Third"} in [
        {name: value for name, value in event.items() if name != "seq"} for event in _clean
    ]
    assert current().llm.budget.totals()["calls"] == 2


def test_a_budget_stop_is_not_an_exception_flows_catch():
    assert not issubclass(BudgetExceeded, Exception)


def test_a_run_budget_is_the_subclass_that_ends_only_its_run_and_the_process_budget_is_not(monkeypatch, _clean):
    assert issubclass(RunBudgetExceeded, BudgetExceeded) and not issubclass(RunBudgetExceeded, Exception)
    monkeypatch.setenv("MBSE_MAX_LLM_CALLS", "1")
    with_settings(monkeypatch, {"budgets.llm_calls_per_run": 5})
    run(llm.call_llm("A", "p", {}))
    with pytest.raises(BudgetExceeded) as process:
        run(llm.call_llm("A", "p", {}))
    assert not isinstance(process.value, RunBudgetExceeded)


def test_the_call_budget_per_run_is_counted_per_top_level_run(monkeypatch, _clean):
    with_settings(monkeypatch, {"budgets.llm_calls_per_run": 2})

    async def one_run(name):
        top = context.RunInfo(f"{name}#1", name)
        context.RUN.set(top)
        await llm.call_llm("A", "p", {})
        await llm.call_llm("A", "p", {})
        context.RUN.set(context.RunInfo(f"{name}#1/call", name, 1, top.resources))  # a call shares the run's resources
        with pytest.raises(RunBudgetExceeded, match="per run"):
            await llm.call_llm("A", "p", {})

    run(one_run("First"))
    run(one_run("Second"))  # a new run starts from zero
    assert [e["message"] for e in _clean if e["type"] == "error"] == ["LLM call budget of 2 per run reached before A"] * 2


class Costly(llm.EchoClient):
    async def complete(self, node, model, system, messages, tools=None, *, prompt=None, node_id=""):
        return llm.Reply("x", usage=llm.Usage(input_tokens=60, output_tokens=10, cost=0.3))


def test_the_token_budget_uses_what_the_calls_reported(monkeypatch):
    with_settings(monkeypatch, {"budgets.tokens_per_run": 100})
    current().llm.set_client(Costly())
    with in_run():
        run(llm.call_llm("A", "p", {}))  # 70 tokens
        run(llm.call_llm("A", "p", {}))  # 140 tokens: used up
        with pytest.raises(BudgetExceeded, match="token budget of 100"):
            run(llm.call_llm("A", "p", {}))


def test_the_cost_budget_uses_what_the_calls_reported(monkeypatch):
    with_settings(monkeypatch, {"budgets.cost_per_run": 0.5})
    current().llm.set_client(Costly())
    with in_run():
        run(llm.call_llm("A", "p", {}))
        run(llm.call_llm("A", "p", {}))  # $0.6
        with pytest.raises(BudgetExceeded, match=r"cost budget of \$0.5"):
            run(llm.call_llm("A", "p", {}))


def test_no_budget_means_no_limit():
    for _ in range(20):
        run(llm.call_llm("A", "p", {}))
    assert current().llm.budget.totals()["calls"] == 20


def test_the_concurrency_limit_caps_the_calls_in_flight(monkeypatch):
    with_settings(monkeypatch, {"limits.llm_concurrency": 2})
    slow = Slow()
    current().llm.set_client(slow)

    async def go():
        await asyncio.gather(*(llm.call_llm("A", "p", {}) for _ in range(6)))

    run(go())
    assert slow.peak == 2


def test_without_a_limit_all_calls_run_together():
    slow = Slow()
    current().llm.set_client(slow)

    async def go():
        await asyncio.gather(*(llm.call_llm("A", "p", {}) for _ in range(6)))

    run(go())
    assert slow.peak == 6


def test_before_llm_may_change_the_call_and_after_llm_sees_the_reply(monkeypatch):
    seen: list = []

    def before_llm(call):
        seen.append(("before", call.node, call.model, call.system))
        system = call.system.replace("secret", "***")
        return llm.LlmCall(call.node, "swapped/model", system, call.messages, call.tools, call.schema, call.prompt)

    async def after_llm(call, reply):
        seen.append(("after", call.model, reply.text))

    class Capture(llm.EchoClient):
        async def complete(self, node, model, system, messages, tools=None, *, prompt=None, node_id=""):
            seen.append(("client", model, system))
            return llm.Reply("answer")

    with_hooks(monkeypatch, before_llm=before_llm, after_llm=after_llm)
    current().llm.set_client(Capture())
    current().llm.configure(default_model="claude-a")
    assert run(llm.call_llm("Agent", "the secret", {})) == "answer"
    assert seen == [
        ("before", "Agent", "claude-a", "the secret"),
        ("client", "swapped/model", "the ***"),
        ("after", "swapped/model", "answer"),
    ]


def test_a_before_llm_hook_that_returns_nothing_leaves_the_call_alone(monkeypatch):
    with_hooks(monkeypatch, before_llm=lambda call: None)
    assert run(llm.call_llm("Agent", "p", {})) == "[Agent] p"


def test_after_llm_receives_a_structured_result_as_a_dict(monkeypatch):
    results: list = []
    with_hooks(monkeypatch, after_llm=lambda call, result: results.append(result))
    run(llm.call_llm_structured("Agent", "p", {}, OUT))
    assert results == [{"reply": "[Agent] p"}]
