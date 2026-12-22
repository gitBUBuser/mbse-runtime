# SPDX-License-Identifier: Apache-2.0
"""One gate for every tool call: a direct «call» step (an MCP server's tool, a capability), a `call_tool` step with a tool
handle and an agent's tool loop (a tool of older generated code) all run the same function (`llm.tool_call.invoke`).

One theory over callers x outcomes counts the three things that must hold for each: the `before_tool` hook runs once, the
approval question is asked as the rule says, and the tool is invoked exactly as often as the person or the policy let it
(a blocked, denied, timed-out or stopped call runs zero tools and writes nothing).
"""

from __future__ import annotations

import asyncio
import importlib
import itertools
import sys
from dataclasses import dataclass
from typing import Any

import pytest
from llm_support import in_run, tool_spec, with_hooks
from test_ir_capabilities import APPROVAL, CAPABILITIES, FakeCode, FakeMcp, asked, call_node, node, play_handles

from mbse_runtime import mcp, scheduler
from mbse_runtime.context import runtime as current
from mbse_runtime.graph import Activity, Node, Retry
from mbse_runtime.handlers import HANDLERS, LoadContext
from mbse_runtime.keys import Key, table
from mbse_runtime.llm.tool_call import call_tool
from mbse_runtime.toolspec import ToolBlocked, ToolDenied

TIMEOUT = object()  # the broker answers the question's default when time is up
STOP = object()  # the run is stopped while the question waits

RULES = {
    "always": ("always", (), "allowed"),
    "allowlist": ("unknown", ("*",), "allowed"),
    "remember": ("unknown", (), "allowed"),
}


@dataclass
class Outcome:
    rule: str
    answer: Any = "deny"
    block: bool = False
    remembered: bool = False
    expect: tuple[int, int, int] = (1, 0, 0)  # hooks, questions, invocations


OUTCOMES = {
    "hook block": Outcome("always", block=True, expect=(1, 0, 0)),
    "allowlist": Outcome("allowlist", expect=(1, 0, 1)),
    "allow once": Outcome("always", answer="allow once", expect=(1, 1, 1)),
    "remembered": Outcome("remember", remembered=True, expect=(1, 0, 1)),
    "deny": Outcome("always", answer="deny", expect=(1, 1, 0)),
    "timeout": Outcome("always", answer=TIMEOUT, expect=(1, 1, 0)),
    "stop": Outcome("always", answer=STOP, expect=(1, 1, 0)),
}


def play(step: dict[str, Any], state: dict[str, Any], keys: tuple[Key, ...], code: Any = None) -> dict[str, Any]:
    """One direct step as an activity on the test's runtime (so it has an acting step with a state and an update)."""
    return play_steps([step], state, keys, code)


def play_steps(steps: list[dict[str, Any]], state: dict[str, Any], keys: tuple[Key, ...], code: Any = None) -> dict[str, Any]:
    """These steps one after the other as an activity on the test's runtime."""
    model = {
        "capabilities": CAPABILITIES,
        "mcp": {},
        "activities": [{"nodes": [{k: v for k, v in s.items() if k != "retry"} for s in steps]}],
    }
    load = LoadContext(package="pkg", root="", model=model, activity={}, keys=table(keys), code=code or FakeCode())
    built = [
        Node(s["name"], HANDLERS[s["kind"]](s, load), title=s["title"], id=s["id"], retry=Retry(**s["retry"]) if "retry" in s else None)
        for s in steps
    ]
    names = [n.name for n in built]
    act = Activity("Main", table(keys), built, edges=list(itertools.pairwise(names)), entries=(names[0],))
    return asyncio.run(scheduler.run_activity(current(), act, state))


DIRECT_KEYS = (Key("session"), Key("persisted"), Key("allowed", [], reducer="append"))


class Caller:
    """Where a call comes from: `rule(...)` gives the tool its rule, `go(state)` makes one call and counts its invocations."""

    name = ""
    text = ""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.invocations = 0

    def configure(self, rule: tuple[str, tuple[str, ...], str]) -> None:
        raise NotImplementedError

    def go(self, state: dict[str, Any]) -> Any:
        raise NotImplementedError


class DirectServer(Caller):
    name, text = "direct server", "docs/append_transcript session=s n=2"

    def configure(self, rule: tuple[str, tuple[str, ...], str]) -> None:
        current().llm.configure_gate(server_tool_approvals={"docs": {"append_transcript": rule}}, memory_keys={"allowed": True})

    def go(self, state: dict[str, Any]) -> Any:
        fake = FakeMcp()
        self.monkeypatch.setattr(mcp, "mcp_call_tool", fake.call)
        try:
            return play(call_node({"server": "docs"}), {"session": "s", **state}, DIRECT_KEYS)
        finally:
            self.invocations = len(fake.calls)


class DirectCapability(Caller):
    name, text = "direct capability", "scale session=s n=2"

    def configure(self, rule: tuple[str, tuple[str, ...], str]) -> None:
        current().llm.configure_gate(tool_approvals={"cap_tool": rule}, memory_keys={"allowed": True})

    def go(self, state: dict[str, Any]) -> Any:
        code = FakeCode()
        try:
            return play(call_node({"capability": "cap_tool"}), {"session": "s", **state}, DIRECT_KEYS, code)
        finally:
            self.invocations = len(code.calls)


class Handle(Caller):
    name, text = "tool handle", "scale x=1"

    def configure(self, rule: tuple[str, tuple[str, ...], str]) -> None:
        current().llm.configure_gate(tool_approvals={"cap_tool": rule}, memory_keys={"allowed": True})

    def go(self, state: dict[str, Any]) -> Any:
        code = FakeCode()
        try:
            return play_handles(asked(), state={"calls": {"id": "c1", "name": "scale", "args": {"x": 1}}, **state}, code=code)
        finally:
            self.invocations = len(code.calls)


class LegacyAgent(Caller):
    """A tool of older generated code, called by an agent's tool loop: known by its name."""

    name, text = "legacy agent", "t x=1"

    def configure(self, rule: tuple[str, tuple[str, ...], str]) -> None:
        current().llm.configure_gate(tool_approvals={"t": rule}, memory_keys={"allowed": True})

    def go(self, state: dict[str, Any]) -> Any:
        seen: list[Any] = []
        try:
            with in_run(state):
                return asyncio.run(call_tool(current(), "A", {"t": tool_spec("t", calls=seen)}, "t", {"x": 1}))
        finally:
            self.invocations = len(seen)


CALLERS: list[type[Caller]] = [DirectServer, DirectCapability, Handle, LegacyAgent]


@pytest.mark.parametrize("outcome", OUTCOMES, ids=list(OUTCOMES))
@pytest.mark.parametrize("make", CALLERS, ids=[c.name for c in CALLERS])
def test_every_caller_goes_through_one_gate(monkeypatch: pytest.MonkeyPatch, make: type[Caller], outcome: str):
    wanted = OUTCOMES[outcome]
    caller = make(monkeypatch)
    caller.configure(RULES[wanted.rule])
    hooks: list[Any] = []
    with_hooks(monkeypatch, before_tool=lambda request: hooks.append(request) or not wanted.block)
    questions: list[dict[str, Any]] = []

    async def ask(**kwargs: Any) -> Any:
        questions.append(kwargs)
        if wanted.answer is STOP:
            raise asyncio.CancelledError
        return kwargs["default"] if wanted.answer is TIMEOUT else wanted.answer

    monkeypatch.setattr(current().approvals, "ask", ask)
    state: dict[str, Any] = {"allowed": [caller.text]} if wanted.remembered else {}
    try:
        caller.go(state)
    except (ToolBlocked, ToolDenied, asyncio.CancelledError) as error:  # a direct step fails; a model is told, so its step goes on
        assert wanted.expect[2] == 0, error
    assert (len(hooks), len(questions), caller.invocations) == wanted.expect, outcome
    if questions:
        assert (
            questions[0]["question"]
            == f"{'Step one' if caller.name.startswith('direct') else 'Run tool' if caller.name == 'tool handle' else 'A'} wants to call {caller.text}. Allow once, allow always or deny?"
        )
        assert questions[0]["default"] == "deny"


def test_a_direct_only_model_gates_calls_and_loads_no_model_provider(monkeypatch: pytest.MonkeyPatch):
    """No default model and no tool handle: the gate still has its rules (`Manifest.gate`), and nothing of a provider is loaded."""
    loader = importlib.import_module("mbse_runtime.ir.load")
    from mbse_runtime.ir.load import gate_tables, llm_tables

    providers = ("litellm", "openai", "anthropic")
    loaded_before = {name for name in sys.modules if name.startswith(providers)}

    model: dict[str, Any] = {
        "capabilities": [{**CAPABILITIES[0], "approval": {"mode": "always", "allow": [], "memory_key": None}}],
        "mcp": {"docs": {"tool_approvals": {"search": {"mode": "always", "allow": [], "memory_key": None}}}},
        "default_model": None,
        "activities": [{"nodes": [call_node({"capability": "cap_tool"})], "keys": []}],
    }
    assert llm_tables(model) is None
    assert gate_tables(model) == {
        "tool_approvals": {"cap_tool": ("always", (), "")},
        "server_tool_approvals": {"docs": {"search": ("always", (), "")}},
    }
    server_call = {**call_node({"server": "docs"}), "id": "n_server", "tool": "search"}
    other_call = {**call_node({"server": "docs"}), "id": "n_other", "tool": "other"}  # no rule of its own, and the server has none
    model["activities"] = [{"id": "act", "nodes": [call_node({"capability": "cap_tool"}), server_call, other_call], "keys": []}]
    askers = vars(loader)["_askers"]
    assert askers(model) == ("node_1", "n_server")  # a person can answer the direct calls whose own tool asks
    assert {name for name in sys.modules if name.startswith(providers)} == loaded_before  # nothing of a provider came in


# --- "approved by": an approval step's accepted answer covers one call, once --------------------------------------------

COVER_KEYS = (*DIRECT_KEYS, Key("approval"), Key("other"))


def covered_steps(*calls: str) -> list[dict[str, Any]]:
    """An approval step, then one direct call per name, each covered by it when the answer is `allow-once`."""
    ask = {**node("approval", **{**APPROVAL, "key": "approval"}), "id": "n_ask", "name": "ask", "title": "Exec approval"}
    steps = [ask]
    for name in calls:
        call = call_node({"capability": "cap_tool"}, key_=name)
        call.update(id=f"n_{name}", name=name, title=name.capitalize(), covered_by={"approval": "n_ask", "accepted": "allow-once"})
        steps.append(call)
    return steps


def with_answers(monkeypatch: pytest.MonkeyPatch, *answers: Any) -> tuple[list[dict[str, Any]], list[Any]]:
    """The approval step's answer, then the gate's answers; every question the broker gets is kept."""
    asked_for: list[dict[str, Any]] = []
    given = list(answers)

    async def ask(*args: Any, **kwargs: Any) -> Any:
        asked_for.append({**dict(zip(("node", "name", "question"), args, strict=False)), **kwargs})
        if "detail" in kwargs:
            kwargs["detail"]["defaulted"] = not given  # with no answer left, the default answers
        return given.pop(0) if given else "deny"

    monkeypatch.setattr(current().approvals, "ask", ask)
    return asked_for, given


@pytest.mark.parametrize(
    "answers, questions, invoked, verdicts",
    [
        (["allow-once"], 1, 1, ["covered"]),  # the person is asked once: the call's own question is skipped
        (["allow-once", "allow once"], 2, 2, ["covered", "once"]),  # one record per answer: a second covered call asks
        (["deny", "allow once"], 2, 1, ["once"]),  # any other answer leaves no record: the call asks as its rule says
    ],
)
def test_an_accepted_answer_covers_one_call_once(
    monkeypatch: pytest.MonkeyPatch, rt: Any, answers: list[str], questions: int, invoked: int, verdicts: list[str]
):
    current().llm.configure_gate(tool_approvals={"cap_tool": ("always", (), "")})
    asked_for, _ = with_answers(monkeypatch, *answers)
    code = FakeCode()
    seen: list[dict[str, Any]] = []
    rt.events.add_sink(seen.append)
    calls = ["first", "second"] if len(answers) == 2 and answers[0] == "allow-once" else ["first"]
    play_steps(covered_steps(*calls), {"session": "s"}, COVER_KEYS, code)
    assert (len(asked_for), len(code.calls)) == (questions, invoked)
    ended = [e["approval"] for e in seen if e["type"] == "node_finished" and e["node"] != "n_ask" and "approval" in e]
    assert ended == verdicts
    covered = [e for e in seen if e["type"] == "node_finished" and e.get("approval") == "covered"]
    assert all(e["covered_by"] == "Exec approval" for e in covered)


def test_a_record_belongs_to_its_place_and_its_answer(monkeypatch: pytest.MonkeyPatch):
    from mbse_runtime.approvals import coverage
    from mbse_runtime.context import PLACE, Place

    with in_run():
        coverage.record("n_ask", "yes")
        assert not coverage.take("n_ask", "yes, all")  # a call that accepts another answer is not covered by this one
        assert coverage.take("n_ask", "yes") and not coverage.take("n_ask", "yes")  # single use
        token = PLACE.set(Place(("loop#1",)))
        try:
            coverage.record("n_ask", "yes")
            PLACE.set(Place(("loop#2",)))  # a new loop turn is another place: nothing covers it
            assert not coverage.take("n_ask", "yes")
            PLACE.set(Place(("loop#1",)))
            coverage.clear("n_ask")  # another answer at the same place withdraws it
            assert not coverage.take("n_ask", "yes")
        finally:
            PLACE.reset(token)


@pytest.mark.parametrize(
    ("timeout", "preset", "ran"),
    [
        (0.05, None, 0),  # time is up: the default answers
        (None, None, 0),  # no channel can answer: the default answers
        (None, "maybe", 0),  # MBSE_APPROVAL is not one of the options: the default answers
        (None, "allow-once", 1),  # MBSE_APPROVAL is an answer someone gave
    ],
)
def test_a_default_that_equals_the_accepted_answer_covers_nothing(
    monkeypatch: pytest.MonkeyPatch, timeout: float | None, preset: str | None, ran: int
):
    if preset is not None:
        monkeypatch.setenv("MBSE_APPROVAL", preset)
    current().llm.configure_gate(tool_approvals={"cap_tool": ("always", (), "")})
    steps = covered_steps("first")
    steps[0].update(default={"value": "allow-once"}, options=["allow-once", "deny"], timeout=timeout)
    code = FakeCode()
    if ran:
        play_steps(steps, {"session": "s"}, COVER_KEYS, code)
    else:  # the call asks for itself, and nobody answers that either
        with pytest.raises(ToolDenied):
            play_steps(steps, {"session": "s"}, COVER_KEYS, code)
    assert len(code.calls) == ran


def test_a_denied_call_is_not_retried_and_an_allow_always_survives_a_failed_attempt(monkeypatch: pytest.MonkeyPatch):
    retry = {"attempts": 3, "interval": 0, "backoff": 1, "on": ("tool",)}
    current().llm.configure_gate(tool_approvals={"cap_tool": ("always", (), "allowed")}, memory_keys={"allowed": True})
    asked_for, _ = with_answers(monkeypatch, "deny")
    with pytest.raises(ToolDenied):
        play_steps([{**call_node({"capability": "cap_tool"}), "retry": retry}], {"session": "s"}, DIRECT_KEYS)
    assert len(asked_for) == 1  # a retry must not ask the person again

    class Flaky(FakeCode):
        def tool(self, capability: dict[str, Any]) -> Any:
            spec = super().tool(capability)
            run = spec.run

            async def once_then_works(args: dict[str, Any]) -> Any:
                if not self.calls:
                    self.calls.append(("failed", args))
                    raise RuntimeError("flaky")
                return await run(args)

            spec.run = once_then_works
            return spec

    current().llm.configure_gate(tool_approvals={"cap_tool": RULES["remember"]})
    asked_for, _ = with_answers(monkeypatch, "allow always")
    final = play_steps(
        [{**call_node({"capability": "cap_tool"}), "retry": {**retry, "on": ("any",)}}], {"session": "s"}, DIRECT_KEYS, Flaky()
    )
    assert len(asked_for) == 1 and final["allowed"] == ["scale session=s n=2"]  # the second attempt did not ask again
