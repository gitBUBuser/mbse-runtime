# SPDX-License-Identifier: Apache-2.0
"""«callActivity» steps and teams built from the IR (`handlers/call.py`,
`handlers/team.py`).

Hand-written IR fragments run on the handlers with a recording LLM client and, where a test does not need the callee to
run, a stand-in for `compose.call`; each test asserts what the step wrote, every model call (its order, its agent's
node id and run path) and the node events:
- calls and activity workers in a map (the shape of the Personal Agent's Gateway and Agent Loop: a recursive
  sub-session call, a map team over spawned sub-tasks);
- one run per team process: hierarchical with a structured lead (offline, live and the LLM mode it reads), a parallel
  map with a pinned worker, sequential with a plain lead;
- activity workers outside a map, idle workers, nested teams, and calls through the loader.

The agent handler (`handlers.agent.turn` / `instructions`) runs the agents (`agent_stub` lets a test replace
one of them); the test agents have the context the IR compiler writes for an agent without context items of its own:
persona and instructions as the system message, all data as the user message.
"""

from __future__ import annotations

import asyncio
import os
import sys
import types
from typing import Any

import pytest

from mbse_runtime import Runtime, RuntimeConfig, compose, context, handlers, scheduler
from mbse_runtime.errors import RecursionLimitError, StepLimitError
from mbse_runtime.graph import Activity, Node
from mbse_runtime.handlers import HANDLERS, LoadContext
from mbse_runtime.handlers import team as team_handler
from mbse_runtime.ir import IrError, build, check
from mbse_runtime.keys import Key, table
from mbse_runtime.llm.protocol import Reply

# --- stand-ins: the agent handler, the model, compose.call ----------------------------------------------------------


@pytest.fixture
def agent_stub(monkeypatch):
    """handlers.agent behind a module of its own, so a test can replace one of its functions."""
    from mbse_runtime.handlers import agent

    module = types.ModuleType("mbse_runtime.handlers.agent")
    module.instructions = agent.instructions
    module.turn = agent.turn
    monkeypatch.setitem(sys.modules, "mbse_runtime.handlers.agent", module)
    monkeypatch.setattr(handlers, "agent", module, raising=False)
    return module


def fields_of(schema: Any) -> list[str]:
    return list(schema["properties"])


class Recorder:
    """The model: answers from what it was given, and records every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.where: list[tuple[str, str, str | None]] = []  # (agent, node id, run path) of each call

    def _where(self, node, node_id):
        run = context.RUN.get()
        self.where.append((node, node_id, run.path if run else None))

    async def complete(self, node, model, system, messages, tools=None, *, prompt=None, node_id=""):
        self.calls.append(("text", node, system, messages))
        self._where(node, node_id)
        return Reply(text=f"[{node}] {system}")

    async def complete_structured(self, node, model, system, messages, schema, *, prompt=None, node_id=""):
        fields = fields_of(schema)
        self.calls.append(("structured", node, system, messages, fields))
        self._where(node, node_id)
        return {name: f"[{node}] {name}" for name in fields}


class CallStub:
    """compose.call: records what it was asked, from where, and answers without running the callee."""

    def __init__(self, update=None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.update = update or {}

    async def __call__(self, activity, state, *, args=None, max_depth=0, recursive=False, as_tool=False):
        run, node = context.RUN.get(), context.NODE.get()
        self.calls.append(
            {
                "activity": activity,
                "state": dict(state),
                "args": dict(args or {}),
                "max_depth": max_depth,
                "recursive": recursive,
                "as_tool": as_tool,
                "run": run.path if run else None,
                "node": (node.name, node.id) if node else None,
            }
        )
        return dict(self.update), {"result": f"done: {(args or {}).get('message')}", "other": 1}


VOLATILE = {"duration", "time", "ts", "at", "seq", "elapsed", "started", "run_id"}


def play(fn, keys, inputs, *, name="lead", title="Lead", node_id="lead", environ=None, client=None):
    """One run of `fn` as the only step of an activity, on a runtime of its own: (final state, node events, model calls).
    The node events are the model's steps: an agent turn's inner steps (`frame`, test_tool_events.py) are left out."""
    runtime = Runtime(RuntimeConfig(environ=environ if environ is not None else os.environ))
    client = client or Recorder()
    runtime.llm.set_client(client)
    events: list[dict[str, Any]] = []
    runtime.events.add_sink(events.append)
    activity = Activity("Main", keys, [Node(name, fn, title=title, id=node_id)], entries=(name,))
    try:
        with runtime.activate():
            final = asyncio.run(scheduler.run_activity(runtime, activity, dict(inputs)))
    finally:
        runtime.approvals.close()
    kept = [
        {k: v for k, v in e.items() if k not in VOLATILE}
        for e in events
        if e["type"] in ("node_started", "node_finished") and "frame" not in e
    ]
    return dict(final), kept, client.calls


# --- IR fragments -------------------------------------------------------------------------------------------------


def key_rows(keys) -> list[dict[str, Any]]:
    return [
        {"name": k.name, "default": k.default, "reducer": k.reducer, "window": k.window, "per_run": k.per_run, "shared": k.shared}
        for k in keys.values()
    ]


# What the IR compiler writes for an agent without context items of its own: the old implicit order.
LEGACY_CONTEXT = [{"kind": "persona", "role": "system"}, {"kind": "instructions", "role": "system"}, {"kind": "data", "role": "user"}]


def agent_config(instructions=None, *, role="", goal="", backstory="", key=None, pins=None, schema=None):
    output: dict[str, Any] = {"mode": "plain", "key": key}
    if pins is not None:
        output = {
            "mode": "structured",
            "key": None,
            "pins": [{"pin": p, "key": k} for p, k in pins],
            "schema": schema or {"type": "object", "properties": {p: {"type": "string", "default": ""} for p, _ in pins}},
        }
    return {
        "instructions": instructions,
        "instructions_from": None,
        "persona": {"role": role, "goal": goal, "backstory": backstory},
        "model": None,
        "model_from": None,
        "fallbacks": None,
        "context": LEGACY_CONTEXT,
        "tools": [],
        "mcp_servers": [],
        "output": output,
    }


def envelope(kind, node_id, name, title, **fields):
    return {
        "kind": kind,
        "id": node_id,
        "name": name,
        "title": title,
        "category": "llm" if kind == "team" else "python",
        "guard": True,
        **fields,
    }


def call_node(node_id, name, title, activity, args=(), results=(), max_depth=0, recursive=False):
    return envelope(
        "call",
        node_id,
        name,
        title,
        activity=activity,
        args=[{"param": p, "value": v} for p, v in args],
        results=[{"key": k, "param": p} for k, p in results],
        max_depth=max_depth,
        recursive=recursive,
    )


def call_worker(node_id, name, title, activity, args=(), results=(), max_depth=0, recursive=False, output=None):
    worker = call_node(node_id, name, title, activity, args, results, max_depth, recursive)
    for envelope_field in ("category", "guard"):
        del worker[envelope_field]
    worker["output"] = output
    return worker


def agent_worker(node_id, name, title, config):
    return {"kind": "agent", "id": node_id, "name": name, "title": title, "agent": config}


def key(name, optional=False):
    return {"kind": "key", "key": name, **({"optional": True} if optional else {})}


def model_of(*activities, default_model="openai/gpt-4o-mini"):
    return {
        "generated_by": "test",
        "ir_version": 1,
        "name": "pkg",
        "project": "Test",
        "plain": False,
        "single": None,
        "requirement_line": None,
        "default_model": default_model,
        "mcp": {},
        "capabilities": [],
        "data_types": {},
        "blocks": [],
        "block_checks": [],
        "activities": list(activities),
    }


def activity_of(activity_id, name, keys, nodes, edges=(), start=True, max_steps=50):
    return {
        "id": activity_id,
        "name": name,
        "module": name.lower().replace(" ", "_"),
        "description": "",
        "start": start,
        "max_steps": max_steps,
        "keys": key_rows(keys),
        "entries": [nodes[0]["id"]],
        "nodes": list(nodes),
        "edges": [{"from": a, "to": b} for a, b in edges],
        "regions": [],
        "triggers": [],
    }


def loading(keys, *, prompts=None, expressions=None, activities=None, model=None) -> LoadContext:
    return LoadContext(
        package="pkg",
        root=".",
        model=model or model_of(),
        activity={},
        keys=keys,
        expressions=expressions,
        prompts=(prompts or {}).__getitem__,
        activities=activities if activities is not None else {},
    )


def valid(node, keys, *extra_activities):
    """`node` checked against ir/schema.json, as a step of an activity of a whole model."""
    check(model_of(activity_of("act_main", "Main", keys, [node]), *extra_activities))
    return node


# --- calls and activity workers in a map (the shape of the Personal Agent's Gateway and Agent Loop) ------------------

LOOP_KEYS = table(
    [
        Key("spawn", []),
        Key("subtask", ""),
        Key("session", ""),
        Key("part", ""),
        Key("announcements", ""),
        Key("rounds", 0),
        Key("text", ""),
        Key("answer", ""),
    ]
)
SESSION_EXPR = types.SimpleNamespace(e_1=lambda s: s.get("session") + ":subagent")  # session = session + ":subagent"
SUB_SESSION_CALL = dict(
    activity="act_loop",
    args=[("message", key("subtask")), ("session", {"kind": "expr", "id": "e_1", "reads": ["session"], "source": 'session + ":subagent"'})],
    results=[("part", "result")],
    max_depth=5,
    recursive=True,
)
SPAWN_PROMPT = "prompts/loop/spawn.md"
TASKS = ["read the docs", "write the tests", "ship"]


def loop_load() -> LoadContext:
    """The callee is a stand-in: `compose.call` is replaced by a `CallStub` in these tests."""
    return loading(
        LOOP_KEYS,
        prompts={SPAWN_PROMPT: "Pass on what the sub-agents announced."},
        expressions=SESSION_EXPR,
        activities={"act_loop": "<the Agent Loop>"},
        model=model_of({"id": "act_loop"}),
    )


def spawn_team():
    """A map over `spawn`: each item runs the Agent Loop as a sub-session; the lead announces what came back."""
    return envelope(
        "team",
        "n_spawn",
        "spawn_team",
        "Spawn",
        process="map",
        lead=agent_config(SPAWN_PROMPT, role="Announce", key="announcements"),
        workers=[call_worker("n_sub", "sub_session", "Sub session", output="part", **SUB_SESSION_CALL)],
        over="spawn",
        item_key="subtask",
        max_rounds=None,
        max_steps=10,
        pins=False,
        tool_run=False,
    )


def play_spawn(inputs):
    return play(HANDLERS["team"](spawn_team(), loop_load()), LOOP_KEYS, inputs, name="spawn_team", title="Spawn", node_id="n_spawn")


def test_the_call_and_map_fragments_are_valid():
    callee = activity_of("act_loop", "Agent Loop", LOOP_KEYS, [envelope("pass", "n_pass", "nothing", "Nothing")], start=False)
    valid(call_node("n_call", "sub_session", "Sub session", **SUB_SESSION_CALL), LOOP_KEYS, callee)
    valid(spawn_team(), LOOP_KEYS, callee)
    valid(call_node("n_idle", "idle", "Idle", None), LOOP_KEYS)


def test_a_call_passes_its_arguments_depth_and_recursion_and_writes_its_results_over_the_callees_update(monkeypatch):
    stub = CallStub(update={"announcements": "kept"})
    monkeypatch.setattr(compose, "call", stub)
    recursive = HANDLERS["call"](call_node("n_sub", "sub_session", "Sub session", **SUB_SESSION_CALL), loop_load())
    flat = HANDLERS["call"](
        call_node(
            "n_loop",
            "agent_loop",
            "Agent Loop",
            "act_loop",
            results=[("answer", "result")],
            max_depth=5,
            args=[("message", key("text")), ("session", key("session"))],
        ),
        loop_load(),
    )
    assert asyncio.run(recursive({"subtask": "find the docs", "session": "agent:main:main", "part": "old"})) == {
        "announcements": "kept",
        "part": "done: find the docs",
    }
    assert asyncio.run(flat({"text": "hi", "session": "s"})) == {"announcements": "kept", "answer": "done: hi"}
    assert [(c["activity"], c["args"], c["max_depth"], c["recursive"], c["as_tool"]) for c in stub.calls] == [
        ("<the Agent Loop>", {"message": "find the docs", "session": "agent:main:main:subagent"}, 5, True, False),
        ("<the Agent Loop>", {"message": "hi", "session": "s"}, 5, False, False),
    ]


def test_an_activity_worker_in_a_map_answers_with_its_item_and_its_writes_are_dropped(monkeypatch, agent_stub):
    monkeypatch.setattr(compose, "call", CallStub(update={"rounds": 3}))
    team = team_handler.build_team(spawn_team(), loop_load())
    update = asyncio.run(team.workers[0].fn({"subtask": "t2", "session": "s", "team_item": 1, "part": "old part"}))
    assert update == {"team_results": [{"node": "sub_session", "worker": "Sub session", "output": "done: t2", "item": 1}]}


def test_a_maps_aggregation_lists_the_results_by_item_and_answers_the_leads_key(rt, agent_stub):
    team = team_handler.build_team(spawn_team(), loop_load())
    results = [{"node": "sub_session", "worker": "Sub session", "output": f"out {i}", "item": i} for i in (2, 0, 1)]
    client = Recorder()
    rt.llm.set_client(client)
    with context_of("spawn_team", "n_spawn"):
        update = asyncio.run(team.aggregate({"session": "s", "team_results": results, "team_updates": [], "team_item": None}))
    ((kind, name, system, _),) = client.calls
    assert (kind, name) == ("text", "Spawn")
    assert system == (
        "Pass on what the sub-agents announced.\n\nRole: Announce\n\nTeam results:\n"
        "- Sub session: out 0\n- Sub session: out 1\n- Sub session: out 2"
    )
    assert update == {"announcements": f"[Spawn] {system}", "team_updates": [{"announcements": f"[Spawn] {system}"}]}


class context_of:
    """A run and a node, as the scheduler sets them, for a helper called outside a run."""

    def __init__(self, name, node_id):
        self.name, self.node_id = name, node_id

    def __enter__(self):
        self.tokens = (
            context.RUN.set(context.RunInfo("Agent Loop#1", "Agent Loop")),
            context.NODE.set(context.NodeInfo(self.name, self.name, self.node_id, {})),
        )

    def __exit__(self, *exc):
        context.NODE.reset(self.tokens[1])
        context.RUN.reset(self.tokens[0])


def test_a_map_of_activity_workers_calls_each_item_on_a_run_path_of_its_own(monkeypatch, agent_stub):
    stub = CallStub(update={"rounds": 1})
    monkeypatch.setattr(compose, "call", stub)
    final, events, calls = play_spawn({"spawn": TASKS, "session": "agent:main:main"})
    assert sorted((c["run"], c["node"], c["args"], c["max_depth"], c["recursive"]) for c in stub.calls) == [
        (f"Main#1/spawn_team[{i}]/sub_session", ("sub_session", "n_sub"), {"message": task, "session": "agent:main:main:subagent"}, 5, True)
        for i, task in enumerate(TASKS)
    ]
    assert [c[1] for c in calls] == ["Spawn"]
    assert final["announcements"] == (
        "[Spawn] Pass on what the sub-agents announced.\n\nRole: Announce\n\nTeam results:\n"
        "- Sub session: done: read the docs\n- Sub session: done: write the tests\n- Sub session: done: ship"
    )
    assert final["rounds"] == 0  # a map worker's writes go to the lead only
    assert final["part"] == ""
    steps = steps_of(events)
    assert steps[0] == ("started", "n_spawn", None, "Main#1", None)
    assert sorted(steps[1:-1]) == sorted(
        (kind, "n_sub", "spawn_team", f"Main#1/spawn_team[{i}]/sub_session", None if kind == "started" else ["team_results"])
        for i in range(3)
        for kind in ("started", "finished")
    )
    assert steps[-1] == ("finished", "n_spawn", None, "Main#1", ["announcements"])


def test_a_map_team_stops_at_the_max_steps_of_its_ir(monkeypatch, agent_stub):
    monkeypatch.setattr(compose, "call", CallStub())
    with pytest.raises(StepLimitError) as caught:
        play_spawn({"spawn": [f"task {i}" for i in range(10)], "session": "s"})
    assert str(caught.value) == "team spawn_team reached its step limit (10 steps). Raise the team's max steps, or check its rounds."


# --- teams of agents: one run per process ---------------------------------------------------------------------------

LEAD_PROMPT = "prompts/main/lead.md"
PROMPTS = {
    LEAD_PROMPT: "Summarize the team's work on {{topics}}.",
    "prompts/main/analyst.md": "Analyse {{topic}}.",
    "prompts/main/scribe.md": "Write a note.",
}
ANALYST_SCHEMA = {
    "type": "object",
    "properties": {"finding": {"type": "string", "default": ""}, "score": {"type": "integer", "default": 0}},
}
HIERARCHICAL = dict(max_rounds=4, max_steps=13)


def agent_team_keys(*, collected=False):
    """The keys of a team of agents; a map collects its pinned worker's fields per item (`finding`, `score` as lists)."""
    return table(
        [
            Key("topics", ["tides", "wind"]),
            Key("topic", ""),
            Key("finding", [] if collected else ""),
            Key("score", [] if collected else 0),
            Key("note", ""),
            Key("verdict", ""),
            Key("headline", ""),
        ]
    )


def lead_team(process, *, lead_pins=True, max_rounds=None, max_steps):
    lead = agent_config(
        LEAD_PROMPT,
        role="Editor",
        goal="One verdict",
        **({"pins": [("verdict", "verdict"), ("headline", "headline")]} if lead_pins else {"key": "verdict"}),
    )
    workers = [
        agent_worker(
            "analyst",
            "analyst",
            "Analyst",
            agent_config(
                "prompts/main/analyst.md",
                role="Analyst role",
                goal="Find",
                pins=[("finding", "finding"), ("score", "score")],
                schema=ANALYST_SCHEMA,
            ),
        ),
        agent_worker("scribe", "scribe", "Scribe", agent_config("prompts/main/scribe.md", key="note")),
    ]
    fields = dict(over="topics", item_key="topic") if process == "map" else {}
    return envelope(
        "team",
        "lead",
        "lead",
        "Lead",
        process=process,
        lead=lead,
        workers=workers,
        max_rounds=max_rounds,
        max_steps=max_steps,
        pins=process == "map",
        tool_run=False,
        **fields,
    )


def steps_of(events):
    """The node events of a run as (event, node id, team name, run path, keys written)."""
    return [(e["type"].removeprefix("node_"), e["node"], e.get("team"), e["run_path"], e.get("keys")) for e in events]


def run_agent_team(ir, keys, inputs=None, **options):
    """(final state, steps_of the events, model calls, (agent, node id, run path) of each call)."""
    client = Recorder()
    final, events, calls = play(HANDLERS["team"](ir, loading(keys, prompts=PROMPTS)), keys, inputs or {}, client=client, **options)
    return final, steps_of(events), calls, client.where


def lead_text(topics, *lines):
    return f"Summarize the team's work on {topics}.\n\nRole: Editor\nGoal: One verdict\n\nTeam results:\n" + "\n".join(lines)


ANALYST_TEXT = "Role: Analyst role\nGoal: Find\n\nAnalyse ."  # outside a map `topic` stays empty
ANALYST_WROTE = ["finding", "score", "team_results", "team_updates"]


def test_the_team_fragments_are_valid_ir():
    valid(lead_team("hierarchical", **HIERARCHICAL), agent_team_keys())
    valid(lead_team("map", max_steps=10), agent_team_keys(collected=True))
    valid(lead_team("sequential", lead_pins=False, max_steps=9), agent_team_keys())


def assert_each_worker_once(run):
    """Offline (or at max rounds) a hierarchical team runs each worker once, in team order, then its structured lead."""
    final, steps, calls, where = run
    assert where == [("Analyst", "analyst", "Main#1"), ("Scribe", "scribe", "Main#1"), ("Lead", "lead", "Main#1")]
    assert [(c[0], c[2]) for c in calls] == [
        ("structured", ANALYST_TEXT),
        ("text", "Write a note."),
        ("structured", lead_text(["tides", "wind"], "- Analyst: [Analyst] finding", "- Scribe: [Scribe] Write a note.")),
    ]
    assert (calls[0][4], calls[2][4]) == (["finding", "score"], ["verdict", "headline"])
    assert steps == [
        ("started", "lead", None, "Main#1", None),
        ("started", "analyst", "lead", "Main#1", None),
        ("finished", "analyst", "lead", "Main#1", ANALYST_WROTE),
        ("started", "scribe", "lead", "Main#1", None),
        ("finished", "scribe", "lead", "Main#1", ["note", "team_results", "team_updates"]),
        ("finished", "lead", None, "Main#1", ["finding", "headline", "note", "score", "verdict"]),
    ]
    assert final == {
        "topics": ["tides", "wind"],
        "topic": "",
        "finding": "[Analyst] finding",
        "score": "[Analyst] score",
        "note": "[Scribe] Write a note.",
        "verdict": "[Lead] verdict",
        "headline": "[Lead] headline",
    }


def test_a_hierarchical_team_offline_runs_each_worker_once_then_its_structured_lead(agent_stub):
    assert_each_worker_once(run_agent_team(lead_team("hierarchical", **HIERARCHICAL), agent_team_keys()))


def test_fake_llm_mode_keeps_the_offline_order(monkeypatch, agent_stub):
    monkeypatch.setenv("MBSE_LLM", "fake")
    assert_each_worker_once(run_agent_team(lead_team("hierarchical", **HIERARCHICAL), agent_team_keys()))


def supervisor_text(rounds_done):
    so_far = "\n".join(["- Analyst: [Analyst] finding"] * rounds_done) or "(none)"
    return (
        "Summarize the team's work on ['tides', 'wind'].\n\nRole: Editor\nGoal: One verdict\n\nYou lead this team:\n"
        f"- Analyst (role: Analyst role; goal: Find)\n- Scribe\n\nResults so far:\n{so_far}\n\n"
        "Reply with the name of the worker to delegate to next, or FINISH when the goal is met."
    )


def assert_the_lead_picks_each_round(run):
    """Live, the lead picks the next worker: the echoing model names Analyst first every time, until the max rounds (4)
    hand the team to the aggregation. Scribe never runs."""
    final, steps, calls, where = run
    assert where == [("Lead", "lead", "Main#1"), ("Analyst", "analyst", "Main#1")] * 4 + [("Lead", "lead", "Main#1")]
    assert [(c[0], c[2]) for c in calls] == [
        *[call for done in range(4) for call in (("text", supervisor_text(done)), ("structured", ANALYST_TEXT))],
        ("structured", lead_text(["tides", "wind"], *["- Analyst: [Analyst] finding"] * 4)),
    ]
    assert steps == [
        ("started", "lead", None, "Main#1", None),
        *[
            step
            for _ in range(4)
            for step in (("started", "analyst", "lead", "Main#1", None), ("finished", "analyst", "lead", "Main#1", ANALYST_WROTE))
        ],
        ("finished", "lead", None, "Main#1", ["finding", "headline", "score", "verdict"]),
    ]
    assert final == {
        "topics": ["tides", "wind"],
        "topic": "",
        "finding": "[Analyst] finding",
        "score": "[Analyst] score",
        "note": "",
        "verdict": "[Lead] verdict",
        "headline": "[Lead] headline",
    }


@pytest.mark.parametrize("mode", ["live", "claude"])
def test_a_hierarchical_team_live_asks_its_lead_each_round(monkeypatch, agent_stub, mode):
    monkeypatch.setenv("MBSE_LLM", mode)
    assert_the_lead_picks_each_round(run_agent_team(lead_team("hierarchical", **HIERARCHICAL), agent_team_keys()))


def test_the_hierarchical_supervisor_reads_the_runtimes_llm_mode_not_os_environ(monkeypatch, agent_stub):
    """A warm process's MBSE_LLM is in RuntimeConfig.environ only (the generated supervisor read os.environ and
    stayed offline)."""
    monkeypatch.delenv("MBSE_LLM", raising=False)
    run = run_agent_team(lead_team("hierarchical", **HIERARCHICAL), agent_team_keys(), environ={**os.environ, "MBSE_LLM": "live"})
    assert_the_lead_picks_each_round(run)


def test_a_map_with_a_pinned_worker_runs_each_item_on_a_run_path_of_its_own(agent_stub):
    final, steps, calls, where = run_agent_team(lead_team("map", max_steps=10), agent_team_keys(collected=True))
    paths = {(i, w): f"Main#1/lead[{i}]/{w}" for i in (0, 1) for w in ("analyst", "scribe")}
    # the items run at once: what happened, not the interleaving
    assert sorted(where[:4]) == sorted(
        [("Analyst", "analyst", paths[i, "analyst"]) for i in (0, 1)] + [("Scribe", "scribe", paths[i, "scribe"]) for i in (0, 1)]
    )
    assert where[4] == ("Lead", "lead", "Main#1")
    assert sorted(c[2] for c in calls[:4]) == [
        "Role: Analyst role\nGoal: Find\n\nAnalyse tides.",
        "Role: Analyst role\nGoal: Find\n\nAnalyse wind.",
        "Write a note.",
        "Write a note.",
    ]
    assert (calls[4][0], calls[4][2]) == (
        "structured",
        lead_text(["tides", "wind"], *["- Analyst: [Analyst] finding", "- Scribe: [Scribe] Write a note."] * 2),
    )  # by item, then team order
    assert steps[0] == ("started", "lead", None, "Main#1", None)
    assert sorted(steps[1:-1]) == sorted(
        [
            *[
                (kind, "analyst", "lead", paths[i, "analyst"], None if kind == "started" else ["team_pins", "team_results"])
                for i in (0, 1)
                for kind in ("started", "finished")
            ],
            *[
                (kind, "scribe", "lead", paths[i, "scribe"], None if kind == "started" else ["team_results"])
                for i in (0, 1)
                for kind in ("started", "finished")
            ],
        ]
    )
    assert steps[-1] == ("finished", "lead", None, "Main#1", ["finding", "headline", "score", "verdict"])
    # the pinned worker's fields are collected per item; the unpinned worker's writes go to the lead only
    assert final == {
        "topics": ["tides", "wind"],
        "topic": "",
        "finding": ["[Analyst] finding"] * 2,
        "score": ["[Analyst] score"] * 2,
        "note": "",
        "verdict": "[Lead] verdict",
        "headline": "[Lead] headline",
    }


def test_a_sequential_team_with_a_plain_lead_keeps_its_workers_writes(agent_stub):
    final, steps, calls, where = run_agent_team(
        lead_team("sequential", lead_pins=False, max_steps=9), agent_team_keys(), {"topics": ["sea"]}
    )
    lead = lead_text(["sea"], "- Analyst: [Analyst] finding", "- Scribe: [Scribe] Write a note.")
    assert where == [("Analyst", "analyst", "Main#1"), ("Scribe", "scribe", "Main#1"), ("Lead", "lead", "Main#1")]
    assert [(c[0], c[2]) for c in calls] == [("structured", ANALYST_TEXT), ("text", "Write a note."), ("text", lead)]
    assert steps == [
        ("started", "lead", None, "Main#1", None),
        ("started", "analyst", "lead", "Main#1", None),
        ("finished", "analyst", "lead", "Main#1", ANALYST_WROTE),
        ("started", "scribe", "lead", "Main#1", None),
        ("finished", "scribe", "lead", "Main#1", ["note", "team_results", "team_updates"]),
        ("finished", "lead", None, "Main#1", ["finding", "note", "score", "verdict"]),
    ]
    assert final == {
        "topics": ["sea"],
        "topic": "",
        "finding": "[Analyst] finding",
        "score": "[Analyst] score",
        "note": "[Scribe] Write a note.",
        "verdict": f"[Lead] {lead}",
        "headline": "",
    }


# --- activity workers outside a map, idle workers, nested teams -----------------------------------------------------

TEAM_KEYS = table(
    [
        Key("topics", ["a", "b"]),
        Key("topic", ""),
        Key("log", [], reducer="append"),
        Key("summary", ""),
        Key("note", ""),
        Key("verdict", ""),
        Key("message", ""),
    ]
)
CALLEE_KEYS = table([Key("log", [], reducer="append"), Key("message", "", shared=False), Key("result", "", shared=False)])


def callee_activity(writes):
    async def work(state):
        return {**writes, "result": f"did {state['message']}"}

    return Activity("Helper", CALLEE_KEYS, [Node("work", work, title="Work")], entries=("work",))


def worker_team(process, workers, **fields):
    return envelope(
        "team",
        "lead",
        "lead",
        "Lead",
        process=process,
        lead=agent_config(LEAD_PROMPT, key="verdict"),
        workers=workers,
        max_rounds=fields.pop("max_rounds", None),
        max_steps=fields.pop("max_steps", 20),
        pins=False,
        tool_run=False,
        **fields,
    )


def helper_load(writes, keys=TEAM_KEYS):
    return loading(keys, prompts=PROMPTS, activities={"act_helper": callee_activity(writes)}, model=model_of({"id": "act_helper"}))


def test_an_activity_worker_outside_a_map_reports_its_key_and_keeps_its_writes(agent_stub):
    workers = [
        call_worker("w_log", "logger", "Logger", "act_helper", args=[("message", key("topic"))], output="log"),
        call_worker(
            "w_sum",
            "summer",
            "Summer",
            "act_helper",
            args=[("message", {"kind": "lit", "value": "sum"})],
            results=[("summary", "result")],
            output="summary",
        ),
        call_worker("w_idle", "idle", "Idle", None, output="summary"),
    ]
    ir = valid(
        worker_team("sequential", workers),
        TEAM_KEYS,
        activity_of("act_helper", "Helper", CALLEE_KEYS, [envelope("pass", "p", "p", "P")], start=False),
    )
    ours = HANDLERS["team"](ir, helper_load({"log": ["new"]}))
    final, events, calls = play(ours, TEAM_KEYS, {"log": ["old"], "topic": "t"})
    lead = calls[-1][2]
    # an append key reports the team's list and the call's new items; a plain key what the call wrote; nothing to call: ""
    assert lead.endswith("Team results:\n- Logger: ['old', 'new']\n- Summer: did sum\n- Idle: ")
    assert final["log"] == ["old", "new", "new"]  # both calls appended once each, nothing twice
    assert final["summary"] == "did sum"
    assert [e["node"] for e in events if e["type"] == "node_started" and "team" in e] == ["w_log", "w_sum", "w_idle"]


def test_an_idle_worker_in_a_map_answers_without_an_item(rt, agent_stub):
    ir = worker_team("map", [call_worker("w_idle", "idle", "Idle", None)], over="topics", item_key="topic")
    team = team_handler.build_team(ir, helper_load({}))
    assert team.workers[0].fn({"team_item": 3}) == {"team_results": [{"node": "idle", "worker": "Idle", "output": ""}]}


def test_an_activity_worker_with_an_append_result_key_gets_one_item(agent_stub):
    workers = [
        call_worker("w_log", "logger", "Logger", "act_helper", args=[("message", key("topic"))], results=[("log", "result")], output="log")
    ]
    ours = HANDLERS["team"](worker_team("sequential", workers), helper_load({}))
    final, _, _ = play(ours, TEAM_KEYS, {"topic": "t"})
    assert final["log"] == ["did t"]


def test_a_map_without_its_keys_runs_only_the_aggregation(agent_stub):
    """A blank list or item key is " " (no key): nothing is mapped, the lead still answers."""
    ir = worker_team("map", [agent_worker("scribe", "scribe", "Scribe", agent_config("prompts/main/scribe.md", key="note"))], max_steps=10)
    team = team_handler.build_team(ir, helper_load({}))
    assert (team.over, team.item_key) == (" ", " ")
    final, _, calls = play(HANDLERS["team"](ir, helper_load({})), TEAM_KEYS, {})
    assert [c[1] for c in calls] == ["Lead"]
    assert final["verdict"].endswith("Team results:\n(none)")


def test_a_lead_without_a_visible_key_still_asks_the_model_and_stores_nothing(agent_stub):
    ir = worker_team("sequential", [agent_worker("scribe", "scribe", "Scribe", agent_config("prompts/main/scribe.md", key="note"))])
    ir["lead"] = agent_config(LEAD_PROMPT, key="not_a_key")
    final, _, calls = play(HANDLERS["team"](ir, helper_load({})), TEAM_KEYS, {})
    assert [c[1] for c in calls] == ["Scribe", "Lead"]
    assert final["verdict"] == "" and final["note"] == "[Scribe] Write a note."


def test_an_agent_worker_with_an_append_key_reports_its_last_item(agent_stub):
    keys = table([*TEAM_KEYS.values(), Key("notes", [], reducer="append")])
    ir = worker_team("sequential", [agent_worker("scribe", "scribe", "Scribe", agent_config("prompts/main/scribe.md", key="notes"))])
    stub_turn = agent_stub.turn
    agent_stub.turn = lambda config, load, **kw: (
        (lambda state: {"notes": ["first", "second"]}) if config["output"]["key"] == "notes" else stub_turn(config, load, **kw)
    )
    final, _, calls = play(HANDLERS["team"](ir, loading(keys, prompts=PROMPTS)), keys, {})
    assert calls[-1][2].endswith("Team results:\n- Scribe: second")
    assert final["notes"] == ["first", "second"]


def test_a_nested_team_worker_runs_its_own_team_and_reports_its_leads_key(agent_stub):
    inner = {
        "kind": "team",
        "id": "middle",
        "name": "middle",
        "title": "Middle",
        "process": "sequential",
        "lead": agent_config(LEAD_PROMPT, key="summary"),
        "workers": [agent_worker("scribe", "scribe", "Scribe", agent_config("prompts/main/scribe.md", key="note"))],
        "max_rounds": None,
        "max_steps": 9,
        "pins": False,
        "tool_run": False,
    }
    ir = valid(worker_team("hierarchical", [inner], max_rounds=2, max_steps=9), TEAM_KEYS)
    final, events, calls = play(HANDLERS["team"](ir, loading(TEAM_KEYS, prompts=PROMPTS)), TEAM_KEYS, {"topics": ["x"]})
    assert [c[1] for c in calls] == ["Scribe", "Middle", "Lead"]
    assert final["summary"].startswith("[Middle] Summarize the team's work on ['x'].\n\nTeam results:\n- Scribe: [Scribe] Write a note.")
    assert calls[-1][2].endswith("Team results:\n- Middle: " + final["summary"])
    started = [(e["node"], e["team"]) for e in events if e["type"] == "node_started" and "team" in e]
    assert started == [("middle", "lead"), ("scribe", "middle")]


def test_the_members_text_introduces_each_worker():
    workers = [
        agent_worker("a", "a", "Writer", agent_config(role=" Drafts ", goal="Clear text")),
        agent_worker("b", "b", "Critic", agent_config(goal="Flaws")),
        agent_worker("c", "c", "Plain", agent_config()),
        call_worker("d", "d", "Study", "act_helper"),
        {**call_worker("e", "e", "Given", "act_helper"), "intro": "Given (as the IR says)"},
    ]
    assert team_handler._members(workers) == (
        "- Writer (role: Drafts; goal: Clear text)\n- Critic (goal: Flaws)\n- Plain\n- Study\n- Given (as the IR says)"
    )


def test_a_hierarchical_team_needs_its_max_rounds(agent_stub):
    ir = worker_team("hierarchical", [agent_worker("scribe", "scribe", "Scribe", agent_config("prompts/main/scribe.md", key="note"))])
    with pytest.raises(ValueError, match="needs max_rounds"):
        team_handler.build_team(ir, loading(TEAM_KEYS, prompts=PROMPTS))


# --- calls through the loader: callees built later, recursion, nothing to call -------------------------------------------

CALLER_KEYS = table([Key("text", "hello"), Key("got", "", shared=False), Key("depth", 0, shared=False)])
HELPER_KEYS = table([Key("text", "hello"), Key("param", "", shared=False), Key("out", "", shared=False), Key("depth", 0, shared=False)])


def assign(node_id, name, lines):
    return envelope("assign", node_id, name, name.title(), lines=[{"key": k, "value": v, "text": f"{k} = ..."} for k, v in lines])


def load_model(model, expressions=None):
    check(model)
    return build(model, package="pkg", folder=".", expressions=expressions, scripted=True)


def run_plan(manifest, name, inputs=None):
    plan = next(p for p in manifest.activities if p.name == name)
    return asyncio.run(scheduler.run_activity(context.runtime(), plan.description(), dict(inputs or {})))


def test_a_call_reaches_an_activity_the_loader_builds_after_its_caller():
    expressions = types.SimpleNamespace(e_1=lambda s: s["param"] + "!", e_2=lambda s: s["text"].upper())
    main = activity_of(
        "act_main",
        "Main",
        CALLER_KEYS,
        [
            call_node(
                "n_call",
                "ask_helper",
                "Ask helper",
                "act_helper",
                args=[("param", {"kind": "expr", "id": "e_2"})],
                results=[("got", "out")],
            ),
        ],
    )
    helper = activity_of(
        "act_helper", "Helper", HELPER_KEYS, [assign("n_assign", "shout", [("out", {"kind": "expr", "id": "e_1"})])], start=False
    )
    manifest = load_model(model_of(main, helper), expressions)
    assert run_plan(manifest, "Main")["got"] == "HELLO!"


def test_a_recursive_call_counts_its_depth_and_stops_at_the_limit():
    deep_keys = table([Key("text", ""), Key("seen", [], reducer="append"), Key("depth", 0, shared=False)])
    expressions = types.SimpleNamespace(e_1=lambda s: s["depth"])
    deep = activity_of(
        "act_deep",
        "Deep",
        deep_keys,
        [
            assign("n_note", "note", [("seen", {"kind": "expr", "id": "e_1"})]),
            call_node("n_again", "again", "Again", "act_deep", max_depth=2, recursive=True),
        ],
        edges=[("n_note", "n_again")],
    )
    manifest = load_model(model_of(deep), expressions)
    with pytest.raises(RecursionLimitError, match=r"recursion limit of «activity» Deep \(2\) reached at depth 3"):
        run_plan(manifest, "Deep")


def test_a_call_with_nothing_to_call_writes_nothing():
    main = activity_of("act_main", "Main", CALLER_KEYS, [call_node("n_call", "nothing", "Nothing", None, results=[("got", "out")])])
    manifest = load_model(model_of(main))
    assert run_plan(manifest, "Main")["got"] == ""


def test_a_call_to_an_activity_the_model_lacks_fails_the_load():
    main = activity_of("act_main", "Main", CALLER_KEYS, [call_node("n_call", "lost", "Lost", "act_gone")])
    with pytest.raises(IrError, match="Lost calls activity 'act_gone', which the model does not have"):
        load_model(model_of(main))
