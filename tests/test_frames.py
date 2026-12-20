# SPDX-License-Identifier: Apache-2.0
"""Frames: a call of an activity that acts as one step (`Activity.acts_as_one_step`) is not a nested run.

The fixture (`fixtures/ir/one_step_frame`): `Main` calls the activity `TinyAgent` from its step `n_write` ("Writer"); the
callee's body is a tool loop as steps (list the tools, a loop of a model call and one `call_tool` per call it asked
for, the answer). Each test runs the program in a scripted dry run and pins one row of the behaviour: the events of
the inner steps, who the model calls, tool approvals, errors and requirements are charged to (the acting step), what
the dry run answers with, what hooks.py sees, and what the debugger holds.
"""

from __future__ import annotations

import asyncio
import copy
import importlib
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from core_support import undescribed

from mbse_runtime import Runtime, RuntimeConfig, ide
from mbse_runtime.errors import Stopped
from mbse_runtime.ir.load import IrError, build, check

SOURCE = Path(__file__).resolve().parent / "fixtures" / "ir" / "one_step_frame" / "one_step_frame"
FRAME = {"run_path": "Main#1", "node": "n_write", "path": "Main#1/writer#1"}
LOOP1, LOOP2 = "Main#1/writer#1/loop#1", "Main#1/writer#1/loop#2"

Edit = Callable[[dict[str, Any]], None]


def activity(model: dict[str, Any], name: str) -> dict[str, Any]:
    return next(a for a in model["activities"] if a["name"] == name)


def node(model: dict[str, Any], activity_name: str, node_id: str) -> dict[str, Any]:
    return next(n for n in activity(model, activity_name)["nodes"] if n["id"] == node_id)


def run_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    edit: Edit | None = None,
    offline: dict[str, Any] | None = None,
    toml: str | None = None,
    hooks: str | None = None,
    environ: dict[str, str | None] | None = None,
    configure: Callable[[Runtime], None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The fixture's program (its model edited by `edit`, its dry-run script replaced by `offline`) in a scripted dry run:
    Main's end state and every event."""
    root = tmp_path / "package"
    folder = root / "one_step_frame"
    shutil.copytree(SOURCE, folder, ignore=shutil.ignore_patterns("__pycache__"))
    model = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    if edit is not None:
        edit(model)
    check(model)
    (folder / "model.json").write_text(json.dumps(model), encoding="utf-8")
    if offline is not None:
        (folder / "offline.json").write_text(json.dumps(offline), encoding="utf-8")
    if hooks is not None:
        (folder / "hooks.py").write_text(hooks, encoding="utf-8")  # scripted runs never load hooks.py: the test loads it below
    given = {"MBSE_APPROVAL": "allow always", **(environ or {})}
    env = {key: value for key, value in given.items() if value is not None}  # None leaves the variable unset
    if toml is not None:
        (tmp_path / "mbse.toml").write_text(toml, encoding="utf-8")
        env["MBSE_CONFIG"] = str(tmp_path / "mbse.toml")
    monkeypatch.syspath_prepend(str(root))
    try:
        expressions = importlib.import_module("one_step_frame.expressions")
        manifest = build(model, package="one_step_frame", folder=str(folder), expressions=expressions, scripted=True)
        runtime = Runtime(RuntimeConfig(environ=env, code="scripted"))
        seen: list[dict[str, Any]] = []
        runtime.events.add_sink(seen.append)
        if hooks is not None:
            runtime.hooks.load_file(str(folder / "hooks.py"), "one_step_frame")
        if configure is not None:
            configure(runtime)
        final = asyncio.run(runtime.run_program(manifest))["Main"]
        runtime.events.flush_blocking()  # user sinks run on their own lanes
        return final, seen
    finally:
        for name in [m for m in sys.modules if m == "one_step_frame" or m.startswith("one_step_frame.")]:
            del sys.modules[name]


def inner(seen: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """The events of the inner steps of a frame (not a model call's `llm_usage`, which is the acting step's)."""
    return [e for e in seen if e["type"] == kind and "frame" in e and e["type"] != "llm_usage"]


def at(seen: list[dict[str, Any]], kind: str) -> list[tuple[str, str]]:
    return [(e["node"], e["run_path"]) for e in inner(seen, kind)]


def described(seen: list[dict[str, Any]]) -> list[str]:
    return [problem for event in seen for problem in undescribed(event)]


# --- the shape: a frame is no run, its steps are inner steps of the acting step -----------------------------------------


def test_a_frame_reports_its_steps_as_inner_steps_of_the_calling_step_and_opens_no_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    final, seen = run_frames(tmp_path, monkeypatch)
    assert (final["summary"], final["allowed"]) == ("done", ["lookup q=bees"])
    assert at(seen, "node_started") == [
        ("n_list", "Main#1/writer#1"),
        ("n_llm", LOOP1),
        ("n_tool", f"{LOOP1}/tool_calls[0]"),
        ("n_llm", LOOP2),
        ("n_answer", "Main#1/writer#1"),
    ]  # the router and the merge report nothing
    assert [e["node"] for e in inner(seen, "node_finished")] == ["n_list", "n_llm", "n_tool", "n_llm", "n_answer"]
    assert all(e["frame"] == FRAME and e["activity"] == "TinyAgent" for e in seen if "frame" in e and e["type"] != "llm_usage")
    assert not [e for e in seen if e["type"] in ("run_started", "run_finished", "flow") and e["run_path"].startswith("Main#1/")]
    states = inner(seen, "state")
    assert states[0]["run_path"] == FRAME["path"] and states[0]["seq"] < inner(seen, "node_started")[0]["seq"]
    assert states[0]["snapshot"] and "messages" in states[0]["values"]
    assert all("node" not in state for state in states)
    (second_round,) = [state for state in states if state["run_path"] == LOOP2 and state.get("snapshot")]
    assert second_round["round"] == 2 and len(second_round["values"]["messages"]) > len(states[0]["values"]["messages"])
    assert states[-1]["values"]["answer"] == "done"
    finished = {(e["node"], e["run_path"]): e for e in inner(seen, "node_finished")}
    assert all("next" not in e for e in finished.values())
    assert finished[("n_llm", LOOP1)]["keys"] == ["calls", "messages", "text"] and finished[("n_llm", LOOP1)]["round"] == 1
    tool = finished[("n_tool", f"{LOOP1}/tool_calls[0]")]
    assert (tool["keys"], tool["tool"], tool["approval"], tool["item"]) == (["messages"], "lookup", "always", 0)
    assert finished[("n_answer", "Main#1/writer#1")]["keys"] == ["answer"]
    (outer,) = [e for e in seen if e["type"] == "node_finished" and e["node"] == "n_write"]
    assert (outer["run_path"], outer["keys"], outer["next"], "frame" in outer) == ("Main#1", ["allowed", "summary"], ["n_end"], False)
    assert described(seen) == []


# --- acting-step attribution and isolation ------------------------------------------------------------------------------


def test_a_frames_model_calls_are_charged_to_the_acting_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _, seen = run_frames(tmp_path, monkeypatch)
    usage = [e for e in seen if e["type"] == "llm_usage"]
    assert [(e["node"], e["step"], e["run_path"], e["frame"], e["path"], e["calls"]) for e in usage] == [
        ("n_write", "Writer", "Main#1", FRAME, LOOP1, 1),
        ("n_write", "Writer", "Main#1", FRAME, LOOP2, 2),
    ]
    assert [e["node"] for e in seen if e["type"] == "answered" and e["node"] == "n_llm"] == ["n_llm"]  # one turn, two rounds


def test_a_constant_the_calling_step_gives_loses_to_mbse_toml_and_a_model_from_data_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    toml = '[models.agents]\nWriter = "toml/model"\n'
    _, seen = run_frames(tmp_path / "own", monkeypatch, toml=toml)
    assert {e["model"] for e in seen if e["type"] == "llm_usage"} == {"toml/model"}

    def from_data(model: dict[str, Any]) -> None:
        activity(model, "Main")["keys"].append(
            {"name": "chosen", "default": "data/model", "reducer": "last", "window": 0, "per_run": True, "shared": False}
        )
        node(model, "Main", "n_write")["args"][1]["value"] = {"kind": "key", "key": "chosen"}

    _, seen = run_frames(tmp_path / "data", monkeypatch, toml=toml, edit=from_data)
    assert {e["model"] for e in seen if e["type"] == "llm_usage"} == {"data/model"}
    _, seen = run_frames(tmp_path / "plain", monkeypatch)
    assert {e["model"] for e in seen if e["type"] == "llm_usage"} == {"openai/gpt-4o-mini"}


def test_fallback_models_and_budgets_are_the_acting_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    script = {"llm_calls": {"n_llm": [{"error": {"kind": "timeout", "message": "slow"}}, "done"]}}
    _, seen = run_frames(tmp_path, monkeypatch, offline=script, toml='[models.fallbacks]\nWriter = ["toml/fallback"]\n')
    (usage,) = [e for e in seen if e["type"] == "llm_usage"]
    assert (usage["model"], usage["calls"], usage["step"]) == ("toml/fallback", 1, "Writer")  # one call, however many models

    _, seen = run_frames(tmp_path / "budget", monkeypatch, toml="[budgets]\nllm_calls_per_run = 1\n")  # the second round is one too many
    assert [e["message"] for e in seen if e["type"] == "error"] == ["LLM call budget of 1 per run reached before Writer"]


def test_a_failure_inside_a_frame_names_the_acting_step_and_the_inner_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    final, seen = run_frames(
        tmp_path, monkeypatch, offline={"llm_calls": {"n_llm": [{"error": {"kind": "llm", "message": "no model today"}}]}}
    )
    assert final["summary"] == "failed"
    assert final["error"] == {
        "type": "llm",
        "message": "no model today",
        "step": "Writer",
        "attempts": 1,
        "path": "Main#1/writer#1/loop#1/llm_tools",
    }
    (failed,) = [e for e in inner(seen, "node_finished") if e["error"]]
    assert (failed["node"], failed["error"]) == ("n_llm", "no model today")
    assert described(seen) == []


def test_a_frames_steps_count_against_the_frame_activitys_own_step_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def small(model: dict[str, Any]) -> None:
        activity(model, "TinyAgent")["max_steps"] = 2

    final, _ = run_frames(tmp_path, monkeypatch, edit=small)
    assert final["summary"] == "failed" and "TinyAgent reached its step limit (2 steps" in final["error"]["message"]


def test_a_retry_of_the_acting_step_is_a_new_turn_of_the_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def retry(model: dict[str, Any]) -> None:
        node(model, "Main", "n_write")["retry"] = {"attempts": 2, "interval": 0, "backoff": 1, "on": ["any"]}

    script = {"llm_calls": {"n_llm": [{"error": {"kind": "llm", "message": "boom"}}, "done"]}}
    final, seen = run_frames(tmp_path, monkeypatch, edit=retry, offline=script)
    assert final["summary"] == "done"
    starts = [e["frame"]["path"] for e in inner(seen, "node_started") if e["node"] == "n_list"]
    assert starts == ["Main#1/writer#1", "Main#1/writer#2"]
    (retrying,) = [e for e in seen if e["type"] == "step_retrying"]
    assert (retrying["node"], "frame" in retrying) == ("n_write", False)


def test_a_tool_approval_inside_a_frame_asks_as_the_acting_step_and_allow_always_lands_in_its_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ask = {"text": "", "tool_calls": [{"name": "lookup", "args": {"q": "bees"}}]}
    script = {"llm_calls": {"n_llm": [ask, ask, "done"]}, "answers": {"cap_lookup": ["2 bees"]}}
    final, seen = run_frames(tmp_path, monkeypatch, offline=script)
    (asked,) = [e for e in seen if e["type"] == "approval_requested"]
    assert (asked["key"], asked["node"], asked["name"]) == (["Main#1", "n_write", 1], "n_write", "Writer")
    assert asked["question"] == "Writer wants to call lookup q=bees. Allow once, allow always or deny?"
    assert asked["run_path"] == "Main#1" and "frame" not in asked
    assert [e["approval"] for e in inner(seen, "node_finished") if e["node"] == "n_tool"] == ["always", "remembered"]
    assert final["allowed"] == ["lookup q=bees"]  # the acting step's memory key, once
    (outer,) = [e for e in seen if e["type"] == "node_finished" and e["node"] == "n_write"]
    assert outer["keys"] == ["allowed", "summary"]  # the memory key reaches the acting step's own update


def test_two_parallel_tool_calls_of_a_frame_each_remember_their_allow_always(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def parallel(model: dict[str, Any]) -> None:
        next(r for r in activity(model, "TinyAgent")["regions"] if r["name"] == "tool_calls")["for_each"]["parallel"] = True

    both = {"text": "", "tool_calls": [{"name": "lookup", "args": {"q": "bees"}}, {"name": "lookup", "args": {"q": "ants"}}]}
    script = {"llm_calls": {"n_llm": [both, "done"]}, "answers": {"cap_lookup": ["x"]}}
    final, seen = run_frames(tmp_path, monkeypatch, edit=parallel, offline=script)
    assert sorted(final["allowed"]) == ["lookup q=ants", "lookup q=bees"]
    assert sorted(e["key"][2] for e in seen if e["type"] == "approval_requested") == [1, 2]
    assert sorted(e["item"] for e in inner(seen, "node_started") if e["node"] == "n_tool") == [0, 1]


def test_an_inner_scripts_replies_win_and_the_enclosing_steps_answers_follow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    own = {"llm_calls": {"n_llm": ["done"]}, "answers": {"n_write": ["from the writer"]}}
    final, seen = run_frames(tmp_path / "own", monkeypatch, offline=own)
    assert final["summary"] == "done"  # the model call step's own replies first
    assert [e["node"] for e in seen if e["type"] == "answered"] == ["n_llm"]
    final, seen = run_frames(tmp_path / "outer", monkeypatch, offline={"answers": {"n_write": ["done"]}})
    assert final["summary"] == "done"  # none of its own: the step the frame acts as
    assert [e["node"] for e in seen if e["type"] == "answered"] == ["n_write"]


def test_a_nested_run_without_replies_takes_the_nearest_enclosing_steps_answers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def plain(model: dict[str, Any]) -> None:
        del activity(model, "TinyAgent")["acts_as_one_step"]
        node(model, "Main", "n_write")["requirements"] = []  # an ordinary call has no answer for a requirement to check

    final, seen = run_frames(tmp_path, monkeypatch, edit=plain, offline={"answers": {"n_write": ["done"]}})
    assert final["summary"] == "done"
    assert [e["node"] for e in seen if e["type"] == "answered"] == ["n_write"]
    assert [e["run_path"] for e in seen if e["type"] == "run_started"] == ["Main#1", "Main#1/writer"]  # now an ordinary run


def test_a_requirement_on_the_acting_step_checks_the_frames_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    final, seen = run_frames(tmp_path, monkeypatch, offline={"llm_calls": {"n_llm": ["nope"]}})
    (checked,) = [e for e in seen if e["type"] == "requirement_checked"]
    assert (checked["satisfied"], checked["node"]) == (False, "n_write")
    assert (final["summary"], final["error"]["type"], final["error"]["step"]) == ("failed", "requirement-violated", "Writer")


# --- the places: nesting, regions, turns ---------------------------------------------------------------------------------------


def test_a_frame_inside_a_frame_acts_as_the_same_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def wrap(model: dict[str, Any]) -> None:
        keys = [dict(k) for k in activity(model, "TinyAgent")["keys"] if k["name"] in ("topic", "model")] + [
            {"name": "answer", "default": "", "reducer": "last", "window": 0, "per_run": True, "shared": False}
        ]
        model["activities"].append(
            {
                "id": "act_wrapper",
                "name": "Wrapper",
                "module": "wrapper",
                "description": "",
                "start": False,
                "max_steps": 10,
                "keys": keys,
                "entries": ["n_inner"],
                "nodes": [
                    {
                        "kind": "call",
                        "id": "n_inner",
                        "name": "inner",
                        "title": "Inner",
                        "category": "llm",
                        "guard": True,
                        "activity": "act_tiny",
                        "args": [{"param": p, "value": {"kind": "key", "key": p}} for p in ("topic", "model")],
                        "results": [{"key": "answer", "param": "answer"}],
                        "max_depth": 0,
                        "recursive": False,
                    },
                    {"kind": "flow_final", "id": "n_done", "name": "done", "title": "Done"},
                ],
                "edges": [{"from": "n_inner", "to": "n_done"}],
                "regions": [],
                "triggers": [],
                "acts_as_one_step": True,
                "answer": "answer",
            }
        )
        node(model, "Main", "n_write")["activity"] = "act_wrapper"

    toml = '[models.agents]\nWriter = "toml/model"\n'
    final, seen = run_frames(tmp_path, monkeypatch, edit=wrap, toml=toml)
    assert final["summary"] == "done" and final["allowed"] == ["lookup q=bees"]
    assert ("n_inner", "Main#1/writer#1") in at(seen, "node_started")
    nested = "Main#1/writer#1/inner#1"
    assert ("n_llm", f"{nested}/loop#1") in at(seen, "node_started")
    llm = [e for e in inner(seen, "node_started") if e["node"] == "n_llm"]
    assert {e["frame"]["path"] for e in llm} == {nested}  # the inner frame; both name the same acting step
    assert {e["frame"]["node"] for e in llm} == {"n_write"}
    usage = [e for e in seen if e["type"] == "llm_usage"]
    assert [(e["node"], e["step"], e["path"], e["model"]) for e in usage] == [
        ("n_write", "Writer", f"{nested}/loop#1", "toml/model"),  # the constant of Main's step, handed through Wrapper
        ("n_write", "Writer", f"{nested}/loop#2", "toml/model"),
    ]
    assert [e["key"] for e in seen if e["type"] == "approval_requested"] == [["Main#1", "n_write", 1]]
    wrapped = json.loads((SOURCE / "model.json").read_text(encoding="utf-8"))
    wrap(wrapped)
    monkeypatch.syspath_prepend(str(SOURCE.parent))
    try:
        exprs = importlib.import_module("one_step_frame.expressions")
        assert "n_write" in build(wrapped, package="one_step_frame", folder=str(SOURCE), expressions=exprs, scripted=True).askers
    finally:
        for name in [m for m in sys.modules if m == "one_step_frame" or m.startswith("one_step_frame.")]:
            del sys.modules[name]


@pytest.mark.parametrize("parallel", [False, True])
def test_a_frame_in_a_for_each_item_is_placed_at_the_item_and_counts_its_turns_per_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parallel: bool
):
    def each(model: dict[str, Any]) -> None:
        main = activity(model, "Main")
        main["keys"] += [
            {"name": "topics", "default": ["bees", "ants"], "reducer": "last", "window": 0, "per_run": True, "shared": False},
            {"name": "out", "default": [], "reducer": "last", "window": 0, "per_run": True, "shared": False},
        ]
        main["regions"] = [
            {
                "id": "r_each",
                "name": "each",
                "title": "Each",
                "nodes": ["n_write"],
                "for_each": {
                    "items": {"kind": "key", "key": "topics"},
                    "parallel": parallel,
                    "item_key": "topic",
                    "locals": ["summary"],
                    "results": [{"key": "out", "param": "summary"}],
                },
            }
        ]
        node(model, "Main", "n_write")["catch"] = []

    final, seen = run_frames(tmp_path, monkeypatch, edit=each, offline={"llm_calls": {"n_llm": ["done"]}})
    assert final["out"] == ["done", "done"]
    starts = sorted((e["run_path"], e["frame"]["path"]) for e in inner(seen, "node_started") if e["node"] == "n_llm")
    assert starts == [
        ("Main#1/each[0]/writer#1/loop#1", "Main#1/each[0]/writer#1"),
        ("Main#1/each[1]/writer#1/loop#1", "Main#1/each[1]/writer#1"),
    ]  # the frame starts at the item's place; each place counts its own turns from 1
    assert {e["frame"]["run_path"] for e in inner(seen, "node_started")} == {"Main#1"}
    assert described(seen) == []


# --- tools: the acting step's state and activity tools below call_tool --------------------------------------------------


def with_probe(model: dict[str, Any]) -> None:
    """An activity tool `probe` in the frame's tool list: it returns the shared key `marker` of the state it runs on."""
    activity(model, "Main")["keys"].append(
        {"name": "marker", "default": "acting step", "reducer": "last", "window": 0, "per_run": True, "shared": True}
    )
    model["activities"].append(
        {
            "id": "act_probe",
            "name": "Probe",
            "module": "probe",
            "description": "",
            "start": False,
            "max_steps": 10,
            "keys": [
                {"name": "q", "default": "", "reducer": "last", "window": 0, "per_run": True, "shared": False},
                {"name": "marker", "default": "none", "reducer": "last", "window": 0, "per_run": True, "shared": True},
                {"name": "found", "default": "", "reducer": "last", "window": 0, "per_run": True, "shared": False},
            ],
            "entries": ["n_read"],
            "nodes": [
                {
                    "kind": "assign",
                    "id": "n_read",
                    "name": "read",
                    "title": "Read",
                    "category": "python",
                    "guard": True,
                    "lines": [{"key": "found", "value": {"kind": "key", "key": "marker"}, "text": "found = marker"}],
                },
                {"kind": "flow_final", "id": "n_stop", "name": "stop", "title": "Stop"},
            ],
            "edges": [{"from": "n_read", "to": "n_stop"}],
            "regions": [],
            "triggers": [],
        }
    )
    node(model, "TinyAgent", "n_list")["tools"].append(
        {
            "kind": "activity",
            "name": "probe",
            "activity": "act_probe",
            "description": "Reads the marker.",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
            "inputs": ["q"],
            "outputs": ["found"],
        }
    )


def test_an_activity_tool_in_a_frame_reads_the_acting_steps_state_and_runs_below_its_call_tool_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    probe = {"text": "", "tool_calls": [{"name": "probe", "args": {"q": "x"}}]}
    _, seen = run_frames(tmp_path, monkeypatch, edit=with_probe, offline={"llm_calls": {"n_llm": [probe, "done"]}})
    (tool,) = [e for e in inner(seen, "node_finished") if e["node"] == "n_tool"]
    assert tool["result"] == "acting step"  # the acting step's state (`run_state()`), not the frame body's (which has no marker)
    ran = f"{LOOP1}/tool_calls[0]/call_tool"
    (started,) = [e for e in seen if e["type"] == "run_started"][1:]
    assert (started["run_path"], started["calls"]) == (ran, ["n_write"])  # an ordinary run below the call_tool step
    assert ("n_read", ran) in [(e["node"], e["run_path"]) for e in seen if e["type"] == "node_started"]
    assert described(seen) == []


# --- hooks and the debugger -------------------------------------------------------------------------------------------------


def hooks_source(log: Path, *, inner_steps: bool) -> str:
    return (
        ("INNER_STEPS = True\n" if inner_steps else "")
        + f"LOG = {str(log)!r}\n"
        + """
def note(text):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(text + "\\n")


def on_node_start(run, node):
    note(f"start {node.id} {run.path} frame={run.frame is not None}")


def before_llm(call):
    note(f"llm {call.node} {call.node_id} {call.acting_id} {call.path}")


def before_tool(call):
    note(f"tool {call.node} {call.name} {call.path}")
"""
    )


def test_node_hooks_see_inner_steps_only_when_the_hooks_file_opts_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    plain, opted = tmp_path / "plain.log", tmp_path / "opted.log"
    run_frames(tmp_path / "a", monkeypatch, hooks=hooks_source(plain, inner_steps=False))
    run_frames(tmp_path / "b", monkeypatch, hooks=hooks_source(opted, inner_steps=True))
    outer = ["start n_write Main#1 frame=False"]
    model_and_tool = [
        f"llm Writer n_llm n_write {LOOP1}",
        f"tool Writer lookup {LOOP1}/tool_calls[0]",
        f"llm Writer n_llm n_write {LOOP2}",
    ]
    plain_lines = plain.read_text(encoding="utf-8").splitlines()
    assert [line for line in plain_lines if line.startswith("start")] == outer  # an existing hooks.py sees the outer step only
    assert [line for line in plain_lines if not line.startswith("start")] == model_and_tool  # the acting step's title, the inner path
    opted_starts = [line for line in opted.read_text(encoding="utf-8").splitlines() if line.startswith("start")]
    assert opted_starts[0] == outer[0]
    assert opted_starts.count("start n_llm Main#1/writer#1 frame=True") == 2  # the hook's `run` is the frame
    assert "start n_tool Main#1/writer#1 frame=True" in opted_starts


def test_step_over_holds_outer_step_and_inner_breakpoint_enters_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def step_over(runtime: Runtime) -> None:
        runtime.debug.stepping = True

        def release(event: dict[str, Any]) -> None:
            if event["type"] == "paused":
                ide.command(runtime, "step", {})

        runtime.events.add_sink(release)

    final, seen = run_frames(tmp_path / "over", monkeypatch, configure=step_over)
    assert final["summary"] == "done"
    assert [(e["run_path"], e["node"]) for e in seen if e["type"] == "paused"] == [("Main#1", "n_write")]

    def inner_bp(runtime: Runtime) -> None:
        runtime.debug.stepping = True
        runtime.debug.set_breakpoints(["n_llm"])

        def release(event: dict[str, Any]) -> None:
            if event["type"] == "paused":
                ide.command(runtime, "step", {})

        runtime.events.add_sink(release)

    final, seen = run_frames(tmp_path / "bp", monkeypatch, configure=inner_bp)
    assert final["summary"] == "done"
    paused = [e for e in seen if e["type"] == "paused"]
    assert paused[0]["run_path"] == "Main#1" and paused[0]["node"] == "n_write"
    assert paused[1]["node"] == "n_llm" and paused[1]["reason"] == "breakpoint"
    assert paused[1]["frame"]["node"] == "n_write"
    assert paused[1]["frame"]["path"] == "Main#1/writer#1"
    assert len(inner(seen, "node_started")) == 5


def test_step_into_enters_frame_and_pause_waits_for_outer_step_unless_entered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def step_into(runtime: Runtime) -> None:
        runtime.debug.stepping = True

        def release(event: dict[str, Any]) -> None:
            if event["type"] == "paused":
                ide.command(runtime, "step_into" if event["node"] == "n_write" else "step", {})

        runtime.events.add_sink(release)

    final, seen = run_frames(tmp_path / "into", monkeypatch, configure=step_into)
    assert final["summary"] == "done"
    paused = [e for e in seen if e["type"] == "paused"]
    assert [(e["run_path"], e["node"], e["reason"]) for e in paused[:2]] == [
        ("Main#1", "n_write", "step"),
        ("Main#1/writer#1", "n_list", "step"),
    ]
    assert paused[1]["frame"]["path"] == "Main#1/writer#1"

    def pause_mid_frame(runtime: Runtime) -> None:
        def on_event(event: dict[str, Any]) -> None:
            if event["type"] == "node_started" and event.get("node") == "n_list":
                ide.command(runtime, "pause", {})
            elif event["type"] == "paused":
                ide.command(runtime, "resume", {})

        runtime.events.add_sink(on_event)

    final, seen = run_frames(tmp_path / "pause", monkeypatch, configure=pause_mid_frame)
    assert final["summary"] == "done"
    assert not any(e["type"] == "paused" for e in seen)  # no outer step follows n_write in Main


def test_pause_mid_frame_stops_at_following_outer_step_and_inside_entered_frame_holds_next_inner_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def pause_mid_frame(runtime: Runtime) -> None:
        def on_event(event: dict[str, Any]) -> None:
            if event["type"] == "node_started" and event.get("node") == "n_list":
                ide.command(runtime, "pause", {})
            elif event["type"] == "paused":
                ide.command(runtime, "resume", {})

        runtime.events.add_sink(on_event)

    def add_outer_after(model: dict[str, Any]) -> None:
        main = activity(model, "Main")
        main["nodes"].append({"kind": "pass", "id": "n_after", "name": "after", "title": "After", "category": "python", "guard": True})
        for edge in main["edges"]:
            if edge["from"] == "n_write" and edge["to"] == "n_end":
                edge["to"] = "n_after"
        main["edges"].append({"from": "n_after", "to": "n_end"})

    final, seen = run_frames(tmp_path / "pause_outer", monkeypatch, edit=add_outer_after, configure=pause_mid_frame)
    assert final["summary"] == "done"
    assert [(e["run_path"], e["node"], e["reason"]) for e in seen if e["type"] == "paused"] == [("Main#1", "n_after", "step")]

    def pause_inside_entered_frame(runtime: Runtime) -> None:
        runtime.debug.stepping = True

        def on_event(event: dict[str, Any]) -> None:
            if event["type"] == "paused" and event["node"] == "n_write":
                ide.command(runtime, "step_into", {})
            elif event["type"] == "node_started" and event["node"] == "n_list":
                ide.command(runtime, "pause", {})
            elif event["type"] == "paused":
                ide.command(runtime, "step", {})

        runtime.events.add_sink(on_event)

    final, seen = run_frames(tmp_path / "pause_entered", monkeypatch, configure=pause_inside_entered_frame)
    assert final["summary"] == "done"
    inner_paused = [(e["run_path"], e.get("path", e["run_path"]), e["node"]) for e in seen if e["type"] == "paused" and "frame" in e]
    assert inner_paused[:2] == [
        ("Main#1/writer#1", "Main#1/writer#1", "n_list"),
        ("Main#1/writer#1", "Main#1/writer#1/loop#1", "n_llm"),
    ]


def test_pace_waits_at_the_acting_step_and_not_at_each_inner_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    waits: list[float] = []

    def paced(runtime: Runtime) -> None:
        runtime.debug.pace = 0.001
        original = asyncio.sleep

        async def sleep(delay: float, *args: Any) -> Any:
            if delay == 0.001:
                waits.append(delay)
            return await original(delay, *args)

        monkeypatch.setattr(asyncio, "sleep", sleep)

    run_frames(tmp_path, monkeypatch, configure=paced)
    assert len(waits) == 1


def test_a_frame_with_a_wrong_answer_key_or_an_agent_step_is_refused_when_the_model_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def wrong_answer(model: dict[str, Any]) -> None:
        activity(model, "TinyAgent")["answer"] = "nothing"

    with pytest.raises(IrError, match="TinyAgent: answer names 'nothing', which is not a key of the activity"):
        run_frames(tmp_path, monkeypatch, edit=wrong_answer)
    model = json.loads((SOURCE / "model.json").read_text(encoding="utf-8"))
    node(model, "Main", "n_write")["requirements"] = []
    activity(model, "TinyAgent")["nodes"][1] = copy.deepcopy(
        {"kind": "agent", "id": "n_a", "name": "a", "title": "A", "category": "llm", "guard": True}
    )
    with pytest.raises(IrError, match="not supported inside an activity that acts as one step yet"):
        build(model, package="one_step_frame", folder=str(SOURCE), scripted=True)


# --- Stop and a team worker's call ----------------------------------------------------------------------------------


def test_stop_ends_a_run_that_waits_inside_a_frame_and_leaves_no_task_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The tool gate of an inner step asks and nobody answers: the run waits inside the frame until the IDE stops it."""
    seen: list[dict[str, Any]] = []
    runtimes: list[Runtime] = []

    def stopping(runtime: Runtime) -> None:
        runtimes.append(runtime)
        runtime.events.add_sink(seen.append)

        def stop(event: dict[str, Any]) -> None:
            if event["type"] == "approval_requested":
                ide.command(runtime, "stop", {})

        runtime.events.add_sink(stop)

    ask = {"text": "", "tool_calls": [{"name": "lookup", "args": {"q": "bees"}}]}
    script = {"llm_calls": {"n_llm": [ask, "done"]}, "answers": {"cap_lookup": ["2 bees"]}}
    with pytest.raises(Stopped) as stopped:
        run_frames(tmp_path, monkeypatch, offline=script, environ={"MBSE_APPROVAL": None}, configure=stopping)
    assert stopped.value.reason == "stop"
    assert [e["type"] for e in seen if e["type"] in ("approval_requested", "stopped")] == ["approval_requested", "stopped"]
    assert not [e for e in seen if e["type"] == "node_finished" and e["node"] == "n_write"]  # the acting step never finished
    (runtime,) = runtimes
    assert not runtime.approvals.waiting()  # the question was withdrawn, nothing waits for an answer any more


def test_a_team_workers_call_to_a_frame_activity_acts_as_the_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def team(model: dict[str, Any]) -> None:
        main = activity(model, "Main")
        call = node(model, "Main", "n_write")
        worker = {k: v for k, v in call.items() if k not in ("category", "guard", "requirements", "catch")}
        worker.update(id="w_write", name="w", title="W", output="answer")
        lead = {
            "instructions": None,
            "instructions_from": None,
            "persona": {"role": "", "goal": "", "backstory": ""},
            "model": None,
            "model_from": None,
            "fallbacks": None,
            "context": [{"kind": "persona", "role": "system"}, {"kind": "instructions", "role": "system"}],
            "tools": [],
            "mcp_servers": [],
            "output": {"mode": "plain", "key": "summary"},
        }
        call.clear()
        call.update(
            kind="team", id="n_write", name="writer", title="Writer", category="llm", guard=True, process="sequential",
            lead=lead, workers=[worker], max_rounds=None, max_steps=20, pins=False, tool_run=False,
        )  # fmt: skip
        assert main["entries"] == ["n_write"]

    _, seen = run_frames(tmp_path, monkeypatch, edit=team)
    started = inner(seen, "node_started")
    assert started and {e["frame"]["node"] for e in started} == {"w_write"}  # the worker is the acting step
    assert {e["frame"]["path"] for e in started} == {"Main#1/w#1"}
    usage = [e for e in seen if e["type"] == "llm_usage" and e.get("frame")]
    assert usage and {e["node"] for e in usage} == {"w_write"}
    assert described(seen) == []
