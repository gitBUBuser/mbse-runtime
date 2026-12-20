# SPDX-License-Identifier: Apache-2.0
"""The IR: ir/schema.json, the loader, ValueRefs and the first handlers.

The golden `fixtures/ir/milestone_committer` is the hand-specified exemplar the IDE's IR compiler must produce; the
loader's graph of it (nodes, edges, routes, keys) is asserted here as concrete values.
"""

from __future__ import annotations

import copy
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from mbse_runtime.graph import Control, Node
from mbse_runtime.handlers import HANDLERS, LoadContext, assign
from mbse_runtime.ir import IrError, build, check
from mbse_runtime.ir.load import schema
from mbse_runtime.ir.values import ValueRefError, compile_value, compile_values
from mbse_runtime.keys import Key, table

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "fixtures" / "ir" / "milestone_committer"
GOLDEN_PACKAGE = GOLDEN / "milestone_committer"


def golden_model() -> dict:
    return json.loads((GOLDEN_PACKAGE / "model.json").read_text(encoding="utf-8"))


def stub(node, load):
    """A builder for kinds whose handler is not written yet: the graph is what is checked here."""
    return lambda state: {}


STUBS = {kind: stub for kind in ("agent", "code", "approval", "router", "pass", "assign")}


# --- the schema ------------------------------------------------------------------------------------------------------


def test_the_schema_is_valid_json_schema():
    jsonschema.Draft202012Validator.check_schema(schema())


def test_the_golden_is_valid():
    check(golden_model())


def test_a_wrong_version_says_what_to_do():
    model = golden_model()
    model["ir_version"] = 2
    with pytest.raises(IrError, match=r"IR version 2.*reads version 1.*Export the package again"):
        check(model)


def test_an_invalid_model_names_each_problem_by_its_path():
    model = golden_model()
    del model["activities"][0]["nodes"][0]["code"]
    model["activities"][0]["edges"][0]["guard"] = {"kind": "key"}
    with pytest.raises(IrError) as caught:
        check(model)
    text = str(caught.value)
    assert "2 problem(s)" in text
    assert "$.activities[0].nodes[0]" in text
    assert "$.activities[0].edges[0].guard" in text


def test_every_step_kind_of_the_schema_has_a_node_definition_with_the_envelope():
    defs = schema()["$defs"]
    kinds = {defs[r["$ref"].split("/")[-1]]["properties"]["kind"]["const"] for r in defs["Node"]["oneOf"]}
    assert {
        "fork",
        "join",
        "merge",
        "flow_final",
        "activity_final",
        "router",
        "pass",
        "agent",
        "assign",
        "code",
        "raise",
        "approval",
        "read_resource",
        "call_tool",
        "get_prompt",
        "send_signal",
        "wait",
        "call",
        "team",
        "llm_call",
        "list_tools",
    } == kinds


# --- the loader on the golden ---------------------------------------------------------------------------------------


def forget_package():
    for name in [m for m in sys.modules if m == "milestone_committer" or m.startswith("milestone_committer.")]:
        sys.modules.pop(name, None)


def load_golden(monkeypatch, handlers=None):
    forget_package()
    monkeypatch.syspath_prepend(str(GOLDEN))
    expressions = importlib.import_module("milestone_committer.expressions")
    registry = handlers or STUBS
    manifest = build(
        golden_model(), package="milestone_committer", folder=str(GOLDEN_PACKAGE), expressions=expressions, scripted=True, handlers=registry
    )
    forget_package()
    return manifest


def shape(activity):
    """What the scheduler sees of an activity, without the step functions."""
    nodes = {}
    for n in activity.nodes:
        if isinstance(n, Control):
            nodes[n.name] = ("control", n.kind, n.id, n.title)
        else:
            assert isinstance(n, Node)
            nodes[n.name] = ("step", n.title, n.id, n.kind if n.retry or n.catch else None, n.retry, n.catch)
    return {
        "name": activity.name,
        "nodes": nodes,
        "edges": sorted(set(map(tuple, activity.edges))),
        "routes": sorted(activity.routes),
        "entries": activity.entries,
        "max_steps": activity.max_steps,
        "regions": activity.regions,
        "keys": {k: (v.default, v.reducer, v.window, v.per_run, v.shared) for k, v in activity.keys.items()},
    }


def a_step(title, node_id):
    return ("step", title, node_id, None, None, ())


def test_the_golden_builds_its_graph(monkeypatch):
    manifest = load_golden(monkeypatch)
    (plan,) = manifest.activities
    assert plan.name == "Main" and plan.module == "main" and plan.start is True
    last = ("", "last", 0, True, False)  # default, reducer, window, per run, shared
    assert shape(plan.description()) == {
        "name": "Main",
        "nodes": {
            "get_git_status": a_step("Get git status", "node_000000000003"),
            "read_todo_md": a_step("Read TODO.md", "node_000000000004"),
            "milestone_matcher": a_step("Milestone matcher", "node_000000000005"),
            "open_items": a_step("Open items?", "node_000000000006"),
            "warn_about_open_items": a_step("Warn about open items", "node_000000000007"),
            "commit_writer": a_step("Commit writer", "node_000000000009"),
            "approve_commit": a_step("Approve commit", "node_00000000000a"),
            "approved": a_step("Approved?", "node_approved_q01"),
            "commit_changes": a_step("Commit changes", "node_00000000000b"),
            "end_1": ("control", "flow_final", "node_000000000008", "End 1"),
        },
        "edges": [
            ("approve_commit", "approved"),
            ("approved", "commit_changes"),
            ("approved", "end_1"),
            ("commit_changes", "end_1"),
            ("commit_writer", "approve_commit"),
            ("get_git_status", "read_todo_md"),
            ("milestone_matcher", "open_items"),
            ("open_items", "commit_writer"),
            ("open_items", "warn_about_open_items"),
            ("read_todo_md", "milestone_matcher"),
            ("warn_about_open_items", "end_1"),
        ],
        "routes": ["approved", "open_items"],
        "entries": ("get_git_status",),
        "max_steps": 50,
        "regions": (),
        "keys": {
            "changed_files": ([], *last[1:]),
            "diff_summary": last,
            "repo_root": last,
            "todo_content": last,
            "milestone": last,
            "done_items": ([], *last[1:]),
            "open_items": ([], *last[1:]),
            "warning": last,
            "commit_message": last,
            "approval": last,
            "commit_sha": last,
        },
    }


def test_the_golden_routes_follow_their_guards_else_the_default_edge(monkeypatch):
    routes = load_golden(monkeypatch).activities[0].description().routes
    for state, expected in (
        ({"open_items": ["x"], "approval": "yes"}, ("warn_about_open_items", "commit_changes")),
        ({"open_items": [], "approval": "no"}, ("commit_writer", "end_1")),
        ({"open_items": [], "approval": "yes"}, ("commit_writer", "commit_changes")),
    ):
        assert (routes["open_items"](state), routes["approved"](state)) == expected


def test_the_manifest_derives_what_the_ir_leaves_out(monkeypatch):
    manifest = load_golden(monkeypatch)
    assert manifest.askers == ("node_00000000000a",)  # the approval step
    assert manifest.signal_waits == {}
    assert manifest.llm == {  # by node id; mbse.toml's titles map to the ids through `titles`
        "default_model": "openai/gpt-4o-mini",
        "titles": {
            "node_000000000005": "Milestone matcher",
            "node_000000000007": "Warn about open items",
            "node_000000000009": "Commit writer",
        },
        "agent_models": {
            "node_000000000005": "claude-haiku-5-5",
            "node_000000000007": "claude-haiku-5-5",
            "node_000000000009": "claude-sonnet-5-5",
        },
    }
    assert manifest.offline is not None and manifest.offline.endswith("offline.json")
    assert manifest.plain is False


def test_a_missing_handler_names_the_kind_and_the_step(monkeypatch):
    with pytest.raises(IrError, match=r"no handler for node kind 'agent' \(Milestone matcher\)"):
        load_golden(monkeypatch, handlers={"code": stub, "router": stub})


def test_a_key_read_of_a_key_the_activity_lacks_is_refused_at_load(monkeypatch):
    model = golden_model()
    model["activities"][0]["nodes"][1]["inputs"][0]["value"]["key"] = "nope"
    monkeypatch.syspath_prepend(str(GOLDEN))
    with pytest.raises(IrError, match=r"Read TODO\.md: nope"):
        build(model, package="milestone_committer", folder=str(GOLDEN_PACKAGE), handlers=STUBS)


def test_an_edge_to_an_unknown_node_is_refused(monkeypatch):
    model = golden_model()
    model["activities"][0]["edges"][0]["to"] = "node_gone"
    with pytest.raises(IrError, match="an edge names 'node_gone'"):
        build(model, package="milestone_committer", folder=str(GOLDEN_PACKAGE), handlers=STUBS)


# --- ValueRefs -------------------------------------------------------------------------------------------------------


class Exprs:
    @staticmethod
    def e_1(s):
        return s["a"] + 1


def test_a_key_reads_the_state_and_a_missing_one_fails_unless_optional():
    assert compile_value({"kind": "key", "key": "a"})({"a": 3}) == 3
    with pytest.raises(ValueRefError, match="no key 'b'"):
        compile_value({"kind": "key", "key": "b"}, where="Step: x")({"a": 3})
    assert compile_value({"kind": "key", "key": "b", "optional": True})({}) is None


def test_a_key_path_walks_nested_values():
    state = {"customer": {"emails": ["a@x", "b@x"]}}
    assert compile_value({"kind": "key", "key": "customer", "path": ["emails", 1]})(state) == "b@x"
    assert compile_value({"kind": "key", "key": "customer", "path": ["phone"], "optional": True})(state) is None
    with pytest.raises(ValueRefError, match=r"customer\['phone'\] is missing"):
        compile_value({"kind": "key", "key": "customer", "path": ["phone"]})(state)
    assert compile_value({"kind": "key", "key": "c", "path": ["x"], "optional": True})({"c": None}) is None


def test_a_literal_is_copied_on_every_read():
    value = compile_value({"kind": "lit", "value": {"items": [1]}})
    first = value({})
    first["items"].append(2)
    assert value({}) == {"items": [1]}


def test_an_expression_calls_its_function_and_an_unknown_one_fails_at_compile_time():
    assert compile_value({"kind": "expr", "id": "e_1"}, Exprs)({"a": 1}) == 2
    with pytest.raises(ValueRefError, match=r"expressions\.py has no function e_9"):
        compile_value({"kind": "expr", "id": "e_9"}, Exprs)


def test_values_keep_their_order():
    values = compile_values({"b": {"kind": "lit", "value": 1}, "a": {"kind": "key", "key": "a"}})
    assert list(values({"a": 0})) == ["b", "a"]


# --- assign ----------------------------------------------------------------------------------------------------------


class AssignExprs:
    @staticmethod
    def e_1(s):
        return s.get("rounds") + 1

    @staticmethod
    def e_2(s):
        return s.get("rounds") * 10


def assign_step(lines, keys):
    load = LoadContext(package="p", root=".", model={}, activity={}, keys=table(keys), expressions=AssignExprs)
    return assign.build({"kind": "assign", "title": "Count", "lines": lines}, load)


def test_assign_lines_see_the_lines_above_them_and_write_their_last_values():
    step = assign_step(
        [
            {"key": "rounds", "value": {"kind": "expr", "id": "e_1"}, "text": "rounds = rounds + 1"},
            {"key": "score", "value": {"kind": "expr", "id": "e_2"}, "text": "score = rounds * 10"},
            {"key": "rounds", "value": {"kind": "expr", "id": "e_1"}, "text": "rounds = rounds + 1"},
            {"key": "temp", "value": {"kind": "lit", "value": 1}, "text": "temp = 1"},
        ],
        [Key("rounds", 0), Key("score", 0)],
    )
    state = {"rounds": 1, "score": 0}
    assert step(state) == {"rounds": 3, "score": 20}  # temp is not a key: not written; first-assigned order
    assert state == {"rounds": 1, "score": 0}  # the state is not changed in place


def test_assign_writes_an_append_key_as_one_item():
    step = assign_step([{"key": "log", "value": {"kind": "lit", "value": "x"}, "text": 'log = "x"'}], [Key("log", [], reducer="append")])
    assert step({"log": ["a"]}) == {"log": ["x"]}


def test_the_registry_has_one_builder_per_kind_and_never_a_control_kind():
    assert {"router", "pass", "assign"} <= set(HANDLERS)
    assert not {"fork", "join", "merge", "flow_final", "activity_final"} & set(HANDLERS)


def test_the_golden_round_trips_through_json_unchanged():
    text = (GOLDEN_PACKAGE / "model.json").read_text(encoding="utf-8")
    assert json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n" == text
    assert "\r" not in text
    copy.deepcopy(golden_model())  # plain JSON data


# --- placeholders ----------------------------------------------------------------------------------------------------


def test_placeholders_fill_distinct_tokens_of_known_keys_in_first_appearance_order():
    from mbse_runtime.ir.text import filler, placeholders

    text = "{{b}} and {{ a }} and {{b}} and {{nope}} and {{a}}"
    assert placeholders(text, {"a", "b"}) == [("{{b}}", "b"), ("{{ a }}", "a"), ("{{a}}", "a")]
    fill = filler(text, {"a", "b"})
    assert fill({"a": [1, "x"], "b": None}) == "None and [1, 'x'] and None and {{nope}} and [1, 'x']"
    assert fill({}) == " and  and  and {{nope}} and "  # a missing key is ""
    assert filler("plain", {"a"})({"a": 1}) == "plain"


def test_a_filled_value_holding_a_token_is_never_expanded_again():
    """The one change of the single-pass expansion: a value that holds a token of a LATER key used to be filled again."""
    from mbse_runtime.ir.text import filler

    assert filler("{{a}} {{b}}", {"a", "b"})({"a": "{{b}}", "b": "B"}) == "{{b}} B"
    assert filler("{{a}} {{b}}", {"a", "b"})({"a": "x", "b": "{{a}}"}) == "x {{a}}"


def test_block_references_keep_the_exact_token():
    from mbse_runtime.ir.text import block_references

    assert block_references("max {{ Openclaw Json . max_spawn_depth }}") == [
        ("{{ Openclaw Json . max_spawn_depth }}", "Openclaw Json", "max_spawn_depth")
    ]


def test_a_model_without_activities_loads_and_runs_nothing(monkeypatch):
    import asyncio

    from mbse_runtime.runtime import Runtime

    model = golden_model()
    model["activities"] = []
    model["plain"] = True  # the export marks a model with one or no activity plain
    check(model)
    manifest = build(model, package="milestone_committer", folder=str(GOLDEN_PACKAGE), handlers=STUBS)
    assert manifest.activities == ()
    assert asyncio.run(Runtime().run_program(manifest)) == {}


# --- loop and for_each regions ---------------------------------------------------------------------------------------

LOOPS = HERE / "fixtures" / "ir" / "standard_agent_tools"
LOOPS_PACKAGE = LOOPS / "standard_agent_tools"


def loops_model() -> dict[str, Any]:
    return json.loads((LOOPS_PACKAGE / "model.json").read_text(encoding="utf-8"))


def test_the_loop_fixture_is_valid_and_round_trips_through_json_unchanged():
    text = (LOOPS_PACKAGE / "model.json").read_text(encoding="utf-8")
    assert json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n" == text
    assert "\r" not in text
    check(loops_model())


def test_a_loop_and_a_for_each_region_load_into_the_graph(monkeypatch: pytest.MonkeyPatch):
    from mbse_runtime.graph import Catch, ForEach, Loop

    monkeypatch.syspath_prepend(str(LOOPS))
    expressions = importlib.import_module("standard_agent_tools.expressions")
    try:
        manifest = build(loops_model(), package="standard_agent_tools", folder=str(LOOPS_PACKAGE), expressions=expressions, scripted=True)
    finally:
        for name in [m for m in sys.modules if m == "standard_agent_tools" or m.startswith("standard_agent_tools.")]:
            sys.modules.pop(name, None)
    (plan,) = manifest.activities
    loop, tools = plan.description().regions
    assert (loop.name, loop.id, loop.title, loop.nodes) == (
        "loop",
        "r_loop",
        "Tool loop",
        {"merge_loop", "llm_tools", "has_tool_calls", "call_tool"},
    )
    assert isinstance(loop.loop, Loop) and loop.for_each is None
    assert (loop.loop.head, loop.loop.round_key) == ("merge_loop", "round")
    assert loop.loop.max_rounds({"max_rounds": 4}) == 4  # a key: read when a flow enters
    assert loop.loop.when_rounds_run_out({"when_rounds_run_out": "fail"}) == "fail"
    assert loop.catch == (Catch(types=("rounds-exhausted",), goto="give_up", key="error"),)
    assert (tools.name, tools.nodes, tools.loop, tools.catch) == ("tool_calls", {"call_tool"}, None, ())
    assert isinstance(tools.for_each, ForEach)
    assert tools.for_each == ForEach(items=tools.for_each.items, item_key="call")
    assert tools.for_each.items({"calls": [1, 2]}) == [1, 2]


def test_a_regions_values_are_resolved_like_a_steps(tmp_path: Path):
    from mbse_runtime.ir.load import resolve_values

    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "policy.md").write_text("return_last", encoding="utf-8")
    model = loops_model()
    model["activities"][0]["regions"][0]["loop"]["when_rounds_run_out"] = {"kind": "prompt_file", "path": "prompts/policy.md"}
    resolved = resolve_values(model, str(tmp_path))
    assert resolved["activities"][0]["regions"][0]["loop"]["when_rounds_run_out"] == {"kind": "lit", "value": "return_last"}
    assert model["activities"][0]["regions"][0]["loop"]["when_rounds_run_out"]["kind"] == "prompt_file"  # the caller's model is kept


def test_an_activity_named_like_the_stale_fix_store_of_another_is_refused():
    model = golden_model()
    other = copy.deepcopy(model["activities"][0])
    other["name"] = model["activities"][0]["name"] + "__baselines"
    other["id"] = "act_other"
    model["activities"].append(other)
    with pytest.raises(IrError, match="reserved for the stale-fix guard"):
        build(model, package="milestone_committer", folder=str(GOLDEN_PACKAGE), handlers=STUBS)
