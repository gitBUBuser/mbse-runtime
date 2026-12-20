# SPDX-License-Identifier: Apache-2.0
"""«code» and «raise» steps, the code provider, requirements in the pipeline, loading a package.

Hand-written IR fragments check each handler; the golden `fixtures/ir/milestone_committer` runs its own steps/ code.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import sys
import textwrap
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from core_support import activity, keys, run
from ir_support import capability, envelope, run_module, tiny_model, write_package

from mbse_runtime import Runtime, RuntimeConfig, cli, context, failures, offline, pipeline, usercode
from mbse_runtime.errors import CodeRejected, RequirementViolation
from mbse_runtime.graph import Catch, Node, RequirementCheck, Retry
from mbse_runtime.handlers import HANDLERS, LoadContext
from mbse_runtime.handlers.capability import capability_tool
from mbse_runtime.ir import IrError, check
from mbse_runtime.ir.code import LiveCode, ScriptedCode
from mbse_runtime.ir.load import schema as ir_schema
from mbse_runtime.keys import Key, table
from mbse_runtime.program import Manifest
from mbse_runtime.toolspec import ToolSpec

ir_load = importlib.import_module("mbse_runtime.ir.load")

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "fixtures" / "ir" / "milestone_committer"


# --- helpers ---------------------------------------------------------------------------------------------------------


class Functions:
    """A code provider of plain functions by name."""

    def __init__(self, **functions: Any) -> None:
        self.functions = functions

    def function(self, ref: dict[str, str]) -> Any:
        return self.functions[ref["function"]]


def step_of(node: dict[str, Any], functions: Any = None, key_table: Any = None, other_keys: tuple[str, ...] = ()) -> Any:
    """The step function the handler builds for an IR node."""
    key_table = key_table if key_table is not None else keys()
    model = {"activities": [{"keys": [{"name": name} for name in (*key_table, *other_keys)]}]}
    context_ = LoadContext(package="p", root="", model=model, activity={}, keys=key_table, code=functions or Functions())
    return HANDLERS[node["kind"]](node, context_)


def code_node(form: str = "pins", **fields: Any) -> dict[str, Any]:
    base = {"code": {"module": "steps.f", "function": "f"}, "form": form, "inputs": [], "outputs": [], "source": "return 1"}
    return envelope("code", name="f", title="The step", **{**base, **fields})


def bind(name: str, key: str) -> dict[str, Any]:
    return {"name": name, "value": {"kind": "key", "key": key}}


def purge(package: str) -> None:
    for name in [m for m in sys.modules if m == package or m.startswith(package + ".")]:
        del sys.modules[name]


# --- «code», pins ----------------------------------------------------------------------------------------------------


def test_a_pinned_code_step_calls_its_function_with_its_inputs_and_writes_its_pins():
    seen = {}

    def f(a, b):
        seen.update(a=a, b=b)
        return 7

    node = code_node(inputs=[bind("a", "x"), {"name": "b", "value": {"kind": "lit", "value": "k"}}], outputs=[{"pin": "r", "key": "y"}])
    assert step_of(node, Functions(f=f))({"x": 3, "y": 0}) == {"y": 7}
    assert seen == {"a": 3, "b": "k"}


def test_several_pins_return_a_dict_a_missing_pin_is_reported_and_a_plain_value_is_refused(capsys):
    node = code_node(outputs=[{"pin": "p", "key": "x"}, {"pin": "q", "key": "y"}])
    assert step_of(node, Functions(f=lambda: {"p": 1}))({}) == {"x": 1}
    assert capsys.readouterr().err == "[The step] did not return: q\n"
    with pytest.raises(TypeError, match=r"The step has 2 outputs \(p, q\) and must return a dict of them, not int"):
        step_of(node, Functions(f=lambda: 5))({})
    assert step_of(node, Functions(f=lambda: None))({}) == {}


def test_one_pin_takes_any_value_even_a_dict_and_a_step_without_outputs_writes_nothing():
    one = code_node(outputs=[{"pin": "p", "key": "seen"}])
    assert step_of(one, Functions(f=lambda: {"a": 1}))({}) == {"seen": {"a": 1}}
    none = code_node()
    assert step_of(none, Functions(f=lambda: {"x": 1}))({}) == {}


def test_an_append_key_gets_one_item_and_a_key_no_activity_has_is_dropped_with_a_warning(caplog):
    node = code_node(outputs=[{"pin": "p", "key": "log"}])
    assert step_of(node, Functions(f=lambda: "line"))({}) == {"log": ["line"]}
    state_form = code_node("state")
    with caplog.at_level(logging.WARNING, logger="mbse_runtime.model"):
        update = step_of(state_form, Functions(f=lambda state: {"x": 1, "zzz": 2, "aaa": 3}))({"x": 0})
    assert update == {"x": 1}
    assert [r.getMessage() for r in caplog.records] == ["[The step] ignored keys that are not in the state: aaa, zzz"]


def test_a_key_of_another_activity_passes_the_step_and_is_dropped_later():
    node = code_node("state")
    step = step_of(node, Functions(f=lambda state: {"elsewhere": 1}), other_keys=("elsewhere",))
    assert step({}) == {"elsewhere": 1}


# --- «code», state ---------------------------------------------------------------------------------------------------


def test_a_state_form_step_gets_a_copy_of_the_state_and_returns_keys():
    def f(state):
        state["x"] = 99  # a copy: the flow's own state is not changed
        return {"y": state["x"] + 1}

    original = {"x": 1}
    assert step_of(code_node("state"), Functions(f=f))(original) == {"y": 100}
    assert original == {"x": 1}


def test_a_state_form_step_returning_a_non_dict_fails_and_none_changes_nothing():
    with pytest.raises(TypeError, match="The step must return a dict of state keys, not list"):
        step_of(code_node("state"), Functions(f=lambda state: [1]))({})
    assert step_of(code_node("state"), Functions(f=lambda state: None))({}) == {}


def test_a_failure_of_the_code_carries_its_code_inputs_and_traceback_into_the_error_dict():
    def f(a):
        raise ValueError("boom " + str(a))

    node = code_node(inputs=[bind("a", "x")], source="raise ValueError('boom')")
    with pytest.raises(ValueError) as caught:
        step_of(node, Functions(f=f))({"x": 5})
    info = failures.error_info(caught.value, "python", "The step")
    assert info["code"] == "raise ValueError('boom')" and info["inputs"] == {"a": 5}
    assert info["message"] == "boom 5" and "ValueError: boom 5" in info["traceback"]


def test_a_code_step_failure_in_a_state_form_step_has_no_inputs():
    with pytest.raises(KeyError) as caught:
        step_of(code_node("state", source="return state['k']"), Functions(f=lambda state: state["k"]))({})
    assert failures.error_info(caught.value, "python", "S")["inputs"] == {}


def test_pins_to_keys_no_activity_has_are_dropped_with_a_warning(capsys, caplog):
    node = code_node(outputs=[{"pin": "a", "key": "gone"}, {"pin": "b", "key": "x"}, {"pin": "c", "key": "log"}])
    with caplog.at_level(logging.WARNING, logger="mbse_runtime.model"):
        update = step_of(node, Functions(f=lambda: {"a": 1, "b": 2, "zzz": 3}))({})
    assert update == {"x": 2}  # an extra field of the dict is no pin: not written
    assert capsys.readouterr().err == "[The step] did not return: c\n"
    assert [r.getMessage() for r in caplog.records] == ["[The step] ignored keys that are not in the state: gone"]


# --- «code», the golden's own code ------------------------------------------------------------------------------------


def test_the_golden_committers_read_todo_step_runs_its_steps_module(monkeypatch, tmp_path):
    """Live code: the step calls `steps/read_todo_md.py` of the golden package with `repo_root` and writes its pin."""
    purge("milestone_committer")
    monkeypatch.syspath_prepend(str(GOLDEN))
    model = json.loads((GOLDEN / "milestone_committer" / "model.json").read_text(encoding="utf-8"))
    main = model["activities"][0]
    node = next(n for n in main["nodes"] if n["name"] == "read_todo_md")
    key_table = table(Key(k["name"], k["default"], reducer=k["reducer"]) for k in main["keys"])
    try:
        step = step_of(node, LiveCode("milestone_committer"), key_table)
        for text in ("## Next: Milestone Two\n- [ ] item", None):
            folder = tmp_path / ("with" if text else "without")
            folder.mkdir()
            if text:
                (folder / "TODO.md").write_text(text, encoding="utf-8")
            state = {k: key.default for k, key in key_table.items()} | {"repo_root": str(folder)}
            assert step(state) == {"todo_content": text or ""}
    finally:
        purge("milestone_committer")


# --- code from data: the patch gate ----------------------------------------------------------------------------------


PATCH = {"signature": "def f(a: int) -> int:", "pins": ["a"], "examples": [{"inputs": {"a": 2}, "expected": 4}]}


def patched(text: Any, **override: Any) -> Any:
    node = code_node(
        inputs=[bind("a", "x")],
        outputs=[{"pin": "r", "key": "y"}],
        source="return a",
        patch={**PATCH, "value": {"kind": "key", "key": "seen"}, **override},
    )
    return step_of(node, Functions(f=lambda a: -1)), text


def run_patch(text: Any, **override: Any) -> Any:
    step, text = patched(text, **override)
    return step({"x": 5, "seen": text})


def test_a_patch_that_passes_the_gate_runs_in_another_process_instead_of_the_steps_own_code():
    assert run_patch("return a * 2") == {"y": 10}
    assert run_patch("```python\ndef f(a):\n    return a + 100\n```", examples=[]) == {"y": 105}


def test_a_step_without_a_patch_text_or_with_its_own_code_as_the_patch_runs_its_own_function():
    assert run_patch(None) == {"y": -1}
    assert run_patch("  \n ") == {"y": -1}
    assert run_patch("return a") == {"y": -1}  # equal to the step's own code


@pytest.mark.parametrize(
    "text, message",
    [
        ("return (", "patched code rejected: syntax error:"),
        ("def f(b):\n    return b", "patched code rejected: the patched function takes (b), the step's inputs are (a)"),
        ("return a + 1", "patched code rejected: test case 1 failed: expected 4, got 3"),
        ("return 1 / 0", "patched code rejected: test case 1 raised ZeroDivisionError: division by zero"),
    ],
)
def test_a_patch_the_gate_refuses_fails_the_step_with_a_reason(text, message):
    with pytest.raises(CodeRejected) as caught:
        run_patch(text)
    assert str(caught.value).startswith(message)
    assert failures.error_info(caught.value, "python", "The step")["code"] == text


def test_patched_code_that_fails_or_runs_too_long_fails_the_step():
    with pytest.raises(ValueError, match="no way") as caught:
        run_patch("raise ValueError('no way')", examples=[])
    assert "ValueError: no way" in caught.value.mbse_traceback
    rt = context.runtime()
    rt_config = RuntimeConfig(environ={"MBSE_CODE_TIMEOUT": "0.5"})
    with Runtime(rt_config).activate(), pytest.raises(TimeoutError, match=r"ran longer than 0\.5 s"):
        run_patch("import time\ntime.sleep(5)\nreturn 1", examples=[])
    assert context.runtime() is rt


def test_in_the_dry_run_a_patch_is_checked_but_never_run():
    node = code_node(
        inputs=[bind("a", "x")],
        outputs=[{"pin": "r", "key": "y"}],
        source="return a",
        patch={**PATCH, "value": {"kind": "key", "key": "seen"}},
    )
    marker = Path(__file__).with_name("never-written")
    ran = []
    step = step_of(node, Functions(f=lambda a: ran.append(a) or "answer"))
    with Runtime(RuntimeConfig(environ={}, code="scripted")).activate():
        assert step({"x": 5, "seen": f"open({str(marker)!r}, 'w')\nreturn a * 2"}) == {"y": "answer"}  # the stub answers
        with pytest.raises(CodeRejected, match="syntax error"):
            step({"x": 5, "seen": "return ("})
    assert ran == [5] and not marker.exists()


# --- a tool whose body is a «code» step: its failure, its code from data (the tool-repair loop) ---------------------


class Tools:
    """A code provider whose tools call plain functions by capability name."""

    def __init__(self, **functions: Any) -> None:
        self.functions = functions

    def tool(self, capability: dict[str, Any]) -> ToolSpec:
        function = self.functions[capability["name"]]

        async def run(args: dict[str, Any]) -> Any:
            return function(**args)

        return ToolSpec(capability["name"], "", {"type": "object", "properties": {}}, run)


def body_tool(provider: Any, patch: bool = True, **override: Any) -> ToolSpec:
    """The capability `f(a)` whose body is a pinned «code» step (`return a`), with its code from the key `seen`."""
    capability = {"id": "cap_f", "kind": "tool", "name": "f", "code": {"module": "capabilities.f", "function": "f"}, "source": "return a"}
    if patch:
        capability["patch"] = {**PATCH, "value": {"kind": "key", "key": "seen"}, **override}
    jsonschema.Draft202012Validator({"$ref": "#/$defs/Capability", "$defs": ir_schema()["$defs"]}).validate(capability)
    load = LoadContext(package="p", root="", model={"capabilities": [capability]}, activity={}, keys=keys(), code=provider)
    return capability_tool(capability, load)


def call_tool(spec: ToolSpec, args: dict[str, Any], state: dict[str, Any]) -> Any:
    """The tool called by an agent's step, which was given `state` (`run_state()`)."""
    token = context.NODE.set(context.NodeInfo(name="agent", title="Agent", id="agent", state=state))
    try:
        return asyncio.run(spec.ainvoke(args))
    finally:
        context.NODE.reset(token)


def test_a_tool_body_takes_its_code_from_the_runs_data_through_the_same_gate_as_a_step():
    spec = body_tool(Tools(f=lambda a: -1))
    assert call_tool(spec, {"a": 5}, {"seen": "return a * 2"}) == 10  # passed the gate, ran in another process
    assert call_tool(spec, {"a": 5}, {"seen": ""}) == -1  # no code in the data: the tool's own function
    assert call_tool(spec, {"a": 5}, {"seen": "return a"}) == -1  # its own code
    assert call_tool(body_tool(Tools(f=lambda a: -1), patch=False), {"a": 5}, {"seen": "return a * 2"}) == -1
    with pytest.raises(CodeRejected, match="test case 1 failed: expected 4, got 3") as caught:
        call_tool(spec, {"a": 5}, {"seen": "return a + 1"})
    assert failures.error_info(caught.value, "tool", "Agent")["code"] == "return a + 1"


def test_a_failing_tool_body_carries_its_code_and_inputs():
    def f(a: Any) -> Any:
        return float(a)

    with pytest.raises(ValueError) as caught:
        call_tool(body_tool(Tools(f=f)), {"a": "€1"}, {"seen": None})
    info = failures.error_info(caught.value, "tool", "Assistant")
    assert (info["code"], info["inputs"]) == ("return a", {"a": "€1"})
    assert info["traceback"].endswith("ValueError: could not convert string to float: '€1'")
    with pytest.raises(ValueError, match="no way") as caught:
        call_tool(body_tool(Tools(f=f), examples=[]), {"a": 1}, {"seen": "raise ValueError('no way')"})
    assert (caught.value.mbse_code, caught.value.mbse_inputs) == ("raise ValueError('no way')", {"a": 1})


def test_in_the_dry_run_a_tool_bodys_patch_is_checked_but_never_run_and_a_scripted_failure_carries_its_code():
    rt = Runtime(RuntimeConfig(environ={}, code="scripted"))
    rt.offline.configure(offline.OfflineData.of({"answers": {"body": ["!error: ValueError: bad amount", "1.5"]}}))
    marker = Path(__file__).with_name("never-written")

    class Scripted:
        def tool(self, capability: dict[str, Any]) -> ToolSpec:
            return ScriptedCode("p").tool({**capability, "answers": "body"})

    spec = body_tool(Scripted())
    with rt.activate():
        with pytest.raises(ValueError) as caught:
            call_tool(spec, {"a": "€1"}, {"seen": None})
        info = failures.error_info(caught.value, "tool", "Assistant")
        assert (info["code"], info["inputs"]) == ("return a", {"a": "€1"})
        assert info["traceback"].endswith("ValueError: bad amount")
        assert call_tool(spec, {"a": "1.5"}, {"seen": f"open({str(marker)!r}, 'w')\nreturn a * 2"}) == 1.5  # the answer
        with pytest.raises(CodeRejected, match="syntax error"):
            call_tool(spec, {"a": "1.5"}, {"seen": "return ("})
    assert not marker.exists()
    assert "code" not in failures.error_info(ValueError("x"), "tool", "Assistant")


# --- «raise» ---------------------------------------------------------------------------------------------------------


def raising(value: Any, error_type: str = "") -> Exception:
    node = envelope("raise", name="r", title="Give up", value=value, error_type=error_type)
    with pytest.raises(Exception) as caught:
        step_of(node)({"x": 1, "seen": {"type": "tool", "message": "disk", "step": "Writer"}, "error": "plain text", "y": 0})
    return caught.value


def test_a_raise_step_fails_with_its_value_as_the_message():
    error = raising({"kind": "key", "key": "error"})
    assert isinstance(error, usercode.RaisedError) and str(error) == "plain text"
    assert (error.mbse_type, error.mbse_step) == ("python", "Give up")
    assert str(raising({"kind": "lit", "value": None})) == "raised"


def test_a_raise_step_keeps_the_type_message_and_step_of_an_error_dict():
    error = raising({"kind": "key", "key": "seen"})
    assert (str(error), error.mbse_type, error.mbse_step) == ("disk", "tool", "Writer")


def test_a_raise_step_with_an_exception_class_keeps_the_category_of_its_error_dict():
    error = raising({"kind": "key", "key": "seen"}, "ValueError")
    assert isinstance(error, usercode.RaisedError)
    tagged = vars(error)
    assert (type(error).__name__, tagged["mbse_type"], tagged["mbse_step"], str(error)) == ("ValueError", "tool", "Writer", "disk")


@pytest.mark.parametrize(
    "error_type, category, name",
    [
        ("llm", "llm", "RaisedError"),
        ("any", "python", "RaisedError"),
        ("ValueError", "python", "ValueError"),
        ("my.pkg.QuotaError", "python", "QuotaError"),
        ("routing", "routing", "RaisedError"),
    ],
)
def test_a_raise_steps_type_names_a_category_or_an_exception_class(error_type, category, name):
    error = raising({"kind": "lit", "value": "x"}, error_type)
    assert (error.mbse_type, type(error).__name__) == (category, name)
    assert isinstance(error, usercode.RaisedError)
    assert failures.catches(error, "python", (error_type.rsplit(".", 1)[-1],) if name != "RaisedError" else ("any",))


def test_a_raise_step_is_caught_by_a_clause_naming_its_class_and_its_error_dict_says_who():
    node = envelope("raise", name="boom", title="Boom", value={"kind": "lit", "value": "bad"}, error_type="QuotaError")
    act = activity(
        [Node("boom", step_of(node), title="Boom", catch=(Catch(("QuotaError",), "h"),), guard=False), _writes("h")],
        entries=("boom",),
    )
    out = run(act)
    assert out["error"] == {"type": "python", "message": "bad", "step": "Boom", "attempts": 1} and out["log"] == ["h"]


def _writes(name: str) -> Node:
    return Node(name, lambda state: {"log": [name]})


# --- the code provider -----------------------------------------------------------------------------------------------


def test_the_scripted_provider_never_imports_user_code_and_answers_from_the_dry_run_answers(tmp_path, monkeypatch):
    package = tmp_path / "scripted_pkg" / "steps"
    package.mkdir(parents=True)
    (tmp_path / "scripted_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "f.py").write_text("raise RuntimeError('imported')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    provider = ScriptedCode("scripted_pkg")
    function = provider.function({"module": "steps.f", "function": "f"})
    data = offline.OfflineData.of(
        {
            "answers": {"id_f": ["5"], "tool_id": ["3 hits"], "res_id": ["notes"]},
            "steps": {"id_f": {"outputs": [["r", 0, False]]}},
        }
    )
    rt = Runtime(RuntimeConfig(environ={}, code="scripted"))
    rt.offline.configure(data)
    tool = provider.tool(
        {
            "id": "tool_id",
            "kind": "tool",
            "name": "search",
            "code": {"module": "capabilities.s", "function": "s"},
            "description": "Searches.",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        }
    )
    stub_tool = provider.tool({"id": "none", "kind": "tool", "name": "ping", "code": {"module": "capabilities.p", "function": "p"}})
    resource = provider.resource(
        {
            "id": "res_id",
            "kind": "resource",
            "name": "notes",
            "uri": "notes://{topic}",
            "code": {"module": "capabilities.n", "function": "notes"},
        }
    )
    stub_resource = provider.resource(
        {
            "id": "none",
            "kind": "resource",
            "name": "notes",
            "uri": "notes://{topic}",
            "code": {"module": "capabilities.n", "function": "notes"},
        }
    )
    prompt = provider.prompt({"id": "none", "kind": "prompt", "name": "review", "code": {"module": "capabilities.r", "function": "review"}})
    with rt.activate():
        token = context.NODE.set(context.NodeInfo(name="f", title="F", id="id_f", state={}))
        try:
            assert function(a=1) == 5
        finally:
            context.NODE.reset(token)
        assert (tool.name, tool.description, tool.parameters["properties"]) == ("search", "Searches.", {"q": {"type": "string"}})
        assert asyncio.run(tool.ainvoke({"q": "x"})) == 3 or asyncio.run(tool.ainvoke({"q": "x"})) == "3 hits"
        assert asyncio.run(stub_tool.ainvoke({})) == "[call ping]"
        assert resource(topic="bees") == "notes"
        assert stub_resource(topic="bees") == "[read notes://bees]"
        assert prompt(focus="speed") == "[prompt review(focus = speed)]"
    assert not any(name.startswith("scripted_pkg.steps") for name in sys.modules)


def test_the_live_provider_makes_a_tool_of_a_decorated_or_plain_function_with_the_irs_name_and_parameters(tmp_path, monkeypatch):
    package = tmp_path / "live_pkg"
    (package / "capabilities").mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "capabilities" / "__init__.py").write_text("", encoding="utf-8")
    (package / "capabilities" / "decorated.py").write_text(
        textwrap.dedent('''
        from mbse_runtime.tools import tool

        @tool
        def lookup(query: str) -> str:
            """Looks it up."""
            return "found " + query
        '''),
        encoding="utf-8",
    )
    (package / "capabilities" / "plain.py").write_text(
        "def count(text: str, times: int = 1) -> int:\n    return len(text) * times\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    provider = LiveCode("live_pkg")
    schema = {"type": "object", "properties": {"query": {"type": "string", "description": "from the IR"}}, "required": ["query"]}
    decorated = provider.tool(
        {
            "id": "t1",
            "kind": "tool",
            "name": "lookup_tool",
            "parameters": schema,
            "code": {"module": "capabilities.decorated", "function": "lookup"},
        }
    )
    plain = provider.tool(
        {
            "id": "t2",
            "kind": "tool",
            "name": "count",
            "description": "Counts.",
            "code": {"module": "capabilities.plain", "function": "count"},
        }
    )
    try:
        assert (decorated.name, decorated.description, decorated.parameters) == ("lookup_tool", "Looks it up.", schema)
        assert asyncio.run(decorated.ainvoke({"query": "x"})) == "found x"
        assert (plain.name, plain.description, plain.parameters["required"]) == ("count", "Counts.", ["text"])
        assert asyncio.run(plain.ainvoke({"text": "ab", "times": 3})) == 6
        assert provider.resource({"code": {"module": "capabilities.plain", "function": "count"}})("abc") == 3
    finally:
        purge("live_pkg")


# --- requirements in the pipeline ------------------------------------------------------------------------------------


def checked(rule: Any, *, strict: bool = False, requirement_id: str = "R1") -> RequirementCheck:
    return RequirementCheck(requirement_id, "must hold", rule, strict)


def requirement_run(node: Node, state: dict[str, Any] | None = None) -> dict[str, Any]:
    return run(activity([node], entries=(node.name,)), state)


def stepping(update: dict[str, Any] | None = None, output: Any = "unset") -> Any:
    def fn(state: dict[str, Any]) -> dict[str, Any]:
        if output != "unset":
            pipeline.set_output(output)
        return {"log": ["a"], **(update or {})}

    return fn


def test_a_satisfied_requirement_lets_the_step_commit_and_is_reported(capsys):
    node = Node("a", stepping({"x": 5}), requirements=(checked(lambda s: s["x"] == 5),))
    assert requirement_run(node, {"x": 0})["x"] == 5
    assert capsys.readouterr().err == "[R1] VERIFIED: must hold\n" and context.runtime().requirements.results == {"R1": True}


def test_the_rule_sees_the_state_the_steps_writes_and_its_output():
    scopes = []
    node = Node("a", stepping({"x": 5}, output="answer"), requirements=(checked(lambda s: scopes.append(dict(s)) or True),))
    requirement_run(node, {"x": 1, "y": 2})
    assert scopes[0]["x"] == 5 and scopes[0]["y"] == 2 and scopes[0]["output"] == "answer" and scopes[0]["log"] == ["a"]


def test_a_step_that_hands_over_no_output_has_none():
    seen = []
    requirement_run(Node("a", stepping({"x": 5}), requirements=(checked(lambda s: seen.append(s["output"]) or True),)))
    assert seen == [None]


def output_of(node: dict[str, Any], functions: Any = None, state: dict[str, Any] | None = None) -> Any:
    """What a rule reads as `output` for the step the handler builds from `node`."""
    seen: list[Any] = []
    step = Node("a", step_of(node, functions), requirements=(checked(lambda s: seen.append(s["output"]) or True),))
    requirement_run(step, state)
    return seen[0]


def test_a_code_steps_output_is_the_value_of_its_one_pin():
    node = code_node(outputs=[{"pin": "p", "key": "seen"}])
    assert output_of(node, Functions(f=lambda: {"a": 1})) == {"a": 1}


def test_a_code_steps_output_is_a_dict_by_pin_name_for_several_pins():
    node = code_node(outputs=[{"pin": "p", "key": "x"}, {"pin": "q", "key": "y"}])
    assert output_of(node, Functions(f=lambda: {"p": 1, "q": 2})) == {"p": 1, "q": 2}


def test_a_code_steps_output_in_the_state_form_is_its_update_dict():
    assert output_of(code_node("state"), Functions(f=lambda state: {"x": 4, "zzz": 1})) == {"x": 4}


def test_a_code_step_without_outputs_has_no_output():
    assert output_of(code_node(), Functions(f=lambda: 5)) is None


def test_an_assign_steps_output_is_a_dict_of_the_keys_it_assigned_with_their_last_values():

    def lit(value: Any) -> dict[str, Any]:
        return {"kind": "lit", "value": value}

    node = envelope(
        "assign",
        name="set",
        title="Set",
        lines=[
            {"key": "x", "value": lit(1), "text": "x = 1"},
            {"key": "y", "value": lit(2), "text": "y = 2"},
            {"key": "x", "value": lit(3), "text": "x = 3"},
        ],
    )
    assert output_of(node) == {"x": 3, "y": 2}


def test_a_violated_requirement_fails_the_step_and_nothing_is_committed(capsys):
    node = Node("a", stepping({"x": 5}), requirements=(checked(lambda s: s["x"] < 0),), guard=False)
    with pytest.raises(RequirementViolation, match="R1 violated: must hold"):
        requirement_run(node, {"x": 0})
    assert "[R1] VIOLATED: must hold" in capsys.readouterr().err


def test_a_rule_that_raises_does_not_hold():
    node = Node("a", stepping(), requirements=(checked(lambda s: len(s["output"]) > 3),))
    with pytest.raises(RequirementViolation):
        requirement_run(node)
    assert context.runtime().requirements.results == {"R1": False}


def test_a_violation_is_tagged_with_the_step_when_it_guards():
    node = Node("a", stepping(), title="The step", requirements=(checked(lambda s: False),), catch=(Catch(("requirement-violated",), "h"),))
    out = requirement_run_with_handler(node)
    assert out["error"]["type"] == "requirement-violated" and out["error"]["step"] == "The step" and out["log"] == ["h"]


def requirement_run_with_handler(node: Node) -> dict[str, Any]:
    return run(activity([node, _writes("h")], entries=(node.name,)))


def test_warn_mode_reports_a_violation_but_a_strict_check_still_fails():
    with Runtime(RuntimeConfig(environ={"MBSE_REQUIREMENTS": "warn"})).activate():
        assert requirement_run(Node("a", stepping({"x": 5}), requirements=(checked(lambda s: False),)))["x"] == 5
        with pytest.raises(RequirementViolation):
            requirement_run(Node("a", stepping(), requirements=(checked(lambda s: False, strict=True),)))


def test_requirements_are_checked_in_order_and_the_first_violation_stops_the_rest():
    node = Node(
        "a",
        stepping(),
        requirements=(
            checked(lambda s: True, requirement_id="A"),
            checked(lambda s: False, requirement_id="B"),
            checked(lambda s: True, requirement_id="C"),
        ),
    )
    with pytest.raises(RequirementViolation, match="B violated"):
        requirement_run(node)
    assert context.runtime().requirements.results == {"A": True, "B": False}


def test_a_violation_is_one_attempt_of_the_retry_and_the_output_is_fresh_each_attempt():
    outputs = []

    def fn(state: dict[str, Any]) -> dict[str, Any]:
        pipeline.set_output(len(outputs))
        outputs.append(1)
        return {"x": len(outputs)}

    node = Node(
        "a",
        fn,
        requirements=(checked(lambda s: s["output"] == 2 and s["x"] == 3),),
        retry=Retry(attempts=3, interval=0, backoff=1, on=("requirement-violated",)),
    )
    with pytest.raises(RequirementViolation):  # attempt 1: output 0, x 1; attempt 2: output 1, x 2; attempt 3: output 2, x 3 holds
        requirement_run(Node("a", fn, requirements=(checked(lambda s: False),), retry=node.retry))
    assert len(outputs) == 3
    outputs.clear()
    assert requirement_run(node)["x"] == 3 and len(outputs) == 3


def test_set_output_outside_a_step_does_nothing():
    pipeline.set_output("x")  # no NODE: must not raise


# --- the loader --------------------------------------------------------------------------------------------------------


def two_step_model(name: str) -> dict[str, Any]:
    first = envelope(
        "code",
        id="n1",
        name="first",
        title="First",
        code={"module": "steps.first", "function": "first"},
        form="pins",
        inputs=[],
        outputs=[{"pin": "n", "key": "n"}],
        source="return 5",
    )
    second = envelope(
        "code",
        id="n2",
        name="second",
        title="Second",
        code={"module": "steps.second", "function": "second"},
        form="state",
        inputs=[],
        outputs=[],
        source="return {'text': 'n=' + str(state['n'])}",
        requirements=[{"id": "REQ-1", "text": "n is big", "rule": {"kind": "expr", "id": "e_1"}, "strict": False}],
    )
    return tiny_model(name, [first, second], [("n1", "n2")], ("n", "text", "log"))


STEPS = {
    "first": "def first():\n    return 5\n",
    "second": "def second(state):\n    return {'text': 'n=' + str(state['n'])}\n",
}


def test_the_loader_fills_a_nodes_requirements_and_handlers_build_from_the_model(tmp_path, monkeypatch):
    write_package(tmp_path, "ir_req_pkg", two_step_model("ir_req_pkg"), STEPS)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        manifest = ir_load.load("ir_req_pkg")
        first, second = manifest.activities[0].description().nodes
        assert first.requirements == () and len(second.requirements) == 1
        requirement = second.requirements[0]
        assert (requirement.id, requirement.text, requirement.strict) == ("REQ-1", "n is big", False)
        assert requirement.rule({"n": 9}) is True and requirement.rule({"n": 1}) is False
        assert manifest.before == ()
    finally:
        purge("ir_req_pkg")


def test_a_declared_effect_replaces_the_kinds_own_and_an_undeclared_step_keeps_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = two_step_model("ir_eff_pkg")
    model["activities"][0]["nodes"][1]["effect"] = "read"
    model["activities"][0]["nodes"][1]["requirements"] = []
    write_package(tmp_path, "ir_eff_pkg", model, STEPS)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        first, second = ir_load.load("ir_eff_pkg").activities[0].description().nodes
        assert (first.effect, second.effect) == ("write", "read")
    finally:
        purge("ir_eff_pkg")


def test_a_call_tool_step_takes_the_effect_declared_on_its_capability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    node = envelope(
        "call_tool", id="n1", name="fetch", title="Fetch", source={"capability": "cap_1"}, tool="lookup", arguments=[], key=None
    )
    model = tiny_model("ir_cap_eff_pkg", [node], [], ("log",), capabilities=[capability("cap_1", "tool", "lookup", effect="read")])
    write_package(tmp_path, "ir_cap_eff_pkg", model, {}, capabilities={"lookup": "def lookup():\n    return 1\n"})
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        (step,) = ir_load.load("ir_cap_eff_pkg").activities[0].description().nodes
        assert step.effect == "read"
        step_without = dict(node, source={"capability": "cap_1"})
        model["capabilities"][0].pop("effect")
        assert (
            ir_load._effect_of(
                {}, "call_tool", step_without, LoadContext(package="p", root="", model=model, activity={}, keys=keys(), code=Functions())
            )
            == "write"
        )
    finally:
        purge("ir_cap_eff_pkg")


def test_block_checks_run_once_before_the_first_run_against_the_blocks_fields_and_the_key_defaults(tmp_path, monkeypatch, capsys):
    model = two_step_model("ir_blk_pkg")
    model["blocks"] = [{"id": "blk", "name": "Limits", "fields": {"n": 9}}]
    model["block_checks"] = [
        {"id": "REQ-B", "text": "n is big", "rule": {"kind": "expr", "id": "e_1"}, "block": "blk"},
        {"id": "REQ-C", "text": "output is none", "rule": {"kind": "expr", "id": "e_2"}, "block": "blk"},
    ]
    write_package(tmp_path, "ir_blk_pkg", model, STEPS)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        manifest = ir_load.load("ir_blk_pkg")
        (before,) = manifest.before
        before()
        assert context.runtime().requirements.results == {"REQ-B": True, "REQ-C": True}
        model["blocks"][0]["fields"]["n"] = 1  # the block's own field wins over the key's default
        purge("ir_blk_pkg")
        write_package(tmp_path / "again", "ir_blk_pkg", model, STEPS)
        monkeypatch.syspath_prepend(str(tmp_path / "again"))
        with pytest.raises(RequirementViolation, match="REQ-B violated"):
            ir_load.load("ir_blk_pkg").before[0]()
    finally:
        purge("ir_blk_pkg")
    assert "[REQ-B] VIOLATED" in capsys.readouterr().err


def test_a_block_check_naming_a_missing_block_is_refused_at_load(tmp_path, monkeypatch):
    model = two_step_model("ir_nob_pkg")
    model["block_checks"] = [{"id": "REQ-B", "text": "x", "rule": {"kind": "expr", "id": "e_1"}, "block": "nope"}]
    write_package(tmp_path, "ir_nob_pkg", model, STEPS)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with pytest.raises(IrError, match="REQ-B constrains block 'nope'"):
            ir_load.load("ir_nob_pkg")
    finally:
        purge("ir_nob_pkg")


def test_an_exported_package_runs_through_its_three_line_main_live_and_scripted(tmp_path):
    answers = {
        "answers": {"n1": ["9"], "n2": ['{"text": "scripted"}']},
        "agents": {},
        "capabilities": {},
        "servers": {},
        "steps": {"n1": {"outputs": [["n", 0, False]]}, "n2": None},
    }
    write_package(tmp_path, "ir_run_pkg", two_step_model("ir_run_pkg"), STEPS, answers)
    (tmp_path / "ir_run_pkg" / "__main__.py").write_text('from mbse_runtime.cli import main\n\nmain("ir_run_pkg")\n', encoding="utf-8")
    live = run_module("ir_run_pkg", tmp_path)
    assert json.loads(live.stdout)["text"] == "n=5" and "[REQ-1] VERIFIED: n is big" in live.stderr
    scripted = run_module("ir_run_pkg", tmp_path, "--code", "scripted")
    assert json.loads(scripted.stdout)["text"] == "scripted"
    via_runtime = run_module("ir_run_pkg", tmp_path, "--code", "scripted", module="mbse_runtime")
    assert json.loads(via_runtime.stdout) == json.loads(scripted.stdout)


def test_scripted_loading_never_imports_the_users_modules(tmp_path):
    model = two_step_model("ir_trap_pkg")
    del model["activities"][0]["nodes"][1]["requirements"]
    write_package(
        tmp_path, "ir_trap_pkg", model, {"first": "raise RuntimeError('imported')\n", "second": "raise RuntimeError('imported')\n"}
    )
    (tmp_path / "ir_trap_pkg" / "__main__.py").write_text('from mbse_runtime.cli import main\n\nmain("ir_trap_pkg")\n', encoding="utf-8")
    done = run_module("ir_trap_pkg", tmp_path, "--code", "scripted")
    assert json.loads(done.stdout)["text"] is None  # no answers: the steps change nothing
    live = run_module("ir_trap_pkg", tmp_path, check_exit=False)
    assert live.returncode != 0 and "imported" in live.stderr


def test_a_missing_package_and_an_invalid_model_are_one_line_errors(tmp_path):
    missing = run_module("no_such_pkg", tmp_path, module="mbse_runtime", check_exit=False)
    assert missing.returncode == 2 and "no package 'no_such_pkg' on the path" in missing.stderr
    model = two_step_model("ir_bad_pkg")
    del model["activities"][0]["nodes"][0]["code"]
    write_package(tmp_path, "ir_bad_pkg", model, STEPS)
    bad = run_module("ir_bad_pkg", tmp_path, module="mbse_runtime", check_exit=False)
    assert bad.returncode == 1 and "is not a valid model" in bad.stderr and "Traceback" not in bad.stderr


def test_breakpoints_come_from_the_command_line_when_the_model_has_none():
    manifest = Manifest("t", ())
    assert cli.parse(manifest, []).breakpoints == ()
    assert cli.parse(manifest, ["--breakpoints", "node_a, node_b,"]).breakpoints == ("node_a", "node_b")


def test_the_golden_committers_code_steps_answer_from_its_offline_json(monkeypatch):
    purge("milestone_committer")
    monkeypatch.syspath_prepend(str(GOLDEN))
    stub = {kind: (lambda node, load: lambda state: {}) for kind in ("agent", "approval")}
    handlers = {**{k: v for k, v in HANDLERS.items()}, **stub}
    try:
        manifest = ir_load.load("milestone_committer", scripted=True, handlers=handlers)
        rt = Runtime(RuntimeConfig(environ={}, code="scripted"))
        states = asyncio.run(rt.run_program(manifest))
    finally:
        purge("milestone_committer")
    state = states["Main"]
    assert state["changed_files"] == [" M TODO.md", " M docs/ux-rules.md"] and state["repo_root"] == "."
    assert state["todo_content"].startswith("## Next: Milestone Two")
    assert "milestone_committer.steps.read_todo_md" not in sys.modules  # never imported
    assert check is not None


def test_the_schema_accepts_a_capability_with_answers_and_source():
    model = json.loads((GOLDEN / "milestone_committer" / "model.json").read_text(encoding="utf-8"))
    model["capabilities"] = [
        {
            "id": "cap",
            "kind": "tool",
            "name": "t",
            "code": {"module": "capabilities.t", "function": "t"},
            "answers": "node_body",
            "source": "return 1",
        }
    ]
    check(model)


def test_a_rules_output_for_a_step_with_a_write_key_follows_the_keys_reducer():
    from mbse_runtime.keys import Key, table
    from mbse_runtime.pipeline import _key_output

    keys = table([Key("answer", ""), Key("log", [], reducer="append"), Key("facts", {}, reducer="merge")])
    assert _key_output("answer", {"answer": "old"}, {"answer": "yes"}, keys) == "yes"
    assert _key_output("answer", {"answer": "old"}, {}, keys) == "old"  # not written: the value it has
    assert _key_output("log", {"log": ["a"]}, {"log": ["b"]}, keys) == "b"  # the newest item
    assert _key_output("log", {"log": []}, {}, keys) is None
    assert _key_output("facts", {"facts": {"a": 1}}, {"facts": {"b": 2}}, keys) == {"a": 1, "b": 2}
    assert _key_output("nope", {}, {}, keys) is None
