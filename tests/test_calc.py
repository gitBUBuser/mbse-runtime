# SPDX-License-Identifier: Apache-2.0
"""Pure calculations and value sources (`ir/calc.py`, `ir/values.py`, the loader's prompt-file pass): `template`
(one-pass expansion), `compose_messages` (equal to the request an agent step sends), `prompt_file`, `record_from_keys`
and the field paths of a `call` step's results."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, cast

import pytest
from ir_support import key_of, tiny_model, write_package
from test_ir_agents import config, loader

from mbse_runtime import compose
from mbse_runtime.handlers import agent
from mbse_runtime.handlers import call as call_handler
from mbse_runtime.ir.calc import DEFAULT_LAYOUT
from mbse_runtime.ir.load import IrError, load
from mbse_runtime.ir.text import expand
from mbse_runtime.ir.values import ValueRefError, compile_value
from mbse_runtime.keys import Key
from mbse_runtime.llm import agent as legacy
from mbse_runtime.llm import engine, messages
from mbse_runtime.llm.protocol import DRAFT_MARKER


def lit(value: Any) -> dict[str, Any]:
    return {"kind": "lit", "value": value}


def calc(name: str, **inputs: Any) -> dict[str, Any]:
    return {"kind": "calc", "name": name, "inputs": inputs}


def value(ref: dict[str, Any], state: dict[str, Any] | None = None) -> Any:
    return compile_value(ref, None, where="Step: slot")(state or {})


# --- template --------------------------------------------------------------------------------------------------------


def test_expand_fills_every_token_once_and_never_scans_a_filled_value() -> None:
    assert expand("{{a}} {{ b }} {{c}}", {"a": "{{b}}", "b": "B"}) == "{{b}} B {{c}}"
    assert expand("{{a}}{{a}}", {"a": 1}, known={"a", "z"}) == "11"
    assert expand("{{z}}", {}, known={"z"}) == ""  # a known key the state lacks is empty text
    assert expand("{{a}}", {"a": None}) == "None"


def test_template_fills_values_and_blocks_by_name_then_ignoring_case_and_leaves_the_rest() -> None:
    ref = calc(
        "template",
        text=lit("{{topic}} {{Spec.limit}} {{ spec . tags }} {{Spec.nope}} {{Other.x}} {{unknown}}"),
        values=lit({"topic": "{{Spec.limit}}"}),
        blocks=lit({"Spec": {"limit": 3.0, "tags": ["a"]}}),
    )
    assert value(ref) == "{{Spec.limit}} 3.0 ['a'] {{Spec.nope}} {{Other.x}} {{unknown}}"


def test_template_nests_other_values_and_names_the_step_when_an_input_is_not_text() -> None:
    ref = calc("template", text=calc("template", text=lit("{{x}}"), values=lit({"x": "{{y}}"})), values=lit({"y": 2}))
    assert value(ref) == "2"  # each calculation is one pass: the outer one fills what the inner one left
    with pytest.raises(ValueRefError, match=r"Step: slot: template: text is a number, not text"):
        value(calc("template", text=lit(3)))
    with pytest.raises(ValueRefError, match=r"template: values is a list, not a mapping"):
        value(calc("template", text=lit("x"), values=lit([1])))


# --- compose_messages == today's request -----------------------------------------------------------------------------


def data_entry(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """The one data entry the compiler writes for an agent's data entries: the union of their keys, or all data."""
    if not all("keys" in e for e in entries):
        return {"kind": "data", "source": "Input data: all data", "data": {"kind": "record_from_keys", "all": True}}
    keys = list(dict.fromkeys(k for e in entries for k in e["keys"]))
    label = "Input data: " + ", ".join(keys) if keys else "Input data: (no data)"
    return {"kind": "data", "source": label, "data": {"kind": "record_from_keys", "keys": [key_of(k) for k in keys]}}


def entries_of(cfg: dict[str, Any], persona: str, prompt: str) -> list[dict[str, Any]]:
    """The entries of an agent's context list (what the compiler will write for `compose_messages`)."""
    out: list[dict[str, Any]] = []
    data = [e for e in cfg["context"] if e["kind"] == "data"]
    for entry in cfg["context"]:
        suffix = " (user)" if entry["role"] == "user" and entry["kind"] != "data" else ""
        if entry["kind"] == "persona":
            out.append({"kind": "text", "role": entry["role"], "source": "persona" + suffix, "text": lit(persona)})
        elif entry["kind"] == "instructions":
            out.append({"kind": "text", "role": entry["role"], "source": "instructions" + suffix, "text": lit(prompt)})
        elif entry is data[0]:  # the producer merges every data entry into the first one
            out.append(data_entry(data))
    return out


def both(
    context: list[dict[str, Any]], state: dict[str, Any], *, draft: str = "", persona: dict[str, str] | None = None
) -> tuple[Any, Any]:
    """The legacy request and `compose_messages` for the same agent: (system, messages, usage context) each."""
    keys = [Key(k, "") for k in state]
    cfg = config(context=context, persona=persona or {"role": "", "goal": "", "backstory": ""})
    load_ = loader(keys=keys, prompts={"prompts/act/a.md": "Write about {{topic}}."})
    text = agent.prompt_text(cfg, load_, title="Writer")
    system, data, request, after, parts = asyncio.run(agent.context_of(cfg, load_, title="Writer", prompt=text).render(state))
    old_messages = [{"role": "user", "content": legacy.user_message(data, request, after, draft)}]
    old = (system, old_messages, engine.agent_context(system, old_messages, legacy.with_draft(parts, draft)))
    persona_text = agent.persona_text(cfg["persona"])
    inputs: dict[str, Any] = {"entries": entries_of(cfg, persona_text, text(state))}
    if draft:
        inputs["draft"] = lit(draft)
    made = compile_value(calc("compose_messages", **inputs), None, where="Writer")(state)
    sent = messages.wire(made)
    return old, (sent.system, sent.messages, messages.usage_context(made))


EQUIVALENT = {
    "plain": ([{"kind": "instructions", "role": "system"}], {"topic": "bees"}, ""),
    "persona and data": (
        [
            {"kind": "persona", "role": "system"},
            {"kind": "instructions", "role": "system"},
            {"kind": "data", "role": "user", "keys": ["topic", "n"]},
        ],
        {"topic": "bees ü {{x}}", "n": {"a": [1, 2]}},
        "",
    ),
    "structured with a draft": (
        [{"kind": "instructions", "role": "system"}, {"kind": "data", "role": "user", "keys": ["topic"]}],
        {"topic": "t"},
        "A {{topic}} draft\nline 2",
    ),
    "an empty record": ([{"kind": "instructions", "role": "system"}, {"kind": "data", "role": "user", "keys": []}], {"topic": "t"}, ""),
    "all data": ([{"kind": "data", "role": "user"}], {"topic": "t", "notes": ["a"]}, "draft"),
    "user entries around the data": (
        [
            {"kind": "persona", "role": "user"},
            {"kind": "data", "role": "user", "keys": ["topic"]},
            {"kind": "instructions", "role": "user"},
        ],
        {"topic": "t"},
        "",
    ),
    "two data entries": (
        [
            {"kind": "data", "role": "user", "keys": ["topic"]},
            {"kind": "instructions", "role": "system"},
            {"kind": "data", "role": "user", "keys": ["n"]},
        ],
        {"topic": "t", "n": 1},
        "",
    ),
    "no input": ([{"kind": "persona", "role": "system"}], {"topic": "t"}, ""),
    "nothing at all": ([], {"topic": "t"}, ""),
}


@pytest.mark.parametrize("case", EQUIVALENT)
def test_compose_messages_sends_the_request_an_agent_step_sends(case: str) -> None:
    context, state, draft = EQUIVALENT[case]
    persona = {"role": "Editor", "goal": "", "backstory": "Old hand"} if "persona" in case else None
    old, new = both(context, state, draft=draft, persona=persona)
    assert new == old


def test_compose_messages_puts_the_history_between_the_system_and_the_user_message() -> None:
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    ref = calc(
        "compose_messages",
        entries=[
            {"kind": "text", "role": "system", "source": "instructions", "text": lit("Be brief.")},
            {"kind": "text", "role": "user", "text": lit("Next?")},
        ],
        history=lit(history),
    )
    made = value(ref)
    assert [m["role"] for m in made] == ["system", "user", "assistant", "user"]
    assert messages.wire(made).messages == [*history, {"role": "user", "content": "Next?"}]
    assert value(calc("compose_messages", entries=[], layout=lit({"empty": "nothing"})))[0]["parts"][0]["text"] == "nothing"


@pytest.mark.parametrize("bad", [None, 42, "x", [1]])
def test_a_constant_layout_that_is_no_mapping_is_a_calculation_error_naming_the_step(bad: Any) -> None:
    with pytest.raises(ValueRefError, match=r"Step: slot: compose_messages: layout is .*, not a mapping"):
        value(calc("compose_messages", entries=[], layout=lit(bad)))


def test_a_data_entry_that_is_no_mapping_names_the_step_and_the_entry() -> None:
    ref = calc("compose_messages", entries=[{"kind": "data", "data": lit([1])}])
    with pytest.raises(ValueRefError, match=r"Step: slot: compose_messages: entries\[0\] data is a list, not a mapping"):
        value(ref)
    assert value(calc("compose_messages", entries=[{"kind": "data", "data": lit(None)}]))[0]["parts"][0]["text"] == "(no input)"


def test_the_default_layout_draft_text_starts_with_the_draft_marker() -> None:
    assert DEFAULT_LAYOUT["draft"].startswith(DRAFT_MARKER)
    assert json.loads(json.dumps(DEFAULT_LAYOUT)) == DEFAULT_LAYOUT


# --- prompt_file and record_from_keys --------------------------------------------------------------------------------


def package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: dict[str, Any], prompts: dict[str, str] | None = None, name: str = "calcpkg"
):
    node = {
        "kind": "assign",
        "id": "n1",
        "name": "set",
        "title": "Set the note",
        "category": "python",
        "guard": False,
        "lines": [{"key": "note", "value": ref, "text": "note = ..."}],
    }
    model = tiny_model(name, [node], [], ("topic", "note", "other"))
    write_package(tmp_path, name, model, prompts=prompts or {})
    monkeypatch.syspath_prepend(str(tmp_path))
    return model


def test_a_prompt_file_is_read_once_at_load_and_the_callers_model_is_not_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ref = {"kind": "prompt_file", "path": "prompts/main/a.md"}
    model = package(tmp_path, monkeypatch, ref, {"main/a.md": "Hello {{topic}}"})
    before = copy.deepcopy(model)
    from mbse_runtime.ir.load import resolve_values

    resolved = resolve_values(model, str(tmp_path / "calcpkg"))
    assert model == before
    assert resolved["activities"][0]["nodes"][0]["lines"][0]["value"] == lit("Hello {{topic}}")


@pytest.mark.parametrize(
    ("path", "problem"),
    [("prompts/missing.md", "does not exist"), ("../outside.md", "not inside"), ("/abs.md", "not inside"), ("model.json", "not inside")],
)
def test_a_prompt_file_outside_prompts_or_missing_is_refused_naming_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, problem: str
) -> None:
    name = "calc_" + tmp_path.name.replace("-", "_")  # a package of its own: the import system caches by name
    package(tmp_path, monkeypatch, {"kind": "prompt_file", "path": path}, {"main/a.md": "x"}, name)
    with pytest.raises(IrError, match=rf"Set the note: prompt_file .*{problem}"):
        load(name, scripted=True)


def test_record_from_keys_in_its_three_forms() -> None:
    state = {"topic": "t", "note": None, "other": 3}
    assert value({"kind": "record_from_keys", "keys": [key_of("topic"), key_of("topic"), key_of("gone")]}, state) == {
        "topic": "t",
        "gone": None,
    }
    assert value({"kind": "record_from_keys", "keys": []}, state) == {}
    assert value({"kind": "record_from_keys", "all": True}, state) == state
    with pytest.raises(ValueRefError, match="whole keys"):
        value({"kind": "record_from_keys", "keys": [{"kind": "key", "key": "topic", "path": ["a"]}]}, state)


def test_named_in_is_the_activitys_keys_the_text_names_in_the_activitys_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = "{{other}} then {{ topic }}, {{hidden}} and {{Block.x}}"
    model = package(
        tmp_path,
        monkeypatch,
        {"kind": "record_from_keys", "named_in": {"kind": "prompt_file", "path": "prompts/main/a.md"}},
        {"main/a.md": text},
    )
    from mbse_runtime.ir.load import resolve_values

    node = resolve_values(model, str(tmp_path / "calcpkg"))["activities"][0]["nodes"][0]
    assert node["lines"][0]["value"] == {"kind": "record_from_keys", "keys": [key_of("topic"), key_of("other")]}
    package(tmp_path, monkeypatch, {"kind": "record_from_keys", "named_in": key_of("topic")}, name="calcpkg2")
    with pytest.raises(IrError, match="Set the note: record_from_keys named_in needs a prompt_file or a constant text"):
        load("calcpkg2", scripted=True)


# --- call.results paths ----------------------------------------------------------------------------------------------


def run_call(monkeypatch: pytest.MonkeyPatch, results: list[dict[str, Any]], final: dict[str, Any]) -> dict[str, Any]:
    async def stub(
        callee: Any, state: Any, *, args: Any = None, max_depth: int = 0, recursive: bool = False, as_tool: bool = False
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return {}, final

    monkeypatch.setattr(compose, "call", stub)
    spec = {"activity": "act_2", "title": "Ask", "args": [], "results": results, "max_depth": 0, "recursive": False}
    load_ = loader(
        keys=[Key("summary", ""), Key("risks", ""), Key("whole", "")],
        model={"activities": [{"id": "act_2"}]},
        activities={"act_2": object()},
    )
    step = call_handler.step(spec, load_)
    return asyncio.run(cast(Coroutine[Any, Any, dict[str, Any]], step({})))


def test_call_results_write_several_fields_of_one_value_to_several_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    final = {"structured": {"summary": "S", "risks": ["a", {"b": 1}]}}
    update = run_call(
        monkeypatch,
        [
            {"key": "summary", "param": "structured", "path": ["summary"]},
            {"key": "risks", "param": "structured", "path": ["risks", 1, "b"]},
            {"key": "whole", "param": "structured"},
        ],
        final,
    )
    assert update == {"summary": "S", "risks": 1, "whole": final["structured"]}


def test_a_call_result_path_the_value_lacks_fails_naming_the_step_result_and_path(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(
        ValueRefError, match=r"Ask: result 'summary' reads structured\['nope'\], which the called activity's value does not have"
    ):
        run_call(monkeypatch, [{"key": "summary", "param": "structured", "path": ["nope"]}], {"structured": {"summary": "S"}})


def test_the_schema_accepts_the_new_value_kinds_and_refuses_a_calc_without_its_inputs() -> None:
    from mbse_runtime.ir.load import check

    line: dict[str, Any] = {"key": "topic", "value": calc("template", text=lit("x")), "text": "topic = x"}
    node: dict[str, Any] = {
        "kind": "assign",
        "id": "n1",
        "name": "set",
        "title": "S",
        "category": "python",
        "guard": False,
        "lines": [line],
    }
    model = tiny_model("schemapkg", [node], [], ("topic",))
    check(model)
    line["value"] = calc("compose_messages", text=lit("x"))
    with pytest.raises(IrError):
        check(model)
    line["value"] = {"kind": "record_from_keys", "all": True, "keys": []}
    with pytest.raises(IrError):
        check(model)
