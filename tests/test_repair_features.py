# SPDX-License-Identifier: Apache-2.0
"""Tests for normalized baseline comparisons, patch gate log events, and baseline drift protection."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
from importlib import resources
from typing import Any

import jsonschema
import pytest

from mbse_runtime import context, usercode
from mbse_runtime.errors import CodeRejected
from mbse_runtime.graph import Activity, Node, PatchBaseline
from mbse_runtime.handlers import LoadContext, agent, code
from mbse_runtime.keys import Key
from mbse_runtime.runner import ActivityRunner
from mbse_runtime.runtime import Runtime
from mbse_runtime.store import MemoryStore


def _events_validator() -> jsonschema.Draft202012Validator:
    schema = json.loads((resources.files("mbse_runtime") / "protocol" / "events.schema.json").read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema)


class _RecordingStore(MemoryStore):
    def __init__(self) -> None:
        super().__init__()
        self.saved_keys: list[str] = []
        self.loaded_keys: list[str] = []

    def load_activity(self, activity: str, session: str = "") -> dict[str, Any] | None:
        self.loaded_keys.append(activity)
        return super().load_activity(activity, session=session)

    def save_activity(self, activity: str, state: dict[str, Any], session: str = "") -> None:
        self.saved_keys.append(activity)
        super().save_activity(activity, state, session=session)


def test_crlf_baseline_does_not_trigger_patch_or_duplicate_stepio(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def fail_if_isolated(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("isolated subprocess must not run when patch matches model baseline")

    monkeypatch.setattr(usercode, "_run_patched", fail_if_isolated)

    class _Code:
        def function(self, _name: str) -> Any:
            return lambda a: a * 2

    node: dict[str, Any] = {
        "id": "n_calc",
        "kind": "code",
        "name": "calc",
        "title": "Calc",
        "code": "calc",
        "form": "pins",
        "source": "return a * 2\n",
        "inputs": [{"name": "a", "value": {"kind": "key", "key": "a"}}],
        "outputs": [{"pin": "out", "key": "out"}],
        "patch": {
            "value": {"kind": "key", "key": "calc_code"},
            "signature": "def body(a: int) -> int:",
            "pins": ["a"],
            "examples": [],
        },
    }
    load = LoadContext(
        package="pkg",
        root=".",
        model={"activities": [{"keys": [{"name": "a"}, {"name": "out"}, {"name": "calc_code"}]}]},
        activity={},
        keys={"a": Key("a", 3), "out": Key("out", 0), "calc_code": Key("calc_code", "")},
        expressions=None,
        code=_Code(),
        prompts=lambda _p: "",
        activities={},
    )
    fn = code.build(node, load)
    info = context.NodeInfo("calc", "Calc", "n_calc", {}, io={"inputs": {}, "outputs": {}})
    token = context.NODE.set(info)
    try:
        result = fn({"a": 4, "calc_code": "return a * 2\r\n"})
    finally:
        context.NODE.reset(token)

    assert not called
    assert result == {"out": 8}
    assert info.io is not None
    assert "patch" not in info.io.get("inputs", {})
    assert info.io["outputs"]["patched"] is False
    assert info.io["outputs"]["patch_version"] == "model"


def test_agent_prompt_expands_blocks_when_instructions_from_matches_baseline() -> None:
    cfg: dict[str, Any] = {
        "instructions": "prompts/writer.md",
        "instructions_from": {"kind": "key", "key": "writer_instructions"},
        "blocks": ["b1"],
    }
    load = LoadContext(
        package="pkg",
        root=".",
        model={"blocks": [{"id": "b1", "name": "Policy", "fields": {"tone": "concise"}}]},
        activity={},
        keys={"topic": Key("topic", ""), "writer_instructions": Key("writer_instructions", "")},
        expressions=None,
        code=None,
        prompts=lambda _p: "Write about {{topic}} in a {{Policy.tone}} voice.\n",
        activities={},
    )
    render = agent.prompt_text(cfg, load, title="Writer")
    # Same text with CRLF line endings: still expands {{Block.prop}}
    assert render({"topic": "cats", "writer_instructions": "Write about {{topic}} in a {{Policy.tone}} voice.\r\n"}) == (
        "Write about cats in a concise voice.\n"
    )
    # Different text from data: key-only expansion, blocks are not expanded
    assert render({"topic": "cats", "writer_instructions": "Custom {{topic}} {{Policy.tone}}."}) == ("Custom cats {{Policy.tone}}.")


def test_patch_gate_emits_schema_valid_rejected_and_accepted_log_events() -> None:
    rt = Runtime()
    emitted: list[dict[str, Any]] = []
    rt.events.add_sink(emitted.append)
    validator = _events_validator()

    with rt.activate():
        with pytest.raises(CodeRejected, match="syntax error"):
            usercode.run_code(
                "Parse",
                lambda x: x,
                {"x": 1},
                "return x",
                patch="return (",
                signature="def body(x: int) -> int:",
                pins=("x",),
                examples=(({"x": 2}, 4),),
                node_id="parse_id",
            )
        info = context.NodeInfo("parse", "Parse", "parse_id", {}, io={"inputs": {}, "outputs": {}})
        token = context.NODE.set(info)
        try:
            value = usercode.run_code(
                "Parse",
                lambda x: x,
                {"x": 3},
                "return x",
                patch="return x * 2",
                signature="def body(x: int) -> int:",
                pins=("x",),
                examples=(({"x": 2}, 4),),
                node_id="parse_id",
            )
        finally:
            context.NODE.reset(token)

    assert value == 6
    assert info.io is not None
    assert info.io["outputs"]["patched"] is True
    assert info.io["outputs"]["patch_version"] == "fix #2"

    patch_logs = [e for e in emitted if e.get("type") == "log" and "patch_status" in e]
    assert len(patch_logs) == 2
    for event in patch_logs:
        validator.validate(event)
    assert patch_logs[0]["patch_status"] == "rejected"
    assert patch_logs[0]["patch_attempt"] == 1
    assert patch_logs[0]["node"] == "parse_id"
    assert patch_logs[0]["level"] == "warning"
    assert patch_logs[0]["message"].startswith("fix #1 rejected:")
    assert patch_logs[1]["patch_status"] == "accepted"
    assert patch_logs[1]["patch_attempt"] == 2
    assert patch_logs[1]["node"] == "parse_id"
    assert patch_logs[1]["level"] == "info"
    assert patch_logs[1]["message"] == "fix #2 accepted (1 test passed)"


def test_baseline_drift_guard_drops_stale_fix_and_ignores_plain_activities() -> None:
    def make_activity(source: str, *, with_baseline: bool) -> Activity:
        norm = usercode.normalize_code(source)
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        baselines = {"parse_code": PatchBaseline("parse_code", "n_parse", "Parse", norm, digest, "code")} if with_baseline else {}
        return Activity(
            "Main",
            keys={"parse_code": Key("parse_code", norm, per_run=False)},
            nodes=[Node("step", lambda s: {"parse_code": "return 99"}, title="Step", id="n_step")],
            entries=("step",),
            baselines=baselines,
        )

    async def scenario() -> None:
        # 1. Plain activity never touches companion __baselines namespace
        plain_store = _RecordingStore()
        plain_rt = Runtime(store=plain_store)
        plain_runner = ActivityRunner(plain_rt, "Plain", make_activity("return 1", with_baseline=False), announce=False)
        await plain_runner.run()
        assert "Plain__baselines" not in plain_store.saved_keys
        assert "Plain__baselines" not in plain_store.loaded_keys

        # 2. Persistent repair activity saves baseline hash; unchanged model preserves fix
        store = _RecordingStore()
        rt1 = Runtime(store=store)
        runner1 = ActivityRunner(rt1, "Main", make_activity("return 1", with_baseline=True), announce=False)
        await runner1.run()
        assert store.load_activity("Main") == {"parse_code": "return 99"}
        assert "Main__baselines" in store.saved_keys
        assert "Main__baselines" not in (store.load_activity("Main") or {})

        # Unchanged model keeps fix
        emitted_same: list[dict[str, Any]] = []
        rt2 = Runtime(store=store)
        rt2.events.add_sink(emitted_same.append)
        runner2 = ActivityRunner(
            rt2,
            "Main",
            Activity(
                "Main",
                keys={"parse_code": Key("parse_code", "return 1", per_run=False)},
                nodes=[Node("step", lambda s: {}, title="Step", id="n_step")],
                entries=("step",),
                baselines=make_activity("return 1", with_baseline=True).baselines,
            ),
            announce=False,
        )
        await runner2.run()
        assert runner2.state["parse_code"] == "return 99"
        assert not [e for e in emitted_same if e.get("patch_status") == "dropped_drift"]

        # Changed model drops stale fix and emits schema-valid dropped_drift log event
        emitted_drift: list[dict[str, Any]] = []
        rt3 = Runtime(store=store)
        rt3.events.add_sink(emitted_drift.append)
        runner3 = ActivityRunner(
            rt3,
            "Main",
            Activity(
                "Main",
                keys={"parse_code": Key("parse_code", "return 2", per_run=False)},
                nodes=[Node("step", lambda s: {}, title="Step", id="n_step")],
                entries=("step",),
                baselines=make_activity("return 2", with_baseline=True).baselines,
            ),
            announce=False,
        )
        await runner3.run()
        assert runner3.state["parse_code"] == "return 2"
        drift_logs = [e for e in emitted_drift if e.get("type") == "log" and e.get("patch_status") == "dropped_drift"]
        assert len(drift_logs) == 1
        _events_validator().validate(drift_logs[0])
        assert drift_logs[0]["node"] == "n_parse"
        assert drift_logs[0]["level"] == "warning"
        assert drift_logs[0]["message"] == "stale fix dropped for 'Parse': model definition changed"
        assert store.load_activity("Main__baselines") == {
            "parse_code": make_activity("return 2", with_baseline=True).baselines["parse_code"].sha256
        }

    asyncio.run(scenario())


def test_loader_discovers_baselines_for_code_agent_and_tool_capabilities(tmp_path: Any) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "writer.md").write_text("Be brief.\r\n", encoding="utf-8")
    model: dict[str, Any] = {
        "ir_version": 1,
        "name": "Demo",
        "plain": False,
        "single": True,
        "default_model": "openai/gpt-4o-mini",
        "requirement_line": False,
        "block_checks": [],
        "blocks": [],
        "mcp": {},
        "capabilities": [
            {
                "id": "cap1",
                "kind": "tool",
                "name": "lookup",
                "description": "lookup",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                "source": "return 'ok'\r\n",
                "patch": {
                    "value": {"kind": "key", "key": "lookup_code"},
                    "signature": "def body(q: str) -> str:",
                    "pins": ["q"],
                    "examples": [],
                },
            }
        ],
        "activities": [
            {
                "id": "act1",
                "name": "Main",
                "module": "main",
                "max_steps": 50,
                "keys": [
                    {"name": "parse_code", "default": "", "reducer": "last", "window": 0, "per_run": False, "shared": False},
                    {"name": "writer_instructions", "default": "", "reducer": "last", "window": 0, "per_run": False, "shared": False},
                    {"name": "lookup_code", "default": "", "reducer": "last", "window": 0, "per_run": False, "shared": False},
                    {"name": "x", "default": 0, "reducer": "last", "window": 0, "per_run": True, "shared": False},
                    {"name": "y", "default": 0, "reducer": "last", "window": 0, "per_run": True, "shared": False},
                    {"name": "reply", "default": "", "reducer": "last", "window": 0, "per_run": True, "shared": False},
                ],
                "nodes": [
                    {
                        "id": "n1",
                        "kind": "code",
                        "name": "parse",
                        "title": "Parse",
                        "category": "python",
                        "guard": True,
                        "code": {"module": "steps.parse", "function": "parse"},
                        "form": "pins",
                        "source": "return 1\r\n",
                        "inputs": [{"name": "x", "value": {"kind": "key", "key": "x"}}],
                        "outputs": [{"pin": "y", "key": "y"}],
                        "patch": {
                            "value": {"kind": "key", "key": "parse_code"},
                            "signature": "def body(x: int) -> int:",
                            "pins": ["x"],
                            "examples": [],
                        },
                    },
                    {
                        "id": "n2",
                        "kind": "agent",
                        "name": "writer",
                        "title": "Writer",
                        "category": "llm",
                        "guard": True,
                        "agent": {
                            "instructions": "prompts/writer.md",
                            "instructions_from": {"kind": "key", "key": "writer_instructions"},
                            "model": None,
                            "model_from": None,
                            "persona": None,
                            "context": [{"kind": "instructions", "role": "system"}],
                            "tools": [{"kind": "capability", "id": "cap1"}],
                            "mcp_servers": [],
                            "blocks": [],
                            "output": {"mode": "text", "key": "reply"},
                        },
                    },
                ],
                "edges": [],
                "entries": ["n1"],
                "start": True,
                "triggers": [],
                "regions": [],
            }
        ],
    }
    ir_load = importlib.import_module("mbse_runtime.ir.load")
    manifest = ir_load.build(model, package="pkg", folder=str(tmp_path), scripted=True)
    built = manifest.activities[0].activity
    assert isinstance(built, Activity)
    found = built.baselines
    assert set(found) == {"parse_code", "writer_instructions", "lookup_code"}
    assert found["parse_code"].text == "return 1"
    assert found["writer_instructions"].text == "Be brief."
    assert found["lookup_code"].text == "return 'ok'"


def test_security_invariants_remain_intact(monkeypatch: pytest.MonkeyPatch) -> None:
    assert usercode.DEFAULT_CODE_TIMEOUT == 10.0
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("MBSE_IDE_TOKEN", "tok-secret")
    monkeypatch.setenv("CUSTOM_SECRET", "s3cr3t")
    with pytest.raises(CodeRejected, match="top-level"):
        usercode.run_code(
            "Step",
            lambda x: x,
            {"x": 1},
            "return x",
            patch="def f(x):\n    return x\nx = 1",
            signature="def body(x: int) -> int:",
            pins=("x",),
            examples=(),
        )
    out = usercode.run_code(
        "Step",
        lambda x: x,
        {"x": 1},
        "return x",
        patch="import os\nreturn os.environ.get('OPENAI_API_KEY', '') + os.environ.get('MBSE_IDE_TOKEN', '') + os.environ.get('CUSTOM_SECRET', '')",
        signature="def body(x: int) -> str:",
        pins=("x",),
        examples=(),
    )
    assert out == ""


def test_fenced_baseline_does_not_record_patch_input(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_isolated(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("isolated subprocess must not run for fenced baseline")

    monkeypatch.setattr(usercode, "_run_patched", fail_if_isolated)

    class _Code:
        def function(self, _name: str) -> Any:
            return lambda a: a + 1

    node: dict[str, Any] = {
        "id": "n_inc",
        "kind": "code",
        "name": "inc",
        "title": "Inc",
        "code": "inc",
        "form": "pins",
        "source": "return a + 1\n",
        "inputs": [{"name": "a", "value": {"kind": "key", "key": "a"}}],
        "outputs": [{"pin": "out", "key": "out"}],
        "patch": {
            "value": {"kind": "key", "key": "inc_code"},
            "signature": "def body(a: int) -> int:",
            "pins": ["a"],
            "examples": [],
        },
    }
    load = LoadContext(
        package="pkg",
        root=".",
        model={"activities": [{"keys": [{"name": "a"}, {"name": "out"}, {"name": "inc_code"}]}]},
        activity={},
        keys={"a": Key("a", 0), "out": Key("out", 0), "inc_code": Key("inc_code", "")},
        expressions=None,
        code=_Code(),
        prompts=lambda _p: "",
        activities={},
    )
    fn = code.build(node, load)
    info = context.NodeInfo("inc", "Inc", "n_inc", {}, io={"inputs": {}, "outputs": {}})
    token = context.NODE.set(info)
    try:
        result = fn({"a": 5, "inc_code": "```python\r\nreturn a + 1\r\n```"})
    finally:
        context.NODE.reset(token)

    assert result == {"out": 6}
    assert info.io is not None
    assert "patch" not in info.io.get("inputs", {})
    assert info.io["outputs"]["patched"] is False
    assert info.io["outputs"]["patch_version"] == "model"


def test_rejected_patch_writes_patched_false_without_empty_patch_version() -> None:
    rt = Runtime()
    with rt.activate():
        info = context.NodeInfo("parse", "Parse", "parse_id", {}, io={"inputs": {}, "outputs": {}})
        token = context.NODE.set(info)
        try:
            with pytest.raises(CodeRejected):
                usercode.run_code(
                    "Parse",
                    lambda x: x,
                    {"x": 1},
                    "return x",
                    patch="return (",
                    signature="def body(x: int) -> int:",
                    pins=("x",),
                    examples=(),
                    node_id="parse_id",
                )
        finally:
            context.NODE.reset(token)

    assert info.io is not None
    assert info.io["outputs"]["patched"] is False
    assert "patch_version" not in info.io["outputs"]


def test_run_tool_code_does_not_overwrite_enclosing_agent_stepio() -> None:
    rt = Runtime()

    async def scenario() -> tuple[Any, dict[str, Any] | None]:
        with rt.activate():
            info = context.NodeInfo("agent", "Agent", "agent_id", {}, io={"inputs": {}, "outputs": {"reply": "hi"}})
            token = context.NODE.set(info)
            try:

                async def fallback(args: dict[str, Any]) -> Any:
                    return args["x"]

                result = await usercode.run_tool_code(
                    "ToolBody",
                    fallback,
                    {"x": 3},
                    "return x",
                    patch="return x * 10",
                    signature="def body(x: int) -> int:",
                    pins=("x",),
                    examples=(),
                    node_id="tool_body_id",
                )
            finally:
                context.NODE.reset(token)
        return result, info.io

    value, io = asyncio.run(scenario())
    assert value == 30
    assert io is not None
    assert io["outputs"] == {"reply": "hi"}
    assert "patched" not in io["outputs"]
    assert "patch_version" not in io["outputs"]


def test_identical_patch_on_distinct_nodes_is_gated_and_emits_per_node() -> None:
    rt = Runtime()
    emitted: list[dict[str, Any]] = []
    rt.events.add_sink(emitted.append)

    with rt.activate():
        assert (
            usercode.run_code(
                "StepA",
                lambda x: x,
                {"x": 2},
                "return x",
                patch="return x + 1",
                signature="def body(x: int) -> int:",
                pins=("x",),
                examples=(),
                node_id="node_a",
            )
            == 3
        )
        assert (
            usercode.run_code(
                "StepB",
                lambda x: x,
                {"x": 4},
                "return x",
                patch="return x + 1",
                signature="def body(x: int) -> int:",
                pins=("x",),
                examples=(),
                node_id="node_b",
            )
            == 5
        )

    accepted = [e for e in emitted if e.get("type") == "log" and e.get("patch_status") == "accepted"]
    assert [e["node"] for e in accepted] == ["node_a", "node_b"]
    assert [e["patch_attempt"] for e in accepted] == [1, 1]


def test_emit_patch_log_scrubs_secrets_and_caps_length(monkeypatch: pytest.MonkeyPatch) -> None:
    from mbse_runtime import stepio

    secret = "super-secret-value-12345"
    monkeypatch.setenv("CUSTOM_API_TOKEN", secret)
    stepio.forget_environment()
    rt = Runtime()
    emitted: list[dict[str, Any]] = []
    rt.events.add_sink(emitted.append)
    validator = _events_validator()

    with rt.activate(), pytest.raises(CodeRejected):
        usercode.run_code(
            "Parse",
            lambda x: x,
            {"x": 1},
            "return x",
            patch="return 'wrong'",
            signature="def body(x: int) -> str:",
            pins=("x",),
            examples=(({"x": 1}, secret + " " + ("z" * 700)),),
            node_id="parse_id",
        )

    rejected = [e for e in emitted if e.get("type") == "log" and e.get("patch_status") == "rejected"]
    assert len(rejected) == 1
    validator.validate(rejected[0])
    msg = rejected[0]["message"]
    assert isinstance(msg, str)
    assert secret not in msg
    assert "[hidden]" in msg
    assert len(msg) <= 500
    assert msg.endswith("...")
    stepio.forget_environment()


def _guarded(text: str, step_sets: str | None = None) -> Activity:
    norm = usercode.normalize_code(text)
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    return Activity(
        "Main",
        keys={"parse_code": Key("parse_code", norm, per_run=False)},
        nodes=[Node("step", (lambda s: {}) if step_sets is None else (lambda s: {"parse_code": step_sets}), title="Step", id="n_step")],
        entries=("step",),
        baselines={"parse_code": PatchBaseline("parse_code", "n_parse", "Parse", norm, digest, "code")},
    )


async def _run_guarded(store: MemoryStore, text: str, step_sets: str | None = None) -> tuple[str, list[dict[str, Any]]]:
    rt = Runtime(store=store)
    events: list[dict[str, Any]] = []
    rt.events.add_sink(events.append)
    runner = ActivityRunner(rt, "Main", _guarded(text, step_sets), announce=False)
    await runner.run()
    drops = [e for e in events if e.get("patch_status") == "dropped_drift"]
    return runner.state["parse_code"], drops


def test_drift_guard_drops_an_unpatched_old_model_text_after_the_model_is_edited() -> None:
    async def scenario() -> None:
        store = MemoryStore()
        assert await _run_guarded(store, "return 1") == ("return 1", [])
        value, drops = await _run_guarded(store, "return 2")
        assert value == "return 2"
        assert len(drops) == 1
        # a second edit is guarded the same way (the dropped value recorded the new hash)
        value, drops = await _run_guarded(store, "return 3")
        assert value == "return 3"
        assert len(drops) == 1
        assert await _run_guarded(store, "return 3") == ("return 3", [])

    asyncio.run(scenario())


def test_drift_guard_keeps_a_real_fix_recorded_against_the_current_model() -> None:
    async def scenario() -> None:
        store = MemoryStore()
        assert (await _run_guarded(store, "return 1", step_sets="return 99"))[0] == "return 99"
        assert await _run_guarded(store, "return 1") == ("return 99", [])
        value, drops = await _run_guarded(store, "return 2")
        assert value == "return 2"
        assert len(drops) == 1

    asyncio.run(scenario())
