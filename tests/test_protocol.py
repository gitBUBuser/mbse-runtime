# SPDX-License-Identifier: Apache-2.0
"""The protocol's documents (src/mbse_runtime/protocol/: PROTOCOL.md and events.schema.json) and the code cannot drift.

Every test's events are checked against the schema as they are emitted (conftest, test_ide's FakeIde). These tests
cover what a test run might not reach: every event kind the source emits is in the schema, PROTOCOL.md describes the
same kinds and the channel's error codes, and the check itself finds what it should.
"""

from __future__ import annotations

import ast
import re
from importlib import resources
from pathlib import Path

from core_support import EVENTS_SCHEMA, undescribed

from mbse_runtime import ide

SRC = Path(__file__).resolve().parents[1] / "src" / "mbse_runtime"
PROTOCOL_MD = (resources.files("mbse_runtime") / "protocol" / "PROTOCOL.md").read_text(encoding="utf-8")
KINDS = set(EVENTS_SCHEMA["properties"]["type"]["enum"])


def emitted_kinds() -> dict[str, str]:
    """Every event kind the runtime's source emits with a literal name, and where: `events.emit("kind", ...)`, the
    scheduler's `_emit`, the approval audit's `record`."""
    found: dict[str, str] = {}
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            first = node.args[0]
            if name in ("emit", "_emit", "record") and isinstance(first, ast.Constant) and isinstance(first.value, str):
                found.setdefault(first.value, f"{path.relative_to(SRC)}:{node.lineno}")
    return found


def test_every_event_kind_the_source_emits_is_in_the_schema():
    emitted = emitted_kinds()
    assert {"run_started", "node_finished", "llm_usage", "approval_settled", "stopped"} <= emitted.keys()  # the scan works
    assert {kind: where for kind, where in emitted.items() if kind not in KINDS} == {}
    # the one kind only generated code emits: a signal wait's `waiting`
    assert KINDS - emitted.keys() <= {"waiting"} and "waiting" in KINDS


def test_protocol_md_describes_the_same_event_kinds_and_every_error_code():
    section = PROTOCOL_MD.split("### 3.4 Event types", 1)[1].split("## 4.", 1)[0]
    documented = set(re.findall(r"(?m)^\| `([a-z_]+)` \|", section))
    assert documented == KINDS
    for code in (
        ide.PARSE_ERROR,
        ide.INVALID_REQUEST,
        ide.METHOD_NOT_FOUND,
        ide.INVALID_PARAMS,
        ide.INTERNAL_ERROR,
        ide.NOT_IMPLEMENTED,
        ide.CANNOT_FIRE,
        ide.ANSWER_REJECTED,
        ide.NOT_LOADED,
    ):
        assert f"`{code}`" in PROTOCOL_MD
    for method in ("fire", "answer", "resume", "stop", "load", *ide.DEBUG_COMMANDS):
        assert f"| `{method}` |" in PROTOCOL_MD
    assert f"# The IDE channel and its events, protocol {ide.PROTOCOL}" in PROTOCOL_MD
    essential = PROTOCOL_MD.split("The essential ones are never dropped:", 1)[1].split("\n- ", 1)[0]
    assert sorted(ide.ESSENTIAL) == sorted(re.findall(r"`([a-z_]+)`", essential))


def test_the_check_finds_a_missing_field_an_unknown_one_and_an_unknown_kind_but_passes_a_cut_event(monkeypatch):
    good = {"type": "node_started", "seq": 1, "run_path": "Main#1", "activity": "Main", "node": "a"}
    assert undescribed(good) == []
    assert undescribed({**good, "team": "lead"}) == []
    assert any("'activity' is a required property" in p for p in undescribed({k: v for k, v in good.items() if k != "activity"}))
    assert any("Unevaluated properties" in p for p in undescribed({**good, "colour": "red"}))
    assert undescribed({**good, "type": "made_up"}) != []
    nested = {"type": "run_started", "seq": 2, "run_path": "Main#1/outer", "activity": "Middle", "calls": ["outer"], "state": {}}
    assert undescribed(nested) == []
    assert undescribed({**nested, "run": 1}) != []  # a nested run has no run number
    monkeypatch.setattr(ide, "MAX_MESSAGE", 8 * 1024)
    assert undescribed({"type": "state", "seq": 3, "run_path": "Main#1", "values": {"x": "z" * 100_000}}) == []  # cut: not checked
