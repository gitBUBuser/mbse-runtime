# SPDX-License-Identifier: Apache-2.0
"""The README's example (`examples/self_healing_import`) runs offline as the README shows, so the README stays true."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from ir_support import run_module

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EXPORT = EXAMPLES / "self_healing_import"


def run_example(tmp_path: Path, *args: str) -> tuple[dict, list[dict]]:
    events = tmp_path / "events.jsonl"
    done = run_module("self_healing_import", EXPORT, "--events", str(events), *args, module="mbse_runtime")
    assert "[REQ-LEDGER-1] VIOLATED" in done.stderr and "[REQ-LEDGER-1] VERIFIED" in done.stderr
    return json.loads(done.stdout), [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("args", [(), ("--code", "scripted")], ids=["user code runs", "dry run"])
def test_the_example_repairs_its_parser_and_shortens_its_summary_then_reaches_end(tmp_path, args):
    state, events = run_example(tmp_path, *args)

    assert state["total"] == 1299.5 and state["amount"] == 1299.5
    assert state["parse_amount_repairs"] == 1 and state["parse_amount_fixed_code"].startswith("return float(raw.replace(")
    assert state["summary_critiques"] == 1 and state["summary_instructions"] == "Booked {{amount}}."
    assert state["summary"] == "[Summary] Booked 1299.5."
    caught = [event["goto"] for event in events if event["type"] == "error_caught"]
    assert caught == [["fix_parse_amount"], ["critique_summary"]]
    ends = [event for event in events if event["type"] == "flow" and event["kind"] == "flow_final"]
    assert len(ends) == 1 and events[-1]["type"] == "run_finished" and events[-1]["error"] is None
    model = json.loads((EXPORT / "self_healing_import" / "model.json").read_text(encoding="utf-8"))
    end = next(node for activity in model["activities"] for node in activity["nodes"] if node["id"] == ends[0]["node"])
    assert end["title"] == "End"


def test_the_trace_script_tells_the_story(tmp_path):
    run_example(tmp_path)
    model = EXPORT / "self_healing_import" / "model.json"
    trace = subprocess.run(
        [sys.executable, str(EXAMPLES / "trace.py"), str(tmp_path / "events.jsonl"), str(model)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=True,
    ).stdout
    lines = [line.strip() for line in trace.splitlines()]
    assert lines[0].startswith("Parse amount") and "failed: could not convert string to float" in lines[0]
    assert lines[1] == "caught -> Fix Parse amount"
    assert "total = 1299.5" in lines
    assert "caught -> Critique Summary" in lines
    assert lines[-2:] == ["summary = [Summary] Booked 1299.5.", "End"]
