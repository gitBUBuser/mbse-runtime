# SPDX-License-Identifier: Apache-2.0
"""«approval»: asks a person and waits for the answer.

The question is the node's text with its `{{key}}` placeholders filled (`ir.text.filler`); the answer goes to the step's
key (an append key gets it as one item). `options`, `default`, `timeout` and `channels` are passed to `ask` only when
the model gives them, `fail_on_timeout` only when the step's "on timeout" setting is "fail", so an expired question
raises (category `timeout`) instead of answering the default.

A «call» step may name the step in `covered_by` with the answer it accepts: when the person's answer is that one, the step
leaves a single-use record (`approvals.coverage`) for its place, which the covered call consumes before it is dispatched
(llm/gate.py). Any other answer leaves none and clears an earlier one; so does the default, which nobody gave.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mbse_runtime import approvals, stepio
from mbse_runtime import keys as keys_mod
from mbse_runtime.approvals import coverage
from mbse_runtime.handlers import LoadContext, StepFunction, reads_only
from mbse_runtime.ir.text import filler


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    question = filler(node["question"], load.keys)
    node_id, title = node["id"], node["title"]
    options: dict[str, Any] = {}
    if node["options"]:
        options["options"] = list(node["options"])
    if node["default"] is not None:
        options["default"] = node["default"]["value"]
    if node["timeout"] is not None:
        options["timeout"] = float(node["timeout"])
    if node["channels"]:
        options["channels"] = list(node["channels"])
    if node["fail_on_timeout"]:
        options["fail_on_timeout"] = True
    key = node["key"]
    keys = load.keys
    accepted = {
        str(step["covered_by"]["accepted"])
        for activity in load.model.get("activities", ())
        for step in activity.get("nodes", ())
        if step["kind"] == "call_tool" and (step.get("covered_by") or {}).get("approval") == node_id
    }

    @reads_only
    async def approval(state: Mapping[str, Any]) -> dict[str, Any]:
        asked = question(state)
        stepio.inputs(question=asked, **{name: value for name, value in options.items() if name != "fail_on_timeout"})
        detail: dict[str, Any] = {}
        given = False
        try:
            answer = await approvals.ask(node_id, title, asked, detail=detail, **options)
        finally:
            given = detail.pop("defaulted", True) is False  # not said: nobody is known to have answered
            coverage.clear(node_id)
            stepio.outputs(detail)  # who answered, from where, after how long; also when the question timed out
        stepio.outputs(answer=answer)
        if given and isinstance(answer, str) and answer in accepted:
            coverage.record(node_id, answer)
        return keys_mod.write_entry(keys, key, answer)

    return approval
