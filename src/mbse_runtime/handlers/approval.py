# SPDX-License-Identifier: Apache-2.0
"""«approval»: asks a person and waits for the answer.

The question is the node's text with its `{{key}}` placeholders filled (`ir.text.filler`); the answer goes to the step's
key (an append key gets it as one item). `options`, `default`, `timeout` and `channels` are passed to `ask` only when
the model gives them, `fail_on_timeout` only when a catch clause or the retry listens for a timeout, so an expired
question raises (category `timeout`) instead of answering the default.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mbse_runtime import approvals
from mbse_runtime import keys as keys_mod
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

    @reads_only
    async def approval(state: Mapping[str, Any]) -> dict[str, Any]:
        answer = await approvals.ask(node_id, title, question(state), **options)
        return keys_mod.write_entry(keys, key, answer)

    return approval
