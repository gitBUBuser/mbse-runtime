# SPDX-License-Identifier: Apache-2.0
"""«callActivity»: runs another activity as a nested run and waits for it (`compose.call`).

    {"kind": "call", "activity": "act_2", "args": [{"param": "message", "value": {"kind": "key", "key": "text"}}],
     "results": [{"key": "answer", "param": "result"}], "max_depth": 5, "recursive": false, ...}

The arguments are computed from the state in order; the call returns what the callee changed in the shared keys, and
each result then writes the callee's final value of its parameter to the caller's key (an append key gets it as one
item), in order, over that update. `max_depth` 0 = the export does not manage the callee's `depth`. `activity` null =
nothing to call (the callee is missing, has no steps, or recurses without a limit): the step writes nothing.

The callee is looked up by id when the step runs, not when it is built: an activity may call itself or one the loader
builds after it. Team workers that call an activity run the same step (`step`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mbse_runtime import compose
from mbse_runtime.handlers import LoadContext, StepFunction
from mbse_runtime.ir.values import compile_value


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    return step(node, load)


def step(spec: Mapping[str, Any], load: LoadContext) -> StepFunction:
    """The call of a «callActivity» step or an activity worker (`spec` holds activity, args, results, max_depth and
    recursive)."""
    activity_id = spec["activity"]
    if activity_id is None:

        def nothing(state: Mapping[str, Any]) -> dict[str, Any]:
            return {}

        return nothing

    if activity_id not in {a["id"] for a in load.model["activities"]}:
        from mbse_runtime.ir.load import IrError

        raise IrError(f"{spec['title']} calls activity {activity_id!r}, which the model does not have")
    activities = load.activities  # filled by the loader as it builds; complete before anything runs
    arguments = [
        (arg["param"], compile_value(arg["value"], load.expressions, where=f"{spec['title']}: arguments.{arg['param']}"))
        for arg in spec["args"]
    ]
    results = [(r["key"], r["param"], r["key"] in load.keys and load.keys[r["key"]].reducer == "append") for r in spec["results"]]
    options: dict[str, Any] = {"max_depth": spec["max_depth"], "recursive": spec["recursive"]}

    async def call(state: Mapping[str, Any]) -> dict[str, Any]:
        args = {param: value(state) for param, value in arguments}
        update, final = await compose.call(activities[activity_id], state, args=args, **options)
        for key, param, append in results:
            update[key] = [final.get(param)] if append else final.get(param)
        return update

    return call
