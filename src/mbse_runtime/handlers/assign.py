# SPDX-License-Identifier: Apache-2.0
"""«assign»: `key = expression` lines in order.

The scope is a shallow copy of the state; each line's value is computed on the scope, so a line sees the values
assigned above it. The step writes the distinct assigned keys that are keys of the activity, in first-assigned order,
each with its last value (an append key gets it as one item). A failing line fails the step. A requirement rule reads
the step's `output` as a dict of every key the lines assigned (to their last values), whether or not the key is written.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mbse_runtime import keys as keys_mod
from mbse_runtime import pipeline, stepio
from mbse_runtime.handlers import LoadContext, StepFunction
from mbse_runtime.ir.values import compile_value


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    lines = [
        (line["key"], compile_value(line["value"], load.expressions, where=f"{node['title']}: {line['text']}")) for line in node["lines"]
    ]
    written = [key for key in dict.fromkeys(key for key, _ in lines) if key in load.keys]
    assigned = list(dict.fromkeys(key for key, _ in lines))
    keys = load.keys

    def assign(state: Mapping[str, Any]) -> dict[str, Any]:
        scope = dict(state)
        for key, value in lines:
            scope[key] = value(scope)
            stepio.outputs({key: scope[key]})  # each line as it is computed: a failing line leaves the ones before it
        pipeline.set_output({key: scope[key] for key in assigned})
        return {key: keys_mod.wrap_write(keys, key, scope[key]) for key in written}

    return assign
