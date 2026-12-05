# SPDX-License-Identifier: Apache-2.0
"""«assign»: `key = expression` lines in order.

The scope is a shallow copy of the state; each line's value is computed on the scope, so a line sees the values
assigned above it. The step writes the distinct assigned keys that are keys of the activity, in first-assigned order,
each with its last value (an append key gets it as one item). A failing line fails the step.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mbse_runtime.handlers import LoadContext, StepFunction
from mbse_runtime.ir.values import compile_value


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    lines = [
        (line["key"], compile_value(line["value"], load.expressions, where=f"{node['title']}: {line['text']}")) for line in node["lines"]
    ]
    written = [key for key in dict.fromkeys(key for key, _ in lines) if key in load.keys]
    append = {key for key in written if load.keys[key].reducer == "append"}

    def assign(state: Mapping[str, Any]) -> dict[str, Any]:
        scope = dict(state)
        for key, value in lines:
            scope[key] = value(scope)
        return {key: [scope[key]] if key in append else scope[key] for key in written}

    return assign
