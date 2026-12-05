# SPDX-License-Identifier: Apache-2.0
"""«raise»: fails with the value it is handed (UML RaiseExceptionAction).

The value is an error dict (its type, message and step are kept) or any other value (its text is the message);
`error_type` names a failure category or an exception class, and "" takes it from the value. The step has no flow out.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mbse_runtime import usercode
from mbse_runtime.handlers import LoadContext, StepFunction
from mbse_runtime.ir.values import compile_value


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    title = node["title"]
    error_type = node["error_type"]
    value = compile_value(node["value"], load.expressions, where=f"{title}: value")

    def raise_error(state: Mapping[str, Any]) -> dict[str, Any]:
        raise usercode.raised_error(value(state), error_type, title)

    return raise_error
