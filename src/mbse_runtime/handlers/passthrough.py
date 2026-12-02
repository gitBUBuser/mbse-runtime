# SPDX-License-Identifier: Apache-2.0
"""Steps that write nothing: «router» (its outgoing edges carry the guards; the loader builds its route) and `pass`
(a data store, a step with nothing wired)."""

from __future__ import annotations

from typing import Any, Mapping

from mbse_runtime.handlers import LoadContext, StepFunction


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    def nothing(state: Mapping[str, Any]) -> dict[str, Any]:
        return {}

    return nothing
