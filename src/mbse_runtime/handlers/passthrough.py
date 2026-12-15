# SPDX-License-Identifier: Apache-2.0
"""Steps that write nothing: «router» (its outgoing edges carry the guards; the loader builds its route) and `pass`
(a data store, a step with nothing wired)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mbse_runtime.handlers import LoadContext, StepFunction, reads_only


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    @reads_only
    def nothing(state: Mapping[str, Any]) -> dict[str, Any]:
        return {}

    return nothing
