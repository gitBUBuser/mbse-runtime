# SPDX-License-Identifier: Apache-2.0
"""mbse_runtime: runs activity models described as data (model.json) and the packages exported with them.

ARCHITECTURE.md walks through a run.

A package describes its program as a `Manifest` and runs it with `cli.main(manifest)`; one `Runtime` owns all state.
Generated code imports these names: renaming or removing one means changing the exporter too.
"""

from __future__ import annotations

from mbse_runtime._version import __version__
from mbse_runtime.compose import (
    Team,
    call,
    collect_pins,
    map_items,
    merge_updates,
    next_in_order,
    pick_worker,
    run_team,
    subgraph_update,
    team_lines,
)
from mbse_runtime.config import RuntimeConfig
from mbse_runtime.context import current_node, current_run, run_path, run_state
from mbse_runtime.errors import (
    ApprovalTimeout,
    BudgetExceeded,
    CodeRejected,
    LlmError,
    ParallelWriteError,
    RecursionLimitError,
    RequirementViolation,
    RunBudgetExceeded,
    StepLimitError,
    Stopped,
)
from mbse_runtime.graph import END, Activity, Catch, Control, Node, Region, Retry
from mbse_runtime.keys import Key
from mbse_runtime.program import ActivityPlan, After, Every, FileChanged, Manifest, OnSignal, ResourceChanged, Webhook
from mbse_runtime.runtime import Runtime
from mbse_runtime.scheduler import run_activity

__all__ = [
    "__version__",
    "END",
    "Activity",
    "ActivityPlan",
    "After",
    "ApprovalTimeout",
    "BudgetExceeded",
    "Catch",
    "Control",
    "CodeRejected",
    "Every",
    "FileChanged",
    "Key",
    "LlmError",
    "Manifest",
    "Node",
    "OnSignal",
    "ParallelWriteError",
    "Region",
    "RecursionLimitError",
    "RequirementViolation",
    "ResourceChanged",
    "Retry",
    "RunBudgetExceeded",
    "Runtime",
    "RuntimeConfig",
    "StepLimitError",
    "Stopped",
    "Team",
    "Webhook",
    "call",
    "collect_pins",
    "current_node",
    "current_run",
    "map_items",
    "merge_updates",
    "next_in_order",
    "pick_worker",
    "run_activity",
    "run_path",
    "run_state",
    "run_team",
    "subgraph_update",
    "team_lines",
]
