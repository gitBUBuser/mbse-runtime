# SPDX-License-Identifier: Apache-2.0
"""SysML <<requirement>> checks at runtime: `verify_requirement`, `with_requirements`, `holds`.

Each failed check writes a stderr line and raises `RequirementViolation`; `MBSE_REQUIREMENTS=warn` only warns. A
check with `strict=True` (the step has a handler or retry naming `requirement-violated`) raises even in warn mode,
so the handler sees it. The results of one runtime are kept in its `Requirements` for the closing line.
"""

from __future__ import annotations

import inspect
import json
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from mbse_runtime import context
from mbse_runtime.errors import RequirementViolation

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime


class Requirements:
    """The requirement results of one runtime: requirement id -> its last result."""

    def __init__(self, rt: Runtime) -> None:
        self._rt = rt
        self.results: dict[str, bool] = {}

    def verify(self, requirement_id: str, text: str, satisfied: bool, strict: bool = False) -> None:
        self.results[requirement_id] = satisfied
        node = context.current_node()
        where = {"node": node.id} if node is not None else {}  # the step whose output it checked
        self._rt.events.emit("requirement_checked", requirement=requirement_id, satisfied=satisfied, **where)
        print(f"[{requirement_id}] {'VERIFIED' if satisfied else 'VIOLATED'}: {text}", file=sys.stderr)
        if not satisfied and (strict or not self._rt.config.requirements_warn):
            raise RequirementViolation(f"{requirement_id} violated: {text}")

    def results_line(self) -> str:
        """The text of the closing stderr line: "Requirements: {json}"."""
        return "Requirements: " + json.dumps(self.results, indent=2)


def holds(check: Callable[[], Any]) -> bool:
    """Evaluates a validation rule; a rule that raises (e.g. len(None)) does not hold."""
    try:
        return bool(check())
    except Exception:
        return False


def verify_requirement(requirement_id: str, text: str, satisfied: bool, strict: bool = False) -> None:
    """Runtime check of a <<satisfy>> relation (MBSE_REQUIREMENTS=warn reports instead of raising, unless strict)."""
    context.runtime().requirements.verify(requirement_id, text, satisfied, strict)


def with_requirements(step: Callable[..., Any], check: Callable[[Any, Any], None]) -> Callable[..., Any]:
    """Wraps an activity step: after it runs, `check(state, update)` verifies the requirements it satisfies."""
    if inspect.iscoroutinefunction(step):

        async def run_async(state: Any) -> Any:
            update = await step(state)
            check(state, update or {})
            return update

        return run_async

    def run(state: Any) -> Any:
        update = step(state)
        check(state, update or {})
        return update

    return run
