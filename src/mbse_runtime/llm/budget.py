# SPDX-License-Identifier: Apache-2.0
"""Counting model calls, tokens and cost; the budgets and the concurrency limit, per runtime.

- `RuntimeConfig.process_llm_calls` (--max-llm-calls, MBSE_MAX_LLM_CALLS) limits the whole program (every client
  counts, echo and fake too).
- a call made inside an inner step of the acting step's turn or of a frame (llm/trace.py) has `frame` and `path` on its
  `llm_usage` event; `node`, `step` and `run_path` still name the acting step, which the usage is charged to.
- settings `budgets.llm_calls_per_run`, `budgets.tokens_per_run`, `budgets.cost_per_run` limit one top-level run; the
  counters live in that run's `RunResources` (`values["llm_budget"]`), so a call or map inside it shares them.
- Reaching a limit emits an `error` event and raises `errors.RunBudgetExceeded` (per run: ends that run only)
  or `errors.BudgetExceeded` (the program's: ends it); no flow catches either.
- settings `limits.llm_concurrency` caps the model calls in flight (an `asyncio.Semaphore` per event loop).
"""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from mbse_runtime import context
from mbse_runtime.errors import BudgetExceeded, RunBudgetExceeded
from mbse_runtime.llm.protocol import Usage
from mbse_runtime.llm.trace import inner_step_of

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime


class Budget:
    """The model-call counters and limits of one runtime."""

    def __init__(self, rt: Runtime) -> None:
        self._rt = rt
        self._totals: dict[str, Any] = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "cost": 0.0}
        self._no_run: dict[str, Any] = {"calls": 0, "tokens": 0, "cost": 0.0}  # the counters of calls made outside a run
        self._loops: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]] = weakref.WeakKeyDictionary()

    def totals(self) -> dict[str, Any]:
        """The program's totals: calls, input_tokens, output_tokens, cached_tokens, cost (a copy)."""
        return dict(self._totals)

    def _bucket(self) -> dict[str, Any]:
        resources = context.resources()
        if resources is None:
            return self._no_run
        return resources.values.setdefault("llm_budget", {"calls": 0, "tokens": 0, "cost": 0.0})

    def _limit(self, name: str, parse: Any) -> Any:
        value = self._rt.settings.setting(f"budgets.{name}", parse=parse)
        return value if value else None  # 0 / absent = no limit

    def _stop(self, message: str) -> None:
        self._rt.events.emit("error", message=message)
        raise RunBudgetExceeded(message)

    def _stop_program(self, event_message: str, error_message: str) -> None:
        """The program's budget: the event and the exception carry different texts (the recorded goldens contain both)."""
        self._rt.events.emit("error", message=event_message)
        raise BudgetExceeded(error_message)

    def starting(self, node: str) -> None:
        """Counts one model call; raises BudgetExceeded when a budget is already used up. Tokens and cost are known only
        after a call, so those budgets stop the call after the one that crossed them."""
        process = self._rt.config.process_llm_calls
        if process and self._totals["calls"] >= process:
            self._stop_program(f"LLM call budget of {process} reached before {node}", f"MBSE_MAX_LLM_CALLS={process} reached before {node}")
        bucket = self._bucket()
        if (calls := self._limit("llm_calls_per_run", int)) and bucket["calls"] >= calls:
            self._stop(f"LLM call budget of {calls} per run reached before {node}")
        if (tokens := self._limit("tokens_per_run", int)) and bucket["tokens"] >= tokens:
            self._stop(f"LLM token budget of {tokens} per run reached before {node}")
        if (cost := self._limit("cost_per_run", float)) and bucket["cost"] >= cost:
            self._stop(f"LLM cost budget of ${cost} per run reached before {node}")
        self._totals["calls"] += 1
        bucket["calls"] += 1

    def done(self, node: str, usage: Usage | None = None, **details: Any) -> None:
        """Adds a finished call's usage and emits `llm_usage`: `node` (the running step's id), `step` (the agent's name),
        the program's totals (`calls`, `input_tokens`, `output_tokens`, `cached_tokens`, `cost`), this call's own
        (`call`), the `details` (the engine's `model` and `context`) and, inside an inner step of the running step's
        turn, `frame` and `path` (the inner step's run path)."""
        usage = usage or Usage()
        totals = self._totals
        totals["input_tokens"] += usage.input_tokens or 0
        totals["output_tokens"] += usage.output_tokens or 0
        totals["cached_tokens"] += usage.cached_tokens or 0
        totals["cost"] += usage.cost or 0.0
        bucket = self._bucket()
        bucket["tokens"] += (usage.input_tokens or 0) + (usage.output_tokens or 0)
        bucket["cost"] += usage.cost or 0.0
        running = context.current_node()
        call = {
            "input_tokens": usage.input_tokens or 0,
            "output_tokens": usage.output_tokens or 0,
            "cached_tokens": usage.cached_tokens or 0,
            "cost": usage.cost or 0.0,
        }
        inner = inner_step_of(running)
        acting = context.acting_step()
        frame = context.current_frame()
        if frame is not None:  # a model step of a frame: charged to the step the frame acts as, tagged with the inner path
            where = {"frame": frame.fields(), "path": context.place_path()}
        elif inner is not None:  # a synthesized inner step of an agent turn
            where = {"frame": dict(inner.frame), "path": inner.path}
        else:  # a step inside a loop or for_each: its place's path (`context.placed`)
            where = context.placed()
        self._rt.events.emit(
            "llm_usage", node=acting.id if acting is not None else node, step=node, **totals, call=call, **details, **where
        )

    def read_settings(self) -> None:
        """The budgets and the concurrency limit, read when a run starts so that their overrides are listed then."""
        for name, parse in (("llm_calls_per_run", int), ("tokens_per_run", int), ("cost_per_run", float)):
            self._limit(name, parse)
        self._rt.settings.setting("limits.llm_concurrency", parse=int)

    @asynccontextmanager
    async def limiter(self) -> AsyncGenerator[None, None]:
        """Holds one of the `limits.llm_concurrency` places while a model call is in flight (no limit: no wait)."""
        limit = self._rt.settings.setting("limits.llm_concurrency", parse=int)
        if not limit or limit < 1:
            yield
            return
        loop = asyncio.get_running_loop()
        held = self._loops.get(loop)
        if held is None or held[0] != limit:
            held = (limit, asyncio.Semaphore(limit))
            self._loops[loop] = held
        async with held[1]:
            yield
