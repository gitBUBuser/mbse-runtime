# SPDX-License-Identifier: Apache-2.0
"""Exceptions the runtime raises. Class names matter: an exception flow can catch a failure by class name (or a
class of its MRO), and the error categories are partly read from names (`failures` module)."""

from __future__ import annotations


class RecursionLimitError(RuntimeError):
    """An activity called itself deeper than its max recursion depth (category `recursion-limit`)."""


class StepLimitError(RecursionError):
    """A run started more steps than its activity's `max_steps` (the step limit), or a team more turns than its own. A
    RecursionError, so a clause naming RecursionError still catches it in the step that called the activity."""


class RoundsExhausted(RuntimeError):
    """A loop used all its rounds and its flow went back for another, with `when_rounds_run_out` = fail (category
    `rounds-exhausted`). Raised before anything of the next round runs; a catch clause or retry names it like any
    category."""

    mbse_category = "rounds-exhausted"


class ParallelWriteError(RuntimeError):
    """Two steps in parallel branches wrote the same plain (last-value) key - a modelling error (checker: parallel-write).
    Raised by the join (or at the run's end), so the activity's own handlers never see it; it leaves a called activity
    like any other failure."""


class ReadOnlyKeyError(RuntimeError):
    """A step wrote a read-only key: an `in` parameter of its activity (the caller's input stays as it was passed). A
    modelling error (checker: read-only-key), raised in the step's own commit so its clauses can catch it; it is never
    retried and the write is never dropped silently."""


class CallTypeError(TypeError):
    """A value a call step passed to an activity, or took back from it, does not have the type the activity declares for
    that key (category `python`: a clause naming CallTypeError or TypeError catches it)."""

    mbse_category = "python"


class RequirementViolation(AssertionError):
    """A SysML <<requirement>> did not hold at runtime (category `requirement-violated`)."""


class CodeRejected(Exception):
    """Patched code that did not pass the safety gate: its syntax, its signature or its test cases."""


class LlmError(Exception):
    """A model call that did not give a usable answer: a refusal, a content-filter stop, an unparsable structured
    answer (category `llm`). Live runs only; offline clients never raise it."""


class ToolHandleError(ValueError):
    """A tool handle a step was given that no `list_tools` step of the run made (forged, or kept from another run), or
    one that was changed after it was made (category `tool`)."""

    mbse_category = "tool"


class ApprovalTimeout(TimeoutError):
    """No answer to an approval request before it expired, on a step whose clauses name `timeout` (category `timeout`)."""


class BudgetExceeded(BaseException):
    """A budget (LLM calls, tokens, cost) was reached. A stop, not a failure: it derives from BaseException so no
    exception flow, retry or call node catches it."""


class RunBudgetExceeded(BudgetExceeded):
    """A per-run budget (`llm_calls_per_run`, `tokens_per_run`, `cost_per_run`) was reached. It ends only the top-level
    run it belongs to: `ActivityRunner.run` catches it and takes the next trigger firing. The process budget
    (`MBSE_MAX_LLM_CALLS`) stays a plain `BudgetExceeded` that stops the whole program. Being a subclass, it must be
    caught before `BudgetExceeded`."""


class Stopped(Exception):
    """The program was stopped (`Runtime.stop`): by the IDE's `stop` command ("stop"), a lost IDE connection
    ("disconnected") or SIGINT / SIGTERM / SIGBREAK ("signal"). Raised by `Runtime.run_program` after every `finally`
    has run; `cli` prints "Stopped." and exits 0. Its argument is the reason."""

    @property
    def reason(self) -> str:
        return str(self.args[0]) if self.args else ""


class AnswerRejected(LookupError):
    """A `fire` command's answer to an «approval» step did not count (not one of the options, or already settled). The
    `approval_rejected` event says why; the IDE channel answers the `fire` command with ANSWER_REJECTED."""

    def __init__(self, node: str, outcome: str) -> None:
        super().__init__(f"{node}: the answer did not count ({outcome})")
        self.outcome = outcome
