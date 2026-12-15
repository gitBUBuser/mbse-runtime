# SPDX-License-Identifier: Apache-2.0
"""Failures: the category a handler sees, which clause catches what, the error dict, and retry waits.

The dry run has the same rules: the category names are part of the model
(clauses name them), so they cannot change here alone. A failure is tagged where it is first raised (`mbse_type`,
`mbse_step` on the exception object), so it keeps its category and step when it leaves a called activity. Only
`Exception`s are failures: BaseExceptions (BudgetExceeded, asyncio.CancelledError, KeyboardInterrupt) pass through
every retry and clause untouched.
"""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import functools
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from mbse_runtime.clock import Clock

CATEGORIES: tuple[str, ...] = (
    "any",
    "timeout",
    "tool",
    "llm",
    "python",
    "recursion-limit",
    "requirement-violated",
    "routing",
    "rounds-exhausted",
)

MAX_RETRY_WAIT = 128.0  # real seconds: the longest wait between two tries


def _names(error: BaseException) -> set[str]:
    return {cls.__name__ for cls in type(error).__mro__}


def category(error: BaseException, kind: str) -> str:
    """The exception type a handler sees: a recursion limit, a violated requirement or a timeout, else the category
    the exception's class names (`mbse_category`, e.g. McpError's `tool`), else the step's own kind - unless the
    failure was tagged where it was first raised."""
    tagged = getattr(error, "mbse_type", None)
    if tagged:
        return tagged
    names = _names(error)
    if "RecursionLimitError" in names:
        return "recursion-limit"
    if "RequirementViolation" in names:
        return "requirement-violated"
    if isinstance(error, TimeoutError) or any("Timeout" in name for name in names):
        return "timeout"
    own = getattr(type(error), "mbse_category", None)
    if own in CATEGORIES and own != "any":
        return own
    return kind


def catches(error: BaseException, kind: str, types: tuple[str, ...] | list[str]) -> bool:
    """Whether a clause (or retry) for these types takes the failure: "any", its category, or one of its classes by
    name (`ValueError`, `builtins.ValueError`; a dotted name also matches its last part)."""
    found = category(error, kind)
    mro = type(error).__mro__
    classes = {cls.__name__ for cls in mro} | {f"{cls.__module__}.{cls.__qualname__}" for cls in mro}
    return any(t in ("any", found) or (t not in CATEGORIES and (t in classes or t.rsplit(".", 1)[-1] in classes)) for t in types)


def attach(error: BaseException, **attrs: Any) -> None:
    """Attaches runtime metadata attributes (`mbse_type`, `mbse_step`, ...) to an exception."""
    for name, value in attrs.items():
        setattr(error, name, value)


def tag(error: BaseException, kind: str, step: str, path: str | None = None) -> None:
    """Marks a failure with its category and step. The first tag wins, so the step that raised it stays named on the
    way out of every call around it (an untaggable one stays as it is). `path`: the inner step's full path, for a
    failure inside a frame (`step` is then the step the frame acts as)."""
    if getattr(error, "mbse_type", None) is None:
        with contextlib.suppress(AttributeError):
            attach(error, mbse_type=category(error, kind), mbse_step=step)
            if path:
                attach(error, mbse_path=path)


def error_info(error: BaseException, kind: str, step: str, attempts: int = 1) -> dict[str, Any]:
    """What a handler finds in its error key: the type, the message, the step that raised it and how often the
    catching step was tried; a failure inside a frame adds the inner step's `path`; a failure of a <<code>> step's code adds that code, its inputs and the traceback."""
    info: dict[str, Any] = {
        "type": category(error, kind),
        "message": str(error),
        "step": getattr(error, "mbse_step", step),
        "attempts": max(attempts, 1),
    }
    path = getattr(error, "mbse_path", None)
    if path:
        info["path"] = path  # a failure inside a frame: the step it acts as is `step`, the inner step's full path this
    code = getattr(error, "mbse_code", None)
    if code is not None:
        info["code"] = code
        info["inputs"] = getattr(error, "mbse_inputs", {})
        info["traceback"] = getattr(error, "mbse_traceback", "")
    return info


def retry_wait(interval: float, backoff: float, failed: int) -> float:
    """The model seconds to wait after failed try `failed` (1-based): interval x backoff^(failed - 1)."""
    return max(0.0, interval) * (max(1.0, backoff) ** max(0, failed - 1))


async def wait_before_retry(clock: Clock, interval: float, backoff: float, failed: int) -> None:
    """Waits before the next try, scaled by the runtime's time scale and capped at 128 real seconds (the longest wait
    between two tries)."""
    seconds = retry_wait(interval, backoff, failed)
    if clock.scaled(seconds) > MAX_RETRY_WAIT:
        await asyncio.sleep(MAX_RETRY_WAIT)
        return
    await clock.sleep(seconds, own=True)  # the step is running: Step need not allow this jump


@functools.lru_cache(maxsize=256)
def _synth_error_class(
    name: str,
    bases: tuple[type[Exception], ...],
    attrs: tuple[tuple[str, Any], ...],
) -> type[Exception]:
    return cast("type[Exception]", type(name, bases, dict(attrs)))


def make_error(
    name: str,
    message: str,
    *,
    bases: tuple[type[Exception], ...] = (Exception,),
    use_builtins: bool = True,
    attrs: Mapping[str, Any] | None = None,
) -> Exception:
    """Builds an exception by class name, reusing a matching builtin `Exception` subclass when `use_builtins` is true
    and no extra class attributes are requested, otherwise instantiating a cached synthetic subclass of `bases`."""
    short = name.rsplit(".", 1)[-1] or bases[0].__name__
    if use_builtins and not attrs:
        found = getattr(builtins, short, None)
        if isinstance(found, type) and issubclass(found, Exception):
            with contextlib.suppress(Exception):
                return found(message)
    frozen_attrs = tuple(sorted(attrs.items())) if attrs else ()
    cls = _synth_error_class(short, bases, frozen_attrs)
    return cls(message)
