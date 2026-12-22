# SPDX-License-Identifier: Apache-2.0
"""The single-use record an affirmative answer of an «approval» step leaves for the tool call it covers.

A call step may name one approval step (`covered_by`: its id and the answer it accepts). When a person gives that step an
answer a call accepts, `record` leaves the answer for the place the step ran at: the run (or frame) path plus the loop and
for_each segments, so another loop turn, frame or item is another place. The covered call `take`s it before it is
dispatched: the gate then skips its own question, once. One record per answer: a second covered call asks. A call that
accepts another answer is not covered by it. Any other outcome (a denial, a timeout, the question's default because nobody
could answer - even when the default is an accepted answer) clears a record left by an earlier answer. The records live in
the run's resources, so none outlives its top-level run.
"""

from __future__ import annotations

from mbse_runtime import context

_KEY = "approval_coverage"


def _records() -> dict[tuple[str, str], str] | None:
    resources = context.resources()
    if resources is None:
        return None
    found: dict[tuple[str, str], str] = resources.values.setdefault(_KEY, {})
    return found


def record(approval: str, answer: str) -> None:
    """A person gave the approval step `approval` an answer some call accepts, where the running step is."""
    found = _records()
    if found is not None:
        found[(context.place_path(), approval)] = answer


def clear(approval: str) -> None:
    """The approval step was answered (any answer): an earlier record of the same place is stale."""
    found = _records()
    if found is not None:
        found.pop((context.place_path(), approval), None)


def take(approval: str, accepted: str) -> bool:
    """Consumes the record of `approval` at the running step's place; False when there is none, or when it holds another
    answer than the `accepted` one (it stays for the call that accepts it)."""
    found = _records()
    key = (context.place_path(), approval)
    if found is None or found.get(key) != accepted:
        return False
    del found[key]
    return True
