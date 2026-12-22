# SPDX-License-Identifier: Apache-2.0
"""The single-use record an affirmative answer of an «approval» step leaves for the tool call it covers.

A call step may name one approval step (`covered_by`: its id and the answer it accepts). When that step's answer equals
the accepted one, `record` leaves a record for the place the step ran at: the run (or frame) path plus the loop and
for_each segments, so another loop turn, frame or item is another place. The covered call `take`s it before it is
dispatched: the gate then skips its own question, once. One record per answer: a second covered call asks. Any other
answer (a denial, the question's default, a timeout) clears a record left by an earlier answer. The records live in the
run's resources, so none outlives its top-level run.
"""

from __future__ import annotations

from mbse_runtime import context

_KEY = "approval_coverage"


def _records() -> set[tuple[str, str]] | None:
    resources = context.resources()
    if resources is None:
        return None
    found: set[tuple[str, str]] = resources.values.setdefault(_KEY, set())
    return found


def record(approval: str) -> None:
    """The approval step `approval` was answered with an accepted answer where the running step is."""
    found = _records()
    if found is not None:
        found.add((context.place_path(), approval))


def clear(approval: str) -> None:
    """The approval step was answered (any answer): an earlier record of the same place is stale."""
    found = _records()
    if found is not None:
        found.discard((context.place_path(), approval))


def take(approval: str) -> bool:
    """Consumes the record of `approval` at the running step's place; False when there is none."""
    found = _records()
    key = (context.place_path(), approval)
    if found is None or key not in found:
        return False
    found.discard(key)
    return True
