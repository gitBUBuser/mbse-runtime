# SPDX-License-Identifier: Apache-2.0
"""Every contract case, in group order."""

from __future__ import annotations

from contracts.case import Case


def all_cases() -> list[Case]:
    from contracts import calls, debug, failures, flow, frames, limits, loops, regions, routes, state

    found = [case for group in (flow, state, routes, failures, regions, loops, debug, limits, calls, frames) for case in group.cases.cases]
    ids = [case.id for case in found]
    if len(ids) != len(set(ids)):
        raise ValueError("two cases have one id")
    return found
