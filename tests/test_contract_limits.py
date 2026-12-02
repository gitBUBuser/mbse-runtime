# SPDX-License-Identifier: Apache-2.0
"""The step limit as a matrix (`contracts/limits.py`): a chain of L steps under a limit of N, with a wait for a person or the
debugger at the first / middle / last step, at the top level, in a called activity, as the caller of one and as a team's activity worker."""

from __future__ import annotations

import pytest

from contracts import limits
from mbse_runtime.context import runtime

pytestmark = pytest.mark.unchecked_events  # hundreds of tiny runs: the events are checked by the other suites


@pytest.mark.parametrize("wait", limits.WAITS)
@pytest.mark.parametrize("placement", limits.PLACEMENTS)
def test_a_run_succeeds_iff_its_own_steps_are_within_its_own_limit(placement, wait, monkeypatch):
    monkeypatch.setenv("MBSE_APPROVAL", "yes")
    runtime().settings.reload()
    wrong = [
        f"{placement} L={length} N={limit} {wait}@{at}: {found}"
        for length in limits.LENGTHS
        for limit in limits.LIMITS
        for at in limits.positions(length, wait)
        if (found := limits.run(placement, length, limit, wait, at))
    ]
    assert not wrong, "\n".join(wrong[:20])
