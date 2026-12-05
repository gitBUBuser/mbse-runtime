# SPDX-License-Identifier: Apache-2.0
"""Property tests of the token-flow rules (`contracts/generate.py`): random explicit series-parallel activities."""

from __future__ import annotations

import asyncio
import os
import random

import pytest

from contracts.generate import Generator, attach, reference
from mbse_runtime import scheduler
from mbse_runtime.context import runtime
from mbse_runtime.errors import ParallelWriteError, StepLimitError

SEEDS = int(os.environ.get("MBSE_CONTRACT_SEEDS", "200"))
START = {"log": ["in"]}
pytestmark = pytest.mark.unchecked_events

BIGGEST = 150  # a generated model that needs more steps is replaced by the next seed's


def generated(seed: int, conflict: bool = False):
    for attempt in range(50):
        built = Generator(seed + 100_000 * attempt, conflict).build()
        if conflict:
            return built, 0
        _, steps = reference(built, START)
        if steps <= BIGGEST:
            return built, steps
    raise AssertionError("no small model found")


def delays(seed: int, run: int):
    """A duration per step (turns of the event loop), fixed for the run: every run of a model has its own timing."""

    def pause(name: str) -> int:
        return random.Random(f"{seed}/{run}/{name}").choice([0, 0, 1, 2, 5, 12])

    return pause


def run(built, seed: int, run_number: int, max_steps: int | None = None):
    act = attach(built, delays(seed, run_number), max_steps)
    return asyncio.run(scheduler.run_activity(runtime(), act, START))


@pytest.mark.parametrize("seed", range(SEEDS))
def test_a_generated_activity_is_deterministic_terminates_and_obeys_the_join_law(seed):
    built, steps = generated(seed)
    wanted, _ = reference(built, START)
    # terminates, exactly at its step limit: enough steps run; one fewer fails
    for number, limit in enumerate((steps, None)):
        assert run(built, seed, number, limit) == wanted, f"seed {seed}, limit {limit}"
    with pytest.raises(StepLimitError):
        run(built, seed, 9, steps - 1)
    # deterministic: three runs with different timing, one state (the join law: the sequential reference's)
    for number in (11, 12, 13):
        assert run(built, seed, number) == wanted, f"seed {seed}, run {number}"


@pytest.mark.parametrize("seed", range(SEEDS // 2))
def test_two_parallel_branches_writing_one_plain_key_always_conflict(seed):
    built, _ = generated(seed, conflict=True)
    for number in (1, 2, 3):
        with pytest.raises(ParallelWriteError, match="both wrote 'shared' in parallel branches"):
            run(built, seed, number)
