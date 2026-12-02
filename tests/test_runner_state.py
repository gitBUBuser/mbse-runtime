# SPDX-License-Identifier: Apache-2.0
"""What a generated program reads from its runners: the announce line and the state of an activity that never ran."""

from __future__ import annotations

import asyncio

import pytest

from mbse_runtime import runner
from mbse_runtime.graph import Activity
from mbse_runtime.keys import Key, table
from mbse_runtime.context import runtime as current


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("MBSE_MAX_RUNS", raising=False)
    current().runners.clear()
    yield
    current().runners.clear()


def activity() -> Activity:
    return Activity("Main", table([Key("n", 0)]), ())


def test_an_activity_that_never_ran_shows_its_keys_at_their_defaults():
    assert runner.ActivityRunner(current(), "Main", activity()).state == {"n": 0}


def test_a_program_that_runs_once_does_not_announce_its_run(capsys):
    quiet = runner.ActivityRunner(current(), "Main", activity(), announce=False)
    asyncio.run(quiet.run())
    assert capsys.readouterr().err == ""
    assert quiet.state == {"n": 0}

    asyncio.run(runner.ActivityRunner(current(), "Main", activity()).run())
    assert capsys.readouterr().err == "[Main] run 1 started\n"
