# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio

import pytest
from core_support import wire, without_order

from mbse_runtime import requirements
from mbse_runtime.errors import RequirementViolation
from mbse_runtime.context import runtime as current


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    current().requirements.results.clear()
    monkeypatch.delenv("MBSE_REQUIREMENTS", raising=False)
    yield
    current().requirements.results.clear()


def test_verified_line_and_result(capsys):
    requirements.verify_requirement("R1", "Must be fast", True)
    assert capsys.readouterr().err == "[R1] VERIFIED: Must be fast\n"
    assert current().requirements.results == {"R1": True}


def test_violation_raises(capsys):
    with pytest.raises(RequirementViolation, match="R2 violated: Needs data"):
        requirements.verify_requirement("R2", "Needs data", False)
    assert capsys.readouterr().err == "[R2] VIOLATED: Needs data\n"
    assert current().requirements.results == {"R2": False}


def test_warn_reports_instead_of_raising(monkeypatch, capsys):
    monkeypatch.setenv("MBSE_REQUIREMENTS", "warn")
    requirements.verify_requirement("R2", "Needs data", False)
    assert "VIOLATED" in capsys.readouterr().err


def test_strict_raises_even_in_warn_mode(monkeypatch):
    monkeypatch.setenv("MBSE_REQUIREMENTS", "warn")
    with pytest.raises(RequirementViolation):
        requirements.verify_requirement("R2", "Needs data", False, strict=True)


def test_live_event(capsys):
    seen = wire()
    requirements.verify_requirement("R1", "x", True)
    assert [without_order(e) for e in seen] == [{"type": "requirement_checked", "run_path": "", "requirement": "R1", "satisfied": True}]
    assert capsys.readouterr().out == ""


def test_holds_treats_errors_as_not_holding():
    assert requirements.holds(lambda: 1 == 1) is True
    assert requirements.holds(lambda: len(None)) is False  # type: ignore[arg-type]
    assert requirements.holds(lambda: []) is False


def test_with_requirements_sync_and_async():
    seen = []

    def check(state, update):
        seen.append((dict(state), dict(update)))

    def step(state):
        return {"a": 1}

    async def astep(state):
        return None

    assert requirements.with_requirements(step, check)({"s": 0}) == {"a": 1}
    assert asyncio.run(requirements.with_requirements(astep, check)({"s": 1})) is None
    assert seen == [({"s": 0}, {"a": 1}), ({"s": 1}, {})]


def test_results_line():
    current().requirements.results["R1"] = True
    assert current().requirements.results_line() == 'Requirements: {\n  "R1": true\n}'
