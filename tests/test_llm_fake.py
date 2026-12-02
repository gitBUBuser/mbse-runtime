# SPDX-License-Identifier: Apache-2.0
"""The fake LLM (`MBSE_LLM=fake`, `MBSE_FAKE_LLM`): scripted turns, real tool calls, scripted failures, no replay."""

from __future__ import annotations

import asyncio
import json

import pytest
from llm_support import clean, in_run, tool_spec

from mbse_runtime import llm
from mbse_runtime.context import runtime as current


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    return clean(monkeypatch)


def script(monkeypatch, tmp_path, lines):
    path = tmp_path / "fake.json"
    path.write_text(json.dumps(lines), encoding="utf-8")
    monkeypatch.setenv("MBSE_LLM", "fake")
    monkeypatch.setenv("MBSE_FAKE_LLM", str(path))
    current().llm.set_client(None)


def run(coro):
    return asyncio.run(coro)


def test_scripted_answers_are_taken_in_turn_and_the_last_repeats(monkeypatch, tmp_path):
    script(monkeypatch, tmp_path, {"Agent": ["one", {"answer": "two"}]})
    answers = [run(llm.call_llm_with_tools("Agent", "p", {}, [])) for _ in range(3)]
    assert answers == ["one", "two", "two"]


def test_an_agent_without_a_script_echoes(monkeypatch, tmp_path):
    script(monkeypatch, tmp_path, {"Other": ["x"]})
    assert run(llm.call_llm_with_tools("Agent", "Be brief.", {}, [])) == "[Agent] Be brief."


def test_plain_and_structured_calls_echo_even_for_a_scripted_agent(monkeypatch, tmp_path):
    script(monkeypatch, tmp_path, {"Agent": ["scripted"]})
    assert run(llm.call_llm("Agent", "Be brief.", {})) == "[Agent] Be brief."


def test_no_script_file_at_all_echoes(monkeypatch):
    monkeypatch.setenv("MBSE_LLM", "fake")
    current().llm.set_client(None)
    assert run(llm.call_llm_with_tools("Agent", "p", {}, [tool_spec("t")])) == "[Agent] p"


def test_tool_calls_really_run_and_the_answer_follows(monkeypatch, tmp_path):
    calls: list = []
    script(monkeypatch, tmp_path, {"Agent": [{"tool_calls": [{"name": "git", "args": {"x": 1}}, {"name": "ls"}], "answer": "done"}]})
    answer = run(llm.call_llm_with_tools("Agent", "p", {}, [tool_spec("git", "g", calls), tool_spec("ls", "l", calls)]))
    assert answer == "done"
    assert calls == [("git", {"x": 1}), ("ls", {})]


def test_an_unknown_scripted_tool_is_reported_not_raised(monkeypatch, tmp_path):
    script(monkeypatch, tmp_path, {"Agent": [{"tool_calls": [{"name": "nope"}], "answer": "ok"}]})
    assert run(llm.call_llm_with_tools("Agent", "p", {}, [])) == "ok"


def test_a_scripted_error_raises_that_class(monkeypatch, tmp_path):
    script(monkeypatch, tmp_path, {"Agent": [{"error": {"class": "ValueError", "message": "boom"}}, "after"]})
    with pytest.raises(ValueError, match="boom"):
        run(llm.call_llm_with_tools("Agent", "p", {}, []))
    assert run(llm.call_llm_with_tools("Agent", "p", {}, [])) == "after"  # the failed turn counted


def test_an_unknown_error_class_is_made_up_by_name(monkeypatch, tmp_path):
    script(monkeypatch, tmp_path, {"Agent": [{"error": {"class": "MyOwnError", "message": "m"}}]})
    with pytest.raises(Exception) as caught:
        run(llm.call_llm_with_tools("Agent", "p", {}, []))
    assert type(caught.value).__name__ == "MyOwnError"


def test_a_failing_turn_falls_back_to_the_next_scripted_line(monkeypatch, tmp_path, capsys):
    script(monkeypatch, tmp_path, {"Agent": [{"error": {"class": "RateLimitError", "message": "slow down"}}, "from the fallback"]})
    current().llm.configure(default_model="claude-a", fallbacks={"Agent": (("claude-b",), ("rate-limit",))})
    assert run(llm.call_llm_with_tools("Agent", "p", {}, [])) == "from the fallback"
    assert capsys.readouterr().err == "[Agent] claude-a failed (rate-limit): slow down - falling back to claude-b\n"


def test_a_turn_with_an_approval_runs_each_tool_once(monkeypatch, tmp_path):
    """The question is awaited, nothing before it runs twice."""
    calls: list = []
    asked: list = []

    async def ask(**kwargs):
        asked.append(kwargs)
        return "allow once"

    monkeypatch.setattr(current().approvals, "ask", ask)
    script(monkeypatch, tmp_path, {"Agent": [{"tool_calls": [{"name": "free"}, {"name": "git", "args": {"c": "status"}}], "answer": "ok"}]})
    current().llm.configure(tool_approvals={"git": ("always", (), "")})
    tools = [tool_spec("free", calls=calls), tool_spec("git", calls=calls)]
    with in_run():
        assert run(llm.call_llm_with_tools("Agent", "p", {}, tools)) == "ok"
    assert calls == [("free", {}), ("git", {"c": "status"})]
    assert len(asked) == 1
