# SPDX-License-Identifier: Apache-2.0
"""The offline echo client and the helpers on top of it: byte-identical to today's `_echo`, no litellm."""

from __future__ import annotations

import asyncio
import os
import pathlib
import subprocess
import sys

import pytest
from llm_support import clean, tool_spec

import mbse_runtime
from mbse_runtime import llm
from mbse_runtime.context import runtime as current
from mbse_runtime.llm import offline

SRC = str(pathlib.Path(mbse_runtime.__file__).resolve().parent.parent)


def _python(code: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": SRC}
    env.pop("MBSE_LLM", None)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    return clean(monkeypatch)


ANSWER = {  # the structured answer as a JSON Schema
    "type": "object",
    "properties": {
        "reply": {"type": "string", "default": ""},
        "score": {"type": "integer", "default": 3},
        "tags": {"type": "array", "items": {"type": "string"}, "default": ["a"]},
        "note": {"type": "string", "default": "x"},
    },
}


def test_the_echo_repeats_the_prompt_with_the_node_name():
    assert offline.echo("Planner", "Be brief.") == "[Planner] Be brief."


def test_a_long_prompt_is_cut_at_300_characters():
    text = "x" * 350
    assert offline.echo("A", text) == "[A] " + "x" * 300 + "... (+50 chars)"
    assert offline.ECHO_LIMIT == 300


def test_call_llm_echoes_instructions_request_and_after_but_not_the_data():
    answer = asyncio.run(llm.call_llm("Agent", "Be brief.", {"secret": 1}, "What now?", "Thanks."))
    assert answer == "[Agent] Be brief.\n\nWhat now?\n\nThanks."


def test_empty_parts_are_left_out():
    assert asyncio.run(llm.call_llm("Agent", "Be brief.", {"k": 1})) == "[Agent] Be brief."
    assert asyncio.run(llm.call_llm("Agent", "", {}, "ask")) == "[Agent] ask"


def test_with_tools_offline_echoes_and_never_calls_a_tool():
    calls: list = []
    answer = asyncio.run(llm.call_llm_with_tools("Agent", "Use tools.", {}, [tool_spec("t", calls=calls)], "go"))
    assert answer == "[Agent] Use tools.\n\ngo"
    assert calls == []


def test_a_structured_answer_is_the_defaults_with_every_str_field_echoed():
    result = asyncio.run(llm.call_llm_structured("Agent", "Fill in.", {"d": 1}, ANSWER, "ask", draft="a draft"))
    text = "[Agent] Fill in.\n\nask"
    assert result == {"reply": text, "score": 3, "tags": ["a"], "note": text}


def test_the_client_is_picked_once_from_mbse_llm(monkeypatch):
    assert isinstance(current().llm.client(), llm.EchoClient)
    assert current().llm.client() is current().llm.client()
    for mode, expected in (
        ("", llm.EchoClient),
        ("offline", llm.EchoClient),
        ("fake", llm.FakeClient),
        ("live", llm.LiteLLMClient),
        ("claude", llm.LiteLLMClient),
    ):
        current().llm.set_client(None)
        monkeypatch.setenv("MBSE_LLM", mode)
        assert type(current().llm.client()) is expected, mode


def test_a_client_can_be_set_for_tests():
    class Mine(llm.EchoClient):
        pass

    current().llm.set_client(Mine())
    assert isinstance(current().llm.client(), Mine)


def test_importing_the_llm_layer_does_not_import_litellm():
    code = "import sys, mbse_runtime.llm, mbse_runtime.tools; assert 'litellm' not in sys.modules"
    result = _python(code)
    assert result.returncode == 0, result.stderr


def test_an_offline_run_never_loads_litellm():
    code = (
        "import asyncio, sys\n"
        "from mbse_runtime import Runtime, llm\n"
        "with Runtime().activate():\n"
        "    asyncio.run(llm.call_llm('A', 'p', {}))\n"
        "assert 'litellm' not in sys.modules\n"
    )
    result = _python(code)
    assert result.returncode == 0, result.stderr
