# SPDX-License-Identifier: Apache-2.0
"""The tool loop and its approval gate: today's `call_tool` (llm/tool_call.py) / `_tool_gate` semantics on the awaited approval broker."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from llm_support import clean, in_run, tool_spec, with_hooks

from mbse_runtime import llm
from mbse_runtime.context import runtime as current
from mbse_runtime.llm import agent, gate
from mbse_runtime.llm.tool_call import call_tool


class Scripted:
    """A client that answers with the given replies in turn (the last one repeats) and keeps what it was asked."""

    def __init__(self, *replies: llm.Reply) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict[str, Any]]] = []

    async def complete(self, node, model, system, messages, tools=None, *, prompt=None, node_id=""):
        self.seen.append(json.loads(json.dumps(messages)))
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    async def complete_structured(self, node, model, system, messages, schema, *, prompt=None, node_id=""):
        raise NotImplementedError


def calling(*calls: tuple[str, str, dict[str, Any]]) -> llm.Reply:
    return llm.Reply("", [llm.ToolCall(i, n, a) for i, n, a in calls], stop_reason="tool_calls")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    return clean(monkeypatch)


@pytest.fixture
def asks(monkeypatch):
    """approvals.ask answered by the test (default: deny); every request is kept."""
    log: list[dict[str, Any]] = []
    answers: list[Any] = []

    async def ask(**kwargs):
        log.append(kwargs)
        return answers.pop(0) if answers else "deny"

    monkeypatch.setattr(current().approvals, "ask", ask)
    return log, answers


def run(coro):
    return asyncio.run(coro)


def test_the_loop_runs_calls_and_feeds_results_back():
    calls: list = []
    client = Scripted(calling(("c1", "echo", {"text": "hi"})), llm.Reply("all done"))
    current().llm.set_client(client)
    answer = run(llm.call_llm_with_tools("Agent", "sys", {"k": 1}, [tool_spec("echo", "echoed", calls)], "go"))
    assert answer == "all done"
    assert calls == [("echo", {"text": "hi"})]
    second = client.seen[1]
    assert second[0] == {"role": "user", "content": "go\n\nData store:\n" + json.dumps({"k": 1}, indent=2)}
    assert second[1]["tool_calls"][0] == {"id": "c1", "type": "function", "function": {"name": "echo", "arguments": '{"text": "hi"}'}}
    assert second[2] == {"role": "tool", "tool_call_id": "c1", "content": "echoed"}


def test_the_user_message_is_none_safe():
    assert agent.user_message(None, "", "") == "(no input)"
    assert agent.user_message(None, "a", "b") == "a\n\nb"
    assert agent.user_message({}, "", "", "d").endswith("Draft answer (structure it into the fields):\nd")


def test_rounds_are_limited_and_the_last_text_is_returned():
    current().llm.set_client(Scripted(llm.Reply("again", [llm.ToolCall("c", "t", {})])))
    current().llm.configure(max_tool_rounds=3)
    seen: list = []
    assert run(llm.call_llm_with_tools("Agent", "p", {}, [tool_spec("t", calls=seen)])) == "again"
    assert len(seen) == 2  # the last round's tools are not run: no model would see their results


def test_unknown_tool_failure_and_bad_arguments_are_told_to_the_model():
    by_name = {"boom": tool_spec("boom", ValueError("bad thing"))}
    assert run(call_tool(current(), "A", by_name, "nope", {})) == "Unknown tool 'nope'"
    assert run(call_tool(current(), "A", by_name, "boom", {})) == "Tool 'boom' failed: bad thing"
    client = Scripted(llm.Reply("", [llm.ToolCall("c", "boom", {}, error="its arguments were not a JSON object")]), llm.Reply("fine"))
    current().llm.set_client(client)
    assert run(llm.call_llm_with_tools("A", "p", {}, [tool_spec("boom")])) == "fine"
    assert client.seen[1][-1]["content"] == "Tool 'boom': its arguments were not a JSON object"


def test_a_failing_tool_fails_the_step_tagged():
    current().llm.configure(failing_tools=["boom"])
    by_name = {"boom": tool_spec("boom", ValueError("bad thing"))}
    with pytest.raises(ValueError) as caught:
        run(call_tool(current(), "Agent", by_name, "boom", {}))
    assert (caught.value.mbse_type, caught.value.mbse_step) == ("tool", "Agent")


def test_a_failing_tool_keeps_an_existing_tag():
    current().llm.configure(failing_tools=["boom"])
    error = ValueError("x")
    error.mbse_type = "other"
    with pytest.raises(ValueError) as caught:
        run(call_tool(current(), "Agent", {"boom": tool_spec("boom", error)}, "boom", {}))
    assert caught.value.mbse_type == "other"


def test_call_text_equals_the_cores_call_text():
    assert gate.call_text("run", {"command": "git status", "n": 2, "l": ["a", 1], "u": "é"}) == 'run command=git status n=2 l=["a", 1] u=é'
    assert gate.call_text("noargs", {}) == "noargs"


def test_globs_match_the_whole_text():
    assert gate.glob_matches("git *", "git status")
    assert not gate.glob_matches("git", "git status")
    assert gate.glob_matches("ls?", "lsx")
    assert gate.glob_matches("run command=git*", "run command=git a\nb")


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("allow always", "always"),
        ("Always", "always"),
        ("allow once", "once"),
        ("yes", "once"),
        (True, "once"),
        ("ok", "once"),
        ("y", "once"),
        ("true", "once"),
        ("no", "deny"),
        (False, "deny"),
        (None, "deny"),
        ("", "deny"),
        ("maybe", "deny"),
    ],
)
def test_verdicts(answer, expected):
    assert gate.verdict(answer) == expected


def test_a_free_tool_never_asks(asks):
    log, _ = asks
    assert run(gate.tool_gate(current(), "A", "free", {})) is True
    assert log == []


def test_always_mode_asks_every_time_with_the_agents_id_and_name(asks):
    log, answers = asks
    current().llm.configure(tool_approvals={"git": ("always", (), "")})
    answers.extend(["allow once", "deny"])
    with in_run(node_id="agent_7", title="Main agent"):
        assert run(gate.tool_gate(current(), "Main agent", "git", {"c": "status"})) is True
        assert run(gate.tool_gate(current(), "Main agent", "git", {"c": "status"})) is False
    assert len(log) == 2
    assert log[0] == {
        "node": "agent_7",
        "name": "Main agent",
        "question": "Main agent wants to call git c=status. Allow once, allow always or deny?",
        "options": ("allow once", "allow always", "deny"),
        "strict": False,
        "default": "deny",
        "echo_answer": True,
    }


def test_a_denied_call_tells_the_model(asks):
    current().llm.configure(tool_approvals={"git": ("always", (), "")})
    assert run(call_tool(current(), "A", {"git": tool_spec("git")}, "git", {})) == "Tool 'git': the call was denied by a person."


def test_a_server_rule_applies_to_the_tools_of_that_server(asks):
    log, answers = asks
    current().llm.configure(server_approvals={"exec": ("always", (), "")})
    answers.append("yes")
    calls: list = []
    by_name = {"run": tool_spec("run", "out", calls, mbse_server="exec"), "plain": tool_spec("plain", "p", calls)}
    assert run(call_tool(current(), "A", by_name, "run", {"a": 1})) == "out"
    assert run(call_tool(current(), "A", by_name, "plain", {})) == "p"
    assert len(log) == 1


def test_a_tools_own_rule_comes_before_its_servers(asks):
    log, answers = asks
    current().llm.configure(
        server_tool_approvals={"exec": {"run": ("always", (), "")}}, server_approvals={"exec": ("unknown", ("run*",), "")}
    )
    answers.append("yes")
    run(call_tool(current(), "A", {"run": tool_spec("run", mbse_server="exec")}, "run", {}))
    assert len(log) == 1


def test_unknown_mode_lets_the_allowlist_and_the_memory_through(asks):
    log, answers = asks
    current().llm.configure(tool_approvals={"run": ("unknown", ("run command=git*",), "approved")})
    with in_run({"approved": ["run command=ls"]}):
        assert run(gate.tool_gate(current(), "A", "run", {"command": "git status"})) is True  # allowlist
        assert run(gate.tool_gate(current(), "A", "run", {"command": "ls"})) is True  # remembered in the state
        assert log == []
        answers.append("deny")
        assert run(gate.tool_gate(current(), "A", "run", {"command": "rm -rf"})) is False
    assert len(log) == 1


def test_allow_always_is_written_to_an_append_key_as_the_new_texts_only(asks):
    log, answers = asks
    current().llm.configure(tool_approvals={"run": ("unknown", (), "approved")}, memory_keys={"approved": True})
    answers.append("allow always")
    with in_run({"approved": ["old"]}) as node:
        assert run(gate.tool_gate(current(), "A", "run", {"command": "make"})) is True
        assert node.extra == {"approved": ["run command=make"]}
        assert run(gate.tool_gate(current(), "A", "run", {"command": "make"})) is True  # remembered within the step: no second question
        assert node.extra == {"approved": ["run command=make"]}
    assert len(log) == 1


def test_allow_always_is_written_to_a_last_key_as_the_whole_list(asks):
    _, answers = asks
    current().llm.configure(tool_approvals={"run": ("unknown", (), "approved")}, memory_keys={"approved": False})
    answers.extend(["allow always", "always"])
    with in_run({"approved": ["old"]}) as node:
        run(gate.tool_gate(current(), "A", "run", {"command": "a"}))
        run(gate.tool_gate(current(), "A", "run", {"command": "b"}))
        assert node.extra == {"approved": ["old", "run command=a", "run command=b"]}


def test_allow_always_without_a_known_memory_key_is_not_written(asks):
    _, answers = asks
    current().llm.configure(tool_approvals={"run": ("unknown", (), "approved")})
    answers.append("allow always")
    with in_run() as node:
        assert run(gate.tool_gate(current(), "A", "run", {})) is True
        assert node.extra == {}


def test_allow_once_remembers_nothing(asks):
    _, answers = asks
    current().llm.configure(tool_approvals={"run": ("unknown", (), "approved")}, memory_keys={"approved": True})
    answers.append("allow once")
    with in_run() as node:
        run(gate.tool_gate(current(), "A", "run", {}))
        assert node.extra == {}


def test_mbse_approval_answers_at_once_through_ask_with_todays_line_and_an_audit_record(monkeypatch, capsys):
    seen: list = []
    remove = current().events.add_sink(seen.append)
    try:
        monkeypatch.setenv("MBSE_APPROVAL", "yes")
        current().llm.configure(tool_approvals={"git": ("always", (), "")})
        assert run(gate.tool_gate(current(), "Main agent", "git", {"c": "status"})) is True
        assert capsys.readouterr().err == "[approval] Main agent wants to call git c=status. Allow once, allow always or deny? -> yes\n"
        answered = [e for e in seen if e["type"] == "approval_answered"]
        assert len(answered) == 1 and answered[0]["by"] == "MBSE_APPROVAL" and answered[0]["answer"] == "yes"
        monkeypatch.setenv("MBSE_APPROVAL", "false")  # JSON when it parses, as before
        assert run(gate.tool_gate(current(), "A", "git", {})) is False
        assert "-> False" in capsys.readouterr().err
    finally:
        remove()


def test_the_before_tool_hook_can_block_a_call(monkeypatch, asks):
    log, _ = asks
    seen: list = []

    def before_tool(call):
        seen.append(call)
        return False if call.args.get("danger") else None

    with_hooks(monkeypatch, before_tool=before_tool)
    by_name = {"run": tool_spec("run", "ran", mbse_server="exec")}
    assert run(call_tool(current(), "A", by_name, "run", {"danger": 1})) == "Tool 'run': the call was blocked by a policy."
    assert run(call_tool(current(), "A", by_name, "run", {})) == "ran"
    assert (seen[0].node, seen[0].name, seen[0].server) == ("A", "run", "exec")
    assert log == []


def test_a_hook_that_fails_stops_the_call(monkeypatch):
    def before_tool(call):
        raise RuntimeError("policy broke")

    with_hooks(monkeypatch, before_tool=before_tool)
    with pytest.raises(RuntimeError, match="policy broke"):
        run(call_tool(current(), "A", {"t": tool_spec("t")}, "t", {}))


def test_an_agents_own_rounds_win_over_the_global_count():
    current().llm.set_client(Scripted(llm.Reply("again", [llm.ToolCall("c", "t", {})])))
    current().llm.configure(max_tool_rounds=5, agent_rounds={"n_a": 2})
    seen: list[Any] = []
    run(llm.call_llm_with_tools("Agent", "p", {}, [tool_spec("t", calls=seen)], node_id="n_a"))
    assert len(seen) == 1  # 2 rounds: the tools of the first; the second's are not run
    seen.clear()
    run(llm.call_llm_with_tools("Other", "p", {}, [tool_spec("t", calls=seen)], node_id="n_b"))
    assert len(seen) == 4


def test_a_team_workers_turn_honours_its_own_settings_and_the_lead_has_none():
    from mbse_runtime.ir.load import llm_tables

    own = {"max_rounds": 3, "max_output_tokens": 50, "timeout_s": 7.5, "strict_schema": True, "provider_options": {"temperature": 0.1}}
    lead = {"kind": "team", "id": "n_t", "title": "Team", "lead": {"max_rounds": 9}, "workers": []}
    lead["workers"] = [{"kind": "agent", "id": "n_w", "title": "Worker", "agent": own}]
    model = {"default_model": "d/m", "capabilities": [], "mcp": {}, "activities": [{"keys": [], "nodes": [lead]}]}
    tables = llm_tables(model)
    assert tables is not None
    assert tables["agent_rounds"] == {"n_w": 3} and tables["agent_timeout"] == {"n_w": 7.5}
    assert tables["agent_extra"] == {"n_w": {"temperature": 0.1}}
    current().llm.configure(**tables)
    current().llm.set_client(Scripted(llm.Reply("again", [llm.ToolCall("c", "t", {})])))
    seen: list[Any] = []
    run(llm.call_llm_with_tools("Worker", "p", {}, [tool_spec("t", calls=seen)], node_id="n_w"))
    assert len(seen) == 2  # its own 3 rounds; the last round's tools are not run
    settings = current().llm.call_settings("n_w")
    assert (settings.max_tokens, settings.timeout, settings.strict) == (50, 7.5, True)
    assert current().llm.rounds_for("n_t") == 10 and current().llm.call_settings("n_t").max_tokens == 16000


# --- one tool name on two servers: each call follows its own server's rules ------------------------------------------


def two_servers(first: str):
    """The tables of a model with two servers that both expose `run`: `ops` asks before every call and never fails the
    step, `lab` is free and fails the step; `first` is the server the model lists first."""
    from mbse_runtime.ir.load import llm_tables

    ops = {"transport": "stdio", "tool_approvals": {"run": {"mode": "always", "allow": [], "memory_key": None}}}
    lab = {"transport": "stdio", "failing_tools": ["run"]}
    servers = {"ops": ops, "lab": lab} if first == "ops" else {"lab": lab, "ops": ops}
    tables = llm_tables({"default_model": "m", "mcp": servers, "capabilities": [], "activities": []})
    assert tables is not None
    tables.pop("default_model")
    current().llm.configure(**tables)


@pytest.mark.parametrize("first", ["ops", "lab"])
def test_one_tool_name_on_two_servers_keeps_two_rules(asks: Any, first: str):
    log, answers = asks
    two_servers(first)
    answers.append("allow once")
    ops = {"run": tool_spec("run", "ops out", mbse_server="ops")}
    lab_error = ValueError("lab broke")
    lab = {"run": tool_spec("run", lab_error, mbse_server="lab")}
    assert run(call_tool(current(), "A", ops, "run", {})) == "ops out"  # asked once: ops' rule
    assert len(log) == 1 and log[0]["question"].startswith("A wants to call ops/run")
    with pytest.raises(ValueError) as failed:  # lab's rule: free, and it fails the step
        run(call_tool(current(), "A", lab, "run", {}))
    assert failed.value is lab_error and getattr(failed.value, "mbse_type", None) == "tool"
    assert len(log) == 1  # lab never asked
    ops_error = {"run": tool_spec("run", ValueError("ops broke"), mbse_server="ops")}
    answers.append("allow once")
    assert run(call_tool(current(), "A", ops_error, "run", {})) == "Tool 'run' failed: ops broke"  # ops does not fail the step


def test_a_server_rule_remembers_its_calls_under_the_servers_key(asks: Any):
    log, answers = asks
    current().llm.configure(server_tool_approvals={"ops": {"run": ("unknown", (), "approved")}}, memory_keys={"approved": True})
    answers.append("allow always")
    with in_run() as node:
        assert run(gate.tool_gate(current(), "A", "run", {"c": "x"}, "ops")) is True
        assert node.extra == {"approved": ["ops/run c=x"]}  # the server key is part of what is remembered
        assert run(gate.tool_gate(current(), "A", "run", {"c": "x"}, "ops")) is True
    assert len(log) == 1
    answers.append("deny")
    with in_run({"approved": ["run c=x"]}):  # a text remembered before the prefix asks once more
        assert run(gate.tool_gate(current(), "A", "run", {"c": "x"}, "ops")) is False
    assert len(log) == 2


def test_the_call_text_of_a_server_tool_has_the_server_key():
    assert gate.call_text("search", {"query": "x"}, "docs_fs") == "docs_fs/search query=x"
    assert gate.call_text("search", {"query": "x"}) == "search query=x"


def test_a_tool_with_a_server_never_follows_a_bare_name_rule(asks: Any):
    log, _ = asks
    current().llm.configure(tool_approvals={"run": ("always", (), "")})  # a capability's (or older code's) rule by name
    assert run(call_tool(current(), "A", {"run": tool_spec("run", "out", mbse_server="exec")}, "run", {})) == "out"
    assert log == []
