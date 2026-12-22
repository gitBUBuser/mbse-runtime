# SPDX-License-Identifier: Apache-2.0
"""One agent turn written as an activity that acts as one step, against the same turn as an «agent» step.

The fixture (`fixtures/ir/standard_agent`): `Main` calls the activity `StandardAgent` from its step `n_agent` ("Writer").
The body is the agent's turn as steps: list the tools, a model call (plain or structured), or a loop of model calls and
one `call_tool` per call the reply asked for, then a structuring call of the loop's draft. Its transcript starts at the
key `messages`' initial value (`compose_messages` of the persona, the instructions and the data); the structured answer's
first field is its `answer` through a result path.

The twin is the same model with `n_agent` as an «agent» step (same id, name, title, requirement, retry and catch, the
same prompt file, block, tools and settings). Both run on the same dry-run answers, per mode:
- run A, a scripted dry run (MBSE_CODE=scripted, offline model and tools): the requests the scripted client gets;
- run B, a live run with the provider mocked: the arguments of every `litellm.acompletion` call, byte for byte.
In both runs the two sides give the same requests, the same final state, the same events of the acting step (its
requirement verdicts included) and inner steps with the same ids, in the same order, with the same fields. The values
that differ on purpose are named where they are compared (`DELIBERATE`). Rounds that run out never run the last reply's
tools; a live model is offered an MCP server's tools as offline stubs unless MCP itself is live; a key value that holds
a `{{token}}` is sent as typed. The tests at the end pin what the body changes on purpose: its rounds fail by default
when they run out, and the offline echo repeats the last user message too. The inner ids are the ones PROTOCOL.md 3.5
lists.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import re
import shutil
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import litellm
import pytest
from core_support import undescribed
from llm_support import message

from mbse_runtime import Runtime, RuntimeConfig, loops
from mbse_runtime.graph import CONTROL_KINDS
from mbse_runtime.ir.load import IrError, build, check
from mbse_runtime.llm.offline import ScriptedClient

SOURCE = Path(__file__).resolve().parent / "fixtures" / "ir" / "standard_agent" / "standard_agent"
PROTOCOL = Path(__file__).resolve().parents[1] / "src" / "mbse_runtime" / "protocol" / "PROTOCOL.md"
PACKAGE = "standard_agent"
# an approval's request id is made up per question; `io` (what crossed a step's boundary) is each realization's own report:
# the agent step's loop reports from what its inner steps fill, the body's steps from their handlers (tests/test_step_io.py)
VOLATILE = ("seq", "duration", "request", "io")

FIELDS = '{"title": "Bees", "points": ["hum", "dance"]}'
CALLS = [{"name": "lookup", "args": {"q": "bees"}}, {"name": "lookup", "args": {"q": "hives"}}]
LIVE_CALLS = [("c1", "lookup", '{"q": "bees"}'), ("c2", "lookup", '{"q": "hives"}')]
UNKNOWN = [*CALLS, {"name": "missing", "args": {}}]  # an unknown tool: the model is told, the call reports it as its error
LIVE_UNKNOWN = [*LIVE_CALLS, ("c3", "missing", "{}")]
TWICE = [CALLS[0], CALLS[0]]  # the same call twice: allowed always, then remembered
LIVE_TWICE = [LIVE_CALLS[0], ("c2", "lookup", '{"q": "bees"}')]
DOCS = {"transport": "stdio", "command": "no-such-docs-server", "tools": ["search_docs"]}  # never started: MCP is not live
DOCS_CALL = [{"name": "search_docs", "args": {"q": "bees"}}]
SYSTEM = "Role: Writer\nGoal: Explain\n\nWrite about bees and {{notes}} in a calm tone.\n"  # {{notes}} is topic's value

Response = Callable[[], Any]


def text(content: str) -> Response:
    return lambda: message(content)


def calls(asked: list[tuple[str, str, str]] = LIVE_CALLS) -> Response:
    return lambda: message("", asked)


def refusal() -> Any:
    refused = types.SimpleNamespace(content="", tool_calls=None, refusal="I cannot.")
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=refused, finish_reason="stop")], usage=None)


@dataclass(frozen=True)
class Mode:
    """One way the turn runs: its tools and output, its dry-run answers (`answers` lines, or `replies` of a
    model-call step) and run B's provider responses, in order; `steps`: the inner steps it reports (and the warning),
    `satisfied`: its requirement's verdict (the answer it checks is the text, the first field without tools, the
    draft with tools)."""

    steps: tuple[str, ...]
    satisfied: bool | None = True
    tools: bool = False
    mcp: bool = False
    structured: bool = False
    max_rounds: int = 10
    answers: tuple[str, ...] = ("Bees hum.",)
    replies: tuple[Any, ...] = ()
    live: tuple[Response, ...] = (text("Bees hum."),)
    approval: bool = False
    retry: bool = False
    catch: bool = False
    provider_options: dict[str, Any] | None = field(default_factory=lambda: {"seed": 7})
    warned: tuple[str, str] | None = None  # the warning when the rounds run out: (the agent step's, the body's)


ROUND = {"text": "", "tool_calls": CALLS}
LOOP = ("list_tools", "llm_tools", "call_tool", "call_tool", "llm_tools")
MODES = {
    "plain": Mode(("llm_text",)),
    "structured": Mode(("llm_schema",), structured=True, answers=(FIELDS,), live=(text(FIELDS),), provider_options=None),
    "tools": Mode(
        (*LOOP[:-1], "call_tool", "llm_tools"),
        tools=True,
        answers=(f"!calls {json.dumps(UNKNOWN)} => Bees: found 2.",),
        live=(calls(LIVE_UNKNOWN), text("Bees: found 2.")),
    ),
    "tools and structured": Mode(
        (*LOOP, "llm_schema_draft"),
        satisfied=False,
        tools=True,
        structured=True,
        answers=(f"!calls {json.dumps(CALLS)} => Draft: 2 bees.",),
        live=(calls(), text("Draft: 2 bees."), text(FIELDS)),
    ),
    "tools from an MCP server": Mode(
        ("list_tools", "llm_tools", "call_tool", "llm_tools"),
        tools=True,
        mcp=True,
        answers=(f"!calls {json.dumps(DOCS_CALL)} => Bees: documented.",),
        live=(calls([("c1", "search_docs", '{"q": "bees"}')]), text("Bees: documented.")),
    ),
    "rounds run out": Mode(
        (*LOOP, "warn_rounds"),
        satisfied=False,
        tools=True,
        max_rounds=2,
        replies=(ROUND, ROUND, "never"),
        live=(calls(), calls()),
        warned=(
            "Writer used all 2 tool rounds: the tools the last reply asked for (lookup, lookup) were not run, as no model "
            "would see their results. The answer is that reply's text (empty).",
            "Writer used all 2 rounds: round 3 was not started. The flow goes on with the keys as round 2 left them.",
        ),
    ),
    "rounds run out, structured": Mode(
        ("list_tools", "llm_tools", "warn_rounds", "llm_schema_draft"),
        satisfied=False,
        tools=True,
        structured=True,
        max_rounds=1,
        replies=(ROUND, "never"),
        live=(calls(), text(FIELDS)),
        warned=(
            "Writer used its only tool round: the tools the last reply asked for (lookup, lookup) were not run, as no "
            "model would see their results. The structuring call gets that reply's text (empty) as its draft.",
            "Writer used its only round: round 2 was not started. The flow goes on with the keys as round 1 left them.",
        ),
    ),
    "refusal, retried": Mode(
        ("llm_text", "llm_text"), answers=("!error: llm: I cannot.", "Bees hum."), live=(refusal, text("Bees hum.")), retry=True
    ),
    "refusal, caught": Mode(("llm_text",), satisfied=None, answers=("!error: llm: I cannot.",), live=(refusal,), catch=True),
    "approval-gated tool": Mode(
        LOOP,
        tools=True,
        approval=True,
        answers=(f"!calls {json.dumps(TWICE)} => Bees: found 2.",),
        live=(calls(LIVE_TWICE), text("Bees: found 2.")),
    ),
}

DELIBERATE = {
    # an inner step names the keys it wrote (the body's own keys); an agent turn's inner steps write none
    ("node_finished", "keys"),
    # the warning when the rounds ran out comes from the loop region: same title, round and region, its own wording
    ("log", "message"),
}


# --- the two models --------------------------------------------------------------------------------------------------


def fixture() -> dict[str, Any]:
    return json.loads((SOURCE / "model.json").read_text(encoding="utf-8"))


def activity(model: dict[str, Any], name: str) -> dict[str, Any]:
    return next(a for a in model["activities"] if a["name"] == name)


def step(model: dict[str, Any], activity_name: str, node_id: str) -> dict[str, Any]:
    return next(n for n in activity(model, activity_name)["nodes"] if n["id"] == node_id)


def schema_of(model: dict[str, Any]) -> dict[str, Any]:
    return step(model, "StandardAgent", "llm_schema")["response_format"]["schema"]


def common(model: dict[str, Any], mode: Mode) -> dict[str, Any]:
    """What both sides share: the MCP server, the tool's approval rule, the acting step's retry and catch."""
    if mode.mcp:
        model["mcp"] = {"docs": DOCS}
    if mode.approval:
        model["capabilities"][0]["approval"] = {"mode": "unknown", "allow": [], "memory_key": "allowed"}
    writer = step(model, "Main", "n_agent")
    if mode.retry:
        writer["retry"] = {"attempts": 2, "interval": 0, "backoff": 1, "on": ["llm"]}
    if mode.catch:
        writer["catch"] = [{"types": ["any"], "goto": "n_failed", "key": "error", "region": None}]
    return writer


def body(mode: Mode) -> dict[str, Any]:
    """The fixture: the call step's constants and results set for `mode`."""
    model = fixture()
    writer = common(model, mode)
    given = {
        "max_rounds": mode.max_rounds,
        "use_tools": mode.tools,
        "structured_output": mode.structured,
        "provider_options": mode.provider_options,
    }
    for arg in writer["args"]:
        if arg["param"] in given:
            arg["value"] = {"kind": "lit", "value": given[arg["param"]]}
    if mode.structured:
        writer["results"] = [{"key": pin, "param": "structured", "path": [pin]} for pin in ("title", "points")]
    if mode.mcp:
        step(model, "StandardAgent", "list_tools")["mcp_servers"] = ["docs"]
    return model


def twin(mode: Mode) -> dict[str, Any]:
    """The same turn as an «agent» step `n_agent`: the body's arguments as its configuration."""
    model = fixture()
    writer = common(model, mode)
    output: dict[str, Any] = {"mode": "plain", "key": "summary"}
    if mode.structured:
        pins = [{"pin": pin, "key": pin} for pin in ("title", "points")]
        output = {"mode": "structured", "key": None, "pins": pins, "schema": schema_of(model)}
    config: dict[str, Any] = {
        "instructions": "prompts/main/writer.md",
        "instructions_from": None,
        "persona": {"role": "Writer", "goal": "Explain", "backstory": ""},
        "blocks": ["b_style"],
        "model": "openai/gpt-4o-mini",
        "model_from": None,
        "fallbacks": None,
        "context": [
            {"kind": "persona", "role": "system"},
            {"kind": "instructions", "role": "system"},
            {"kind": "data", "role": "user", "keys": ["topic", "notes"]},
        ],
        "tools": [{"kind": "capability", "id": "cap_lookup"}] if mode.tools else [],
        "mcp_servers": ["docs"] if mode.mcp else [],
        "output": output,
        "max_rounds": mode.max_rounds,
        "max_output_tokens": 16000,
        "strict_schema": False,
    }
    if mode.provider_options is not None:
        config["provider_options"] = mode.provider_options
    kept = {
        name: writer[name]
        for name in ("kind", "id", "name", "title", "category", "guard", "requirements", "retry", "catch")
        if name in writer
    }
    agent = {**kept, "kind": "agent", "agent": config}
    main = activity(model, "Main")
    main["nodes"] = [agent if node["id"] == "n_agent" else node for node in main["nodes"]]
    model["activities"] = [main]
    return model


def offline_of(mode: Mode) -> dict[str, Any]:
    data: dict[str, Any] = {"answers": {"n_agent": list(mode.answers), "cap_lookup": ["2 bees"]}}
    if mode.replies:
        data["llm_calls"] = {"n_agent": list(mode.replies)}
    if mode.mcp:
        data["servers"] = {"docs": {"tools": {"search_docs": None}}}  # the stub's answer
    return data


# --- one run ---------------------------------------------------------------------------------------------------------


@dataclass
class Ran:
    final: dict[str, Any]
    events: list[dict[str, Any]]
    requests: list[str]


def record(monkeypatch: pytest.MonkeyPatch, requests: list[str]) -> None:
    """Run A's seam: what the scripted client is asked, as JSON (the step's own id and the echo text left out: the
    model-call step is the body's, and the echo changes on purpose)."""
    for name in ("complete", "complete_structured"):
        original = getattr(ScriptedClient, name)

        async def recorded(
            self: Any, node: str, model: str, system: str, messages: Any, extra: Any = None, *, _original: Any = original, **kw: Any
        ) -> Any:
            shown = [[t.name, t.description, t.parameters, t.metadata] for t in extra] if isinstance(extra, list) else extra
            requests.append(json.dumps({"node": node, "model": model, "system": system, "messages": messages, "tools or schema": shown}))
            return await _original(self, node, model, system, messages, extra, **kw)

        monkeypatch.setattr(ScriptedClient, name, recorded)


def mocked(monkeypatch: pytest.MonkeyPatch, responses: tuple[Response, ...], requests: list[str]) -> None:
    """Run B's seam: `litellm.acompletion` records its arguments and gives the next response."""
    queue = list(responses)

    async def acompletion(**kwargs: Any) -> Any:
        requests.append(json.dumps(kwargs, default=str))
        return queue.pop(0)()

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    monkeypatch.setattr(litellm, "completion_cost", lambda **kwargs: 0.0)


def run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    model: dict[str, Any],
    offline: dict[str, Any],
    *,
    live: tuple[Response, ...] | None = None,
) -> Ran:
    """The program of `model` (in its own package folder) on `offline`'s answers: a scripted dry run, or with `live` a
    live run whose provider gives those responses."""
    root = tmp_path / side
    folder = root / PACKAGE
    shutil.copytree(SOURCE, folder, ignore=shutil.ignore_patterns("__pycache__"))
    check(model)
    (folder / "model.json").write_text(json.dumps(model), encoding="utf-8")
    (folder / "offline.json").write_text(json.dumps(offline), encoding="utf-8")
    env = {"MBSE_APPROVAL": "allow always", "MBSE_REQUIREMENTS": "warn"}  # a violated requirement is reported
    requests: list[str] = []
    with monkeypatch.context() as patched:
        if live is None:
            record(patched, requests)
        else:
            env["MBSE_LLM"] = "live"
            mocked(patched, live, requests)
        patched.syspath_prepend(str(root))
        try:
            expressions = importlib.import_module(f"{PACKAGE}.expressions")
            manifest = build(model, package=PACKAGE, folder=str(folder), expressions=expressions, scripted=True)
            runtime = Runtime(RuntimeConfig(environ=env, code="scripted"))
            seen: list[dict[str, Any]] = []
            runtime.events.add_sink(seen.append)
            final = asyncio.run(runtime.run_program(manifest))["Main"]
            runtime.events.flush_blocking()
            return Ran(final, seen, requests)
        finally:
            for name in [m for m in sys.modules if m == PACKAGE or m.startswith(f"{PACKAGE}.")]:
                del sys.modules[name]


def both(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: Mode, *, live: bool) -> tuple[Ran, Ran]:
    """(the twin, the body) in run A or run B of `mode`."""
    responses = mode.live if live else None
    seam = "b" if live else "a"
    legacy = run(tmp_path, monkeypatch, f"twin_{seam}", twin(mode), offline_of(mode), live=responses)
    decomposed = run(tmp_path, monkeypatch, f"body_{seam}", body(mode), offline_of(mode), live=responses)
    return legacy, decomposed


# --- comparing -------------------------------------------------------------------------------------------------------


def stripped(event: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in event.items() if name not in VOLATILE}


def is_inner(event: dict[str, Any]) -> bool:
    """An inner step's event (a model call's `llm_usage` carries `frame` too, but it is the acting step's)."""
    return "frame" in event and event["type"] != "llm_usage"


def outer(ran: Ran) -> list[dict[str, Any]]:
    return [stripped(e) for e in ran.events if not is_inner(e)]


def inner(ran: Ran) -> list[dict[str, Any]]:
    return [stripped(e) for e in ran.events if is_inner(e)]


def same_turn(legacy: Ran, decomposed: Ran) -> None:
    """The comparison every mode passes, in both runs."""
    assert decomposed.requests == legacy.requests
    assert decomposed.final == legacy.final
    assert outer(decomposed) == outer(legacy)
    old = inner(legacy)
    new = [e for e in inner(decomposed) if e["type"] != "state"]  # the body reports its local state separately
    assert [(e["type"], e["node"], e["run_path"]) for e in new] == [(e["type"], e["node"], e["run_path"]) for e in old]
    for was, now in zip(old, new, strict=True):
        assert sorted(now) == sorted(was), f"{now['type']} {now['node']}: other fields"
        kind = now["type"]
        assert {k: v for k, v in now.items() if (kind, k) not in DELIBERATE} == {
            k: v for k, v in was.items() if (kind, k) not in DELIBERATE
        }
    assert [problem for event in decomposed.events for problem in undescribed(event)] == []


def verdicts(ran: Ran) -> list[tuple[str, bool]]:
    return [(e["requirement"], e["satisfied"]) for e in ran.events if e["type"] == "requirement_checked"]


# --- the differential cases ------------------------------------------------------------------------------------------


def reported(ran: Ran) -> list[str]:
    """The inner steps a turn reported, in order (and the warning when its rounds ran out)."""
    return [e["node"] for e in inner(ran) if e["type"] in ("node_started", "log")]


def warning(ran: Ran) -> str | None:
    return next((e["message"] for e in inner(ran) if e["type"] == "log"), None)


def started(ran: Ran, node: str) -> list[dict[str, Any]]:
    return [e for e in inner(ran) if e["type"] == "node_started" and e["node"] == node]


def finished(ran: Ran, node: str) -> list[dict[str, Any]]:
    return [e for e in inner(ran) if e["type"] == "node_finished" and e["node"] == node]


@pytest.mark.parametrize("name", list(MODES))
def test_the_body_gives_the_agent_steps_turn_in_a_scripted_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str):
    mode = MODES[name]
    legacy, decomposed = both(tmp_path, monkeypatch, mode, live=False)
    same_turn(legacy, decomposed)
    assert reported(decomposed) == list(mode.steps)  # the mode runs what it is named for
    assert verdicts(decomposed) == ([] if mode.satisfied is None else [("REQ-1", mode.satisfied)])
    assert json.loads(decomposed.requests[0])["system"] == SYSTEM  # a value's {{token}} is not expanded again
    if mode.warned is not None:  # the same title, round and region; each side's own wording
        assert (warning(legacy), warning(decomposed)) == mode.warned


@pytest.mark.parametrize("name", list(MODES))
def test_the_body_sends_the_agent_steps_requests_byte_for_byte_in_a_live_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str):
    legacy, decomposed = both(tmp_path, monkeypatch, MODES[name], live=True)
    assert len(decomposed.requests) == len(MODES[name].live)
    same_turn(legacy, decomposed)


@pytest.mark.parametrize("fact", ["request", "result", "tool call", "verdict"])
def test_the_comparison_fails_when_one_fact_of_the_turn_is_another(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fact: str):
    legacy, decomposed = both(tmp_path, monkeypatch, MODES["tools"], live=False)
    same_turn(legacy, decomposed)
    if fact == "request":
        decomposed.requests[-1] = decomposed.requests[-1].replace("in a calm tone", "in a loud tone")
    elif fact == "result":
        decomposed.final["summary"] += " Or 3."
    elif fact == "tool call":
        next(e for e in decomposed.events if e.get("node") == "call_tool")["args"] = {"q": "wasps"}
    else:
        next(e for e in decomposed.events if e["type"] == "requirement_checked")["satisfied"] = False
    with pytest.raises(AssertionError):
        same_turn(legacy, decomposed)


def test_the_bodys_steps_report_what_crossed_their_boundary_where_the_loop_reports_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """`io` is not compared with the loop's (each reports from where it resolves): the body's steps carry their handlers'."""
    _, decomposed = both(tmp_path, monkeypatch, MODES["tools"], live=False)
    done = [e for e in decomposed.events if is_inner(e) and e["type"] == "node_finished"]  # not `stripped`: `io` is in them
    model_call = next(e for e in done if e["node"] == "llm_tools")["io"]
    assert model_call["effect"] == "read" and model_call["inputs"]["messages"] and "stop_reason" in model_call["outputs"]
    tool = next(e for e in done if e["node"] == "call_tool")["io"]
    assert tool["effect"] == "write" and tool["inputs"]["tool"] == "lookup" and tool["outputs"]["approval"] == "free"


def test_a_live_model_is_offered_an_mcp_servers_tools_as_offline_stubs_unless_mcp_is_live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """MBSE_LLM=live reaches the model only: on both sides the server (whose command does not exist) is never started,
    its modelled tool is listed and called as the dry run's stub (MBSE_MCP=live alone starts it)."""
    legacy, decomposed = both(tmp_path, monkeypatch, MODES["tools from an MCP server"], live=True)
    for ran in (legacy, decomposed):
        offered = [tool["function"]["name"] for tool in json.loads(ran.requests[0])["tools"]]
        assert offered == finished(ran, "list_tools")[0]["tools"] == ["lookup", "search_docs"]
        assert [(e["tool"], e.get("server")) for e in started(ran, "call_tool")] == [("search_docs", "docs")]


# --- what the body changes on purpose --------------------------------------------------------------------------------


def test_the_bodys_rounds_fail_by_default_when_they_run_out_and_the_last_replys_tools_never_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An agent step's rounds that run out always warn and answer (`return_last`); the body's default is `fail`."""
    mode = MODES["rounds run out"]
    model = body(mode)
    writer = step(model, "Main", "n_agent")
    writer["args"] = [arg for arg in writer["args"] if arg["param"] != "when_rounds_run_out"]
    writer["catch"] = [{"types": ["rounds-exhausted"], "goto": "n_failed", "key": "error", "region": None}]
    ran = run(tmp_path, monkeypatch, "body", model, offline_of(mode))
    assert reported(ran) == list(LOOP)  # round 2 asked for two tools: neither ran, and no warning
    assert ran.final["summary"] == "failed"
    assert ran.final["error"] == {
        "type": "rounds-exhausted",
        "message": "Writer used all 2 rounds: round 3 was not started (when_rounds_run_out is fail). Raise max_rounds, or "
        "end the loop sooner.",
        "step": "Writer",
        "attempts": 1,
        "path": "Main#1/writer#1/loop",
    }


def test_the_offline_echo_repeats_the_last_user_message_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Without dry-run answers the model echoes: an agent step its system text and request (here none), the body's
    model call its system text and the last user message (the data)."""
    offline: dict[str, Any] = {"answers": {"cap_lookup": ["2 bees"]}}
    legacy = run(tmp_path, monkeypatch, "twin", twin(MODES["plain"]), offline)
    decomposed = run(tmp_path, monkeypatch, "body", body(MODES["plain"]), offline)
    assert decomposed.requests == legacy.requests
    data = json.loads(decomposed.requests[0])["messages"][-1]["content"]
    assert legacy.final["summary"] == f"[Writer] {SYSTEM}"
    assert decomposed.final["summary"] == f"[Writer] {SYSTEM}\n\n{data}"


def test_a_call_may_not_pass_a_value_to_a_key_that_starts_at_its_initial_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = body(MODES["plain"])
    step(model, "Main", "n_agent")["args"].append({"param": "messages", "value": {"kind": "lit", "value": []}})
    with pytest.raises(IrError, match="Writer passes 'messages' to StandardAgent, which starts that key at its initial value"):
        run(tmp_path, monkeypatch, "body", model, offline_of(MODES["plain"]))


# --- the protocol's ids ----------------------------------------------------------------------------------------------


def test_the_body_reports_the_inner_steps_protocol_3_5_names_and_the_modes_cover_each():
    section = PROTOCOL.read_text(encoding="utf-8").split("### 3.5 ", 1)[1].split("\n## ", 1)[0]
    rows = [line.split("|")[1:-1] for line in section.splitlines() if line.startswith("| ") and "`" in line]
    table = [cells[1].strip().strip("`") for cells in rows if cells[1].strip() != "`node`"]
    quiet_text = section.split("The body's other steps report nothing:", 1)[1].split("names the warning below.", 1)[0]
    quiet = set(re.findall(r"`([a-z_]+)`", quiet_text))
    standard = activity(fixture(), "StandardAgent")
    control = {n["id"] for n in standard["nodes"] if n["kind"] in (*CONTROL_KINDS, "router")}
    works = [n["id"] for n in standard["nodes"] if n["id"] not in control]
    initial = [k for k in standard["keys"] if "initial" in k]
    assert sorted(works) == sorted(table)
    assert control | {r["name"] for r in standard["regions"]} | {k["name"] for k in initial} <= quiet
    assert {k["initial"]["name"] for k in initial} <= quiet and loops.WARN_ROUNDS in quiet
    assert {name for mode in MODES.values() for name in mode.steps} == {*table, loops.WARN_ROUNDS}
