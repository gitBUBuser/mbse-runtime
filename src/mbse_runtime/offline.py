# SPDX-License-Identifier: Apache-2.0
"""Offline answers and scripted user code: what a run does without its model, its MCP servers or - in the IDE's dry
run - its user code.

The model's dry-run answers (simulation data) come in the package's `offline.json` (`Manifest.offline`), which the
export writes only when the model has something to put in it:

    {"answers": {node id: [line, ...]},             every node with dry-run answers, its non-empty lines in order
     "agents": {agent name: node id},               whose answers an agent's model calls take (offline LLM); an agent
                                                    of model.json takes its own id's answers, the title is
                                                    for older generated code
     "llm_calls": {node id: [entry, ...]},          the replies of a model-call step (an agent or an `llm_call` step), one
                                                    entry per call: "text", {"text": ..., "tool_calls": [{"name": ...,
                                                    "args": {...}}]} or {"error": {"kind": ..., "message": ...}}; it wins
                                                    over `answers` of the same node
     "steps": {node id: {"outputs": [[name, placeholder, text], ...] | null}},   «code» steps (null: no pins)
     "capabilities": {function: {"kind": "tool" | "resource" | "prompt", "answers": node id | null,
                                 "name": tool name, "uri": URI template, "prompt": prompt name}},
     "servers": {server key: {"tools": {name: node id | null}, "resources": [[URI template, node id]],
                                 "prompts": {name: node id}}}}

`!error: server: <text>` stands for a server's error reply (an MCP `isError` result): a model is told `text` as the
result, a direct call fails as a `tool` failure, as live.

A «read», «call» or «getPrompt» step may have lines of its own (`answers` under the step's id). They win over the
lines of the tool, resource or prompt it uses, which win over the stub. Inside a for_each region item i starts at line
i + 1 (a further use within the item, a retry too, takes the next line); a team that maps over a list counts as items
too (its run path ends in "[i]"), so a step in a team worker's activity starts at line i + 1 likewise. The step
reports which answer it used (`scripted_answer` among its outputs: `from` the node id or "stub", with `line` and
`of`).

A node's n-th use takes its n-th line, the last one repeating (`Offline.next_line`); the uses are counted per runtime,
calls and team workers included. A model-call step takes a *turn* per use (`Offline.next_turn`): the replies up to and
including the first one without tool calls (an `!calls [...] => answer` line is two replies: the calls, the answer); the
last turn repeats. `compile_line` and `compile_entries` are the one place that reads a line or an entry list. A line is JSON when it parses, else its text. `!error`, `!error: <category>`,
`!error: <category or class>: <message>` makes the use fail; an agent's `!calls [{"name": ..., "args": {...}}] => answer`
calls tools first.

Who uses them:
- the offline LLM client (`llm.offline.ScriptedClient`, MBSE_LLM unset): a model-call step with answers takes them;
- the offline MCP helpers (MBSE_MCP not live): Read Resource, Call Tool, Get Prompt and a model's MCP tools answer from
  the server's modelled primitives, else with the stubs;
- scripted user code (MBSE_CODE=scripted, `RuntimeConfig.code_mode`): the loader's scripted code provider (`ir.code`)
  never imports the package's `steps` and `capabilities` modules: their functions are the `Scripted*` classes below,
  which answer from the answers (a «code» step with none changes nothing; a tool, resource or prompt gives the dry
  run's stub text).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
from collections.abc import Generator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mbse_runtime import context, stepio
from mbse_runtime import text as text_helpers
from mbse_runtime.failures import CATEGORIES, make_error
from mbse_runtime.toolspec import ToolErrorReply, ToolSpec, error_report

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

ERROR_PREFIX = "!error"
CALLS_PREFIX = "!calls"

# the «read», «call» or «getPrompt» step that is making its one use (`step_script`)
_STEP: ContextVar[str | None] = ContextVar("mbse_step_script", default=None)


@contextlib.contextmanager
def step_script(node_id: str) -> Generator[None]:
    """While the step `node_id` runs: its own dry-run lines answer its use, and the step reports which answer it took."""
    token = _STEP.set(node_id)
    try:
        yield
    finally:
        _STEP.reset(token)


def _scripted_step() -> str | None:
    """The step `step_script` names, while it is the running node (not while something it runs has steps of its own)."""
    step = _STEP.get()
    current = context.current_node()
    return step if step is not None and current is not None and current.id == step else None


def _items() -> tuple[int, ...]:
    """The for_each items around the running step, outermost first (of its run's path and of its place in the run)."""
    run = context.current_run()
    place = context.PLACE.get()
    segments = (*(run.path.split("/") if run is not None else ()), *(place.segments if place is not None else ()))
    return tuple(int(found[1]) for found in (_ITEM_SEGMENT.search(s) for s in segments) if found)


_ITEM_SEGMENT = re.compile(r"\[(\d+)\]$")


# --- answer lines -----------------------------------------------------------------------------------------------


def parse_payload(text: str) -> Any:
    """A line as a value: JSON when it parses, else the text itself; "" = None (as the IDE parses it)."""
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return text


class ScriptedFailure(Exception):
    """A use that a dry-run answer makes fail (`!error ...`). Its class is the one the line names, its category the
    one it names (else the step's own)."""


def failure_of(line: str | None) -> Exception | None:
    """The exception an `!error` line raises (None for any other line): `!error` (the step's own category),
    `!error: tool` (a category), `!error: server: text` (a server's error reply), `!error: ValueError: message` (a
    Python class, the step's own category)."""
    if line is None or not line.lstrip().startswith(ERROR_PREFIX):
        return None
    rest = line.lstrip()[len(ERROR_PREFIX) :].lstrip()
    if rest and rest[0] != ":":
        return None  # "!errors are fine" is an ordinary answer
    parts = [part.strip() for part in rest.lstrip(":").split(":", 1)]
    kind = parts[0]
    message = parts[1] if len(parts) > 1 else ""
    if not kind:
        return ScriptedFailure(message or "failed (dry-run answer)")
    if kind == "server":
        return _server_reply(message or "server error (dry-run answer)")
    if kind in CATEGORIES and kind != "any":
        bases: tuple[type[Exception], ...] = (ScriptedFailure, TimeoutError) if kind == "timeout" else (ScriptedFailure,)
        cls_name = "ScriptedTimeout" if kind == "timeout" else "ScriptedFailure"
        return make_error(
            cls_name,
            message or f"{kind} error (dry-run answer)",
            bases=bases,
            use_builtins=False,
            attrs={"mbse_category": kind},
        )
    return make_error(kind, message or kind, bases=(ScriptedFailure,), use_builtins=True)


def _server_reply(text: str) -> Exception:
    """The failure a live tool reply marked `isError` raises (`mcp.McpToolError`), so a dry run takes the same paths."""
    from mbse_runtime.mcp import McpToolError  # here: mcp imports this module

    return make_error("McpToolError", text, bases=(McpToolError, ScriptedFailure), use_builtins=False)


@dataclass(frozen=True)
class Turn:
    """An agent's scripted turn that calls tools first: `!calls [...] => answer`."""

    calls: tuple[tuple[str, dict[str, Any]], ...]
    answer: str


def turn_of(line: str | None) -> Turn | None:
    """The turn of an `!calls` line (None for any other line, or a malformed one; as the IDE parses it)."""
    if line is None or not line.lstrip().startswith(CALLS_PREFIX):
        return None
    rest = line.lstrip()[len(CALLS_PREFIX) :].strip()
    at = rest.find("=>")
    while at >= 0:
        calls = _calls(rest[:at].strip())
        if calls is not None:
            return Turn(calls, rest[at + 2 :].strip())
        at = rest.find("=>", at + 2)
    calls = _calls(rest)
    return Turn(calls, "") if calls is not None else None


def _calls(text: str) -> tuple[tuple[str, dict[str, Any]], ...] | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if not isinstance(value, list):
        return None
    calls = []
    for item in value:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            return None
        args = item.get("args")
        calls.append((item["name"], dict(args) if isinstance(args, dict) else {}))
    return tuple(calls)


@dataclass(frozen=True)
class Entry:
    """One scripted model reply: text, tool calls (a round of the loop) or a failure (`error`: its `!error` line)."""

    text: str = ""
    calls: tuple[tuple[str, dict[str, Any]], ...] = ()
    error: str | None = None

    def failure(self) -> Exception | None:
        return failure_of(self.error) if self.error is not None else None


def compile_line(line: str) -> tuple[Entry, ...]:
    """The replies of one answer line (the one reader of the line grammar): `!error...` one failing reply,
    `!calls [...] => answer` the calls then the answer (no calls or a malformed list: the answer alone), any other
    line one text reply (as it is)."""
    if failure_of(line) is not None:
        return (Entry(error=line),)
    turn = turn_of(line)
    if turn is None:
        return (Entry(text=line),)
    if not turn.calls:
        return (Entry(text=turn.answer),)
    return (Entry(calls=turn.calls), Entry(text=turn.answer))


def _entry(item: Any) -> Entry:
    if isinstance(item, str):
        return Entry(text=item)
    if not isinstance(item, Mapping):
        raise TypeError(f"a scripted reply is a text or an object (got {item!r})")
    error = item.get("error")
    if error is not None:
        kind = str(error.get("kind", "")) if isinstance(error, Mapping) else str(error)
        message = str(error.get("message", "")) if isinstance(error, Mapping) else ""
        return Entry(error=f"{ERROR_PREFIX}: {kind}: {message}")
    calls = _calls(json.dumps(item.get("tool_calls") or []))
    if calls is None:
        raise ValueError(f"tool_calls of a scripted reply is a list of {{name, args}} (got {item.get('tool_calls')!r})")
    return Entry(text=str(item.get("text", "")), calls=calls)


def compile_entries(items: Sequence[Any]) -> list[tuple[Entry, ...]]:
    """The turns of a list of scripted replies: each ends with the first reply that calls no tool."""
    turns: list[tuple[Entry, ...]] = []
    current: list[Entry] = []
    for item in items:
        entry = _entry(item)
        current.append(entry)
        if not entry.calls:
            turns.append(tuple(current))
            current = []
    if current:  # a list that ends in a round of calls: its last round is answered with nothing
        turns.append((*current, Entry()))
    return turns


# --- the data ---------------------------------------------------------------------------------------------------


@dataclass
class OfflineData:
    """The tables of `offline.json` (see the module docstring); empty when the package has none."""

    answers: dict[str, list[str]] = field(default_factory=dict)
    agents: dict[str, str] = field(default_factory=dict)
    llm_calls: dict[str, list[Any]] = field(default_factory=dict)
    steps: dict[str, Any] = field(default_factory=dict)
    capabilities: dict[str, dict[str, Any]] = field(default_factory=dict)
    servers: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def of(cls, data: Mapping[str, Any] | None) -> OfflineData:
        data = data or {}
        return cls(
            answers={str(k): [str(line) for line in v] for k, v in (data.get("answers") or {}).items()},
            agents={str(k): str(v) for k, v in (data.get("agents") or {}).items()},
            llm_calls={str(k): list(v) for k, v in (data.get("llm_calls") or {}).items()},
            steps=dict(data.get("steps") or {}),
            capabilities={str(k): dict(v) for k, v in (data.get("capabilities") or {}).items()},
            servers={str(k): dict(v) for k, v in (data.get("servers") or {}).items()},
        )

    @classmethod
    def read(cls, path: str | None) -> OfflineData:
        """The tables of an offline.json; none when there is no such file (an installed package may not carry it)."""
        if not path or not os.path.isfile(path):
            return cls()
        with open(path, encoding="utf-8") as source:
            return cls.of(json.load(source))


class Offline:
    """The offline answers of one runtime (`Runtime.offline`) and how often each node has answered."""

    def __init__(self, rt: Runtime) -> None:
        self._rt = rt
        self.data = OfflineData()
        self.uses: dict[str, int] = {}
        self._step_uses: dict[tuple[str, tuple[str, ...], tuple[int, ...]], int] = {}
        self._turns: dict[str, list[tuple[Entry, ...]]] = {}
        self._lock = threading.Lock()  # sync steps and tools use it from worker threads

    def configure(self, data: OfflineData) -> None:
        self.data = data
        self.uses = {}
        self._step_uses = {}
        self._turns = {}

    @property
    def scripted(self) -> bool:
        """MBSE_CODE=scripted: user code answers from the dry-run answers instead of running (the IDE's dry run)."""
        return self._rt.config.code_mode == "scripted"

    def next_line(self, node: str | None) -> str | None:
        """The line `node` answers with now, counted as one use (None: it has no answers)."""
        taken = self._take(node)
        return taken[0] if taken is not None else None

    def _take(self, node: str | None) -> tuple[str, int, int] | None:
        """`next_line` with its number (from 1) and the number of lines."""
        if not node:
            return None
        lines = self.data.answers.get(node)
        if not lines:
            return None
        with self._lock:
            used = self.uses.get(node, 0)
            self.uses[node] = used + 1
        line = min(used, len(lines) - 1)
        self._rt.events.emit("answered", node=node, line=line + 1, lines=len(lines), uses=used + 1)
        return lines[line], line + 1, len(lines)

    def _take_step(self, step: str) -> tuple[str, int, int] | None:
        """The step's own line for this use: counted per step, call chain and for_each items; the innermost item says
        which line it starts at."""
        lines = self.data.answers.get(step)
        if not lines:
            return None
        run = context.current_run()
        items = _items()
        scope = (step, run.calls if run is not None else (), items)
        with self._lock:
            used = self._step_uses.get(scope, 0)
            self._step_uses[scope] = used + 1
        index = min(used + (items[-1] if items else 0), len(lines) - 1)
        self._rt.events.emit("answered", node=step, line=index + 1, lines=len(lines), uses=used + 1)
        return lines[index], index + 1, len(lines)

    def turns(self, node: str) -> list[tuple[Entry, ...]]:
        """The scripted turns of a model-call step: its `llm_calls` replies, else its `answers` lines (empty: none)."""
        cached = self._turns.get(node)
        if cached is None:
            if node in self.data.llm_calls:
                cached = compile_entries(self.data.llm_calls[node])
            else:
                cached = [compile_line(line) for line in self.data.answers.get(node, [])]
            self._turns[node] = cached
        return cached

    def script_for(self, name: str, node_id: str = "", enclosing: Sequence[str] = ()) -> str | None:
        """The node whose replies a model call takes, when it has some (None: it echoes). THE one lookup: the step's own
        id (a node of model.json), else - for older generated code that knows only a title - the id `agents` names for
        it, else the nearest of `enclosing` (the ids of the steps around it, innermost first) that has replies."""
        own = node_id or self.data.agents.get(name)
        for candidate in (own, *enclosing):
            if candidate and self.turns(candidate):
                return candidate
        return None

    def agent(self, name: str, node_id: str = "") -> str | None:
        """`script_for` without enclosing steps (older name)."""
        return self.script_for(name, node_id)

    def next_turn(self, node: str | None) -> tuple[Entry, ...] | None:
        """The turn `node` replies with now, counted as one use (None: it has no replies)."""
        if not node:
            return None
        turns = self.turns(node)
        if not turns:
            return None
        with self._lock:
            used = self.uses.get(node, 0)
            self.uses[node] = used + 1
        index = min(used, len(turns) - 1)
        self._rt.events.emit("answered", node=node, line=index + 1, lines=len(turns), uses=used + 1)
        return turns[index]

    # --- MCP servers offline --------------------------------------------------------------------------------------

    def server_tool(self, server: str, tool: str) -> tuple[bool, str | None]:
        """(whether the server's tool is modelled, the node whose answers it gives)."""
        tools = (self.data.servers.get(server) or {}).get("tools") or {}
        return (tool in tools, tools.get(tool))

    def server_tools(self, server: str) -> list[str]:
        return list(((self.data.servers.get(server) or {}).get("tools") or {}).keys())

    def server_resource(self, server: str, uri: str) -> str | None:
        resources = (self.data.servers.get(server) or {}).get("resources") or ()
        for template, node in resources:
            if template == uri:  # a resource with that very address wins over a template
                return node
        for template, node in resources:
            if text_helpers.uri_pattern(template).fullmatch(uri):
                return node
        return None

    def server_prompt(self, server: str, name: str) -> str | None:
        return ((self.data.servers.get(server) or {}).get("prompts") or {}).get(name)

    def answer(self, node: str | None, stub: Any, *, text: bool = False, asked: tuple[str, str | None] | None = None) -> Any:
        """A use of `node`: its next line as a value (`text`: as it is, for what a live run gets as text - an MCP
        result, a resource, a prompt), raised when it is an `!error` line; `stub` when it has none. In a step that uses
        it directly (`step_script`) the step's own lines come first. `asked`: the server and its tool (None: a resource or
        a prompt), which a server's error reply names as live."""
        step = _scripted_step()
        source, taken = step, self._take_step(step) if step is not None else None
        if taken is None:
            source, taken = node, self._take(node)
        if step is not None:
            said = {"from": "stub"} if taken is None else {"from": source, "line": taken[1], "of": taken[2]}
            stepio.note(scripted_answer=said)
        if taken is None:
            return stub
        line = taken[0]
        failure = failure_of(line)
        if failure is not None:
            if asked is not None and isinstance(failure, ToolErrorReply):
                failure.args = (error_report(asked[0], failure.text, asked[1]),)
            raise failure
        return line if text else parse_payload(line)


fill = text_helpers.fill_uri


def stub_call(tool: str) -> str:
    return f"[call {tool}]"  # identical to the IDE's stub


def stub_read(uri: str) -> str:
    return f"[read {uri}]"


def stub_prompt(name: str, arguments: Mapping[str, Any]) -> str:
    return "[prompt " + name + "(" + ", ".join(f"{k} = {v}" for k, v in arguments.items()) + ")]"


# --- scripted user code -----------------------------------------------------------------------------------------


def _offline() -> Offline:
    return context.runtime().offline


def scripted_code() -> bool:
    """Whether the running step's user code is scripted (MBSE_CODE=scripted): generated code checks a patch from data
    then, without running it."""
    current = context.CURRENT.get()
    return current is not None and current.offline.scripted


class ScriptedCode:
    """A function of a stubbed user module (MBSE_CODE=scripted). Called by a «code» step, it answers with the step's
    next dry-run answer (its output pins filled as the dry run fills them), or changes nothing (None)."""

    def __init__(self, module: str, name: str) -> None:
        self.__module__ = module
        self.__name__ = self.__qualname__ = name

    def __repr__(self) -> str:
        return f"<scripted {self.__module__}.{self.__name__}>"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        node = context.current_node()
        offline = _offline()
        step = offline.data.steps.get(node.id) if node is not None else None
        if node is None or (step is None and node.id not in offline.data.answers):
            return None  # the stub: the step's outputs stay as they are
        line = offline.next_line(node.id)
        if line is None:
            return None
        failure = failure_of(line)
        if failure is not None:
            raise failure
        return pin_values(line, (step or {}).get("outputs"))


def pin_values(line: str, outputs: Sequence[Sequence[Any]] | None) -> Any:
    """What a scripted «code» step returns for its line (as the IDE's dry run): with output pins
    `[[name, placeholder, text], ...]` (the pins with keys; `text` is null but for the step's first output), a JSON
    object fills them by name (a missing one gets its placeholder) and any other line fills the first output (as the
    line itself when it is text); one pin returns its value, several a dict. Without pins, a JSON object of keys
    (anything else changes nothing)."""
    parsed = parse_payload(line)
    if outputs is None:
        return parsed if isinstance(parsed, dict) else None
    values: dict[str, Any] = {}
    for name, placeholder, text in outputs:  # text: None, except for the step's first output (whether it is a str)
        if isinstance(parsed, dict):
            values[name] = parsed.get(name, placeholder)
        elif text is not None:
            values[name] = line.strip() if text else parsed
        else:
            values[name] = placeholder
    if len(outputs) == 1:
        return values[outputs[0][0]]
    return values


class ScriptedTool(ToolSpec):
    """A tool of a stubbed capability module: answers from its dry-run answers, else `[call <name>]` (an `!error`
    line raises). `text`: a server's tool, whose answer is the line as it is (a live MCP result is text). A tool whose
    body is a «code» step runs through `usercode.run_tool_code` around it, which marks a
    failure with the body's code and the call's inputs, as for a real one (`handlers.capability.capability_tool`)."""

    def __init__(
        self,
        name: str,
        answers: str | None,
        metadata: dict[str, Any] | None = None,
        description: str = "",
        parameters: Mapping[str, Any] | None = None,
        *,
        text: bool = False,
    ) -> None:
        self.answers = answers
        self.text = text

        async def run(args: dict[str, Any]) -> Any:
            return self._answer()

        tags = dict(metadata or {})
        if parameters is None and "mbse_server" in tags:
            tags["mbse_args"] = "unchecked"  # a server's stub tool is a name only: its arguments cannot be checked
        super().__init__(
            name=name,
            description=description,
            run=run,
            metadata=tags,
            parameters=dict(parameters) if parameters else {"type": "object", "properties": {}},
        )

    def _answer(self) -> Any:
        server = (self.metadata or {}).get("mbse_server")
        asked = (server, self.name) if server is not None else None
        return _offline().answer(self.answers, stub_call(self.name), text=self.text, asked=asked)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._answer()


class ScriptedResource:
    """A resource function of a stubbed capability module: its answers, else `[read <uri>]` with the URI filled in."""

    def __init__(self, function: str, uri: str, answers: str | None) -> None:
        self.__name__ = function
        self.uri = uri
        self.answers = answers

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return _offline().answer(self.answers, stub_read(fill(self.uri, kwargs)), text=True)


class ScriptedPrompt:
    """A prompt function of a stubbed capability module: its answers, else `[prompt <name>(a = x, ...)]`."""

    def __init__(self, function: str, prompt: str, answers: str | None) -> None:
        self.__name__ = function
        self.prompt = prompt
        self.answers = answers

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return _offline().answer(self.answers, stub_prompt(self.prompt, kwargs), text=True)


__all__ = [
    "Entry",
    "Offline",
    "OfflineData",
    "ScriptedCode",
    "ScriptedFailure",
    "ScriptedPrompt",
    "ScriptedResource",
    "ScriptedTool",
    "Turn",
    "compile_entries",
    "compile_line",
    "failure_of",
    "fill",
    "parse_payload",
    "pin_values",
    "scripted_code",
    "step_script",
    "turn_of",
]
