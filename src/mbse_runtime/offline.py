# SPDX-License-Identifier: Apache-2.0
"""Offline answers and scripted user code: what a run does without its model, its MCP servers or - in the IDE's dry
run - its user code.

The model's dry-run answers (simulation data) come in the package's `offline.json` (`Manifest.offline`), which the
export writes only when the model has something to put in it:

    {"answers": {node id: [line, ...]},             every node with dry-run answers, its non-empty lines in order
     "agents": {agent name: node id},               whose answers an agent's model calls take (offline LLM); an agent
                                                    of model.json takes its own id's answers, the title is
                                                    for older generated code
     "steps": {node id: {"outputs": [[name, placeholder, text], ...] | null}},   «code» steps (null: no pins)
     "capabilities": {function: {"kind": "tool" | "resource" | "prompt", "answers": node id | null,
                                 "name": tool name, "uri": URI template, "prompt": prompt name}},
     "servers": {server key: {"tools": {name: node id | null}, "resources": [[URI template, node id]],
                                 "prompts": {name: node id}}}}

A node's n-th use takes its n-th line, the last one repeating (`Offline.next_line`); the uses are counted per runtime,
calls and team workers included. A line is JSON when it parses, else its text. `!error`, `!error: <category>`,
`!error: <category or class>: <message>` makes the use fail; an agent's `!calls [{"name": ..., "args": {...}}] => answer`
calls tools first.

Who uses them:
- the offline LLM client (`llm.offline.ScriptedClient`, MBSE_LLM unset): an agent with answers takes them;
- the offline MCP helpers (MBSE_MCP not live): Read Resource, Call Tool, Get Prompt and an agent's MCP tools answer from
  the server's modelled primitives, else with the stubs;
- scripted user code (MBSE_CODE=scripted, `RuntimeConfig.code_mode`): the loader's scripted code provider (`ir.code`)
  never imports the package's `steps` and `capabilities` modules: their functions are the `Scripted*` classes below,
  which answer from the answers (a «code» step with none changes nothing; a tool, resource or prompt gives the dry
  run's stub text).
"""

from __future__ import annotations

import builtins
import json
import os
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mbse_runtime import context
from mbse_runtime.failures import CATEGORIES
from mbse_runtime.toolspec import ToolSpec

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

ERROR_PREFIX = "!error"
CALLS_PREFIX = "!calls"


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
    `!error: tool` (a category), `!error: ValueError: message` (a Python class, the step's own category)."""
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
    if kind in CATEGORIES and kind != "any":
        cls = type("ScriptedFailure", (ScriptedFailure,), {"mbse_category": kind})
        if kind == "timeout":
            cls = type("ScriptedTimeout", (ScriptedFailure, TimeoutError), {"mbse_category": kind})
        return cls(message or f"{kind} error (dry-run answer)")
    name = kind.rsplit(".", 1)[-1]
    found = getattr(builtins, name, None)
    if isinstance(found, type) and issubclass(found, Exception):
        return found(message or kind)
    return type(name, (ScriptedFailure,), {})(message or kind)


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


# --- the data ---------------------------------------------------------------------------------------------------


@dataclass
class OfflineData:
    """The tables of `offline.json` (see the module docstring); empty when the package has none."""

    answers: dict[str, list[str]] = field(default_factory=dict)
    agents: dict[str, str] = field(default_factory=dict)
    steps: dict[str, Any] = field(default_factory=dict)
    capabilities: dict[str, dict[str, Any]] = field(default_factory=dict)
    servers: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def of(cls, data: Mapping[str, Any] | None) -> OfflineData:
        data = data or {}
        return cls(
            answers={str(k): [str(line) for line in v] for k, v in (data.get("answers") or {}).items()},
            agents={str(k): str(v) for k, v in (data.get("agents") or {}).items()},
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
        self._lock = threading.Lock()  # sync steps and tools use it from worker threads

    def configure(self, data: OfflineData) -> None:
        self.data = data
        self.uses = {}

    @property
    def scripted(self) -> bool:
        """MBSE_CODE=scripted: user code answers from the dry-run answers instead of running (the IDE's dry run)."""
        return self._rt.config.code_mode == "scripted"

    def next_line(self, node: str | None) -> str | None:
        """The line `node` answers with now, counted as one use (None: it has no answers)."""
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
        return lines[line]

    def agent(self, name: str, node_id: str = "") -> str | None:
        """The node whose answers an agent takes, when it has answers (None: it echoes): its own id (an agent of
        model.json), else the id `agents` names for its title (older generated code knows only the title)."""
        node = node_id or self.data.agents.get(name)
        return node if node is not None and self.data.answers.get(node) else None

    # --- MCP servers offline --------------------------------------------------------------------------------------

    def server_tool(self, server: str, tool: str) -> tuple[bool, str | None]:
        """(whether the server's tool is modelled, the node whose answers it gives)."""
        tools = (self.data.servers.get(server) or {}).get("tools") or {}
        return (tool in tools, tools.get(tool))

    def server_tools(self, server: str) -> list[str]:
        return list(((self.data.servers.get(server) or {}).get("tools") or {}).keys())

    def server_resource(self, server: str, uri: str) -> str | None:
        for template, node in (self.data.servers.get(server) or {}).get("resources") or ():
            if _template(template).fullmatch(uri):
                return node
        return None

    def server_prompt(self, server: str, name: str) -> str | None:
        return ((self.data.servers.get(server) or {}).get("prompts") or {}).get(name)

    def answer(self, node: str | None, stub: Any, *, text: bool = False) -> Any:
        """A use of `node`: its next line as a value (`text`: as it is, for what a live run gets as text - an MCP
        result, a resource, a prompt), raised when it is an `!error` line; `stub` when it has none."""
        line = self.next_line(node)
        if line is None:
            return stub
        failure = failure_of(line)
        if failure is not None:
            raise failure
        return line if text else parse_payload(line)


def _template(uri: str) -> re.Pattern[str]:
    parts = re.split(r"\{[A-Za-z_][A-Za-z0-9_]*\}", uri)
    return re.compile(".+?".join(re.escape(part) for part in parts), re.DOTALL)


def fill(template: str, values: Mapping[str, Any]) -> str:
    """A URI template with its `{name}` parts filled from `values` (a part without a value stays as it is)."""
    return re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), template)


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
    line raises). A tool whose body is a «code» step runs through `usercode.run_tool_code` around it, which marks a
    failure with the body's code and the call's inputs, as for a real one (`handlers.capability.capability_tool`)."""

    def __init__(
        self,
        name: str,
        answers: str | None,
        metadata: dict[str, Any] | None = None,
        description: str = "",
        parameters: Mapping[str, Any] | None = None,
    ) -> None:
        self.answers = answers

        async def run(args: dict[str, Any]) -> Any:
            return self._answer()

        super().__init__(
            name=name,
            description=description,
            run=run,
            metadata=metadata or {},
            parameters=dict(parameters) if parameters else {"type": "object", "properties": {}},
        )

    def _answer(self) -> Any:
        return _offline().answer(self.answers, stub_call(self.name))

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
    "Offline",
    "OfflineData",
    "ScriptedCode",
    "ScriptedFailure",
    "ScriptedPrompt",
    "ScriptedResource",
    "ScriptedTool",
    "Turn",
    "failure_of",
    "fill",
    "parse_payload",
    "pin_values",
    "scripted_code",
    "turn_of",
]
