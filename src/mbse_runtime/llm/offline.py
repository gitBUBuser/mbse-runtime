# SPDX-License-Identifier: Apache-2.0
"""The offline clients: `EchoClient` (a deterministic stub, identical to the IDE's own stub),
`ScriptedClient` (offline with the model's dry-run answers: an agent with answers takes them, the others echo) and
`FakeClient` (`MBSE_LLM=fake`: scripted turns per agent from a JSON file, MBSE_FAKE_LLM, tool calls included).

Neither calls a network, and neither reports tokens or cost (0), but both are counted as calls like any client.
"""

from __future__ import annotations

import builtins
import json
from typing import TYPE_CHECKING, Any

from mbse_runtime.llm import schema as answers
from mbse_runtime.llm.protocol import DRAFT_MARKER, Reply, ToolCall
from mbse_runtime.toolspec import ToolSpec

if TYPE_CHECKING:
    from mbse_runtime.offline import Offline

# Characters of the prompt an offline reply repeats, so state that feeds back into prompts stays small. The dry run
# has the same limit (ISimulationRunner.EchoLimit): change both.
ECHO_LIMIT = 300


def echo(node_name: str, prompt: str) -> str:
    """Offline reply: the agent echoes its prompt (cut, so state that feeds back into prompts stays small)."""
    if len(prompt) > ECHO_LIMIT:
        prompt = f"{prompt[:ECHO_LIMIT]}... (+{len(prompt) - ECHO_LIMIT} chars)"
    return f"[{node_name}] {prompt}"


def _echo_prompt(system: str, messages: list[dict[str, Any]], prompt: str | None) -> str:
    if prompt is not None:
        return prompt
    last = next((m.get("content") for m in reversed(messages) if m.get("role") == "user"), "")
    return "\n\n".join(part for part in (system, last if isinstance(last, str) else "") if part)


class EchoClient:
    """Every answer is the echo of the agent's instructions and request; a structured answer is the schema's defaults with
    every field whose default is text replaced by the echo."""

    async def complete(
        self,
        node: str,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec] | None = None,
        *,
        prompt: str | None = None,
        node_id: str = "",
    ) -> Reply:
        return Reply(text=echo(node, _echo_prompt(system, messages, prompt)))

    async def complete_structured(
        self,
        node: str,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        *,
        prompt: str | None = None,
        node_id: str = "",
    ) -> dict[str, Any]:
        text = echo(node, _echo_prompt(system, messages, prompt))
        return {name: text if isinstance(value, str) else value for name, value in answers.fields(schema).items()}


class FakeClient(EchoClient):
    """`MBSE_LLM=fake`: an agent with tools takes the scripted turns of `path` (MBSE_FAKE_LLM: a JSON file)
    - `{"Agent": ["plain answer", {"tool_calls": [{"name": ..., "args": {...}}], "answer": "..."}, {"error": {"class":
    ..., "message": ...}}]}` - one per call, the last one repeating. Anything else (no script, no tools, a structured
    call) echoes.

    A turn with tool calls is two replies: the calls (the loop runs them through the gate, for real), then the answer.
    A turn counts once, when its answer (or its error) is delivered - nothing is replayed.
    """

    def __init__(self, script: dict[str, Any] | None = None, path: str | None = None) -> None:
        self._script = script
        self._path = path
        self._runs: dict[str, int] = {}  # completed turns of each agent

    def _lines(self, node: str, node_id: str = "") -> list[Any]:
        """The agent's scripted turns: by its node id, else by its title (what the IDE writes)."""
        if self._script is None:
            self._script = {}
            path = self._path or ""
            if path:
                with open(path, encoding="utf-8") as source:
                    self._script = json.load(source)
        return (self._script.get(node_id) if node_id else None) or self._script.get(node) or []

    async def complete(
        self,
        node: str,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec] | None = None,
        *,
        prompt: str | None = None,
        node_id: str = "",
    ) -> Reply:
        lines = self._lines(node, node_id) if tools is not None else []
        if not lines:
            return await super().complete(node, model, system, messages, tools, prompt=prompt, node_id=node_id)
        done = _finished_turn(messages)
        if done is not None:  # the tool results of this turn are in: the scripted answer
            self._runs[node] = self._runs.get(node, 0) + 1
            return Reply(text=str(_line(lines, done).get("answer", "")))
        turn = min(self._runs.get(node, 0), len(lines) - 1)
        line = _line(lines, turn)
        if "error" in line:  # a scripted failure of this turn (an !error dry-run answer)
            self._runs[node] = self._runs.get(node, 0) + 1
            name = line["error"].get("class") or "Exception"
            cls = getattr(builtins, name, None)
            if not (isinstance(cls, type) and issubclass(cls, Exception)):
                cls = type(name, (Exception,), {})
            raise cls(line["error"].get("message", ""))
        calls = line.get("tool_calls") or []
        if not calls:
            self._runs[node] = self._runs.get(node, 0) + 1
            return Reply(text=str(line.get("answer", "")))
        return Reply(
            tool_calls=[ToolCall(f"fake:{turn}:{i}", call["name"], dict(call.get("args", {}))) for i, call in enumerate(calls)],
            stop_reason="tool_calls",
        )


def _line(lines: list[Any], turn: int) -> dict[str, Any]:
    line = lines[min(turn, len(lines) - 1)]
    return line if isinstance(line, dict) else {"answer": line}


def _finished_turn(messages: list[dict[str, Any]]) -> int | None:
    """The turn whose tool calls the trailing tool messages answer (the ids the fake gave them), else None."""
    for message in reversed(messages):
        if message.get("role") != "tool":
            return None
        identifier = str(message.get("tool_call_id", ""))
        if identifier.startswith("fake:"):
            return int(identifier.split(":")[1])
    return None


class ScriptedClient(EchoClient):
    """Offline (MBSE_LLM unset) with the model's dry-run answers (`offline.json`): an agent with answers takes its next
    line on every call - the last one repeating, its fallback models one line each - and the others echo, as in
    the IDE's dry run. A line is the answer (a structured call: a JSON object of its fields, or any other line for the
    first field); `!error ...` fails the call; `!calls [...] => answer` calls the tools first (when the agent has
    tools), then answers. A turn counts one use, however many tool rounds it takes - also the structured pass of an
    agent with tools and output pins, which fills its fields from the draft its turn answered (the same line)."""

    def __init__(self, offline: Offline) -> None:
        self._offline = offline
        self._answers: dict[str, str] = {}  # the answer of each turn whose tool calls are out, by its key
        self._turns = 0
        self._drafts: dict[str, str] = {}  # by agent: what its last turn answered, for the structured pass after it

    def _agent(self, node: str, node_id: str) -> str | None:
        """The node whose answers the agent takes: its own id, else the id offline.json names for its title."""
        return self._offline.agent(node, node_id)

    async def complete(
        self,
        node: str,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec] | None = None,
        *,
        prompt: str | None = None,
        node_id: str = "",
    ) -> Reply:
        from mbse_runtime import offline

        done = _scripted_turn(messages)
        agent = self._agent(node, node_id)
        if done is not None and done in self._answers:  # the tool results of this turn are in: its answer
            return self._answered(agent or node, self._answers.pop(done))
        if agent is None:
            return await super().complete(node, model, system, messages, tools, prompt=prompt, node_id=node_id)
        self._drafts.pop(agent, None)
        line = self._offline.next_line(agent) or ""
        failure = offline.failure_of(line)
        if failure is not None:
            raise failure
        turn = offline.turn_of(line)
        if turn is None:
            return self._answered(agent, line)
        if not turn.calls or tools is None:
            return self._answered(agent, turn.answer)
        self._turns += 1
        key = str(self._turns)
        self._answers[key] = turn.answer
        return Reply(
            tool_calls=[ToolCall(f"scripted:{key}:{i}", name, dict(args)) for i, (name, args) in enumerate(turn.calls)],
            stop_reason="tool_calls",
        )

    def _answered(self, agent: str, answer: str) -> Reply:
        self._drafts[agent] = answer
        return Reply(text=answer)

    async def complete_structured(
        self,
        node: str,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        *,
        prompt: str | None = None,
        node_id: str = "",
    ) -> dict[str, Any]:
        from mbse_runtime import offline

        agent = self._agent(node, node_id)
        if agent is None:
            return await super().complete_structured(node, model, system, messages, schema, prompt=prompt, node_id=node_id)
        draft = self._drafts.pop(agent, None)
        # the structured pass of the turn that answered it: no answer of its own
        line = draft if draft is not None and _structures_a_draft(messages) else self._offline.next_line(agent) or ""
        failure = offline.failure_of(line)
        if failure is not None:
            raise failure
        turn = offline.turn_of(line)
        if turn is not None:
            line = turn.answer
        fields = answers.fields(schema)
        parsed = offline.parse_payload(line)
        if isinstance(parsed, dict):
            return {name: parsed.get(name, value) for name, value in fields.items()}
        names = list(fields)
        if names:
            fields[names[0]] = line.strip() if answers.first_is_text(schema) else parsed
        return fields


def _structures_a_draft(messages: list[dict[str, Any]]) -> bool:
    """Whether a structured call fills its fields from a draft (`agent.user_message(draft=...)`)."""
    return any(DRAFT_MARKER in str(message.get("content", "")) for message in messages if message.get("role") == "user")


def _scripted_turn(messages: list[dict[str, Any]]) -> str | None:
    """The key of the scripted turn whose tool calls the trailing tool messages answer, else None."""
    for message in reversed(messages):
        if message.get("role") != "tool":
            return None
        identifier = str(message.get("tool_call_id", ""))
        if identifier.startswith("scripted:"):
            return identifier.split(":")[1]
    return None
