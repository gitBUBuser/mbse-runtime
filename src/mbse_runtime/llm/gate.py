# SPDX-License-Identifier: Apache-2.0
"""The approval gate of the tool loop: the LLM tables' `tool_approvals` by the tool's capability id (`metadata["mbse_tool"]`;
a tool of older generated code by its name), `server_approvals` by the tool's MCP server key
(`metadata["mbse_server"]`), each a rule (mode, allowlist globs, memory key).

A call that is free, on the allowlist or remembered runs; any other asks a person through `approvals.ask` and waits for
the answer (nothing replays). "Allow always" is remembered by adding the call text to the rule's memory key through the
acting step's `extra` update (`context.acting_step()`; the scheduler writes it when the step returns): a key with an append reducer gets only the
new texts, any other key gets its whole list again.

MBSE_APPROVAL answers through `approvals.ask` like an approval step's: it writes the audit record, and the gate's
form of the line is `[approval] <question> -> <answer>`.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from mbse_runtime import context

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

OPTIONS = ("allow once", "allow always", "deny")


def call_text(tool: str, args: dict[str, Any]) -> str:
    """A call as text, `name key=value ...` - what allowlists and memory keys hold."""
    parts = [f"{key}={value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}" for key, value in args.items()]
    return " ".join([tool, *parts])


def glob_matches(pattern: str, text: str) -> bool:
    """An allowlist glob (* any text, ? one character) matches the whole call text."""
    regex = re.escape(pattern.strip()).replace(r"\*", ".*").replace(r"\?", ".")
    return re.fullmatch(regex, text, re.S) is not None


def verdict(answer: Any) -> str:
    """A person's answer: "always", "once" or "deny"."""
    text = ("yes" if answer else "no") if isinstance(answer, bool) else ("" if answer is None else str(answer))
    text = text.strip().lower()
    if text in ("allow always", "always"):
        return "always"
    if text in ("allow", "allow once", "once", "yes", "y", "ok", "true"):
        return "once"
    return "deny"


def _remembered(node: context.NodeInfo | None, memory: str) -> list[str]:
    if node is None or not memory:
        return []
    return list(node.extra.get(memory) or [])


def _remember(rt: Runtime, node: context.NodeInfo | None, memory: str, text: str) -> None:
    """Adds the call to the memory key's update (the lead's tool-run memory semantics)."""
    memory_keys = rt.llm.tables.memory_keys
    if node is None or not memory or memory not in memory_keys:
        return
    added = node.extra.get(memory)
    if added is None:
        added = [] if memory_keys[memory] else list(node.state.get(memory) or [])
    if text not in added:
        added = [*added, text]
    node.extra[memory] = added


async def tool_gate(
    rt: Runtime, node_name: str, tool: str, args: dict[str, Any], server: str | None = None, *, tool_id: str | None = None
) -> bool:
    """Whether a call may run: free, known (allowlist, remembered), or a person's answer. `node_name`: the agent's title
    (the question); `tool`: the name the model called (the call text); `tool_id`: its capability id (the rule)."""
    return await tool_verdict(rt, node_name, tool, args, server, tool_id=tool_id) != "denied"


async def tool_verdict(
    rt: Runtime, node_name: str, tool: str, args: dict[str, Any], server: str | None = None, *, tool_id: str | None = None
) -> str:
    """How the gate decided a call (`tool_gate`'s arguments): "free" (no rule), "allowlist" (a glob matches),
    "remembered" (allowed always before), "once" or "always" (a person allowed it), "denied" (a person did not, or the
    question's default did). The tool loop reports it on the call's `node_finished` (`approval`)."""
    tables = rt.llm.tables
    rule = tables.tool_approvals.get(tool_id or tool) or (tables.server_approvals.get(server) if server else None)
    if rule is None:
        return "free"
    mode, allowlist, memory = rule
    text = call_text(tool, args)
    node = context.acting_step()
    if mode == "unknown":
        if any(glob_matches(p, text) for p in allowlist):
            return "allowlist"
        known = list(node.state.get(memory) or []) if memory and node is not None else []
        if text in known or text in _remembered(node, memory):
            return "remembered"
    question = f"{node_name} wants to call {text}. Allow once, allow always or deny?"
    answer = await rt.approvals.ask(
        node=node.id if node is not None else node_name,
        name=node_name,
        question=question,
        options=OPTIONS,
        strict=False,
        default="deny",
        echo_answer=True,
    )
    decided = verdict(answer)
    if decided == "always":
        _remember(rt, node, memory, text)
    return "denied" if decided == "deny" else decided
