# SPDX-License-Identifier: Apache-2.0
"""The approval gate of the tool loop: the LLM tables' `tool_approvals` by the tool's capability id (`metadata["mbse_tool"]`;
a tool of older generated code by its name), and for a tool of an MCP server (`metadata["mbse_server"]`)
`server_tool_approvals` by (server key, tool name), else `server_approvals` by the server key: each a rule (mode,
allowlist globs, memory key). A tool with a server never reads `tool_approvals`.

A call that is free, on the allowlist or remembered runs; any other asks a person through `approvals.ask` and waits for
the answer (nothing replays). "Allow always" is remembered by adding the call text to the rule's memory key through the
acting step's `extra` update (`context.acting_step()`; the scheduler writes it when the step returns): a key with an append reducer gets only the
new texts, any other key gets its whole list again.

A call that names an «approval» step (`covered_by`) first takes the single-use record that step's accepted answer left
(`approvals.coverage`): when it had one, the call's own question is skipped (verdict "covered"); the allowlist, memory and
the hook still apply as before. The record is taken even when no question would have been asked.

MBSE_APPROVAL answers through `approvals.ask` like an approval step's: it writes the audit record, and the gate's
form of the line is `[approval] <question> -> <answer>`.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from mbse_runtime import context
from mbse_runtime.approvals import coverage

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

OPTIONS = ("allow once", "allow always", "deny")


def call_text(tool: str, args: dict[str, Any], server: str | None = None) -> str:
    """A call as text, `name key=value ...` - what allowlists and memory keys hold. A tool of an MCP server is named
    with its server's key (`docs_fs/search query=x`): the same tool name on two servers is two calls."""
    parts = [f"{key}={value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}" for key, value in args.items()]
    return " ".join([f"{server}/{tool}" if server else tool, *parts])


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
    rt: Runtime,
    node_name: str,
    tool: str,
    args: dict[str, Any],
    server: str | None = None,
    *,
    tool_id: str | None = None,
    covered_by: tuple[str, str] | None = None,
) -> str:
    """How the gate decided a call (`tool_gate`'s arguments): "free" (no rule), "allowlist" (a glob matches),
    "remembered" (allowed always before), "once" or "always" (a person allowed it), "covered" (the approval step the call
    names answered it), "denied" (a person did not, or the question's default did). The tool loop reports it on the call's
    `node_finished` (`approval`)."""
    covered = covered_by is not None and coverage.take(*covered_by)
    tables = rt.llm.tables
    if tool_id:  # a capability: by its id, wherever it is served from
        server = None
        rule = tables.tool_approvals.get(tool_id)
    elif server:  # an MCP tool: its own rule on this server, else the server's; no other server's rule can apply
        rule = tables.server_tool_approvals.get(server, {}).get(tool) or tables.server_approvals.get(server)
    else:  # a tool of older generated code, by its name
        rule = tables.tool_approvals.get(tool)
    if rule is None:
        return "free"
    mode, allowlist, memory = rule
    text = call_text(tool, args, server)
    node = context.acting_step()
    if mode == "unknown":
        bare = call_text(tool, args)  # an allowlist is of this server's rule already: its globs may name the bare tool
        if any(glob_matches(p, text) or glob_matches(p, bare) for p in allowlist):
            return "allowlist"
        known = list(node.state.get(memory) or []) if memory and node is not None else []
        if text in known or text in _remembered(node, memory):
            return "remembered"
    if covered:
        return "covered"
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
