# SPDX-License-Identifier: Apache-2.0
"""Approvals: a question to a person, awaited by the step that asks (never replayed).

Each runtime has its own broker (`Runtime.approvals`, `broker.ApprovalBroker`). The module functions are the thin
helpers step code, hooks and custom channels call: they find the broker through the running step's runtime.

- `broker`: the pending requests, asking, answering, settling.
- `request`: `ApprovalRequest`, `ApprovalChannel` and the parsers.
- `channels`: the ide and webhook channels; `console`: the console channel.
- `tokens`: the signed answer tokens; `audit`: the audit trail.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mbse_runtime import context
from mbse_runtime.approvals.broker import ApprovalBroker
from mbse_runtime.approvals.request import ApprovalChannel, ApprovalRequest, parse_answer, parse_duration

__all__ = [
    "ApprovalBroker",
    "ApprovalChannel",
    "ApprovalRequest",
    "answer",
    "answer_node",
    "ask",
    "find",
    "parse_answer",
    "parse_duration",
    "pending",
]


async def ask(
    node: str,
    name: str,
    question: str,
    *,
    options: Sequence[str] = (),
    strict: bool = True,
    default: Any = None,
    timeout: float | None = None,
    channels: Sequence[str] | None = None,
    fail_on_timeout: bool = False,
    echo_answer: bool = False,
    detail: dict[str, Any] | None = None,
) -> Any:
    """Asks a person and waits for the answer (see `ApprovalBroker.ask`): the «approval» step's helper."""
    return await context.runtime().approvals.ask(
        node,
        name,
        question,
        options=options,
        strict=strict,
        default=default,
        timeout=timeout,
        channels=channels,
        fail_on_timeout=fail_on_timeout,
        echo_answer=echo_answer,
        detail=detail,
    )


def answer(request_id: str, value: Any, *, channel: str, by: str = "", token: str | None = None) -> str:
    """Answers a pending request of the running runtime (a custom channel's answer; see `ApprovalBroker.answer`)."""
    return context.runtime().approvals.answer(request_id, value, channel=channel, by=by, token=token)


def answer_node(node: str, value: Any, *, channel: str = "ide", by: str = "") -> bool:
    """Answers the oldest pending request of a node (see `ApprovalBroker.answer_node`)."""
    return context.runtime().approvals.answer_node(node, value, channel=channel, by=by)


def pending() -> list[ApprovalRequest]:
    """The running runtime's requests still waiting, oldest first."""
    return context.runtime().approvals.pending()


def find(key: tuple[str, str, int]) -> ApprovalRequest | None:
    """The running runtime's pending request with this key (run path, node id, call number)."""
    return context.runtime().approvals.find(key)
