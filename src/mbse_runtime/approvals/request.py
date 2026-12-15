# SPDX-License-Identifier: Apache-2.0
"""What a question to a person is (`ApprovalRequest`), what a channel is (`ApprovalChannel`), and the small parsers
the broker and the channels share."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol


@dataclass
class ApprovalRequest:
    """One question waiting for an answer.

    id: random and unguessable (the public handle: POST /approvals/<id>).
    key: (run path, node id, call number) - deterministic, for a checkpoint store to match after a restart (nothing
    persists today).
    token: signed, single use; never logged, never in events (kept out of the repr).
    options: the allowed answers (empty = any answer); strict=False also accepts others (tool approvals' verdicts).
    default: the answer on expiry (None = no / deny), expires_at: epoch seconds or None (waits forever).
    calls: the model ids of the call and team steps the asking run was started from, outermost first (the IDE shows the
    question on each diagram on the way down).
    path: the asking step's place when it runs inside a loop or for_each region ("Main#1/tool_calls[1]"); "" otherwise.
    """

    id: str
    key: tuple[str, str, int]
    node: str
    name: str
    question: str
    options: tuple[str, ...]
    strict: bool
    default: Any
    expires_at: float | None
    channels: tuple[str, ...]
    token: str = field(repr=False)
    created_at: float = 0.0
    calls: tuple[str, ...] = ()
    path: str = ""


class ApprovalChannel(Protocol):
    """A way to reach a person (built in: console, ide, webhook; custom ones in the package's hooks.py)."""

    name: str

    async def send(self, request: ApprovalRequest) -> None:
        """Delivers the question. The answer comes back through `answer(...)` or POST /approvals/<id>."""

    async def settled(self, request: ApprovalRequest, outcome: dict[str, Any]) -> None:
        """Told that the request is closed: answered elsewhere, or expired."""


def parse_answer(text: str) -> Any:
    """JSON when it parses (42, true, {"id": 7}), else the text; empty = None."""
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return text


_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ms|s|m|h|d)?\s*$")
_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def parse_duration(value: Any) -> float | None:
    """Model seconds from a number or "30s" / "30m" / "2h" / "1d" / "500ms"; None for None; ValueError otherwise."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"not a duration: {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    match = _DURATION.match(str(value).lower())
    if match is None:
        raise ValueError(f"not a duration: {value!r} (use seconds, or 30s / 30m / 2h)")
    return float(match.group(1)) * _UNITS[match.group(2) or "s"]


def text_of(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return "" if value is None else str(value)


def match_option(request: ApprovalRequest, value: Any) -> tuple[bool, Any]:
    """Whether `value` is one of the options (ignoring case and surrounding blanks); a string answer is returned in
    the option's own spelling so guards compare equal."""
    if not request.options:
        return True, value
    text = text_of(value).strip()
    for option in request.options:
        if text == option or text.lower() == option.strip().lower():
            return True, (option if isinstance(value, str) else value)
    return (not request.strict), value


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def iso(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
