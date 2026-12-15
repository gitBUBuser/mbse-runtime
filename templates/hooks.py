"""Created by the export - yours to edit; a re-export never overwrites this file.

The runtime calls these functions when they exist. Each one may be a plain function or `async def`.
Delete any you do not need. A hook that raises is logged and skipped, except `before_llm` and `before_tool`,
whose errors stop the call (a policy that fails must not let the call through).
"""

from __future__ import annotations

from typing import Any


def on_run_start(run: Any) -> None:
    """A run of an activity starts. `run.path` names it, e.g. "Gateway#7"."""


def on_run_end(run: Any, state: Any, error: BaseException | None) -> None:
    """A run ended. `error` is None when it finished normally."""


# Uncomment to also see the steps of an activity that acts as one step (a frame) in on_node_start / on_node_end;
# `run.frame` is then set. Without it these hooks see the outer steps only. A frame sends no on_run_start / on_run_end.
# INNER_STEPS = True


def on_node_start(run: Any, node: Any) -> None:
    """A step starts (`node.name`, `node.id`)."""


def on_node_end(run: Any, node: Any, update: Any, error: BaseException | None) -> None:
    """A step ended with its state `update`, or with `error`."""


def before_llm(call: Any) -> Any:
    """Before a model call: return a changed `call` (model, messages, headers) or None to leave it as it is."""
    return None


def after_llm(call: Any, reply: Any) -> None:
    """After a model call, with its reply (for logging or redaction checks)."""


def before_tool(call: Any) -> bool | None:
    """Before a tool call: return False to block it, anything else lets it run (a policy)."""
    return None


def on_event(event: dict[str, Any]) -> None:
    """Every run event (`{"type": "node_started", ...}`), e.g. to forward them to your own monitoring."""


# Approval channels: name -> an object with `name`, `async send(request)` and `async settled(request, outcome)`.
# `send` delivers the question (request.question, .options, .token, .id ...) and a person's answer comes back through
# mbse_runtime.approvals.answer(request.id, answer, channel="<name>", by="<who>"), or by POST to /approvals/<id>.
# List the channel's name in mbse.toml ([approvals] channels = ["slack"]) or in an approval step.
APPROVAL_CHANNELS: dict[str, Any] = {}
