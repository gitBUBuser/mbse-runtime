# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the LLM tests: the events, settings and hooks of the test's runtime, a run and node to run in, a
scripted LiteLLM."""

from __future__ import annotations

import contextlib
import types
from collections.abc import Generator
from typing import Any

from mbse_runtime import context
from mbse_runtime.settings import Settings
from mbse_runtime.toolspec import ToolSpec


def clean(monkeypatch: Any) -> list[dict[str, Any]]:
    """The test's runtime with no settings (a stand-in that always answers the model's value); returns the list its
    events go to. The runtime is fresh anyway: no tables, no client, no counters, no hooks."""
    collected: list[dict[str, Any]] = []
    context.runtime().events.add_sink(collected.append)
    with_settings(monkeypatch, {})
    return collected


def with_settings(monkeypatch: Any, values: dict[str, Any]) -> None:
    """mbse.toml stand-in on the test's runtime: these dotted settings have these values."""

    def setting(name: str, *, env: str | None = None, model: Any = None, parse: Any = str) -> Any:
        return values.get(name, model)

    monkeypatch.setattr(context.runtime().settings, "setting", setting)


def real_settings() -> None:
    """Undoes `with_settings`: the test's runtime reads its real settings again (the stand-in's slot keeps the real
    method, so monkeypatch can still remove it at teardown)."""
    settings = context.runtime().settings
    settings.setting = Settings.setting.__get__(settings)


def with_hooks(monkeypatch: Any, **functions: Any) -> None:
    module = types.ModuleType("test_hooks")
    for name, fn in functions.items():
        setattr(module, name, fn)
    context.runtime().hooks.use(module)


@contextlib.contextmanager
def in_run(state: dict[str, Any] | None = None, node_id: str = "n1", title: str = "Agent") -> Generator[context.NodeInfo]:
    """A top-level run with one node running, as the scheduler sets them."""
    run = context.RunInfo("Act#1", "Act")
    node = context.NodeInfo(title, title, node_id, state or {})
    run_token = context.RUN.set(run)
    node_token = context.NODE.set(node)
    try:
        yield node
    finally:
        context.NODE.reset(node_token)
        context.RUN.reset(run_token)


def tool_spec(name: str, result: Any = "ok", calls: list[Any] | None = None, **metadata: Any) -> ToolSpec:
    async def run(args: dict[str, Any]) -> Any:
        if calls is not None:
            calls.append((name, args))
        if isinstance(result, BaseException):
            raise result
        return result

    return ToolSpec(name, f"The {name} tool", {"type": "object", "properties": {}}, run, dict(metadata))


def message(
    content: str = "",
    tool_calls: list[tuple[str, str, str]] | None = None,
    finish: str = "stop",
    usage: dict[str, Any] | None = None,
) -> Any:
    """A LiteLLM-shaped response; tool_calls are (id, name, JSON arguments)."""
    calls = [
        types.SimpleNamespace(id=i, type="function", function=types.SimpleNamespace(name=n, arguments=a)) for i, n, a in (tool_calls or [])
    ]
    msg = types.SimpleNamespace(content=content, tool_calls=calls or None, refusal=None)
    choice = types.SimpleNamespace(message=msg, finish_reason="tool_calls" if calls else finish)
    return types.SimpleNamespace(choices=[choice], usage=types.SimpleNamespace(**(usage or {"prompt_tokens": 10, "completion_tokens": 5})))
