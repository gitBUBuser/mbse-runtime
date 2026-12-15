# SPDX-License-Identifier: Apache-2.0
"""The package's own hooks: `<pkg>/hooks.py`, created once by the export and never overwritten, with documented
no-op functions the runtime calls when they exist.

Users write against these signatures in their hooks.py (the template is templates/hooks.py), so they cannot change.
Hook names: on_run_start(run), on_run_end(run, state, error), on_node_start(run, node), on_node_end(run, node,
update, error), before_llm(call) -> call | None, after_llm(call, reply), before_tool(call) -> bool | None (False
blocks it), on_event(event); and the table APPROVAL_CHANNELS = {"name": ApprovalChannel}. A hook may be sync or async.
An async hook is awaited on the event loop; a sync one runs on the runtime's hook executor (`Runtime.hook_executor`,
setting limits.hook_workers) with the context copied, so a slow one never stalls the loop. `on_event` is a user event
sink (`EventBus.add_user_sink`): it sees the events in order, on its own lane. The node hooks fire in nested runs and
for team workers too, unlike node events.

The steps of an activity that acts as one step (a frame, not a run) are inner steps of the step they act as: the node
hooks see them only when hooks.py opts in with a module constant `INNER_STEPS = True` (no new hook names; `run` is then
the frame's `RunInfo`, with `run.frame` set). Without it the node hooks see the outer steps only, as before. A frame
sends no `on_run_start` / `on_run_end` (only top-level runs do), and a model or tool call inside it reaches
`before_llm`, `after_llm` and `before_tool` as a call of the step the frame acts as (`LlmCall.path` / `ToolRequest.path`
name the inner step).

Each runtime loads its own copy: `load_file` executes hooks.py from its path under a module name of its own (with
`__package__` set, so the file's relative imports work), never through a shared `sys.modules` entry. Two runtimes in
one process therefore never share hooks or their module-level state.
"""

from __future__ import annotations

import asyncio
import contextvars
import importlib.util
import inspect
import logging
import os
import sys
import threading
import uuid
from types import ModuleType
from typing import TYPE_CHECKING, Any

from mbse_runtime import context

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.hooks")

_STRICT = ("before_tool", "before_llm")  # their errors propagate: a policy that fails must not let the call through


def load_module(path: str, package: str | None = None) -> ModuleType | None:
    """Executes the hooks file at `path` as a module of its own (None when there is no such file). `package`: the
    package the file belongs to, so `from . import x` inside it works."""
    if not os.path.isfile(path):
        return None
    name = f"{package}._mbse_hooks_{uuid.uuid4().hex}" if package else f"_mbse_hooks_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the hooks file {path}")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = package or ""
    sys.modules[name] = module  # dataclasses and pickling look a module up by name; the name is this runtime's alone
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


class Hooks:
    """The hooks module of one runtime (or none)."""

    def __init__(self, rt: Runtime) -> None:
        self._rt = rt
        self.module: ModuleType | None = None
        self._remove_sink: Any = None
        self._owned: set[str] = set()  # sys.modules entries created by load_file for this runtime
        # one lock per sync hook: its calls run off the event loop but one at a time, as they did inline (a hook that
        # appends to a file or updates a dict was written for that; parallel branches must not interleave it)
        self._locks: dict[str, threading.Lock] = {}

    def load_file(self, path: str, package: str | None = None) -> None:
        """Loads `path` as this runtime's hooks module; a missing file means no hooks."""
        module = load_module(path, package)
        if module is not None:
            self._owned.add(module.__name__)
        self.use(module)

    def use(self, module: ModuleType | None) -> None:
        """Makes `module` (or None) the hooks module; its on_event (when defined) becomes an event sink, replacing the
        previous one."""
        previous = self.module
        self.module = module
        prev_name = getattr(previous, "__name__", None)
        if previous is not None and previous is not module and isinstance(prev_name, str) and prev_name in self._owned:
            self._owned.discard(prev_name)
            sys.modules.pop(prev_name, None)
        if self._remove_sink is not None:
            self._remove_sink()
            self._remove_sink = None
        if module is not None and getattr(module, "on_event", None) is not None:
            self._remove_sink = self._rt.events.add_user_sink(module.on_event)

    def close(self) -> None:
        """Removes dynamically loaded hook modules from `sys.modules` so runtimes do not leak entries."""
        if self._remove_sink is not None:
            self._remove_sink()
            self._remove_sink = None
        for name in list(self._owned):
            sys.modules.pop(name, None)
        self._owned.clear()

    def get(self, name: str, default: Any = None) -> Any:
        """A hook function or table by name, `default` when the hooks module does not define it."""
        return getattr(self.module, name, default) if self.module is not None else default

    def inner_steps(self) -> bool:
        """Whether hooks.py opts in to see the steps of a frame (`INNER_STEPS = True`)."""
        return bool(self.get("INNER_STEPS", False))

    async def call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Calls a hook (awaiting it when it is async) and returns its result; None when it is not defined. A hook that
        raises is logged and treated as returning None, except before_tool / before_llm, whose errors propagate."""
        hook = self.get(name)
        if hook is None:
            return None
        try:
            if context.is_async(hook):
                return await hook(*args, **kwargs)
            ctx = contextvars.copy_context()
            rt = self._rt
            rt.clock.busy += 1  # the virtual clock does not jump while a hook works in its thread
            try:
                lock = self._locks.setdefault(name, threading.Lock())

                def one_at_a_time() -> Any:
                    with lock:
                        return ctx.run(hook, *args, **kwargs)

                result = await asyncio.get_running_loop().run_in_executor(rt.hook_executor, one_at_a_time)
            finally:
                rt.clock.busy -= 1
            if inspect.isawaitable(result):
                result = await result
            return result
        except Exception:
            if name in _STRICT:
                raise
            log.exception("hook %s failed", name)
            return None
