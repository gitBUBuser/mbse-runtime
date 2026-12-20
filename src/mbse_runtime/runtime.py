# SPDX-License-Identifier: Apache-2.0
"""The runtime container: one `Runtime` owns everything a program's runs share.

    rt = Runtime(RuntimeConfig(...))
    states = await rt.run_program(manifest)      # or cli.main(manifest) from `python -m <pkg>`

What it owns: the configuration and settings, the event bus, the hooks, the clock, the LLM layer (tables, client,
budgets), the approval broker, the webhook server, the MCP servers, the signal bus, the requirement results, the
activity runners, the live `fire` handler table, the runs a budget stopped and the offline answers, the state store (state that
outlives one run: `store`) and two thread pools: the step executor, where the user's sync steps and tools run, and the
hook executor, for sync hooks and user event sinks (`step_executor`, `hook_executor`: created on first use, shut down by
`close`). Nothing of it is module-level, so two
runtimes in one process never share state.

Infrastructure is handed its runtime (`ActivityRunner(rt, ...)`, `scheduler.run_activity(rt, ...)`); only the thin
helpers step code calls find it through `context.CURRENT`, which `activate` sets.

Stopping: `run_program` runs the program as one root task. `stop(reason)` cancels it - the IDE's `stop` command, a
lost IDE connection, SIGINT / SIGTERM / SIGBREAK from a terminal (`cli`) - so every `finally` runs, each run's MCP
servers are closed, the `stopped` event goes out and `run_program` raises `Stopped`.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Awaitable, Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from mbse_runtime import compose, context, ide, program, typecheck
from mbse_runtime.approvals.broker import ApprovalBroker
from mbse_runtime.clock import Clock
from mbse_runtime.config import DEFAULT_HOOK_WORKERS, RuntimeConfig, default_step_workers
from mbse_runtime.debug import DebugController
from mbse_runtime.errors import Stopped
from mbse_runtime.events import EventBus
from mbse_runtime.hooks import Hooks
from mbse_runtime.llm.config import LlmLayer
from mbse_runtime.mcp import McpManager
from mbse_runtime.offline import Offline
from mbse_runtime.requirements import Requirements
from mbse_runtime.runner import SignalBus
from mbse_runtime.settings import Settings
from mbse_runtime.store import MemoryStore, StateStore
from mbse_runtime.webhooks import WebhookServer

if TYPE_CHECKING:
    from mbse_runtime.program import Manifest
    from mbse_runtime.runner import ActivityRunner

log = logging.getLogger("mbse_runtime.runner")

USER_SINK_FLUSH = 2.0  # seconds a program's end waits for user event sinks to catch up


class Runtime:
    """Everything one program's runs share (see the module docstring)."""

    def __init__(self, config: RuntimeConfig | None = None, *, store: StateStore | None = None) -> None:
        """store: where the state that outlives one run is kept (see `store`); None = in memory."""
        self.config = config or RuntimeConfig()
        self.settings = Settings(self.config)
        self.store: StateStore = store if store is not None else MemoryStore()
        self._step_executor: ThreadPoolExecutor | None = None
        self._hook_executor: ThreadPoolExecutor | None = None
        self.events = EventBus(self)
        self.hooks = Hooks(self)
        self.clock = Clock(self)
        self.llm = LlmLayer(self)
        self.approvals = ApprovalBroker(self)
        self.webhooks = WebhookServer(self)
        self.mcp = McpManager(self)
        self.offline = Offline(self)
        self.debug = DebugController(self)
        self.signals = SignalBus(self)
        self.requirements = Requirements(self)
        from mbse_runtime.handlers import HandlerRegistry  # the handler modules import the runtime's helpers: not at import time

        self.handlers = HandlerRegistry()  # the node kinds this runtime's programs are built from (`ir.load(handlers=rt.handlers)`)
        self.runners: list[ActivityRunner] = []
        self.fire: dict[str, Callable[[Any], Any]] = {}  # node id -> `fire` command handler (live runs)
        self.fire_first: tuple[str, Any] | None = None  # (node id, payload): initial `fire` before startup (`load` fire)
        self.stopped_runs: list[str] = []  # "<activity>#<n>: <message>" of every run a per-run budget stopped
        self.ide: ide.IdeConnection | None = None  # the IDE channel while a program runs with --ide
        self.wired = False  # the program's triggers, `fire` table and webhooks are set up (`program.run`)
        self.stop_reason: str | None = None  # why the program was stopped: "stop", "signal" or "disconnected"
        self._program: asyncio.Task[Any] | None = None
        self._tasks: set[asyncio.Future[Any]] = set()  # runs started on the side (`fire` on a timer): cancelled at the end
        self._listed: set[int] = set()  # ids of the runners whose first run listed the overrides (self.runners keeps them)
        self._printed: set[str] = set()  # override lines already on stderr: each once
        self.gated_code: dict[
            tuple[str, str, tuple[str, ...], str], str
        ] = {}  # patched code cache scoped to this runtime (node, source, pins, examples)
        self.patch_attempts: dict[str, int] = {}  # uncached patch gate attempts per node id or step name
        self.patch_versions: dict[
            tuple[str, str, tuple[str, ...], str], int
        ] = {}  # accepted patch number per (node, source, pins, examples)

    @property
    def step_executor(self) -> ThreadPoolExecutor:
        """The threads the user's sync steps and sync `@tool`s run on (`mbse-step`), so that they can never starve the
        default executor asyncio and the runtime's own helpers use. Size: limits.step_workers."""
        if self._step_executor is None:
            self._step_executor = ThreadPoolExecutor(
                self._workers("limits.step_workers", "MBSE_STEP_WORKERS", default_step_workers()), thread_name_prefix="mbse-step"
            )
        return self._step_executor

    @property
    def hook_executor(self) -> ThreadPoolExecutor:
        """The threads sync hooks and user event sinks run on (`mbse-hook`). Size: limits.hook_workers."""
        if self._hook_executor is None:
            self._hook_executor = ThreadPoolExecutor(
                self._workers("limits.hook_workers", "MBSE_HOOK_WORKERS", DEFAULT_HOOK_WORKERS), thread_name_prefix="mbse-hook"
            )
        return self._hook_executor

    def _workers(self, name: str, env: str, default: int) -> int:
        try:
            return max(1, int(self.settings.setting(name, env=env, model=default, parse=int)))
        except (ValueError, TypeError) as error:  # a bad value is reported here; the default stands
            log.warning("%s ignored: %s", name, error)
            return default

    def close(self) -> None:
        """Shuts executors, hooks, virtual clock and debug watch tasks down cleanly.
        The runtime may be used again afterwards: the executors are created anew on first use."""
        self.clock.close()
        self.debug.close()
        self.hooks.close()
        for executor in (self._step_executor, self._hook_executor):
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
        self._step_executor = None
        self._hook_executor = None

    @contextmanager
    def activate(self) -> Generator[Runtime, None, None]:
        """Makes this the runtime of the code that runs inside (tasks started there inherit it)."""
        token = context.CURRENT.set(self)
        try:
            yield self
        finally:
            context.CURRENT.reset(token)

    def load(self, manifest: Manifest) -> None:
        """Hands the runtime a package's tables and hooks without running anything: for code that embeds a package and
        calls its activities or steps itself, inside `activate()`."""
        program.prepare(self, manifest)

    async def run_program(self, manifest: Manifest, *, connection: ide.IdeConnection | None = None) -> dict[str, dict[str, Any]]:
        """Runs a package's program (see `program.run`) and returns each selected activity's final state. With an
        events file or an IDE configured, they are attached first; `connection`: the warm process's channel, already
        open and wired (`warm`). Raises `Stopped` after `stop`, `ide.IdeError` when the IDE cannot be reached."""
        with self.activate():
            async with ide.attached(self, connection) as connection:
                self.ide = connection
                task = asyncio.ensure_future(program.run(self, manifest))
                self._program = task
                if self.stop_reason is not None:
                    task.cancel()
                try:
                    return await task
                except asyncio.CancelledError:
                    if self.stop_reason is None or not task.cancelled():
                        raise
                    raise Stopped(self.stop_reason) from None
                finally:
                    self._program = None
                    await self._cancel_side_tasks()
                    await self.webhooks.stop()
                    await self.mcp.stop_local_servers()
                    self.approvals.close()
                    await self.approvals.flush_audit()
                    if self.stop_reason is not None:
                        self.events.emit("stopped", run_path="", reason=self.stop_reason)
                    await self.events.flush(USER_SINK_FLUSH)  # user sinks see the last events, bounded
                    await self.clock.aclose()
                    await self.debug.aclose()
                    self.close()
                    self.ide = None

    def stop(self, reason: str) -> None:
        """Stops the program `run_program` runs (on the event loop thread; once - later calls change nothing)."""
        if self.stop_reason is not None:
            return
        self.stop_reason = reason
        log.info("stopping: %s", reason)
        if self._program is not None:
            self._program.cancel()

    def spawn(self, work: Awaitable[Any]) -> asyncio.Future[Any]:
        """Starts work on the side of the program (e.g. a run added by `fire`); cancelled when the program ends or stops."""
        task = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _cancel_side_tasks(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def read_settings(self) -> None:
        """Reads every setting a run may use, so that their overrides are known when the first run starts and not only
        at first use: the models, the budgets and limits, the approvals."""
        self.llm.read_settings()
        self.llm.budget.read_settings()
        self.approvals.read_settings()
        compose.map_concurrency(self)
        typecheck.call_type_mode(self)
        self._workers("limits.step_workers", "MBSE_STEP_WORKERS", default_step_workers())
        self._workers("limits.hook_workers", "MBSE_HOOK_WORKERS", DEFAULT_HOOK_WORKERS)

    def list_overrides(self, runner: ActivityRunner) -> None:
        """When a runner's first run starts: the settings in force that differ from the model, as the `overrides`
        event, logged at INFO, and - offline, where no IDE shows the event - printed once each as `[settings] <line>`."""
        if id(runner) in self._listed:
            return
        try:
            self.read_settings()
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
        ) as error:  # a bad value is reported where it is used; it must not stop the run start
            log.warning("reading settings: %s", error)
        self._listed.add(id(runner))
        lines = self.settings.overrides()
        for line in lines:
            log.info("%s", line)
            if not self.events.live and line not in self._printed:
                self._printed.add(line)
                sys.stderr.write(f"[settings] {line}\n")
        if lines:
            self.events.emit("overrides", lines=lines)
