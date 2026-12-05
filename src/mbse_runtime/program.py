# SPDX-License-Identifier: Apache-2.0
"""What a package hands the runtime (`Manifest`), and how the runtime runs it (`run`).

A generated package describes its program as data: its activities, how each one starts (a run at startup, the triggers
`Every`, `After`, `Webhook`, `OnSignal`, `FileChanged`, `ResourceChanged`), the model's LLM and MCP tables, its hooks
file, and what a live run's ⚡ Fire answers. Importing the package runs nothing; `cli.main(manifest)` (or
`Runtime.run_program`) builds one `ActivityRunner` per activity, wires the triggers, starts the webhook server when a
webhook trigger needs it, and returns every selected activity's final state.

Live runs (an IDE attached, `RuntimeConfig.events_live`): ⚡ Fire on a timer runs once more, on an event trigger
queues the payload, on a signal trigger or wait sends the signal, on an asker answers its oldest question. The IDE's
`fire` command looks the node up in `rt.fire` (`ide.command`).
"""

from __future__ import annotations

import asyncio
import contextlib
import glob
import inspect
import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mbse_runtime import mcp, offline
from mbse_runtime.graph import Activity
from mbse_runtime.runner import (
    ActivityRunner,
    after,
    every,
    fire_approval,
    fire_signal,
    fire_timer,
    on_event,
    supervise,
)

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.program")


# --- triggers ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Every:
    """A time trigger: a run now, then one every `seconds` model seconds. `payload_key` gets the tick number."""

    seconds: float
    payload_key: str | None = None
    entry: tuple[str, ...] | None = None  # the trigger's own start nodes; None = the activity's
    id: str = ""  # the model's node id (live events, ⚡ Fire)
    label: str = ""  # what the model calls it ("Proactive check: every 30 min")


@dataclass(frozen=True)
class After:
    """A time trigger: one run after `seconds` model seconds."""

    seconds: float
    payload_key: str | None = None
    entry: tuple[str, ...] | None = None
    id: str = ""
    label: str = ""


@dataclass(frozen=True)
class Webhook:
    """An event trigger: a run per POST to `path` on the runtime's webhook server (its body is the payload).
    skip: events that arrive during a run are dropped (else they queue)."""

    path: str
    payload_key: str | None = None
    entry: tuple[str, ...] | None = None
    skip: bool = False
    id: str = ""
    label: str = ""


@dataclass(frozen=True)
class OnSignal:
    """An event trigger: a run per Send Signal of `signal` (its payload)."""

    signal: str
    payload_key: str | None = None
    entry: tuple[str, ...] | None = None
    skip: bool = False
    id: str = ""
    label: str = ""


@dataclass(frozen=True)
class FileChanged:
    """An event trigger: a run whenever files matching `pattern` (a path or glob) are added, changed or removed (the
    payload: their paths, comma-separated)."""

    pattern: str
    payload_key: str | None = None
    entry: tuple[str, ...] | None = None
    skip: bool = False
    id: str = ""
    label: str = ""


@dataclass(frozen=True)
class ResourceChanged:
    """An event trigger: a run whenever a resource's contents change (the payload: the new contents). With `server`,
    an MCP server's resource (subscribed when the server supports it, else polled); without, `read(state)` - the
    package's own resource function on the activity's state - is polled."""

    uri: str
    server: str | None = None
    read: Callable[[Mapping[str, Any]], Any] | None = None
    payload_key: str | None = None
    entry: tuple[str, ...] | None = None
    skip: bool = False
    id: str = ""
    label: str = ""


Trigger = Every | After | Webhook | OnSignal | FileChanged | ResourceChanged


# --- the manifest -----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ActivityPlan:
    """One activity of the program.

    module: its short name on the command line (`python -m <pkg> <module>`); "" = its name only.
    start: True = one run at startup (an activity without triggers); a tuple = a run at startup from these nodes (an
        initial node besides the triggers); False = none (only triggers, or only called by other activities).
    """

    name: str
    activity: Activity | Callable[[], Activity]
    module: str = ""
    start: bool | tuple[str, ...] = False
    triggers: tuple[Trigger, ...] = ()

    def description(self) -> Activity:
        return self.activity if isinstance(self.activity, Activity) else self.activity()


@dataclass(frozen=True)
class Manifest:
    """A program as the package describes it.

    name: the package's name (`python -m <name>`); "" for the single-file export.
    root: the folder that holds its pyproject.toml and mbse.toml.
    hooks / package: the path of its hooks.py and the package it belongs to.
    llm: the model's LLM tables (`LlmLayer.configure`'s arguments); None = no agents.
    mcp: the model's MCP servers (`McpManager.configure`).
    breakpoints: node names a live run pauses before.
    askers: node ids whose questions a live run answers with ⚡ Fire (approval steps, agents whose tools ask).
    signal_waits: node id of a signal wait -> its signal (⚡ Fire sends it).
    before: functions run before the first run (static block requirements, local SSE servers).
    offline: the path of its offline.json: the model's dry-run answers (`offline.OfflineData`); None = none.
    plain: the program is one unannounced run of its only activity (no trigger, wait or second activity).
    single: print the only activity's state alone (default: when there is one result).
    requirement_line: print "Requirements: ..." at the end (default: when any was checked).
    """

    name: str
    activities: tuple[ActivityPlan, ...]
    root: str | None = None
    hooks: str | None = None
    package: str | None = None
    llm: Mapping[str, Any] | None = None
    mcp: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    breakpoints: tuple[str, ...] = ()
    askers: tuple[str, ...] = ()
    signal_waits: Mapping[str, str] = field(default_factory=dict)
    before: tuple[Callable[[], Any], ...] = ()
    offline: str | None = None
    plain: bool = False
    single: bool | None = None
    requirement_line: bool | None = None

    def modules(self) -> dict[str, str]:
        """module -> activity name, for the command line."""
        return {(plan.module or plan.name): plan.name for plan in self.activities}


# --- running it -------------------------------------------------------------------------------------------------


def _files(pattern: str) -> dict[str, tuple[int, int]]:
    found = {}
    for path in glob.glob(pattern, recursive=True):
        try:
            if os.path.isfile(path):
                stat = os.stat(path)
                found[path] = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            pass
    return found


async def watch_files(rt: Runtime, pattern: str, queue: asyncio.Queue[Any]) -> None:
    """File trigger: polls the path / glob and queues the paths that were added, changed or removed."""
    seen = _files(pattern)  # at once: what changes from here on is a change
    logging.getLogger("mbse_runtime.model").warning(f"[files] watching {pattern}")
    while True:
        await asyncio.sleep(max(rt.clock.scaled(1.0), 0.05))
        now = await asyncio.to_thread(_files, pattern)
        changed = sorted(path for path in now.keys() | seen.keys() if now.get(path) != seen.get(path))
        seen = now
        if changed:
            queue.put_nowait(", ".join(changed))


def _resource_job(rt: Runtime, runner: ActivityRunner, trigger: ResourceChanged, queue: asyncio.Queue[Any]) -> Any:
    if trigger.server is not None:
        server = trigger.server

        async def read_server() -> str:
            return await mcp.mcp_read_resource(server, trigger.uri)

        return mcp.subscribe_resource(rt, server, trigger.uri, read_server, queue)
    read = trigger.read
    if read is None:
        raise ValueError(f"resource trigger {trigger.label or trigger.uri}: neither a server nor a read function")

    def read_own() -> Any:
        return read(runner.state)

    return mcp.watch_resource(rt.clock, trigger.uri, read_own, queue)


def _jobs(
    rt: Runtime, plan: ActivityPlan, runner: ActivityRunner, alone: bool = False, listening: bool = False, first: str | None = None
) -> list[Any]:
    """The coroutines that drive one activity: its startup run and one per trigger. Also fills the live ⚡ Fire table.
    `alone` (`RuntimeConfig.alone`: the IDE's dry run of the diagram on screen): one without triggers runs once, even
    when it is otherwise only called. `listening`: another activity of such a run: only its signal triggers, so that a
    Send Signal of the activity on screen starts the listener's own run, as in the program (no start run, no timer).
    `first`: the trigger fired before the program ran (`Runtime.fire_first`): its job goes first, so its run is run 1."""
    jobs: list[Any] = []
    lead: list[Any] = []
    live = rt.events.live
    start = False if listening else True if alone and plan.start is False and not plan.triggers else plan.start
    if start is True:
        jobs.append(runner.run())
    elif start:
        jobs.append(runner.run(None, tuple(start)))
    for trigger in plan.triggers:
        if listening and not isinstance(trigger, OnSignal):
            continue
        if isinstance(trigger, (Every, After)):
            helper = every if isinstance(trigger, Every) else after
            jobs.append(helper(runner, trigger.seconds, trigger.payload_key, trigger.entry, trigger.id))
            if live and trigger.id:
                rt.fire[trigger.id] = fire_timer(runner, trigger.payload_key, trigger.entry, trigger.id)
            continue
        if isinstance(trigger, OnSignal):
            queue = rt.signals.listen(trigger.signal, trigger=True)
            if live and trigger.id:
                rt.fire[trigger.id] = fire_signal(rt, trigger.signal)
        else:
            queue = asyncio.Queue()
            if isinstance(trigger, Webhook):
                rt.webhooks.register(trigger.path, queue)
            elif isinstance(trigger, FileChanged):
                jobs.append(watch_files(rt, trigger.pattern, queue))
            else:
                jobs.append(_resource_job(rt, runner, trigger, queue))
            if live and trigger.id:
                rt.fire[trigger.id] = queue.put_nowait
        (lead if first is not None and trigger.id == first else jobs).append(
            on_event(runner, queue, trigger.payload_key, trigger.entry, trigger.skip, trigger.id)
        )
    return lead + jobs


def prepare(rt: Runtime, manifest: Manifest) -> None:
    """Hands the model's tables and its offline answers to the runtime and loads the hooks (`Runtime.load`); runs
    nothing. Scripted (MBSE_CODE=scripted) the hooks are user code too: they are not loaded, and the package's user
    modules are never imported (`ir.load(scripted=True)` does not)."""
    if manifest.llm is not None:
        rt.llm.configure(**dict(manifest.llm))
    if manifest.mcp:
        rt.mcp.configure(manifest.mcp)
    rt.offline.configure(offline.OfflineData.read(manifest.offline))
    if rt.offline.scripted:
        return
    if manifest.hooks:
        rt.hooks.load_file(manifest.hooks, manifest.package)


async def run(rt: Runtime, manifest: Manifest) -> dict[str, dict[str, Any]]:
    """Runs the program on `rt` (which must be active: `Runtime.run_program` sees to it): triggered activities on
    their triggers, the others once. Returns each selected activity's final state."""
    prepare(rt, manifest)
    for function in manifest.before:
        result = function()
        if inspect.isawaitable(result):
            await result
    if manifest.plain and manifest.activities:  # a model without steps has no activity: nothing runs
        plan = manifest.activities[0]
        runner = ActivityRunner(
            rt, plan.name, plan.description(), breakpoints=(*manifest.breakpoints, *rt.config.breakpoints), announce=False
        )
        rt.wired = True
        await runner.run()
        return {plan.name: runner.state}

    selected = rt.config.selected_activity
    runners: list[tuple[ActivityPlan, ActivityRunner]] = []
    started = []
    for plan in manifest.activities:
        runner = ActivityRunner(rt, plan.name, plan.description(), breakpoints=(*manifest.breakpoints, *rt.config.breakpoints))
        runners.append((plan, runner))
        listening = False
        if selected is not None and selected != plan.name:
            if not rt.config.alone:
                continue  # not wired at all: no webhook route, no ⚡ Fire entry for an activity that does not run
            listening = True  # the diagram on screen runs alone; the others only hear its signals
        first = rt.fire_first[0] if rt.fire_first is not None else None
        jobs = _jobs(rt, plan, runner, alone=rt.config.alone and selected == plan.name, listening=listening, first=first)
        if jobs:
            if first is not None and any(trigger.id == first for trigger in plan.triggers):
                started.insert(0, supervise(runner, jobs))  # the fired trigger's activity starts first
            else:
                started.append(supervise(runner, jobs))
    if rt.events.live:
        for node, signal in manifest.signal_waits.items():
            rt.fire[node] = fire_signal(rt, signal)
        for node in manifest.askers:
            rt.fire[node] = fire_approval(rt, node)
    if rt.fire_first is not None:  # ⚡ Fire before the program ran: its event is waiting when the jobs start
        node, payload = rt.fire_first
        handler = rt.fire.get(node)
        try:
            if handler is None:
                raise LookupError(f"{node} cannot be fired")
            handler(payload)
        except LookupError as error:  # e.g. a question that is not asked yet: said, and the program runs on
            rt.events.emit("log", run_path="", level="warning", message=str(error.args[0]) if error.args else str(error))
    server = asyncio.ensure_future(rt.webhooks.serve()) if rt.webhooks.paths() else None
    rt.wired = True
    try:
        await asyncio.gather(*started)
    finally:
        if server is not None:
            server.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await server
    return {plan.name: runner.state for plan, runner in runners if selected is None or selected == plan.name}


__all__ = [
    "ActivityPlan",
    "After",
    "Every",
    "FileChanged",
    "Manifest",
    "OnSignal",
    "ResourceChanged",
    "Trigger",
    "Webhook",
    "prepare",
    "run",
    "watch_files",
]
