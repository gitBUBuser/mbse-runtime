# SPDX-License-Identifier: Apache-2.0
"""The warm process: `python -m mbse_runtime --ide HOST:PORT` connects to the IDE before there
is anything to run, and runs the package that a `load` command names. Run starts in well under a second.

Until `load` arrives it has imported only the runtime itself and connected: no package, no mbse.toml, no LiteLLM, no
frozen heap. Then:

    load {package, path, mode, environ, stepping, breakpoints, pace, activity, fire}

- `path`: the folder that holds the package (it goes first on `sys.path` and becomes the working directory);
- `mode`: "dry" (the IDE's dry run: user code scripted, the virtual clock, offline LLM and MCP unless `environ`
  says otherwise) or "live";
- `environ`: the environment the program sees (MBSE_* settings and, for a live run, provider keys), over the process's
  own;
- `stepping`: hold the first step (the dry run's Step); `breakpoints`: node ids, besides the manifest's;
- `pace`: seconds before each step (Play's speed); `activity`: run only this activity, once at the start even when it
  is only called (the diagram on screen), as `RuntimeConfig.alone`; `fire`: `{node, payload}`, ⚡ Fire pressed before the
  program ran: that trigger's run is the first, before any timer ticks.

The reply `{}` comes at once; the program runs on the same channel, and `finished {code, states, message}` is its last
event (`code`: the exit code `python -m <package>` would have, `states`: each activity's end state, or null). Then the
process exits with that code, so that the next run starts in a fresh process and no user code carries over. LiteLLM
is imported, and the heap frozen, only for a live run with agents.

`--reuse` (tests only): after `finished` the process waits for the next `load`, with the package's modules forgotten
and a new runtime each time, so a test suite runs many programs in one process.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import traceback
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from mbse_runtime import ide
from mbse_runtime.clock import POLL
from mbse_runtime.config import CLI_WEBHOOK_PORT, RuntimeConfig
from mbse_runtime.errors import BudgetExceeded, Stopped
from mbse_runtime.ide import INVALID_PARAMS, NOT_LOADED, IdeConnection, RpcError
from mbse_runtime.runtime import Runtime


def _forget(package: str) -> None:
    """Drops a package and its modules from `sys.modules`, so the next `load` reads them anew."""
    for name in [name for name in sys.modules if name == package or name.startswith(package + ".")]:
        del sys.modules[name]


@dataclass(frozen=True)
class Load:
    """What a `load` command asks for."""

    package: str
    path: str
    mode: str = "live"
    environ: Mapping[str, str] = field(default_factory=dict)
    stepping: bool = False
    breakpoints: tuple[str, ...] = ()
    pace: float = 0.0
    activity: str | None = None
    fire: tuple[str, Any] | None = None

    @classmethod
    def of(cls, params: Any) -> Load:
        if not isinstance(params, dict):
            raise RpcError(INVALID_PARAMS, "params: an object is required")
        package, path, mode = params.get("package"), params.get("path"), params.get("mode", "live")
        if not isinstance(package, str) or not package.isidentifier():
            raise RpcError(INVALID_PARAMS, "package: a package name is required")
        if not isinstance(path, str) or not os.path.isdir(path):
            raise RpcError(INVALID_PARAMS, "path: the folder that holds the package is required")
        if mode not in ("dry", "live"):
            raise RpcError(INVALID_PARAMS, "mode: 'dry' or 'live'")
        environ = params.get("environ") or {}
        if not isinstance(environ, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in environ.items()):
            raise RpcError(INVALID_PARAMS, "environ: an object of strings is required")
        breakpoints = params.get("breakpoints") or []
        if not isinstance(breakpoints, list) or not all(isinstance(node, str) for node in breakpoints):
            raise RpcError(INVALID_PARAMS, "breakpoints: a list of node ids is required")
        pace = params.get("pace", 0)
        if isinstance(pace, bool) or not isinstance(pace, (int, float)) or pace < 0:
            raise RpcError(INVALID_PARAMS, "pace: seconds (0 or more) are required")
        activity = params.get("activity")
        if activity is not None and (not isinstance(activity, str) or not activity):
            raise RpcError(INVALID_PARAMS, "activity: an activity's name is required")
        fire = params.get("fire")
        if fire is not None and (not isinstance(fire, dict) or not isinstance(fire.get("node"), str) or not fire["node"]):
            raise RpcError(INVALID_PARAMS, "fire: {node, payload} is required")
        return cls(
            package,
            path,
            mode,
            dict(environ),
            bool(params.get("stepping", False)),
            tuple(breakpoints),
            float(pace),
            activity,
            (fire["node"], fire.get("payload")) if fire is not None else None,
        )


class WarmHost:
    """The commands of the warm process: `load` and `stop` before a program, the program's own while it runs."""

    def __init__(self, address: str, environ: Mapping[str, str], reuse: bool) -> None:
        self.address = address
        self.environ = dict(environ)
        self.reuse = reuse
        self.loads: asyncio.Queue[Load] = asyncio.Queue()
        self.closed = asyncio.Event()  # `stop` before a program, or the IDE went away
        self.rt: Runtime | None = None
        self.loading = 0  # loads asked for whose program is not running yet
        # `finished` is out and the program is being cleared away: the IDE may already send the next `load` (it is
        # queued), and the program's own commands are over
        self.ending = False

    @property
    def running(self) -> Runtime | None:
        """The runtime of the program that runs now (None: none, or one that has finished)."""
        return self.rt if self.rt is not None and not self.ending else None

    def command(self, method: str, params: Any) -> Any:
        running = self.running
        if method == "load":
            if running is not None or self.loading:
                raise RpcError(NOT_LOADED, "a program is running: load one when it has finished")
            self.loads.put_nowait(Load.of(params))
            self.loading += 1
            return {}
        if running is not None and running.wired:
            return ide.command(running, method, params)
        if self.loading or running is not None:
            return self._when_wired(method, params)  # it is being imported: the command waits for it
        if method == "stop":
            if not self.ending:  # a stop sent as the program finished has nothing left to stop: the process stays
                self.closed.set()
            return {}
        raise RpcError(NOT_LOADED, f"{method}: no program is loaded")

    async def _when_wired(self, method: str, params: Any) -> Any:
        while (running := self.running) is None or not running.wired:
            if not self.loading and running is None:
                raise RpcError(NOT_LOADED, f"{method}: the program has ended")
            await asyncio.sleep(POLL)
        return ide.command(running, method, params)

    def lost(self) -> None:
        if self.rt is not None:
            self.rt.stop("disconnected")
        self.closed.set()

    async def next_load(self) -> Load | None:
        """The next `load`, or None when the IDE said stop or went away first."""
        getting = asyncio.ensure_future(self.loads.get())
        closing = asyncio.ensure_future(self.closed.wait())
        try:
            await asyncio.wait({getting, closing}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (getting, closing):
                task.cancel()
        if getting.done() and not getting.cancelled():
            return getting.result()
        return None

    async def run(self, load: Load, connection: IdeConnection) -> int:
        """Runs one loaded program on a runtime of its own; returns its exit code."""
        environ = {**self.environ, **load.environ}
        if not self.reuse:  # one program per process: what it is given is its environment (provider keys for LiteLLM)
            os.environ.update({name: value for name, value in load.environ.items() if not name.startswith("MBSE_")})
        dry = load.mode == "dry"
        cwd = os.getcwd()
        sys.path.insert(0, load.path)
        os.chdir(load.path)
        rt: Runtime | None = None
        try:
            try:
                from mbse_runtime.ir.load import load as ir_load  # the schema check is imported with the first program

                manifest = ir_load(load.package, scripted=dry)
            except Exception as error:  # reported as the program's end (never swallow CancelledError)
                self.loading -= 1
                rt = Runtime(self._config(environ, dry, None))
                remove = rt.events.add_wire(connection)
                traceback.print_exc()
                sys.stdout.flush()
                sys.stderr.flush()
                self.ending = True
                rt.events.emit("finished", run_path="", code=1, states=None, message=f"{type(error).__name__}: {error}")
                remove()
                return 1
            rt = Runtime(self._config(environ, dry, manifest.root, load.activity))
            rt.debug.stepping = load.stepping
            rt.debug.pace = load.pace
            rt.fire_first = load.fire
            if load.breakpoints:
                rt.debug.set_breakpoints({*rt.debug.breakpoints, *load.breakpoints})
            if not dry and not self.reuse and rt.config.llm_mode == "live" and manifest.llm is not None:
                from mbse_runtime.llm import litellm_client

                await litellm_client.preload_async()  # imported in a thread: the loop goes on
            remove = rt.events.add_wire(connection)
            self.rt = rt
            connection.rt = rt
            self.loading -= 1
            try:
                running = asyncio.ensure_future(rt.run_program(manifest, connection=connection))
                if load.stepping or dry:
                    asyncio.get_running_loop().call_soon(rt.debug.expect_stop)  # held at the first step, or idle
                code, states, message = await outcome(rt, manifest, running, printed=not dry)
                sys.stdout.flush()
                sys.stderr.flush()
                self.ending = True  # from here on the next `load` is taken (and waits for the clearing away below)
                rt.events.emit("finished", run_path="", code=code, states=states, message=message)
            finally:
                self.rt = None
                connection.rt = None
                remove()
            return code
        finally:
            _forget(load.package)  # the package's modules (user code a live run imported) must not outlive the program
            if load.path in sys.path:
                sys.path.remove(load.path)
            os.chdir(cwd)
            if rt is not None:
                rt.approvals.close()
            self.ending = False

    def _config(self, environ: Mapping[str, str], dry: bool, root: str | None, activity: str | None = None) -> RuntimeConfig:
        return RuntimeConfig(
            environ=environ,
            package_root=root,
            activity=activity,
            alone=activity is not None,
            ide=self.address,  # the channel is this process's: the program is told an IDE is attached
            default_webhook_port=0 if self.reuse else CLI_WEBHOOK_PORT,
            code="scripted" if dry else None,
            clock="virtual" if dry else None,
        )


async def outcome(rt: Runtime, manifest: Any, running: Any, printed: bool = True) -> tuple[int, dict[str, Any] | None, str]:
    """Awaits a program and says how it ended, as `cli.run` does: (exit code, end states or None, a line for the IDE).
    The end states go to stdout as JSON, the requirements line to stderr, as from `python -m <package>`; not `printed`
    (the IDE's dry run), the end states are only in `finished`: the IDE shows them, and stdout would reach its Run Log
    in among the events."""
    from mbse_runtime.cli import missing_key_line

    try:
        results = await running
    except (Stopped, KeyboardInterrupt):
        print("Stopped.", file=sys.stderr)
        return 0, None, "Stopped."
    except BudgetExceeded as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 3, None, f"Stopped: {error}"
    except Exception as error:
        line = missing_key_line(error)
        if line is None:
            traceback.print_exc()
            line = f"{type(error).__name__}: {error}"
        else:
            print(line, file=sys.stderr)
        return 1, None, line
    single = manifest.single if manifest.single is not None else len(results) == 1
    if printed:
        print(json.dumps(next(iter(results.values())) if single else results, indent=2, default=str), flush=True)
    requirement_line = manifest.requirement_line if manifest.requirement_line is not None else bool(rt.requirements.results)
    if requirement_line:
        print(rt.requirements.results_line(), file=sys.stderr)
    return (3 if rt.stopped_runs else 0), json.loads(json.dumps(results, default=str)), ""


async def serve(address: str, token: str, environ: Mapping[str, str], *, reuse: bool = False) -> int:
    """Connects, then runs each program a `load` names (one, unless `reuse`); returns the last one's exit code."""
    host = WarmHost(address, environ, reuse)
    connection = await IdeConnection.open(None, address, token, capabilities={**ide.CAPABILITIES, "load": True, "reuse": reuse})
    connection.commands = host.command
    connection.lost = host.lost
    code = 0
    try:
        while True:
            load = await host.next_load()
            if load is None:
                return code
            code = await host.run(load, connection)
            if not reuse:
                return code
    finally:
        await connection.close()


def main(address: str, *, reuse: bool = False) -> None:
    """`python -m mbse_runtime --ide HOST:PORT [--reuse]`: the token comes in MBSE_IDE_TOKEN."""
    environ = dict(os.environ)
    token = environ.get("MBSE_IDE_TOKEN", "")
    try:
        code = asyncio.run(serve(address, token, environ, reuse=reuse))
    except ide.IdeError as error:
        print(f"IDE channel: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        raise SystemExit(0) from None
    raise SystemExit(code)


__all__ = ["Load", "WarmHost", "main", "outcome", "serve"]
