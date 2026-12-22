# SPDX-License-Identifier: Apache-2.0
"""MCP servers through the official `mcp` SDK: tools for agents, resource reads, prompts and direct tool calls.

Each runtime has its own `McpManager` (`Runtime.mcp`): the servers the description names (`Manifest.mcp`, with
mbse.toml's overrides). The module functions are the thin helpers generated steps call; they find it through the running
step's runtime.

Offline stubs and gating: one switch, MBSE_MCP=live, decides whether any MCP I/O reaches the servers: Read Resource,
Call Tool, Get Prompt and the tools a model is offered (`load_mcp_tools`: an agent's, a `list_tools` step's). Otherwise
they answer from the server's modelled primitives' dry-run answers (`offline.json`), else with the strings the dry run
returns, and a model offline gets the server's modelled tools as stubs that answer the same way. MBSE_LLM=live
chooses real models only; a live model run without MBSE_MCP=live logs one warning that the tools are stubs.

Sessions: inside a run there is one session per server per top-level run (nested calls and maps share it), opened on
first use and closed when the run ends, failed runs included. Outside a run every call opens, uses and closes its own.
The SDK's stdio / HTTP clients and `ClientSession` are anyio context managers whose cancel scopes must be exited by
the task that entered them, but nodes run in many tasks and the run ends in yet another. So each server has an
*owner task* that enters the contexts, initializes, signals ready, waits for the close event and exits the contexts
itself; callers just use the session object from any task. A lock per server makes parallel first use open one session.

Caching: tool listings are cached per run (a server's tools do not change within a run). Resource reads are NOT cached:
a resource such as MEMORY.md can legitimately change between two reads of one run (an earlier step wrote it).

Stateful servers: there is one session per run, so a server
keeps its in-memory state for the rest of the run (and a server that crashes mid-run stays failed for that run).

Outcomes: every call and start goes through `ServerConnection.rpc` / `ServerConnection.ensure`, which name the failure for the caller.
A call or start that outlasts its timeout is a `timeout` failure; an SDK or transport failure, and a server's own
protocol error, a `tool` failure whose message names the server and hides its connection values; a session that ended
under a call (the server exited, the connection closed) retires the server for the run with "stopped: connection lost".
A cancelled call is never turned into a failure. A tool's `isError` result is decoded once (`_Reply`): a direct call
fails as `tool` (`McpToolError`), while a model is told the reply's text (the tool loop decides whether the failure
fails the step).
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import contextvars
import importlib
import logging
import os
import sys
import threading
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TextIO
from urllib.parse import urlparse

from mbse_runtime import context, launch, offline, procguard, serverlog, stepio
from mbse_runtime import interface as stored_interface
from mbse_runtime.toolspec import ToolErrorReply, ToolNotReviewed, ToolSpec, check_arguments, error_report, schema_problem

if TYPE_CHECKING:
    from mbse_runtime.clock import Clock
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.mcp")

_RUN_KEY = "mbse_runtime.mcp"
_OVERRIDABLE = ("command", "args", "url", "cwd")  # replaced whole by an mbse.toml entry
_DEPLOYMENT_TABLES = ("env", "headers", "headers_from")  # merged into the model's by an mbse.toml entry
EMPTY_ERROR = "MCP tool returned an error with empty content."  # what a model is told of an error reply with no content
OUTPUT_GRACE = 1.0  # seconds to wait for the last lines of a stdio server that has ended
HTTP_READ = 300.0  # seconds an HTTP stream may be silent (the SDK's own default); a longer call timeout wins
MAX_LISTING_PAGES = 1000  # pages of one tool listing: a server that never stops paging is an error, not a hang
_LEASED: contextvars.ContextVar[Mapping[str, ServerConnection] | None] = contextvars.ContextVar("mbse_mcp_leased", default=None)


_CHILDREN: set[asyncio.subprocess.Process] = set()  # package servers this process started and has not stopped


@atexit.register
def _stop_children() -> None:
    """Last resort at interpreter exit (an orderly runtime teardown has stopped them already)."""
    for process in list(_CHILDREN):
        with contextlib.suppress(ProcessLookupError, OSError, RuntimeError):
            if process.returncode is None:
                process.kill()


def _write_output(key: str, text: str) -> None:
    sys.stderr.write(f"[mcp {key}] {text}\n")


@contextlib.asynccontextmanager
async def _shown_output(key: str, shown: Callable[[str], str]) -> AsyncGenerator[TextIO, None]:
    """A file for the stderr of a stdio server's process. What the server writes there goes to this process's stderr as
    `[mcp <key>] <line>` with every value that must not be shown left out, as for the package's own servers."""
    source, sink = os.pipe()

    def forward() -> None:
        lines = serverlog.Lines(shown)
        with os.fdopen(source, "rb", buffering=0) as output:
            while data := output.read(serverlog.CHUNK):
                for line in lines.feed(data):
                    _write_output(key, line)
        for line in lines.end():
            _write_output(key, line)

    reader = threading.Thread(target=forward, name=f"mcp-output-{key}", daemon=True)
    with os.fdopen(sink, "w", encoding="utf-8") as file:
        reader.start()
        yield file
    await asyncio.to_thread(reader.join, OUTPUT_GRACE)  # a grandchild may keep the pipe open: the program ends without it


class McpError(RuntimeError):
    """An MCP server could not be started or used: a `tool` failure, whichever step kind it happens under (a server that
    fails to start under an agent step is a `tool` failure, not an `llm` one)."""

    mbse_category = "tool"


class McpTimeoutError(McpError):
    """An MCP server did not start, or did not answer a call, in time: a `timeout` failure (a `tool`-only retry or
    clause does not take it)."""

    mbse_category = "timeout"


class McpToolError(McpError, ToolErrorReply):
    """A tool answered with `isError`: a `tool` failure of a direct call; a model is told `text` (the reply's text)."""


class McpManager:
    """The MCP servers of one runtime."""

    def __init__(self, rt: Runtime) -> None:
        self._rt = rt
        self.connections: dict[str, dict[str, Any]] = {}
        self._model_urls: dict[str, str] = {}  # the description's URL of a server, before an mbse.toml entry
        self._pinned: set[str] = set()  # servers whose URL mbse.toml sets: started by hand or hosted elsewhere
        self._secrets: set[str] = set()  # values read from names (environment variables): never shown
        self._local_processes: list[asyncio.subprocess.Process] = []
        self._pumps: list[asyncio.Task[None]] = []
        self._guard = procguard.ProcessGuard()
        self._noted = False  # the "tools are stubs" warning went out this run
        self._drift_noted: set[str] = set()  # servers whose live listing was compared with the stored interface this run

    def track_local_process(self, process: asyncio.subprocess.Process) -> None:
        self._local_processes.append(process)
        _CHILDREN.add(process)
        self._guard.assign(process.pid)

    def untrack_local_process(self, process: asyncio.subprocess.Process) -> None:
        if process in self._local_processes:
            self._local_processes.remove(process)
        _CHILDREN.discard(process)

    def pump_output(self, key: str, process: asyncio.subprocess.Process) -> None:
        """Forwards the child's output (stdout and stderr, merged) to this process's stderr as `[mcp <key>] <line>`, with
        every value that must not be shown left out (`serverlog`)."""
        self._pumps.append(asyncio.create_task(self._forward(key, process), name=f"mcp-output-{key}"))

    async def _forward(self, key: str, process: asyncio.subprocess.Process) -> None:
        stream = process.stdout
        lines = serverlog.Lines(lambda line: stepio.hide(line, stepio.hidden_values(self._rt)))
        while stream is not None and (data := await stream.read(serverlog.CHUNK)):
            for line in lines.feed(data):
                _write_output(key, line)
        for line in lines.end():
            _write_output(key, line)

    async def stop_local_servers(self) -> None:
        """Stops any local HTTP MCP server processes started by `start_local_servers`."""
        processes, self._local_processes = list(self._local_processes), []
        for process in processes:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 5.0)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        process.kill()
                    with contextlib.suppress(OSError, asyncio.TimeoutError):
                        await asyncio.wait_for(process.wait(), 2.0)
            _CHILDREN.discard(process)
        pumps, self._pumps = self._pumps, []
        for pump in pumps:
            pump.cancel()
        await asyncio.gather(*pumps, return_exceptions=True)
        self._guard.close()

    def configure(self, connections: Mapping[str, Mapping[str, Any]]) -> None:
        """Registers the description's MCP servers (`{key: {"transport": "stdio"|"sse"|"streamable_http", ...}}`;
        stdio: command, args, cwd; sse / streamable_http: url; every server: env, env_from, headers_from, timeouts, see
        `launch`). mbse.toml's `mcp.servers.<key>` table replaces command, args, url and cwd, and adds to the rest
        (`env`, `headers`, `env_from`, `headers_from`, `timeouts`: a `deployment` layer that wins over the description);
        each change is recorded as an override. A zero, negative or non-finite timeout fails here, naming it."""
        settings = self._rt.settings
        self.connections.clear()
        self._model_urls.clear()
        self._pinned.clear()
        self._noted = False
        self._drift_noted.clear()
        # an invalid MBSE_MCP_START_TIMEOUT / MBSE_MCP_TIMEOUT fails at configuration, not at the first call
        _ = (self._rt.config.mcp_start_timeout, self._rt.config.mcp_call_timeout)
        overrides = settings.table("mcp.servers") or {}
        for key, connection in connections.items():
            merged = dict(connection)
            self._model_urls[key] = str(connection.get("url") or "")
            deployment: dict[str, Any] = {}
            for field, value in (overrides.get(key) or {}).items():
                if field in _OVERRIDABLE and merged.get(field) != value:
                    merged[field] = value
                    if field == "url":
                        self._pinned.add(key)
                    # the value is left out: commands, arguments, URLs and environments can carry credentials
                    settings.record(f"mcp.servers.{key}.{field}", "<changed>", "mbse.toml")
                    log.info("MCP server %s: %s taken from mbse.toml", key, field)
                elif field in ("env_from", "timeouts", *_DEPLOYMENT_TABLES):
                    deployment[field] = value
                    shown: Any = value if field == "timeouts" else "<changed>"
                    settings.record(f"mcp.servers.{key}.{field}", shown, "mbse.toml")
                    log.info("MCP server %s: %s taken from mbse.toml", key, field)
            if "url" in (overrides.get(key) or {}):
                self._pinned.add(key)  # pinned even when it equals the description's URL
            if deployment:
                merged["deployment"] = deployment
            try:
                launch.check(key, merged)
                launch.check(key, deployment)
            except launch.LaunchError as error:
                raise McpError(str(error)) from None
            self.connections[key] = merged

    def hidden_values(self) -> list[str]:
        """What a report of a step never shows (`stepio`): the connection values of every server (command, arguments, URL,
        working folder, header values, the mbse.toml layer) and every value read from a name, with the parts that give
        it away (`stepio.secret_texts`). The description's own `env` literals are not secrets and are not hidden. Called
        from the reader threads of the servers' output too: it reads copies."""
        found = [value for connection in list(self.connections.values()) for value in stepio.connection_values(connection)]
        return [*found, *list(self._secrets)]

    def connection(self, server: str) -> dict[str, Any]:
        try:
            return self.connections[server]
        except KeyError:
            raise McpError(f"unknown MCP server {server!r}") from None

    def timeouts(self, key: str) -> tuple[float, float]:
        """(start, call) seconds for `key`: its mbse.toml value, else the description's, else MBSE_MCP_START_TIMEOUT /
        MBSE_MCP_TIMEOUT, else 60."""
        config = self._rt.config
        return launch.timeouts(self.connection(key), config.mcp_start_timeout, config.mcp_call_timeout)

    def resolve(self, key: str, *, starts_script: bool = False) -> launch.Launch:
        """The environment and headers to start or reach `key` with (see `launch.build`; `starts_script`: the runtime
        starts the server's own script, so its environment matters although it is reached over HTTP). Reads names from
        the runtime's environment: called only when a server is really used (live), never in a dry run. A name that is
        not set raises `McpError` naming it, before anything is started."""
        try:
            result = launch.build(key, self.connection(key), self._rt.config.env, starts_script=starts_script)
        except launch.LaunchError as error:
            raise McpError(str(error)) from None
        self._secrets.update(text for secret in result.secrets for text in stepio.secret_texts(secret))
        return result

    def url_pinned(self, key: str) -> bool:
        """mbse.toml sets this server's URL: it is started by hand or hosted elsewhere, so a listener there is used."""
        return key in self._pinned

    def model_url(self, key: str) -> str:
        """The URL the description gives the server (before an mbse.toml entry)."""
        return self._model_urls.get(key, "")

    def server(self, key: str, message_handler: Any = None) -> ServerConnection:
        """A new, private session holder for `key` (the caller closes it)."""
        start, call = self.timeouts(key)
        return ServerConnection(
            key,
            self.connection(key),
            start,
            message_handler,
            call_timeout=call,
            launcher=lambda: self.resolve(key),
            hidden=self.hidden_values,
        )

    def use(self, key: str) -> _Use:
        """`async with manager.use(key) as server`: the run's shared session, or a private one outside a run."""
        return _Use(self, key)

    @property
    def live(self) -> bool:
        """All MCP I/O (Read Resource, Call Tool, prompts and the tools a model is offered) reaches the servers only
        with MBSE_MCP=live."""
        return self._rt.config.mcp_live

    def note_stub_tools(self) -> None:
        """A real model is offered stub tools (MBSE_LLM=live without MBSE_MCP=live): one `log` warning per run."""
        if self._noted or self._rt.config.llm_mode != "live":
            return
        self._noted = True
        self._warn("The MCP tools offered to the model are offline stubs: set MBSE_MCP=live to use the MCP servers.")

    def _warn(self, message: str) -> None:
        if self._rt.ide is None:
            log.warning(message)  # stderr: what a standalone command-line run shows (it never sees `log` events)
        self._rt.events.emit("log", run_path="", level="warning", message=message)

    def stored(self, key: str) -> stored_interface.Interface | None:
        """The interface a person reviewed for `key` (its tools, with their descriptions and schemas), None when the
        description has none: then the server's own listing is used."""
        return stored_interface.Interface.of(self.connections.get(key) or {})

    def note_drift(self, key: str, stored: stored_interface.Interface, listed: Mapping[str, Any]) -> None:
        """Compares a live listing (`{tool name: input schema}`) with the stored interface: one warning per server per
        run when they differ. The stored interface stays what is offered and checked."""
        if key in self._drift_noted:
            return
        self._drift_noted.add(key)
        if (difference := stored.drift(listed)) is not None:
            self._warn(f"MCP server {key!r}: {difference}. Use Fetch from server to review the change.")


def _import_sdk() -> None:
    """The SDK's modules. Their first import takes a third of a second, so it runs in a worker thread."""
    for module in ("mcp.client.sse", "mcp.client.stdio", "mcp.client.streamable_http"):
        importlib.import_module(module)


class ServerConnection:
    """One server's session, owned by one task for its whole life."""

    def __init__(
        self,
        key: str,
        connection: dict[str, Any],
        start_timeout: float,
        message_handler: Any = None,
        *,
        call_timeout: float = 60.0,
        launcher: Callable[[], launch.Launch] | None = None,
        hidden: Callable[[], list[str]] | None = None,
    ) -> None:
        self.key = key
        self.connection = connection
        self._launcher = launcher  # the environment and headers, read from names when the server starts
        self._hidden = hidden
        self._started_with: launch.Launch | None = None
        self.start_timeout = start_timeout
        self.call_timeout = call_timeout
        self.message_handler = message_handler
        self.session: Any = None
        self.error: McpError | None = None  # why the server cannot be used any more in this run (start failure, lost connection)
        self.tools: list[Any] | None = None
        self._lock = asyncio.Lock()
        self._closing = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._ready: asyncio.Future[None] | None = None  # the start under way or done
        self._start_by = 0.0  # when the start under way has taken too long (the loop's clock)

    async def ensure(self) -> Any:
        """The session, opened by the first caller. A caller that is cancelled while the server starts leaves the start to
        the next one (one process per session); a start nobody waits for any more is stopped by `close`."""
        async with self._lock:
            if self.session is not None:
                return self.session
            if self.error is not None:  # not retried within this run
                raise self._again()
            ready = self._ready if self._ready is not None else self._start()
            try:
                await asyncio.wait_for(asyncio.shield(ready), max(0.0, self._start_by - asyncio.get_running_loop().time()))
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                self._closing.set()
                if isinstance(exc, asyncio.TimeoutError):
                    self.error = McpTimeoutError(f"MCP server {self.key!r} failed to start: timed out after {self.start_timeout:g} s")
                    self._cancel_start()  # the owner unwinds its contexts at once: the child is stopped, not waited for
                else:
                    self.error = McpError(f"MCP server {self.key!r} failed to start: {self._shown(exc)}")
                raise self._again() from exc
            if self.session is None:  # it started and ended before this caller came to it
                raise self._again()
            return self.session

    def _start(self) -> asyncio.Future[None]:
        """Starts the owner task; the future says when the session is open (or why it is not)."""
        if self._launcher is not None:
            try:
                self._started_with = self._launcher()  # a name that is not set fails here, before anything starts
            except McpError as exc:
                self.error = exc
                raise self._again() from exc
        loop = asyncio.get_running_loop()
        self._ready = ready = loop.create_future()
        ready.add_done_callback(lambda done: None if done.cancelled() else done.exception())  # its waiter may be cancelled
        self._start_by = loop.time() + self.start_timeout
        self._task = asyncio.create_task(self._own(ready), name=f"mcp-{self.key}")
        return ready

    def _cancel_start(self) -> None:
        """Stops a start that is still under way."""
        if self._task is not None and self._ready is not None and not self._ready.done():
            self._task.cancel()

    def _ended(self) -> bool:
        return self._task is not None and self._task.done()

    def _again(self) -> McpError:
        """The failure that retired this server, as a new exception (a failure object is tagged with the step it
        first failed: each step gets its own)."""
        error = self.error or self.lost()
        return type(error)(str(error))

    def _shown(self, error: BaseException) -> str:
        return self.shown(str(error) or type(error).__name__)

    def shown(self, text: str) -> str:
        """`text` without this server's connection values (the command line, a URL's login, environment, headers)."""
        return stepio.hide(text, self._hidden() if self._hidden is not None else stepio.connection_values(self.connection))

    def lost(self) -> McpError:
        return McpError(f"MCP server {self.key} stopped: connection lost")

    def retire(self) -> McpError:
        """The session is gone (the server exited, the connection closed): no call is made on it again in this run, and
        the failure of every later call names it. Returns the failure."""
        if self.error is None:
            self.error = self.lost()
        self.session = None
        self._closing.set()
        return self._again()

    async def rpc(self, make: Callable[[Any], Awaitable[Any]]) -> Any:
        """`make(session)` awaited within the call timeout: a timeout is a `timeout` failure, a lost connection retires
        the server ("stopped: connection lost"), any other SDK or transport failure is a `tool` failure that names the
        server and leaves out its connection values. A cancellation passes through untouched."""
        session = await self.ensure()
        try:
            return await asyncio.wait_for(make(session), self.call_timeout)
        except asyncio.TimeoutError:
            raise McpTimeoutError(f"MCP server {self.key!r} timed out after {self.call_timeout:g} s") from None
        except McpError:
            raise
        except Exception as exc:  # the SDK's and the transport's: never a bare ClosedResourceError or an `llm` failure
            if self._closing.is_set() and self.error is None:  # closed on purpose: the run is ending
                raise McpError(f"MCP server {self.key} stopped: closed") from exc
            if _connection_lost(exc) or self._ended():
                raise self.retire() from exc
            raise McpError(f"MCP server {self.key!r}: {self._shown(exc)}") from exc

    async def _own(self, ready: asyncio.Future[None]) -> None:
        try:
            await asyncio.to_thread(_import_sdk)
            async with AsyncExitStack() as stack:
                from mcp import ClientSession

                read, write = await self._transport(stack)
                session = await stack.enter_async_context(ClientSession(read, write, message_handler=self.message_handler))
                await session.initialize()
                self.session = session
                if not ready.done():
                    ready.set_result(None)
                await self._closing.wait()
        except BaseException as exc:  # handed to the waiting caller, then the task ends
            if not ready.done():
                ready.set_exception(exc if isinstance(exc, Exception) else McpError(repr(exc)))
            elif not isinstance(exc, asyncio.CancelledError):
                log.warning("MCP server %s ended: %s", self.key, self._shown(exc))
        finally:
            self.session = None
            if self.error is None and not self._closing.is_set():
                self.error = self.lost()

    async def _transport(self, stack: AsyncExitStack) -> tuple[Any, Any]:
        conn = self.connection
        kind = str(conn.get("transport", "stdio")).replace("-", "_")
        if kind == "stdio":
            from mcp import StdioServerParameters
            from mcp.client.stdio import stdio_client

            env = self._started_with.env if self._started_with is not None else conn.get("env")
            params = StdioServerParameters(command=conn["command"], args=list(conn.get("args") or []), env=env, cwd=conn.get("cwd"))
            shown = await stack.enter_async_context(_shown_output(self.key, self.shown))
            read, write = await stack.enter_async_context(stdio_client(params, errlog=shown))
            shown.close()  # the child has its own copy: its end is the end of the output
            return read, write
        headers = (self._started_with.headers if self._started_with is not None else conn.get("headers")) or None
        if kind == "sse":
            from mcp.client.sse import sse_client

            read, write = await stack.enter_async_context(
                sse_client(conn["url"], headers=headers, timeout=self._patience, sse_read_timeout=max(HTTP_READ, self.call_timeout))
            )
            return read, write
        if kind in ("streamable_http", "http"):
            import httpx
            from mcp.client.streamable_http import streamable_http_client
            from mcp.shared._httpx_utils import create_mcp_http_client

            waits = httpx.Timeout(self._patience, read=max(HTTP_READ, self.call_timeout))
            http = await stack.enter_async_context(create_mcp_http_client(headers=headers, timeout=waits))
            read, write, _ = await stack.enter_async_context(streamable_http_client(conn["url"], http_client=http))
            return read, write
        raise McpError(f"MCP server {self.key!r}: unknown transport {kind!r}")

    @property
    def _patience(self) -> float:
        """The HTTP client's own limit for connecting and sending: never shorter than the start and call timeouts, so
        those are what ends a slow start or call, as a `timeout`."""
        return max(self.start_timeout, self.call_timeout)

    async def close(self) -> None:
        self._closing.set()
        task = self._task
        if task is None:
            return
        self._cancel_start()  # nobody waits for it any more
        try:
            await asyncio.wait_for(asyncio.shield(task), 10)
        except asyncio.TimeoutError:
            task.cancel()
        except (McpError, OSError, RuntimeError) as error:  # the owner logged its own end
            log.debug("MCP server %s closed after error: %s", self.key, self._shown(error))


class _RunServers:
    """The servers of one top-level run (kept in `RunResources.values`)."""

    def __init__(self, manager: McpManager) -> None:
        self.manager = manager
        self.servers: dict[str, ServerConnection] = {}

    def get(self, key: str) -> ServerConnection:
        if key not in self.servers:
            self.servers[key] = self.manager.server(key)
        return self.servers[key]

    async def aclose(self) -> None:
        servers, self.servers = list(self.servers.values()), {}
        await asyncio.gather(*(s.close() for s in servers), return_exceptions=True)


class _Use:
    """`async with manager.use(key) as server`: the run's shared server, or a private one closed on exit (outside a run).
    A run's sessions are its runtime's: their slot in `RunResources.values` names the manager. Outside a run, in the
    task of a resource watcher, it is the watcher's own server (`subscribe_resource`): never one process per read."""

    def __init__(self, manager: McpManager, key: str) -> None:
        self.manager = manager
        self.key = key
        self.private: ServerConnection | None = None

    async def __aenter__(self) -> ServerConnection:
        res = context.resources()
        leased = (_LEASED.get() or {}).get(self.key)
        if res is None and leased is not None:  # a watcher's one server, for the watcher's life
            server = leased
        elif res is None:
            self.private = server = self.manager.server(self.key)
        else:
            slot = (_RUN_KEY, id(self.manager))
            run = res.values.get(slot)
            if run is None:
                run = res.values[slot] = _RunServers(self.manager)
                res.on_close(run.aclose)
            server = run.get(self.key)
        try:
            await server.ensure()
        except BaseException:
            await self.__aexit__()
            raise
        return server

    async def __aexit__(self, *exc: object) -> None:
        if self.private is not None:
            await self.private.close()


def shown_without(error: BaseException, connection: Mapping[str, Any]) -> str:
    """A start failure's text without the connection's values: the command line, the URL (a login may be in it), the
    environment and headers, as the SDK or the operating system quotes them."""
    return stepio.hide(str(error) or type(error).__name__, stepio.connection_values(connection))


def _text_of(blocks: Any) -> str:
    """Text blocks joined by newlines; other blocks (image, audio, links, blobs) as short placeholders."""
    parts: list[str] = []
    for block in blocks or []:
        kind = getattr(block, "type", "")
        if kind == "text":
            parts.append(block.text)
        elif kind == "resource":
            res = block.resource
            parts.append(getattr(res, "text", None) or f"[{getattr(res, 'mimeType', None) or 'file'}: {res.uri}]")
        elif kind == "resource_link":
            parts.append(f"[resource {block.uri}]")
        else:
            parts.append(f"[{kind} {getattr(block, 'mimeType', '')}]".replace(" ]", "]"))
    return "\n".join(parts)


@dataclass(frozen=True)
class _Reply:
    """A tool result decoded once, the one place that reads the SDK's result object: the text (blocks joined, the others
    as placeholders), whether the server marked it an error, whether it carried structured content, the kinds of its
    blocks and whether a block was replaced by a placeholder."""

    text: str
    is_error: bool
    structured: bool
    kinds: tuple[str, ...]
    lossy: bool

    @property
    def for_model(self) -> str:
        """What a model is told: the text; an error with no content gets a placeholder."""
        return EMPTY_ERROR if self.is_error and not self.text else self.text


def _reply(result: Any) -> _Reply:
    """Decodes a `call_tool` result and reports what it holds (`stepio.note`: `is_error`, `content_kinds`, `lossy`)."""
    blocks = list(result.content or [])
    reply = _Reply(
        text=_text_of(blocks),
        is_error=bool(getattr(result, "isError", False)),
        structured=getattr(result, "structuredContent", None) is not None,
        kinds=tuple(getattr(block, "type", "") for block in blocks),
        lossy=any(_lossy(block) for block in blocks),
    )
    stepio.note(is_error=reply.is_error, content_kinds=list(reply.kinds), lossy=reply.lossy)
    return reply


def result_text(result: Any) -> str:
    """A tool result as the model sees it (an adapter over the one decoded `_Reply`). An `isError` result is text too (the tool loop decides whether it fails the
    step); an error with no content gets a placeholder."""
    return _reply(result).for_model


def _lossy(block: Any) -> bool:
    """Whether `_text_of` replaced this block by a placeholder (an image, audio, a link, a resource without text)."""
    kind = getattr(block, "type", "")
    return not (kind == "text" or (kind == "resource" and getattr(block.resource, "text", None)))


def _connection_lost(error: BaseException) -> bool:
    """Whether an SDK failure says the session's streams are gone (the server exited or the connection closed)."""
    import anyio
    from mcp.shared.exceptions import McpError as SdkMcpError
    from mcp.types import CONNECTION_CLOSED

    if isinstance(error, SdkMcpError):
        return error.error.code == CONNECTION_CLOSED
    return isinstance(error, (anyio.ClosedResourceError, anyio.BrokenResourceError, anyio.EndOfStream))


async def _call(manager: McpManager, server: str, tool: str, arguments: dict[str, Any]) -> str:
    """One tool call: its text, or `McpToolError` when the server marked the reply an error (a model is told
    `error.text`: the reply's text)."""
    async with manager.use(server) as srv:
        reply = _reply(await srv.rpc(lambda session: session.call_tool(tool, arguments)))
        if reply.is_error:
            shown = srv.shown(reply.for_model)
            raise McpToolError(error_report(server, shown, tool), reply.for_model)
    return reply.text


async def _listing(srv: ServerConnection) -> list[Any]:
    """The tools the live server lists, all pages of them (a listing may come in parts: `nextCursor`), cached with the
    connection: listed once per run."""
    if srv.tools is None:
        await srv.ensure()  # the SDK is imported
        from mcp.types import PaginatedRequestParams

        tools: list[Any] = []
        cursor: str | None = None
        seen: set[str] = set()
        for _ in range(MAX_LISTING_PAGES):
            params = PaginatedRequestParams(cursor=cursor) if cursor else None
            page = await srv.rpc(lambda session, params=params: session.list_tools(params=params))
            tools.extend(page.tools)
            cursor = page.nextCursor
            if not cursor or cursor in seen:  # the last page, or a server that starts over
                break
            seen.add(cursor)
        else:
            raise McpError(f"MCP server {srv.key!r}: its tool listing has more than {MAX_LISTING_PAGES} pages")
        srv.tools = tools
    return srv.tools


def _spec(manager: McpManager, server: str, tool: Any) -> ToolSpec:
    parameters = dict(tool.inputSchema or {"type": "object", "properties": {}})
    checkable = schema_problem(parameters) is None

    async def run(args: dict[str, Any]) -> str:
        return await _call(manager, server, tool.name, check_arguments(args, parameters) if checkable else args)

    annotations = tool.annotations.model_dump() if getattr(tool, "annotations", None) is not None else {}
    # a server's own annotations never overwrite what the runtime tags a tool with (`mbse_server`, `mbse_tool`, ...)
    metadata = {name: value for name, value in annotations.items() if not name.startswith("mbse_")}
    if not checkable:  # the server's schema is no JSON Schema: nothing here can check a call, the server does
        metadata["mbse_args"] = "unchecked"
    return ToolSpec(
        name=tool.name,
        description=tool.description or "",
        parameters=parameters,
        run=run,
        metadata={**metadata, "mbse_server": server},
    )


async def load_mcp_tools(server_names: list[str]) -> list[ToolSpec]:
    """The MCP tools offered to a model as ToolSpecs (tagged `metadata["mbse_server"]`). Unless MBSE_MCP=live no server
    is started: the servers' modelled tools are stubs (`offline.ScriptedTool`), none for a server without any."""
    rt = context.runtime()
    manager = rt.mcp
    if not manager.live:
        if server_names:
            manager.note_stub_tools()
        return [_stub(rt, manager, name, tool) for name in server_names for tool in _stub_names(rt, manager, name)]
    specs: list[ToolSpec] = []
    for name in server_names:
        async with manager.use(name) as srv:
            listed = await _listing(srv)
            stored = manager.stored(name)
            if stored is None:
                specs.extend(_spec(manager, name, tool) for tool in listed)
                continue
            # the stored interface is what a model is offered; the live listing only feeds the drift warning
            manager.note_drift(name, stored, {t.name: t.inputSchema for t in listed})
            specs.extend(_stored_spec(manager, name, stored, tool) for tool in stored.tools)
    return specs


def _stub_names(rt: Runtime, manager: McpManager, server: str) -> list[str]:
    """The tools a server offers offline: the stored interface's, else the modelled ones."""
    stored = manager.stored(server)
    return list(stored.tools) if stored is not None else rt.offline.server_tools(server)


def _stub(rt: Runtime, manager: McpManager, server: str, tool: str) -> ToolSpec:
    """An offline tool: answers from the modelled answers, else the stub text. With a stored interface it carries the
    stored description and schema, so a dry run checks arguments as a live run does."""
    answers = rt.offline.server_tool(server, tool)[1]
    stored = manager.stored(server)
    if stored is None:
        return offline.ScriptedTool(tool, answers, {"mbse_server": server}, text=True)
    metadata = {**stored.annotations(tool), "mbse_server": server}
    return offline.ScriptedTool(tool, answers, metadata, stored.description(tool), stored.parameters(tool), text=True)


def _stored_spec(manager: McpManager, server: str, stored: stored_interface.Interface, tool: str) -> ToolSpec:
    """A tool as the stored interface describes it. Its arguments are checked by the one call path (`llm.tool_call.invoke`)."""

    async def run(args: dict[str, Any]) -> str:
        return await _call(manager, server, tool, args)

    return ToolSpec(
        name=tool,
        description=stored.description(tool),
        parameters=stored.parameters(tool),
        run=run,
        metadata={**stored.annotations(tool), "mbse_server": server},
    )


async def mcp_read_resource(server: str, uri: str) -> str:
    """Read Resource step: reads a resource from an MCP server (a stub unless MBSE_MCP=live). Never cached."""
    rt = context.runtime()
    manager = rt.mcp
    if not manager.live:  # the resource's dry-run answer, else the stub (identical to the IDE's dry run)
        return rt.offline.answer(rt.offline.server_resource(server, uri), offline.stub_read(uri), text=True, asked=(server, None))
    async with manager.use(server) as srv:
        result = await srv.rpc(lambda session: session.read_resource(uri))
    stepio.note(
        content_kinds=["text" if getattr(c, "text", None) is not None else "blob" for c in result.contents],
        lossy=any(getattr(c, "text", None) is None for c in result.contents),
    )
    return "\n".join(getattr(c, "text", None) or "" for c in result.contents)


async def mcp_call_tool(server: str, tool: str, arguments: dict[str, Any]) -> str:
    """Call Tool step: calls an MCP tool directly, no LLM (a stub unless MBSE_MCP=live)."""
    rt = context.runtime()
    manager = rt.mcp
    if not manager.live:  # the tool's dry-run answer, else the stub (identical to the IDE's dry run)
        return rt.offline.answer(rt.offline.server_tool(server, tool)[1], offline.stub_call(tool), text=True, asked=(server, tool))
    return await _call(manager, server, tool, arguments)


async def direct_spec(server: str, tool: str) -> ToolSpec:
    """The tool a direct «call» step calls, as the one gate takes it (`llm.tool_call.invoke`). With a stored interface:
    the stored description and schema (the tool must be in it: `ToolNotReviewed` before anything runs), offline or live.
    Without one: the schema from the server's listing (live: listed once per run and cached with the connection), else a
    name only, which says its arguments cannot be checked (`metadata["mbse_args"] == "unchecked"`: a stub run, a server
    that does not list the tool, lists it with a schema that is no JSON Schema, or whose listing failed). Running it is
    `mcp_call_tool`."""
    manager = context.runtime().mcp
    stored = manager.stored(server)
    parameters: dict[str, Any] | None
    description = ""
    if stored is not None:
        if manager.live:
            await _compare_listing(manager, server, stored)
        if tool not in stored.tools:
            raise ToolNotReviewed(tool, server)
        parameters, description = stored.parameters(tool), stored.description(tool)
    else:
        parameters = await _listed_schema(manager, server, tool) if manager.live else None

    async def run(args: dict[str, Any]) -> Any:
        return await mcp_call_tool(server, tool, args)

    metadata: dict[str, Any] = {"mbse_server": server}
    if parameters is None:
        metadata["mbse_args"] = "unchecked"
    return ToolSpec(tool, description, parameters or {"type": "object", "properties": {}}, run, metadata)


async def _compare_listing(manager: McpManager, server: str, stored: stored_interface.Interface) -> None:
    """Lists the live server (cached per run) to warn once when it differs from the stored interface. A server that cannot
    be listed is not a difference: the call itself will say what is wrong."""
    try:
        async with manager.use(server) as srv:
            listed = {t.name: t.inputSchema for t in await _listing(srv)}
    except McpError:
        return
    manager.note_drift(server, stored, listed)


async def _listed_schema(manager: McpManager, server: str, tool: str) -> dict[str, Any] | None:
    """The input schema the live server lists for `tool`; None when it lists none, when it is no JSON Schema or when
    listing failed (the call still goes)."""
    try:
        async with manager.use(server) as srv:
            listed = list(await _listing(srv))
    except McpError:
        return None
    found = next((t for t in listed if t.name == tool), None)
    if found is None:
        return None
    parameters = dict(found.inputSchema or {"type": "object", "properties": {}})
    return parameters if schema_problem(parameters) is None else None


async def mcp_get_prompt(server: str, name: str, arguments: dict[str, str]) -> str:
    """Fetches a prompt (a stub unless MBSE_MCP=live). All-user messages come back as their text joined by blank
    lines, any other mix as "role: text" paragraphs."""
    rt = context.runtime()
    manager = rt.mcp
    if not manager.live:  # the prompt's dry-run answer, else the stub (identical to the IDE's dry run)
        return rt.offline.answer(
            rt.offline.server_prompt(server, name), offline.stub_prompt(name, arguments), text=True, asked=(server, None)
        )
    async with manager.use(server) as srv:
        result = await srv.rpc(lambda session: session.get_prompt(name, arguments))
    messages = [(str(m.role), getattr(m.content, "text", None) or "") for m in result.messages]
    stepio.note(roles=[role for role, _ in messages], lossy=any(getattr(m.content, "text", None) is None for m in result.messages))
    if all(role == "user" for role, _ in messages):
        return "\n\n".join(text for _, text in messages)
    return "\n\n".join(f"{role}: {text}" for role, text in messages)


def _join_text(contents: Any) -> str:
    return "\n".join(getattr(c, "text", None) or "" for c in contents)


def _enqueue(events: asyncio.Queue[Any], item: Any, where: str) -> None:
    try:
        events.put_nowait(item)
    except asyncio.QueueFull:
        log.warning("trigger queue full for %s; dropping update", where)


async def watch_resource(clock: Clock, name: str, read: Any, events: asyncio.Queue[Any], poll_seconds: float = 1.0) -> None:
    """Resource trigger without a server push: polls `read()` (sync or async) off the event loop and queues its new
    contents whenever they change. Runs until cancelled."""

    async def current() -> str:
        return str(await context.call_fn(read))

    last = await current()
    sys.stderr.write(f"[resource] watching {name}\n")
    while True:
        await asyncio.sleep(max(clock.scaled(poll_seconds), 0.05))
        now = await current()
        if now != last:
            last = now
            _enqueue(events, now, name)


async def subscribe_resource(rt: Runtime, server: str, uri: str, read: Any, events: asyncio.Queue[Any], poll_seconds: float = 1.0) -> None:
    """Resource trigger on an MCP server: subscribes to `uri` (resources/subscribe) and, on every
    notifications/resources/updated for it, re-reads the resource and queues its text on `events`. Offline
    (MBSE_MCP != live), or when the server does not support subscriptions, it polls `read` instead.

    Long-lived: the runner runs it as a task across runs and cancels it to stop. It owns ONE server (not in any run's
    resources) for its whole life: the subscription, the re-reads and, when the server refuses subscriptions, every
    poll of `read` go through that one session (`manager.use` finds it from this task), so a stdio server is started
    once, not once per poll. Its owner task is closed in `finally`, cancellation included. A failure ends the watcher
    with that one error."""
    if not rt.mcp.live:
        await watch_resource(rt.clock, uri, read, events, poll_seconds)
        return
    from mcp.types import ResourceUpdatedNotification
    from pydantic import AnyUrl  # safe: live MCP only, where `mcp` (which requires pydantic) is installed

    updated = asyncio.Event()

    async def on_message(message: Any) -> None:
        notification = getattr(message, "root", None)
        if isinstance(notification, ResourceUpdatedNotification) and str(notification.params.uri) == uri:
            updated.set()

    srv = rt.mcp.server(server, on_message)
    lease = _LEASED.set({**(_LEASED.get() or {}), server: srv})
    try:
        await srv.ensure()
        try:
            await srv.rpc(lambda session: session.subscribe_resource(AnyUrl(uri)))
        except McpError as error:  # any refusal means: poll (a lost connection ends the watcher with its own failure)
            if srv.error is not None:
                raise
            sys.stderr.write(f"[resource] {uri}: {server} does not support subscriptions ({error}); polling\n")
            await watch_resource(rt.clock, uri, read, events, poll_seconds)
            return
        sys.stderr.write(f"[resource] subscribed to {uri} on {server}\n")
        while True:
            await updated.wait()
            updated.clear()
            result = await srv.rpc(lambda session: session.read_resource(AnyUrl(uri)))
            _enqueue(events, _join_text(result.contents), uri)
    finally:
        _LEASED.reset(lease)
        await asyncio.shield(srv.close())


# --- the package's own servers -------------------------------------------------------------------------------------


def server_environment() -> dict[str, str]:
    """The environment of a server script of the package: it imports `mbse_runtime.fastmcp`, so it must find the very
    runtime that started it (a client's stdio environment is minimal and carries no PYTHONPATH)."""
    source = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return {"PYTHONPATH": os.pathsep.join(p for p in (source, os.environ.get("PYTHONPATH")) if p)}


_LOOPBACK = ("127.0.0.1", "localhost", "::1")


async def _listening(host: str, port: int) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=0.5)
    except (OSError, asyncio.TimeoutError):
        return False
    writer.close()
    with contextlib.suppress(OSError, asyncio.TimeoutError):
        await asyncio.wait_for(writer.wait_closed(), 0.5)
    return True


async def start_local_servers(rt: Runtime, scripts: Mapping[str, str], start_timeout: float | None = None) -> None:
    """With MBSE_MCP=live, starts the package's own HTTP servers (`{key: script path}`) and waits until each listens on
    the URL of its connection. The runtime owns what it starts: the child gets only the built environment (`launch`), its
    output goes to this process's stderr as `[mcp <key>] ...`, and it ends with the runtime (a job object on Windows).

    A listener is used only when mbse.toml sets the server's URL (started by hand or hosted elsewhere); otherwise a port
    that is already in use fails, naming the port: another process there is not this package's server. A URL set in
    mbse.toml that is not on this machine is a copy hosted elsewhere: nothing is started or probed for it."""
    if not rt.config.mcp_live:
        return
    manager = rt.mcp
    for key, script in scripts.items():
        connection = manager.connection(key)
        url = urlparse(connection["url"])
        host, port = url.hostname or "127.0.0.1", url.port or (443 if url.scheme == "https" else 80)
        where = f"{host}:{port}"
        if manager.url_pinned(key) and host not in _LOOPBACK:
            continue  # a copy hosted elsewhere is not ours to probe: the client's own connect failure names the server
        listening = await _listening(host, port)
        if manager.url_pinned(key):
            if listening:
                continue
            if connection["url"] != manager.model_url(key):
                raise McpError(f"MCP server {key!r}: mbse.toml sets its URL to {where}, but nothing is listening there")
        elif listening:
            raise McpError(
                f"MCP server {key!r} cannot start: port {port} is already in use "
                "(set its url in mbse.toml to use a server that is already running)"
            )
        wait = start_timeout if start_timeout is not None else manager.timeouts(key)[0]
        started = manager.resolve(key, starts_script=True)
        from mcp.client.stdio import get_default_environment

        process = await asyncio.create_subprocess_exec(
            sys.executable,
            script,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={**get_default_environment(), **started.env},
        )
        manager.track_local_process(process)
        manager.pump_output(key, process)
        deadline = time.monotonic() + wait
        while not await _listening(host, port) or process.returncode is not None:
            if process.returncode is not None or time.monotonic() > deadline:
                await _stop(process)
                manager.untrack_local_process(process)
                why = f"exited with code {process.returncode}" if process.returncode is not None else f"did not listen within {wait:g} s"
                raise McpError(f"MCP server {key!r} on {where}: the script {why}")
            await asyncio.sleep(0.1)
        sys.stderr.write(f"[mcp] started {script} at {url.geturl()}\n")


async def _stop(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
        try:
            await asyncio.wait_for(process.wait(), 2.0)
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            with contextlib.suppress(OSError, asyncio.TimeoutError):
                await asyncio.wait_for(process.wait(), 1.0)
