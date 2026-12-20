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
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging
import os
import sys
import time
from collections.abc import Mapping
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from mbse_runtime import context, offline, stepio
from mbse_runtime.toolspec import ToolSpec, check_arguments

if TYPE_CHECKING:
    from mbse_runtime.clock import Clock
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.mcp")

_RUN_KEY = "mbse_runtime.mcp"
_OVERRIDABLE = ("command", "args", "url", "env", "headers", "cwd")


class McpError(RuntimeError):
    """An MCP server could not be started or used: a `tool` failure, whichever step kind it happens under (a server that
    fails to start under an agent step is a `tool` failure, not an `llm` one)."""

    mbse_category = "tool"


class McpManager:
    """The MCP servers of one runtime."""

    def __init__(self, rt: Runtime) -> None:
        self._rt = rt
        self.connections: dict[str, dict[str, Any]] = {}
        self._local_processes: list[asyncio.subprocess.Process] = []
        self._noted = False  # the "tools are stubs" warning went out this run

    def track_local_process(self, process: asyncio.subprocess.Process) -> None:
        self._local_processes.append(process)

    def untrack_local_process(self, process: asyncio.subprocess.Process) -> None:
        if process in self._local_processes:
            self._local_processes.remove(process)

    async def stop_local_servers(self) -> None:
        """Stops any local SSE MCP server processes started by `start_local_servers`."""
        processes, self._local_processes = list(self._local_processes), []
        for process in processes:
            if process.returncode is not None:
                continue
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 5.0)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                with contextlib.suppress(OSError, asyncio.TimeoutError):
                    await asyncio.wait_for(process.wait(), 2.0)

    def configure(self, connections: Mapping[str, Mapping[str, Any]]) -> None:
        """Registers the description's MCP servers (`{key: {"transport": "stdio"|"sse"|"streamable_http", ...}}`;
        stdio: command, args, env, cwd; sse / streamable_http: url, headers). mbse.toml's `mcp.servers.<key>` table
        (command, args, url, env, headers) overrides single fields; each one is recorded as an override."""
        settings = self._rt.settings
        self.connections.clear()
        self._noted = False
        overrides = settings.table("mcp.servers") or {}
        for key, connection in connections.items():
            merged = dict(connection)
            for field, value in (overrides.get(key) or {}).items():
                if field in _OVERRIDABLE and merged.get(field) != value:
                    merged[field] = value
                    # the value is left out: commands, arguments, URLs and environments can carry credentials
                    settings.record(f"mcp.servers.{key}.{field}", "<changed>", "mbse.toml")
                    log.info("MCP server %s: %s taken from mbse.toml", key, field)
            self.connections[key] = merged

    def hidden_values(self) -> list[str]:
        """The connection values of every server (command, arguments, URL, working folder, environment, headers): what a
        report of a step never shows (`stepio`)."""
        return [value for connection in self.connections.values() for value in stepio.connection_values(connection)]

    def connection(self, server: str) -> dict[str, Any]:
        try:
            return self.connections[server]
        except KeyError:
            raise McpError(f"unknown MCP server {server!r}") from None

    def server(self, key: str, message_handler: Any = None) -> _Server:
        """A new, private session holder for `key` (the caller closes it)."""
        return _Server(
            key,
            self.connection(key),
            self._rt.config.mcp_start_timeout,
            message_handler,
            call_timeout=self._rt.config.mcp_call_timeout,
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
        message = "The MCP tools offered to the model are offline stubs: set MBSE_MCP=live to use the MCP servers."
        if self._rt.ide is None:
            log.warning(message)  # stderr: what a standalone command-line run shows (it never sees `log` events)
        self._rt.events.emit("log", run_path="", level="warning", message=message)


def _import_sdk() -> None:
    """The SDK's modules. Their first import takes a third of a second, so it runs in a worker thread."""
    for module in ("mcp.client.sse", "mcp.client.stdio", "mcp.client.streamable_http"):
        importlib.import_module(module)


class _Server:
    """One server's session, owned by one task for its whole life."""

    def __init__(
        self,
        key: str,
        connection: dict[str, Any],
        start_timeout: float,
        message_handler: Any = None,
        *,
        call_timeout: float = 60.0,
    ) -> None:
        self.key = key
        self.connection = connection
        self.start_timeout = start_timeout
        self.call_timeout = call_timeout
        self.message_handler = message_handler
        self.session: Any = None
        self.error: BaseException | None = None
        self.tools: list[Any] | None = None
        self._lock = asyncio.Lock()
        self._closing = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    async def ensure(self) -> Any:
        async with self._lock:
            if self.session is not None:
                return self.session
            if self.error is not None:  # not retried within this run
                raise McpError(f"MCP server {self.key!r} failed to start: {self._shown(self.error)}") from self.error
            ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._task = asyncio.create_task(self._own(ready), name=f"mcp-{self.key}")
            try:
                await asyncio.wait_for(asyncio.shield(ready), self.start_timeout)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                self._closing.set()
                self.error = exc
                raise McpError(f"MCP server {self.key!r} failed to start: {self._shown(exc)}") from exc
            return self.session

    def _shown(self, error: BaseException) -> str:
        return shown_without(error, self.connection)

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
                log.warning("MCP server %s ended with %r", self.key, exc)
        finally:
            self.session = None
            if self.error is None and not self._closing.is_set():
                self.error = McpError("the session ended")

    async def _transport(self, stack: AsyncExitStack) -> tuple[Any, Any]:
        conn = self.connection
        kind = str(conn.get("transport", "stdio")).replace("-", "_")
        if kind == "stdio":
            from mcp import StdioServerParameters
            from mcp.client.stdio import stdio_client

            params = StdioServerParameters(
                command=conn["command"], args=list(conn.get("args") or []), env=conn.get("env"), cwd=conn.get("cwd")
            )
            read, write = await stack.enter_async_context(stdio_client(params))
            return read, write
        if kind == "sse":
            from mcp.client.sse import sse_client

            read, write = await stack.enter_async_context(sse_client(conn["url"], headers=conn.get("headers")))
            return read, write
        if kind in ("streamable_http", "http"):
            from mcp.client.streamable_http import streamable_http_client
            from mcp.shared._httpx_utils import create_mcp_http_client

            http = await stack.enter_async_context(create_mcp_http_client(headers=conn.get("headers")))
            read, write, _ = await stack.enter_async_context(streamable_http_client(conn["url"], http_client=http))
            return read, write
        raise McpError(f"MCP server {self.key!r}: unknown transport {kind!r}")

    async def close(self) -> None:
        self._closing.set()
        task = self._task
        if task is None:
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), 10)
        except asyncio.TimeoutError:
            task.cancel()
        except (McpError, OSError, RuntimeError) as error:  # the owner logged its own end
            log.debug("MCP server %s closed after error: %s", self.key, error)


class _RunServers:
    """The servers of one top-level run (kept in `RunResources.values`)."""

    def __init__(self, manager: McpManager) -> None:
        self.manager = manager
        self.servers: dict[str, _Server] = {}

    def get(self, key: str) -> _Server:
        if key not in self.servers:
            self.servers[key] = self.manager.server(key)
        return self.servers[key]

    async def aclose(self) -> None:
        servers, self.servers = list(self.servers.values()), {}
        await asyncio.gather(*(s.close() for s in servers), return_exceptions=True)


class _Use:
    """`async with manager.use(key) as server`: the run's shared server, or a private one closed on exit (outside a run).
    A run's sessions are its runtime's: their slot in `RunResources.values` names the manager."""

    def __init__(self, manager: McpManager, key: str) -> None:
        self.manager = manager
        self.key = key
        self.private: _Server | None = None

    async def __aenter__(self) -> _Server:
        res = context.resources()
        if res is None:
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


def _result_text(result: Any) -> str:
    """A tool result as the model sees it. An `isError` result is returned as text too: the adapters surfaced it to
    the model as a failed tool output instead of failing the run; an error with no content gets a placeholder."""
    text = _text_of(result.content)
    blocks = list(result.content or [])
    stepio.note(
        is_error=bool(getattr(result, "isError", False)),
        content_kinds=[getattr(block, "type", "") for block in blocks],
        lossy=any(_lossy(block) for block in blocks),
    )
    if getattr(result, "isError", False) and not text:
        return "MCP tool returned an error with empty content."
    return text


def _lossy(block: Any) -> bool:
    """Whether `_text_of` replaced this block by a placeholder (an image, audio, a link, a resource without text)."""
    kind = getattr(block, "type", "")
    return not (kind == "text" or (kind == "resource" and getattr(block.resource, "text", None)))


async def _rpc(server: str, timeout: float, call: Any) -> Any:
    try:
        return await asyncio.wait_for(call, timeout)
    except asyncio.TimeoutError:
        raise McpError(f"MCP server {server!r} timed out after {timeout:g} s") from None


async def _call(manager: McpManager, server: str, tool: str, arguments: dict[str, Any]) -> str:
    async with manager.use(server) as srv:
        return _result_text(await _rpc(server, srv.call_timeout, srv.session.call_tool(tool, arguments)))


def _spec(manager: McpManager, server: str, tool: Any) -> ToolSpec:
    parameters = dict(tool.inputSchema or {"type": "object", "properties": {}})

    async def run(args: dict[str, Any]) -> str:
        checked = check_arguments(args, parameters)
        return await _call(manager, server, tool.name, checked)

    annotations = tool.annotations.model_dump() if getattr(tool, "annotations", None) is not None else {}
    return ToolSpec(
        name=tool.name,
        description=tool.description or "",
        parameters=parameters,
        run=run,
        metadata={**annotations, "mbse_server": server},
    )


async def load_mcp_tools(server_names: list[str]) -> list[ToolSpec]:
    """The MCP tools offered to a model as ToolSpecs (tagged `metadata["mbse_server"]`). Unless MBSE_MCP=live no server
    is started: the servers' modelled tools are stubs (`offline.ScriptedTool`), none for a server without any."""
    rt = context.runtime()
    manager = rt.mcp
    if not manager.live:
        if server_names:
            manager.note_stub_tools()
        return [
            offline.ScriptedTool(tool, rt.offline.server_tool(name, tool)[1], {"mbse_server": name})
            for name in server_names
            for tool in rt.offline.server_tools(name)
        ]
    specs: list[ToolSpec] = []
    for name in server_names:
        async with manager.use(name) as srv:
            if srv.tools is None:  # cached per run
                srv.tools = list((await _rpc(name, srv.call_timeout, srv.session.list_tools())).tools)
            specs.extend(_spec(manager, name, tool) for tool in srv.tools)
    return specs


async def mcp_read_resource(server: str, uri: str) -> str:
    """Read Resource step: reads a resource from an MCP server (a stub unless MBSE_MCP=live). Never cached."""
    rt = context.runtime()
    manager = rt.mcp
    if not manager.live:  # the resource's dry-run answer, else the stub (identical to the IDE's dry run)
        return rt.offline.answer(rt.offline.server_resource(server, uri), offline.stub_read(uri), text=True)
    async with manager.use(server) as srv:
        result = await _rpc(server, srv.call_timeout, srv.session.read_resource(uri))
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
        return rt.offline.answer(rt.offline.server_tool(server, tool)[1], offline.stub_call(tool), text=True)
    return await _call(manager, server, tool, arguments)


async def mcp_get_prompt(server: str, name: str, arguments: dict[str, str]) -> str:
    """Fetches a prompt (a stub unless MBSE_MCP=live). All-user messages come back as their text joined by blank
    lines, any other mix as "role: text" paragraphs."""
    rt = context.runtime()
    manager = rt.mcp
    if not manager.live:  # the prompt's dry-run answer, else the stub (identical to the IDE's dry run)
        return rt.offline.answer(rt.offline.server_prompt(server, name), offline.stub_prompt(name, arguments), text=True)
    async with manager.use(server) as srv:
        result = await _rpc(server, srv.call_timeout, srv.session.get_prompt(name, arguments))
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

    Long-lived: the runner runs it as a task across runs and cancels it to stop. It owns a private session (not in
    any run's resources) whose owner task is closed in `finally`, cancellation included."""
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
    try:
        session = await srv.ensure()
        from mcp.shared.exceptions import McpError as SdkMcpError

        try:
            await _rpc(server, srv.call_timeout, session.subscribe_resource(AnyUrl(uri)))
        except (McpError, SdkMcpError, OSError, RuntimeError, ValueError, asyncio.TimeoutError) as error:  # any refusal means: poll
            sys.stderr.write(f"[resource] {uri}: {server} does not support subscriptions ({error}); polling\n")
            fallback = True
        else:
            fallback = False
            sys.stderr.write(f"[resource] subscribed to {uri} on {server}\n")
        if fallback:
            await srv.close()
            await watch_resource(rt.clock, uri, read, events, poll_seconds)
            return
        while True:
            await updated.wait()
            updated.clear()
            result = await _rpc(server, srv.call_timeout, session.read_resource(AnyUrl(uri)))
            _enqueue(events, _join_text(result.contents), uri)
    finally:
        await asyncio.shield(srv.close())


# --- the package's own servers -------------------------------------------------------------------------------------


def server_environment() -> dict[str, str]:
    """The environment of a server script of the package: it imports `mbse_runtime.fastmcp`, so it must find the very
    runtime that started it (a client's stdio environment is minimal and carries no PYTHONPATH)."""
    source = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return {"PYTHONPATH": os.pathsep.join(p for p in (source, os.environ.get("PYTHONPATH")) if p)}


async def _listening(host: str, port: int) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=0.5)
    except (OSError, asyncio.TimeoutError):
        return False
    writer.close()
    with contextlib.suppress(OSError, asyncio.TimeoutError):
        await asyncio.wait_for(writer.wait_closed(), 0.5)
    return True


async def start_local_servers(rt: Runtime, scripts: Mapping[str, str], start_timeout: float = 30.0) -> None:
    """With MBSE_MCP=live, starts the package's custom SSE servers (`{key: script path}`) that are not running yet
    and waits until they listen on the URL of their connection (mbse.toml's override included). A server that is
    already listening (started by hand) is left alone; the ones started here are stopped on runtime teardown."""
    if not rt.config.mcp_live:
        return

    for key, script in scripts.items():
        url = urlparse(rt.mcp.connection(key)["url"])
        host, port = url.hostname or "127.0.0.1", url.port or 80
        if await _listening(host, port):
            continue
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            script,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            env={**os.environ, **server_environment()},
        )
        rt.mcp.track_local_process(process)
        deadline = time.monotonic() + start_timeout
        while not await _listening(host, port):
            if process.returncode is not None or time.monotonic() > deadline:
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
                rt.mcp.untrack_local_process(process)
                raise RuntimeError(f"MCP server {script} did not start listening on {url.netloc}")
            await asyncio.sleep(0.1)
        sys.stderr.write(f"[mcp] started {script} at {url.geturl()}\n")
