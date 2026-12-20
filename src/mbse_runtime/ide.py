# SPDX-License-Identifier: Apache-2.0
"""The IDE channel, and the events file: where a runtime's events go besides its sinks.

The protocol (version 1, protocol/PROTOCOL.md): newline-delimited JSON-RPC 2.0 over loopback TCP. The IDE listens on
127.0.0.1 before it starts Python and passes `--ide 127.0.0.1:<port>` and a one-time token (MBSE_IDE_TOKEN). The runtime
connects and sends the request `hello {protocol, token, runtime_version, ir_version, pid, capabilities}`; the IDE
replies `{protocol}`, or closes the connection on a wrong token. After that:
- events go to the IDE as notifications `{"method": "event", "params": <event>}`;
- commands come from the IDE as requests (`fire`, `answer`, `stop`, and the debug controller's `pause`, `resume`,
  `step`, `step_into` and `set_breakpoints`), each answered with a result or an error.

One message is at most `MAX_MESSAGE` bytes. An event that would be longer goes out with its largest values replaced by
`{"$truncated": <length>, "preview": "..."}` (and a `log` warning), so the channel never dies on a big value.

Nothing here stalls the scheduler: every wire has a bounded queue and a writer task (`LineWriter`). When the IDE falls
too far behind, events that are not essential are dropped and counted, and a `log` warning says how many. A lost
connection stops the runtime (`Runtime.stop("disconnected")`): the IDE is gone, so the runtime ends cleanly instead of
being orphaned.

`--events PATH` (MBSE_EVENTS_FILE) writes the same events, one JSON object per line, to a file: a terminal run's
machine-readable log. A file never drops an event.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import threading
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import ExitStack, asynccontextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from mbse_runtime._version import __version__
from mbse_runtime.errors import AnswerRejected

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.ide")

PROTOCOL = 1
MAX_MESSAGE = 16 * 1024 * 1024  # bytes per message, both ways
HELLO_TIMEOUT = 30.0  # seconds the IDE has to answer hello
PREVIEW = 200  # characters of a cut-down value that are kept
MAX_QUEUED_LINES = 10_000
MAX_QUEUED_BYTES = 64 * 1024 * 1024
MAX_PENDING_COMMANDS = 128

# Events a slow IDE still gets: what it needs to show where the run is and what it waits for.
ESSENTIAL = frozenset({"run_started", "run_finished", "waiting", "approval_settled", "paused", "overrides", "error", "stopped", "finished"})

# JSON-RPC error codes: the standard ones, and the runtime's own (-32000 to -32099 are the server's to define).
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
NOT_IMPLEMENTED = -32001
CANNOT_FIRE = -32010
ANSWER_REJECTED = -32011
NOT_LOADED = -32012  # the warm process: a command that needs a program before `load`, or `load` while one runs

DEBUG_COMMANDS = ("pause", "step", "step_into", "set_breakpoints", "focus")
CAPABILITIES = {"debug": True}  # the debug commands work (the debug controller)


class RpcError(Exception):
    """A command that failed: the error reply's code, message and data."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


class IdeError(RuntimeError):
    """The IDE could not be reached, or refused the channel (a wrong token, another protocol)."""


# --- encoding -----------------------------------------------------------------------------------------------------


def _json(value: Any) -> str:
    return json.dumps(value, default=str, ensure_ascii=False, separators=(",", ":"))


def _size(text: str) -> int:
    """The UTF-8 length of `text` (counted only when it could matter)."""
    return len(text) if len(text) * 4 <= MAX_MESSAGE else len(text.encode("utf-8"))


def cut(value: Any, budget: int) -> Any:
    """`value` (any part of an event) with every part whose JSON is longer than its share of `budget` replaced by a truncation marker."""
    text = _json(value)
    if _size(text) <= budget:
        return value
    if isinstance(value, dict) and value:
        share = max(budget // len(value), PREVIEW * 4)
        return {key: cut(item, share) for key, item in value.items()}
    if isinstance(value, list) and value:
        share = max(budget // len(value), PREVIEW * 4)
        return [cut(item, share) for item in value]
    return {"$truncated": len(text), "preview": text[:PREVIEW]}


def encode(event: Mapping[str, Any], limit: int | None = None) -> tuple[str, bool]:
    """One event as a JSON line (no newline) and whether values were cut down to keep it under `limit` bytes (default
    `MAX_MESSAGE`, less room for the JSON-RPC envelope)."""
    limit = (MAX_MESSAGE - 1024) if limit is None else limit
    line = _json(event)
    if _size(line) <= limit:
        return line, False
    fixed = {name: event[name] for name in ("type", "seq", "run_path") if name in event}
    data = {name: value for name, value in event.items() if name not in fixed}
    shortened = {**fixed, **cut(data, limit - len(_json(fixed)) - 256)}
    line = _json(shortened)
    if _size(line) > limit:  # many small values: every data field goes
        line = _json({**fixed, **{name: {"$truncated": len(_json(value)), "preview": ""} for name, value in data.items()}})
    return line, True


def frame_event(line: str) -> str:
    """An encoded event as the channel's notification."""
    return '{"jsonrpc":"2.0","method":"event","params":' + line + "}"


# --- the writer ---------------------------------------------------------------------------------------------------


class LineWriter:
    """A bounded queue of lines and the task that writes them (built on the event loop). `put` may be called from any
    thread; it never waits. `write` gets the queued lines as one block of bytes."""

    def __init__(
        self,
        write: Callable[[bytes], Awaitable[None]],
        *,
        max_lines: int = MAX_QUEUED_LINES,
        max_bytes: int = MAX_QUEUED_BYTES,
        on_drop: Callable[[int], None] | None = None,
        on_error: Callable[[BaseException], None] | None = None,
    ) -> None:
        self._write = write
        self.max_lines = max_lines
        self.max_bytes = max_bytes
        self._on_drop = on_drop
        self._on_error = on_error
        self._lines: deque[bytes] = deque()
        self._bytes = 0
        self._lock = threading.Lock()
        self._loop = asyncio.get_running_loop()
        self._thread = threading.get_ident()
        self._wake = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._closed = False
        self.dropped = 0  # every event dropped so far
        self._unreported = 0
        self._task = self._loop.create_task(self._run())

    def put(self, line: str, essential: bool = False) -> bool:
        """Queues one line; False when it was dropped (the queue is full and the line not essential) or the writer is
        closed."""
        data = (line + "\n").encode("utf-8")
        with self._lock:
            if self._closed:
                return False
            if not essential and (len(self._lines) >= self.max_lines or self._bytes + len(data) > self.max_bytes):
                self.dropped += 1
                self._unreported += 1
                return False
            self._lines.append(data)
            self._bytes += len(data)
        if threading.get_ident() == self._thread:
            self._idle.clear()
            self._wake.set()
        else:
            try:
                self._loop.call_soon_threadsafe(self._woken)
            except RuntimeError:
                with self._lock:
                    self._closed = True
                    self._lines.clear()
                    self._bytes = 0
                return False
        return True

    def _woken(self) -> None:
        self._idle.clear()
        self._wake.set()

    async def _run(self) -> None:
        try:
            while True:
                await self._wake.wait()
                self._wake.clear()
                while True:
                    with self._lock:
                        batch, self._lines, self._bytes = list(self._lines), deque(), 0
                        dropped, self._unreported = self._unreported, 0
                    if batch:
                        await self._write(b"".join(batch))
                    if dropped and self._on_drop is not None:
                        self._on_drop(dropped)
                    if not batch:
                        break
                with self._lock:
                    if not self._lines:
                        self._idle.set()
        except asyncio.CancelledError:
            raise
        except (OSError, RuntimeError, ValueError) as error:  # the other side is gone: nothing more can be written
            with self._lock:
                self._closed = True
                self._lines.clear()
                self._bytes = 0
            self._idle.set()
            if self._on_error is not None:
                self._on_error(error)

    async def flush(self, timeout: float) -> bool:
        """Waits until everything queued (including cross-thread puts) is written; False on timeout."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, timeout)
        while True:
            with self._lock:
                has_pending = bool(self._lines)
                closed = self._closed
            if closed and not has_pending:
                return True
            if not has_pending and self._idle.is_set():
                return True
            if has_pending:
                self._idle.clear()
                self._wake.set()
            remaining = deadline - loop.time()
            if remaining <= 0:
                return False
            try:
                await asyncio.wait_for(self._idle.wait(), remaining)
            except asyncio.TimeoutError:
                return False

    async def close(self, timeout: float = 2.0) -> None:
        """Writes what is queued (for at most `timeout` seconds), then stops the writer task."""
        if not self._task.done():
            await self.flush(timeout)
        with self._lock:
            self._closed = True
        self._task.cancel()
        with suppress(asyncio.CancelledError):
            await self._task


# --- commands -----------------------------------------------------------------------------------------------------


def _text(params: Mapping[str, Any], name: str) -> str:
    value = params.get(name)
    if not isinstance(value, str) or not value:
        raise RpcError(INVALID_PARAMS, f"{name}: a non-empty string is required")
    return value


def _check_debug(method: str, params: Mapping[str, Any]) -> None:
    if method == "set_breakpoints":
        nodes = params.get("nodes")
        if not isinstance(nodes, list) or not all(isinstance(node, str) for node in nodes):
            raise RpcError(INVALID_PARAMS, "nodes: a list of node ids is required")
    elif method == "focus":
        _text(params, "run_path")
        if "path" in params and params["path"] is not None and not isinstance(params["path"], str):
            raise RpcError(INVALID_PARAMS, "path: a string is required")
    elif "run_path" in params and not isinstance(params["run_path"], str):
        raise RpcError(INVALID_PARAMS, "run_path: a string is required")


def _cmd_fire(rt: Runtime, params: dict[str, Any]) -> dict[str, Any]:
    node = _text(params, "node")
    handler = rt.fire.get(node)
    if handler is None:
        raise RpcError(CANNOT_FIRE, f"{node} cannot be fired")
    try:
        handler(params.get("payload"))
    except AnswerRejected as error:  # approval_rejected said why
        raise RpcError(ANSWER_REJECTED, str(error), {"outcome": error.outcome}) from None
    except LookupError as error:  # an asker with no question pending
        raise RpcError(CANNOT_FIRE, str(error.args[0]) if error.args else str(error)) from None
    return {}


def _cmd_answer(rt: Runtime, params: dict[str, Any]) -> dict[str, Any]:
    request = _text(params, "request")
    if "answer" not in params:
        raise RpcError(INVALID_PARAMS, "answer: required (null is an answer too)")
    outcome = rt.approvals.answer(request, params["answer"], channel="ide")
    if outcome != "answered":  # the approval_rejected event says why too
        raise RpcError(ANSWER_REJECTED, f"approval {request}: {outcome}", {"outcome": outcome})
    return {"outcome": outcome}


def _cmd_resume(rt: Runtime, params: dict[str, Any], seq: int) -> dict[str, Any]:
    pace = params.get("pace")
    if pace is not None and (isinstance(pace, bool) or not isinstance(pace, (int, float)) or pace < 0):
        raise RpcError(INVALID_PARAMS, "pace: seconds (0 or more) are required")
    rt.debug.resume(pace)
    return {"seq": seq}


def _cmd_debug(rt: Runtime, method: str, params: dict[str, Any], seq: int) -> dict[str, Any]:
    _check_debug(method, params)
    if not CAPABILITIES["debug"]:
        raise RpcError(NOT_IMPLEMENTED, f"{method} is not implemented yet (capabilities.debug is false)")
    if method == "set_breakpoints":
        rt.debug.set_breakpoints(params["nodes"])
        return {}
    if method == "pause":
        rt.debug.pause()
        return {"seq": seq}
    if method == "focus":  # switch stepping focus to this held run (and optional place path)
        try:
            return {"node": rt.debug.focus_on(params["run_path"], params.get("path")), "seq": seq}
        except LookupError as error:
            raise RpcError(INVALID_PARAMS, str(error)) from None
    return {"node": rt.debug.step(into=method == "step_into"), "seq": seq}


def command(rt: Runtime, method: str, params: Any = None) -> Any:
    """Runs one command of the IDE on the event loop thread (the reader task calls it) and returns its result; raises
    `RpcError` for the error reply. Tests call it directly, as the IDE would."""
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise RpcError(INVALID_PARAMS, "params: an object is required")
    if method == "fire":
        return _cmd_fire(rt, params)
    if method == "answer":
        return _cmd_answer(rt, params)
    # `seq` in a resume / pause / step / step_into / focus result: the last event sent before the command took effect.
    # A stop it leads to (`paused`, `waiting`, `idle`, ...) comes later; one with seq <= it was there already.
    seq = rt.events.seq
    if method == "resume":
        return _cmd_resume(rt, params, seq)
    if method in DEBUG_COMMANDS:
        return _cmd_debug(rt, method, params, seq)
    if method == "stop":
        rt.stop("stop")
        return {}
    raise RpcError(METHOD_NOT_FOUND, f"unknown method {method!r}")


# --- the connection -----------------------------------------------------------------------------------------------


def parse_address(address: str) -> tuple[str, int]:
    """'127.0.0.1:5000' as (host, port)."""
    host, _, port = address.rpartition(":")
    try:
        number = int(port)
    except ValueError:
        number = -1
    if not host or not 0 < number < 65536:
        raise IdeError(f"--ide {address!r}: HOST:PORT is required")
    return host.strip("[]"), number


class IdeConnection:
    """The runtime's end of the channel: a wire of the event bus, and the reader of the IDE's commands.

    rt: the runtime the commands go to (`command`); None in the warm process before a program is loaded (`warm`).
    commands / lost: who answers a command and what a lost connection does, when not `rt` (the warm process).
    """

    def __init__(self, rt: Runtime | None, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.rt = rt
        self.commands: Callable[[str, Any], Any] | None = None
        self.lost: Callable[[], None] | None = None
        self._reader = reader
        self._writer = writer
        self._closing = False
        self._reading: asyncio.Task[None] | None = None
        self._pending: set[asyncio.Task[None]] = set()
        self.output = LineWriter(self._send, on_drop=self._dropped, on_error=self._lost)

    @classmethod
    async def open(
        cls, rt: Runtime | None, address: str, token: str, *, timeout: float = HELLO_TIMEOUT, capabilities: Mapping[str, Any] | None = None
    ) -> IdeConnection:
        """Connects to the IDE, says hello and starts reading its commands. Raises `IdeError` when it cannot."""
        host, port = parse_address(address)
        try:
            reader, writer = await asyncio.open_connection(host, port, limit=MAX_MESSAGE + 1)
        except OSError as error:
            raise IdeError(f"cannot reach the IDE at {address}: {error}") from None
        connection = cls(rt, reader, writer)
        try:
            await connection._hello(token, timeout, capabilities or CAPABILITIES)
        except BaseException:
            await connection.close(0)
            raise
        connection._reading = asyncio.get_running_loop().create_task(connection._read())
        return connection

    async def _send(self, data: bytes) -> None:
        self._writer.write(data)
        await self._writer.drain()

    def _message(self, message: Mapping[str, Any]) -> None:
        self.output.put(_json({"jsonrpc": "2.0", **message}), essential=True)

    async def _hello(self, token: str, timeout: float, capabilities: Mapping[str, Any]) -> None:
        from mbse_runtime.ir.load import IR_VERSION  # the only version it loads (ir.check refuses any other)

        self._message(
            {
                "id": 0,
                "method": "hello",
                "params": {
                    "protocol": PROTOCOL,
                    "token": token,
                    "runtime_version": __version__,
                    "ir_version": IR_VERSION,
                    "pid": os.getpid(),
                    "capabilities": dict(capabilities),
                },
            }
        )
        try:
            line = await asyncio.wait_for(self._reader.readline(), timeout)
        except asyncio.TimeoutError:
            raise IdeError(f"the IDE did not answer hello within {timeout:g} s") from None
        except (OSError, ValueError) as error:
            raise IdeError(f"the IDE channel failed during hello: {error}") from None
        if not line:
            raise IdeError("the IDE closed the channel: it did not accept this runtime (a wrong MBSE_IDE_TOKEN?)")
        try:
            reply = json.loads(line)
        except ValueError:
            raise IdeError("the IDE answered hello with something that is not JSON") from None
        result = reply.get("result") if isinstance(reply, dict) and reply.get("id") == 0 else None
        if not isinstance(result, dict):
            raise IdeError(f"the IDE refused hello: {reply.get('error') if isinstance(reply, dict) else reply}")
        if result.get("protocol") != PROTOCOL:
            raise IdeError(f"the IDE speaks protocol {result.get('protocol')!r}, this runtime {PROTOCOL}")

    # the wire ------------------------------------------------------------------------------------------------------

    def put(self, line: str, essential: bool = False) -> bool:
        return self.output.put(frame_event(line), essential)

    def _dropped(self, count: int) -> None:
        if self.rt is not None:
            self.rt.events.emit(
                "log",
                run_path="",
                level="warning",
                message=f"{count} events were not sent: the IDE fell behind ({self.output.dropped} so far)",
            )

    def _lost(self, error: BaseException) -> None:
        if not self._closing:
            log.warning("the IDE channel failed: %s", error)
            self._disconnected()

    def _disconnected(self) -> None:
        if self.lost is not None:
            self.lost()
        elif self.rt is not None:
            self.rt.stop("disconnected")

    # commands ------------------------------------------------------------------------------------------------------

    async def _read(self) -> None:
        try:
            while True:
                try:
                    line = await self._reader.readline()
                except ValueError as error:
                    if "not found" in str(error):
                        log.warning("newline-free input from the IDE exceeded %d bytes; closing the channel", MAX_MESSAGE)
                        break
                    log.warning("a message from the IDE was over %d bytes and was dropped", MAX_MESSAGE)
                    continue
                except OSError:
                    line = b""
                if not line:
                    break
                if line.strip():
                    self._dispatch(line)
        finally:
            if not self._closing:
                self._disconnected()

    def _dispatch(self, raw: bytes) -> None:
        try:
            message = json.loads(raw)
        except ValueError:
            self._message({"id": None, "error": {"code": PARSE_ERROR, "message": "not JSON"}})
            return
        if not isinstance(message, dict) or not isinstance(message.get("method", ""), str):
            self._message({"id": None, "error": {"code": INVALID_REQUEST, "message": "not a JSON-RPC request"}})
            return
        method = message.get("method")
        if method is None:
            return  # a reply: the runtime asks nothing after hello
        try:
            if self.commands is not None:
                result = self.commands(method, message.get("params"))
            elif self.rt is not None:
                result = command(self.rt, method, message.get("params"))
            else:
                raise RpcError(NOT_LOADED, "no program is loaded")
        except Exception as error:
            self._reply(method, message, error=error)
            return
        if inspect.isawaitable(result):  # answered once it is done (the warm process: a command while a program loads)
            if len(self._pending) >= MAX_PENDING_COMMANDS:
                if inspect.iscoroutine(result):
                    result.close()
                self._reply(method, message, error=RpcError(INTERNAL_ERROR, "too many pending commands"))
                return
            task = asyncio.create_task(self._reply_later(method, message, result))
            self._pending.add(task)
            task.add_done_callback(self._pending.discard)
            return
        self._reply(method, message, result=result)

    async def _reply_later(self, method: str, message: Mapping[str, Any], pending: Awaitable[Any]) -> None:
        try:
            result = await pending
        except asyncio.CancelledError:  # the channel is closing
            return
        except Exception as error:  # every outcome is a reply
            self._reply(method, message, error=error)
            return
        self._reply(method, message, result=result)

    def _reply(self, method: str, message: Mapping[str, Any], *, result: Any = None, error: BaseException | None = None) -> None:
        request_id = message.get("id")
        if isinstance(error, RpcError):
            reply: dict[str, Any] = {"code": error.code, "message": str(error)}
            if error.data is not None:
                reply["data"] = error.data
            if "id" in message:
                self._message({"id": request_id, "error": reply})
            return
        if error is not None:
            if not isinstance(error, Exception):
                raise error
            log.error("command %s failed", method, exc_info=error)  # a command must never take the channel down
            if "id" in message:
                self._message({"id": request_id, "error": {"code": INTERNAL_ERROR, "message": f"{type(error).__name__}: {error}"}})
            return
        if "id" in message:
            self._message({"id": request_id, "result": result})

    async def close(self, timeout: float = 2.0) -> None:
        """Sends what is queued (for at most `timeout` seconds) and closes the connection."""
        self._closing = True
        await self.output.close(timeout)
        if self._reading is not None:
            self._reading.cancel()
            with suppress(asyncio.CancelledError):
                await self._reading
        pending = list(self._pending)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._writer.close()
        with suppress(OSError, asyncio.TimeoutError):
            await asyncio.wait_for(self._writer.wait_closed(), 1.0)


class EventsFile:
    """The events file: every event as one JSON line, written in a thread of its own. It never drops one."""

    def __init__(self, path: str, stream: BinaryIO) -> None:
        self.path = path
        self._file = stream
        self.output = LineWriter(self._write, on_error=self._failed)

    async def _write(self, data: bytes) -> None:
        await asyncio.to_thread(self._write_now, data)

    def _write_now(self, data: bytes) -> None:
        self._file.write(data)
        self._file.flush()

    def _failed(self, error: BaseException) -> None:
        log.warning("the events file %s: %s", self.path, error)

    def put(self, line: str, essential: bool = False) -> bool:
        return self.output.put(line, essential=True)

    async def close(self) -> None:
        await self.output.close(10.0)


@asynccontextmanager
async def attached(rt: Runtime, given: IdeConnection | None = None) -> AsyncGenerator[IdeConnection | None, None]:
    """The wires of a program's run: the events file (`--events`) and the IDE channel (`--ide`), open while it runs.
    `given`: the warm process's channel, already open and wired (`warm`): it is used as it is, and not closed."""
    removers: list[Callable[[], None]] = []
    events_file: EventsFile | None = None
    connection: IdeConnection | None = None
    with ExitStack() as stack:
        try:
            path = rt.config.events_path
            if path:
                try:
                    stream = stack.enter_context(await asyncio.to_thread(Path(path).open, "wb"))
                except OSError as error:
                    raise IdeError(f"--events {path}: {error}") from None
                events_file = EventsFile(path, stream)
                removers.append(rt.events.add_wire(events_file))
            address = rt.config.ide_address
            if given is not None:
                yield given
                return
            if address:
                connection = await IdeConnection.open(rt, address, rt.config.ide_token)
                removers.append(rt.events.add_wire(connection))
            yield connection
        finally:
            for remove in removers:
                remove()
            if connection is not None:
                await connection.close()
            if events_file is not None:
                await events_file.close()
