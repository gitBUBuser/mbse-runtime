# SPDX-License-Identifier: Apache-2.0
"""The runtime's small HTTP server: webhook triggers (a POST queues its JSON body) and approval answers
(POST /approvals/<id>). Binds 127.0.0.1. The port: `RuntimeConfig.webhook_port_in_force()` (MBSE_WEBHOOK_PORT; a
runtime built in code takes any free one, `python -m <pkg>` 8765); `address` is the one actually bound.

Triggers answer: 404 for an unknown path, 405 for a registered path that is not a POST, 202 once the body is queued
(an empty body queues None), 400 for a request that cannot be parsed, 413 for a body over 64 KiB. The HTTP is
minimal: one request per connection; a body comes with Content-Length or `Transfer-Encoding: chunked`.

POST /approvals/<id> takes {"token", "answer", "by"} (the token may instead be `Authorization: Bearer <token>`) and
replies 200 answered, 400 not valid JSON or not one of the options, 403 bad token, 404 unknown id, 409 already
settled, 410 expired. Any other method on /approvals/... is 405. The reply body is {"result": "<outcome>"}.

One `WebhookServer` belongs to one runtime: `serve` (the program, for triggers) and `ensure_serving` (the webhook
approval channel) share its one listening socket.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
import urllib.parse
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.webhooks")

MAX_BODY = 64 * 1024
MAX_HEADERS = 100
MAX_CHUNKS = 4096
MAX_CONNECTIONS = 64
DRAIN_TIMEOUT = 10.0
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_ALLOWED_FETCH_SITES = frozenset({"same-origin", "same-site", "none"})
_BLANK = (b"\r\n", b"\n", b"")  # a line that ends the headers or trailers (b"": the client closed)
_ROUTE_STATUS = {
    "answered": "200 OK",
    "not-an-option": "400 Bad Request",
    "bad-token": "403 Forbidden",
    "unknown": "404 Not Found",
    "settled": "409 Conflict",
    "expired": "410 Gone",
}


class _TooLarge(Exception):
    pass


def _is_cross_origin(headers: dict[str, str]) -> bool:
    """Defends against cross-origin browser CSRF against localhost while allowing curl and non-browser clients."""
    fetch_site = headers.get("sec-fetch-site", "").strip().lower()
    if fetch_site and fetch_site not in _ALLOWED_FETCH_SITES:
        return True
    origin = headers.get("origin", "").strip()
    if not origin:
        return False
    if origin.lower() == "null":
        return True
    parsed = urllib.parse.urlsplit(origin)
    return parsed.scheme.lower() not in ("http", "https") or (parsed.hostname or "").lower() not in _LOOPBACK_HOSTS


async def _read_request(reader: asyncio.StreamReader) -> tuple[str, str, dict[str, str], bytes]:
    method, target, _ = (await reader.readline()).decode("latin-1").split(maxsplit=2)
    headers: dict[str, str] = {}
    header_count = 0
    length = 0
    while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
        header_count += 1
        if header_count > MAX_HEADERS:
            raise ValueError("too many headers")
        name, _, value = line.decode("latin-1").partition(":")
        headers[name.strip().lower()] = value.strip()
    if "chunked" in headers.get("transfer-encoding", "").lower():
        return method, target, headers, await _read_chunked(reader)
    if "content-length" in headers:
        length = int(headers["content-length"] or 0)
    if length < 0:
        raise ValueError("negative length")
    if length > MAX_BODY:
        raise _TooLarge
    body = await reader.readexactly(length) if length else b""
    return method, target, headers, body


async def _read_chunked(reader: asyncio.StreamReader) -> bytes:
    """A `Transfer-Encoding: chunked` body: hex-sized chunks up to a zero-size one, then bounded optional trailers.
    The same MAX_BODY cap as a Content-Length body."""
    body = bytearray()
    chunks = 0
    while True:
        chunks += 1
        if chunks > MAX_CHUNKS:
            raise ValueError("too many chunks")
        size_line = (await reader.readline()).split(b";", 1)[0].strip()  # a chunk extension after ";" is ignored
        if not size_line:
            raise ValueError("missing chunk size")
        size = int(size_line, 16)
        if size < 0:
            raise ValueError("negative chunk size")
        if size == 0:
            trailers = 0
            while (await reader.readline()) not in _BLANK:  # bounded trailers
                trailers += 1
                if trailers > MAX_HEADERS:
                    raise ValueError("too many trailers")
            return bytes(body)
        if len(body) + size > MAX_BODY:
            raise _TooLarge
        body += await reader.readexactly(size)
        if (await reader.readline()) not in _BLANK[:2]:
            raise ValueError("chunk not followed by CRLF")


class WebhookServer:
    """The HTTP server of one runtime: its trigger routes, its socket and the address it is bound to."""

    def __init__(self, rt: Runtime, host: str = "127.0.0.1", *, max_connections: int = MAX_CONNECTIONS) -> None:
        self._rt = rt
        self.host = host
        self._max_connections = max_connections
        self._active = 0
        self._triggers: dict[str, asyncio.Queue[Any]] = {}
        self._server: asyncio.AbstractServer | None = None
        self._port: int | None = None

    # --- routes --------------------------------------------------------------------------------------------------

    def register(self, path: str, queue: asyncio.Queue[Any]) -> None:
        """A webhook trigger: a POST to `path` puts its body (JSON when it parses, else the text) on `queue`."""
        self._triggers[path] = queue

    def unregister(self, path: str) -> None:
        self._triggers.pop(path, None)

    def paths(self) -> list[str]:
        return sorted(self._triggers)

    # --- the socket ----------------------------------------------------------------------------------------------

    def configured_port(self) -> int:
        return self._rt.config.webhook_port_in_force()

    @property
    def address(self) -> tuple[str, int] | None:
        """(host, port) while serving, else None."""
        if self._server is not None and self._server.is_serving() and self._port is not None:
            return self.host, self._port
        return None

    def base_url(self) -> str:
        """The URL the server answers on (the configured port when it is not running yet)."""
        address = self.address
        host, port = address if address is not None else (self.host, self.configured_port())
        return f"http://{host}:{port}"

    async def start(self, port: int | None = None) -> int:
        """Starts listening on `port` (default: the configured one; 0 = any free port) and returns the port bound.
        The caller stops it (`stop`)."""
        server = await asyncio.start_server(self._handle, self.host, self.configured_port() if port is None else port)
        self._server = server
        bound: int = server.sockets[0].getsockname()[1]
        self._port = bound
        return bound

    async def stop(self) -> None:
        if self._server is not None:
            server, self._server, self._port = self._server, None, None
            server.close()
            await server.wait_closed()

    async def ensure_serving(self) -> bool:
        """Starts the server in the background when it is not running (the webhook approval channel needs it).
        Returns False, logging a warning, when the port cannot be bound."""
        if self.address is not None:
            return True
        try:
            await self.start()
        except OSError as error:
            log.warning("cannot serve approval answers on %s:%s: %s", self.host, self.configured_port(), error)
            return False
        return True

    async def serve(self, port: int | None = None) -> None:
        """Serves until cancelled, printing the `[webhook] listening on ...` line to stderr and emitting
        `webhook_listening` (its host, the port bound and the paths). Stopping it stops the server, the approval
        channel's included."""
        if self.address is None:
            await self.start(port)
        if self._server is None or self._port is None:
            raise RuntimeError("webhook server failed to start")
        listed = ", ".join(self.paths()) or "/approvals/<id>"
        sys.stderr.write(f"[webhook] listening on http://{self.host}:{self._port} for POST {listed}\n")
        self._rt.events.emit("webhook_listening", run_path="", host=self.host, port=self._port, paths=self.paths())
        try:
            async with self._server:
                await self._server.serve_forever()
        finally:
            await self.stop()

    def snapshot(self) -> dict[str, Any]:
        """Registered paths and the listening port (diagnostics, tests)."""
        address = self.address
        return {"paths": self.paths(), "port": address[1] if address else None}

    # --- requests ------------------------------------------------------------------------------------------------

    def _approval_route(self, request_id: str, headers: dict[str, str], body: bytes) -> tuple[str, bytes]:
        try:
            payload = json.loads(body.decode("utf-8")) if body else None
        except ValueError:
            payload = None
        if not isinstance(payload, dict) or "answer" not in payload:
            return "400 Bad Request", b'{"result": "bad-request"}'
        token = payload.get("token")
        authorization = headers.get("authorization", "")
        if token is None and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
        result = self._rt.approvals.answer(
            request_id, payload["answer"], channel="webhook", by=str(payload.get("by") or ""), token=str(token or "")
        )
        return _ROUTE_STATUS.get(result, "400 Bad Request"), json.dumps({"result": result}).encode()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._active >= self._max_connections:
            try:
                with contextlib.suppress(OSError, asyncio.TimeoutError):
                    await asyncio.wait_for(reader.read(4096), 0.05)
                writer.write(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await asyncio.wait_for(writer.drain(), DRAIN_TIMEOUT)
                if writer.can_write_eof():
                    writer.write_eof()
            except (ConnectionError, asyncio.TimeoutError):
                pass
            finally:
                writer.close()
                with contextlib.suppress(OSError, asyncio.TimeoutError):
                    await asyncio.wait_for(writer.wait_closed(), 5.0)
            return
        self._active += 1
        status = "400 Bad Request"
        payload = b""
        try:
            try:
                method, target, headers, body = await asyncio.wait_for(_read_request(reader), 15)
                if _is_cross_origin(headers):
                    status = "403 Forbidden"
                else:
                    path = target.split("?")[0]
                    if path.startswith("/approvals/") and len(path) > len("/approvals/"):
                        if method != "POST":
                            status = "405 Method Not Allowed"
                        else:
                            status, payload = self._approval_route(path[len("/approvals/") :], headers, body)
                    else:
                        events = self._triggers.get(path)
                        if events is None:
                            status = "404 Not Found"
                        elif method != "POST":
                            status = "405 Method Not Allowed"
                        else:
                            text = body.decode("utf-8")
                            try:
                                data = json.loads(text) if text else None
                            except ValueError:
                                data = text
                            try:
                                events.put_nowait(data)
                                status = "202 Accepted"
                            except asyncio.QueueFull:
                                status = "429 Too Many Requests"
            except _TooLarge:
                status = "413 Payload Too Large"
            except (ValueError, ConnectionError, asyncio.IncompleteReadError, asyncio.TimeoutError):
                pass
            try:
                head = f"HTTP/1.1 {status}\r\nContent-Length: {len(payload)}\r\n"
                if payload:
                    head += "Content-Type: application/json\r\n"
                writer.write((head + "Connection: close\r\n\r\n").encode() + payload)
                await asyncio.wait_for(writer.drain(), DRAIN_TIMEOUT)
            except (ConnectionError, asyncio.TimeoutError):
                pass
        finally:
            self._active -= 1
            writer.close()
            with contextlib.suppress(OSError, asyncio.TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), 5.0)
