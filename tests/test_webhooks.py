# SPDX-License-Identifier: Apache-2.0
"""The HTTP server: webhook triggers as today, and POST /approvals/<id>."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from mbse_runtime import approvals, context, webhooks
from mbse_runtime.clock import POLL
from mbse_runtime.context import runtime as current


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    for name in ("MBSE_APPROVAL", "MBSE_TIME_SCALE", "MBSE_WEBHOOK_PORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MBSE_CONFIG", str(tmp_path / "none.toml"))
    current().settings.reload()
    yield
    current().hooks.use(None)


async def http(
    port: int, method: str, path: str, body: bytes | str | None = None, headers: dict[str, str] | None = None
) -> tuple[int, bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    data = body.encode() if isinstance(body, str) else (body or b"")
    lines = [f"{method} {path} HTTP/1.1", "Host: x", f"Content-Length: {len(data)}", *(f"{k}: {v}" for k, v in (headers or {}).items())]
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode() + data)
    await writer.drain()
    raw = await reader.read()
    writer.close()
    head, _, payload = raw.partition(b"\r\n\r\n")
    return int(head.split()[1]), payload


class Quiet:
    name = "t"

    def __init__(self) -> None:
        self.sent: list[approvals.ApprovalRequest] = []

    async def send(self, request):
        self.sent.append(request)

    async def settled(self, request, outcome):
        return None


async def until(condition) -> None:
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(POLL)
    raise AssertionError("condition not reached")


def test_trigger_paths_behave_as_today():
    queue: asyncio.Queue = asyncio.Queue()

    async def scenario():
        current().webhooks.register("/hook", queue)
        assert current().webhooks.paths() == ["/hook"]
        port = await current().webhooks.start(0)
        try:
            assert await http(port, "POST", "/hook", '{"id": 1}') == (202, b"")
            assert await http(port, "POST", "/hook?x=1", "plain text") == (202, b"")
            assert await http(port, "POST", "/hook") == (202, b"")
            assert (await http(port, "GET", "/hook"))[0] == 405
            assert (await http(port, "POST", "/other", "{}"))[0] == 404
            assert (await http(port, "GET", "/other"))[0] == 404
            assert (await http(port, "POST", "/hook", b"\xff\xfe"))[0] == 400  # not UTF-8
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b"garbage\r\n\r\n")
            assert (await reader.read()).startswith(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n")
            writer.close()
            assert (await http(port, "POST", "/hook", "x" * (webhooks.MAX_BODY + 1)))[0] == 413
        finally:
            await current().webhooks.stop()
        return [queue.get_nowait() for _ in range(3)]

    assert asyncio.run(scenario()) == [{"id": 1}, "plain text", None]


def test_serve_prints_todays_listening_line(capsys):
    async def scenario():
        current().webhooks.register("/b", asyncio.Queue())
        current().webhooks.register("/a", asyncio.Queue())
        task = asyncio.create_task(current().webhooks.serve(port=0))
        await until(lambda: current().webhooks.snapshot()["port"])
        port = current().webhooks.snapshot()["port"]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return port

    port = asyncio.run(scenario())
    assert f"[webhook] listening on http://127.0.0.1:{port} for POST /a, /b\n" in capsys.readouterr().err


def test_approval_route_status_codes():
    chan = Quiet()
    current().hooks.use(SimpleNamespace(APPROVAL_CHANNELS={"t": chan}))

    async def asker(path: str, **kwargs: Any) -> Any:
        context.RUN.set(context.RunInfo(path, "Main"))
        return await approvals.ask("n1", "Ship", "ship it?", channels=["t"], **kwargs)

    async def scenario():
        port = await current().webhooks.start(0)
        try:
            task = asyncio.create_task(asker("Main#1", options=["yes", "no"]))
            await until(lambda: chan.sent)
            request = chan.sent[0]
            url = f"/approvals/{request.id}"
            good = {"token": request.token, "answer": "yes", "by": "ann"}
            assert (await http(port, "GET", url))[0] == 405
            assert (await http(port, "PUT", url, json.dumps(good)))[0] == 405
            assert (await http(port, "POST", "/approvals/nope", json.dumps(good)))[0] == 404
            assert (await http(port, "POST", url, json.dumps({**good, "token": "bad"})))[0] == 403
            assert (await http(port, "POST", url, json.dumps({"answer": "yes"})))[0] == 403  # no token at all
            assert (await http(port, "POST", url, json.dumps({**good, "answer": "maybe"})))[0] == 400
            assert (await http(port, "POST", url, "not json"))[0] == 400
            assert (await http(port, "POST", url, json.dumps({"token": request.token})))[0] == 400  # no answer
            assert approvals.pending() == [request]  # nothing above settled it
            status, payload = await http(port, "POST", url, json.dumps(good))
            assert (status, json.loads(payload)) == (200, {"result": "answered"})
            assert await task == "yes"
            assert (await http(port, "POST", url, json.dumps(good)))[0] == 409  # reused token
            assert (await http(port, "POST", url, json.dumps({**good, "token": "bad"})))[0] == 403

            bearer = asyncio.create_task(asker("Main#2"))  # token in the Authorization header, any answer
            await until(lambda: len(chan.sent) == 2)
            second = chan.sent[1]
            head = {"Authorization": f"Bearer {second.token}"}
            assert (await http(port, "POST", f"/approvals/{second.id}", json.dumps({"answer": {"n": 5}}), head))[0] == 200
            assert await bearer == {"n": 5}

            monkey_scale = asyncio.create_task(asker("Main#3", timeout=0.05, default="d"))  # real seconds: scale 1
            await until(lambda: len(chan.sent) == 3)
            third = chan.sent[2]
            assert await monkey_scale == "d"
            assert (await http(port, "POST", f"/approvals/{third.id}", json.dumps({"token": third.token, "answer": "x"})))[0] == 410
        finally:
            await current().webhooks.stop()

    asyncio.run(scenario())


def test_approval_route_body_cap_and_by_is_recorded():
    chan = Quiet()
    current().hooks.use(SimpleNamespace(APPROVAL_CHANNELS={"t": chan}))
    seen: list[dict[str, Any]] = []

    remove = current().events.add_sink(seen.append)

    async def scenario():
        port = await current().webhooks.start(0)
        try:
            context.RUN.set(context.RunInfo("Main#1", "Main"))
            task = asyncio.create_task(approvals.ask("n1", "Ship", "ship it?", channels=["t"]))
            await until(lambda: chan.sent)
            request = chan.sent[0]
            big = json.dumps({"token": request.token, "answer": "y" * webhooks.MAX_BODY})
            assert (await http(port, "POST", f"/approvals/{request.id}", big))[0] == 413
            await http(port, "POST", f"/approvals/{request.id}", json.dumps({"token": request.token, "answer": "ok", "by": "carol"}))
            await task
        finally:
            await current().webhooks.stop()

    try:
        asyncio.run(scenario())
    finally:
        remove()
    answered = next(e for e in seen if e["type"] == "approval_answered")
    assert answered["by"] == "carol" and answered["channel"] == "webhook"


def test_ensure_serving_starts_one_shared_server(monkeypatch):
    monkeypatch.setenv("MBSE_WEBHOOK_PORT", "0")

    async def scenario():
        assert await current().webhooks.ensure_serving() is True
        first = current().webhooks.snapshot()["port"]
        assert await current().webhooks.ensure_serving() is True
        assert current().webhooks.snapshot()["port"] == first
        assert current().webhooks.base_url() == f"http://127.0.0.1:{first}"
        await current().webhooks.stop()
        assert current().webhooks.snapshot()["port"] is None

    asyncio.run(scenario())


def test_a_chunked_body_is_read_like_a_content_length_one():
    queue: asyncio.Queue = asyncio.Queue()

    async def post(port: int, chunks: bytes) -> bytes:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"POST /hook HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n" + chunks)
        await writer.drain()
        raw = await reader.read()
        writer.close()
        return raw.split(b"\r\n", 1)[0]

    async def scenario():
        current().webhooks.register("/hook", queue)
        port = await current().webhooks.start(0)
        try:
            assert await post(port, b"5\r\n{\"id\"\r\n4;ext=1\r\n: 1}\r\n0\r\nX-Trailer: t\r\n\r\n") == b"HTTP/1.1 202 Accepted"
            assert await post(port, b"0\r\n\r\n") == b"HTTP/1.1 202 Accepted"  # an empty chunked body queues None
            too_big = webhooks.MAX_BODY + 1
            assert await post(port, f"{too_big:x}\r\n".encode() + b"x" * too_big + b"\r\n0\r\n\r\n") == b"HTTP/1.1 413 Payload Too Large"
            assert await post(port, b"zz\r\n") == b"HTTP/1.1 400 Bad Request"
        finally:
            await current().webhooks.stop()
        return [queue.get_nowait() for _ in range(2)]

    assert asyncio.run(scenario()) == [{"id": 1}, None]
