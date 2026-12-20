# SPDX-License-Identifier: Apache-2.0
"""The approval broker: requests keyed by id, channels, tokens, timeouts, audit events."""

from __future__ import annotations

import asyncio
import builtins
import hashlib
import hmac
import http.server
import json
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from mbse_runtime import approvals, context, errors, events
from mbse_runtime.approvals import channels
from mbse_runtime.clock import POLL
from mbse_runtime.context import runtime as current


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    for name in (
        "MBSE_APPROVAL",
        "MBSE_IDE",
        "MBSE_TIME_SCALE",
        "MBSE_APPROVAL_TIMEOUT",
        "MBSE_APPROVAL_ON_TIMEOUT",
        "MBSE_APPROVAL_CHANNELS",
        "MBSE_APPROVAL_AUDIT_FILE",
        "MBSE_APPROVAL_WEBHOOK_URL",
        "MBSE_WEBHOOK_PORT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MBSE_CONFIG", str(tmp_path / "none.toml"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    current().settings.reload()
    current().hooks.use(None)
    yield
    current().hooks.use(None)
    current().settings.reload()


class Recorder:
    """A custom channel that records what it is told and never answers by itself."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.sent: list[approvals.ApprovalRequest] = []
        self.settled_calls: list[tuple[approvals.ApprovalRequest, dict[str, Any]]] = []

    async def send(self, request: approvals.ApprovalRequest) -> None:
        self.sent.append(request)

    async def settled(self, request: approvals.ApprovalRequest, outcome: dict[str, Any]) -> None:
        self.settled_calls.append((request, outcome))


def install(*channels: Recorder) -> None:
    current().hooks.use(SimpleNamespace(APPROVAL_CHANNELS={c.name: c for c in channels}))


async def until(condition, limit: int = 500) -> None:
    for _ in range(limit):
        if condition():
            return
        await asyncio.sleep(POLL)
    raise AssertionError("condition not reached")


def at(path: str) -> None:
    context.RUN.set(context.RunInfo(path, path.split("#")[0]))


async def asker(path: str, **kwargs: Any) -> Any:
    at(path)
    kwargs.setdefault("channels", ["t"])
    return await approvals.ask("n1", "Exec approval", "run it?", **kwargs)


@pytest.mark.parametrize("first", [0, 1])
def test_two_concurrent_asks_at_one_node_are_independent(first):
    chan = Recorder("t")
    install(chan)

    async def scenario():
        tasks = [asyncio.create_task(asker(p, options=["yes", "no"])) for p in ("Main#1/a[0]", "Main#1/a[1]")]
        await until(lambda: len(chan.sent) == 2)
        by_path = {r.key[0]: r for r in chan.sent}
        assert by_path["Main#1/a[0]"].id != by_path["Main#1/a[1]"].id
        assert len(approvals.pending()) == 2
        order = ["Main#1/a[0]", "Main#1/a[1]"]
        answers = {order[0]: "yes", order[1]: "no"}
        for path in (order[first], order[1 - first]):
            assert approvals.answer(by_path[path].id, answers[path], channel="t") == "answered"
        return await asyncio.gather(*tasks)

    assert asyncio.run(scenario()) == ["yes", "no"]
    assert approvals.pending() == []


def test_first_answer_wins_and_the_other_channels_are_told():
    a, b = Recorder("a"), Recorder("b")
    install(a, b)

    async def scenario():
        task = asyncio.create_task(asker("Main#1", channels=["a", "b"]))
        await until(lambda: a.sent and b.sent)
        request_id = a.sent[0].id
        assert approvals.answer(request_id, {"x": 1}, channel="a", by="ann") == "answered"
        assert approvals.answer(request_id, "late", channel="b") == "settled"
        return await task

    assert asyncio.run(scenario()) == {"x": 1}
    assert a.settled_calls == []  # the answering channel is not told
    assert len(b.settled_calls) == 1
    assert b.settled_calls[0][1]["answer"] == {"x": 1} and b.settled_calls[0][1]["by"] == "ann"


def test_call_numbers_count_per_path_and_node():
    chan = Recorder("t")
    install(chan)

    async def scenario():
        at("Main#1")
        for _ in range(2):
            task = asyncio.create_task(approvals.ask("n1", "x", "q", channels=["t"]))
            await until(approvals.pending)
            approvals.answer(approvals.pending()[0].id, "ok", channel="t")
            await task
        task = asyncio.create_task(approvals.ask("n2", "y", "q", channels=["t"]))
        await until(approvals.pending)
        assert approvals.find(("Main#1", "n2", 1)) is approvals.pending()[0]
        approvals.answer_node("n2", "ok")
        await task

    asyncio.run(scenario())
    assert [r.key for r in chan.sent] == [("Main#1", "n1", 1), ("Main#1", "n1", 2), ("Main#1", "n2", 1)]


def test_tokens_are_checked_single_use_and_expire(monkeypatch):
    chan = Recorder("t")
    install(chan)

    async def scenario():
        task = asyncio.create_task(asker("Main#1"))
        await until(lambda: chan.sent)
        request = chan.sent[0]
        assert approvals.answer(request.id, "yes", channel="webhook", token="nope") == "bad-token"
        assert approvals.answer(request.id, "yes", channel="webhook", token="") == "bad-token"
        assert approvals.answer("unknown-id", "yes", channel="webhook", token=request.token) == "unknown"
        assert approvals.answer(request.id, "yes", channel="webhook", token=request.token) == "answered"
        assert approvals.answer(request.id, "again", channel="webhook", token=request.token) == "settled"
        assert approvals.answer(request.id, "again", channel="webhook", token="nope") == "bad-token"
        assert await task == "yes"

        monkeypatch.setenv("MBSE_TIME_SCALE", "0.01")
        short = asyncio.create_task(asker("Main#2", timeout=5, default="d"))
        await until(lambda: len(chan.sent) == 2)
        second = chan.sent[1]
        assert await short == "d"
        assert approvals.answer(second.id, "late", channel="webhook", token=second.token) == "expired"

    asyncio.run(scenario())


def test_not_an_option_strict_and_lenient():
    chan = Recorder("t")
    install(chan)

    async def scenario():
        strict = asyncio.create_task(asker("Main#1", options=["Yes", "No"]))
        lenient = asyncio.create_task(asker("Main#2", options=["allow once", "deny"], strict=False))
        await until(lambda: len(chan.sent) == 2)
        s, lo = chan.sent
        assert approvals.answer(s.id, "maybe", channel="t") == "not-an-option"
        assert len(approvals.pending()) == 2  # still waiting
        assert approvals.answer(s.id, " yes ", channel="t") == "answered"
        assert approvals.answer(lo.id, "ok", channel="t") == "answered"
        return await strict, await lenient

    assert asyncio.run(scenario()) == ("Yes", "ok")  # an option is returned in its own spelling; a lenient answer as given


def test_timeout_answers_the_default_or_raises(monkeypatch):
    install(Recorder("t"))
    monkeypatch.setenv("MBSE_TIME_SCALE", "0.01")
    assert asyncio.run(asker("Main#1", timeout=10, default="deny")) == "deny"
    assert asyncio.run(asker("Main#1", timeout=10)) is None
    with pytest.raises(errors.ApprovalTimeout):
        asyncio.run(asker("Main#1", timeout=10, fail_on_timeout=True))
    # the setting overrides the step's own rule, both ways
    monkeypatch.setenv("MBSE_APPROVAL_ON_TIMEOUT", "fail")
    with pytest.raises(errors.ApprovalTimeout):
        asyncio.run(asker("Main#1", timeout=10))
    monkeypatch.setenv("MBSE_APPROVAL_ON_TIMEOUT", "default")
    assert asyncio.run(asker("Main#1", timeout=10, fail_on_timeout=True, default=3)) == 3


def test_timeout_from_the_settings_and_duration_texts(monkeypatch, tmp_path):
    install(Recorder("t"))
    monkeypatch.setenv("MBSE_TIME_SCALE", "0")
    config = tmp_path / "mbse.toml"
    config.write_text('[approvals]\ntimeout = "30m"\n', encoding="utf-8")
    monkeypatch.setenv("MBSE_CONFIG", str(config))
    current().settings.reload()
    assert asyncio.run(asker("Main#1", default="d")) == "d"  # scale 0: the 30 minutes pass at once
    assert approvals.parse_duration("30s") == 30 and approvals.parse_duration("2h") == 7200
    assert approvals.parse_duration("30m") == 1800 and approvals.parse_duration(5) == 5.0
    with pytest.raises(ValueError):
        approvals.parse_duration("soon")


def test_mbse_approval_answers_at_once_with_todays_lines(monkeypatch, capsys):
    monkeypatch.setenv("MBSE_APPROVAL", '{"id": 7}')
    assert asyncio.run(asker("Main#1")) == {"id": 7}
    assert "[approval] Exec approval: run it?\n" in capsys.readouterr().err
    monkeypatch.setenv("MBSE_APPROVAL", "allow once")
    assert asyncio.run(asker("Main#1", echo_answer=True)) == "allow once"
    assert "[approval] run it? -> allow once\n" in capsys.readouterr().err
    monkeypatch.setenv("MBSE_APPROVAL", "")
    assert asyncio.run(asker("Main#1")) is None
    monkeypatch.setenv("MBSE_APPROVAL", "maybe")  # outside strict options: the default answers
    assert asyncio.run(asker("Main#1", options=["yes", "no"], default="no")) == "no"


def test_no_console_answers_the_default_at_once(capsys):
    # pytest has no stdin to read: the console withdraws
    assert asyncio.run(approvals.ask("n1", "Approve", "Ship it?")) is None
    err = capsys.readouterr().err
    assert "[approval] Approve: Ship it?\n" in err
    assert "[approval] no console to ask on - answered None (set MBSE_APPROVAL)\n" in err
    assert asyncio.run(approvals.ask("n1", "Approve", "Ship it?", default="no")) == "no"
    assert "answered 'no', the default" in capsys.readouterr().err


def test_console_eof_and_answers(monkeypatch, capsys):

    def at_end(prompt=""):
        raise EOFError

    monkeypatch.setattr(builtins, "input", at_end)
    assert asyncio.run(approvals.ask("n1", "Approve", "Ship it?")) is None
    assert "[approval] no console to ask on - answered None (set MBSE_APPROVAL)\n" in capsys.readouterr().err

    prompts: list[str] = []

    def typed(prompt=""):
        prompts.append(prompt)
        return ["maybe", " 42 "][len(prompts) - 1]

    monkeypatch.setattr(builtins, "input", typed)
    assert asyncio.run(approvals.ask("n1", "Approve", "How many?", options=["1", "42"])) == 42  # parsed like today: JSON when it parses
    assert prompts[0] == "How many? [1 / 42] > "  # asked again after the first answer was refused
    assert len(prompts) == 2


def test_console_asks_one_at_a_time(monkeypatch):
    active: list[str] = []
    overlap: list[int] = []

    def typed(prompt=""):
        active.append(prompt)
        overlap.append(len(active))
        threading.Event().wait(0.05)
        active.remove(prompt)
        return prompt[:1]

    monkeypatch.setattr(builtins, "input", typed)

    async def scenario():
        return await asyncio.gather(approvals.ask("a", "A", "1?"), approvals.ask("b", "B", "2?"))

    assert asyncio.run(scenario()) == [1, 2]
    assert max(overlap) == 1


def test_ide_channel_events_and_answer_node(monkeypatch):
    monkeypatch.setenv("MBSE_IDE", "127.0.0.1:9")  # an IDE run: the ide channel is the default
    seen: list[dict[str, Any]] = []
    remove = current().events.add_sink(seen.append)

    async def scenario():
        task = asyncio.create_task(asker("Main#1", channels=None, options=["a", "b"]))
        await until(approvals.pending)
        assert approvals.answer_node("n1", "b") is True
        assert approvals.answer_node("n1", "b") is False
        return await task

    try:
        assert asyncio.run(scenario()) == "b"
    finally:
        remove()
    waiting = next(e for e in seen if e["type"] == "waiting")
    assert waiting["node"] == "n1" and waiting["question"] == "run it?" and waiting["options"] == ["a", "b"]
    assert waiting["request"] and "expires" in waiting
    settled = next(e for e in seen if e["type"] == "approval_settled")
    assert settled["request"] == waiting["request"] and settled["state"] == "answered"
    assert waiting["run_path"] == settled["run_path"] == "Main#1"  # the request's run, wherever it is settled from


def test_ide_channel_reports_path_on_approval_settled():
    from mbse_runtime.approvals.channels import IdeChannel
    from mbse_runtime.approvals.request import ApprovalRequest

    seen: list[dict[str, Any]] = []
    remove = current().events.add_sink(seen.append)
    req = ApprovalRequest(
        id="req_1",
        key=("Main#1", "n_approve", 1),
        node="n_approve",
        name="Approve",
        question="Ship?",
        options=("yes", "no"),
        strict=True,
        default=None,
        expires_at=None,
        channels=("ide",),
        token="secret",
        path="Main#1/items[1]",
    )
    try:
        asyncio.run(IdeChannel(current()).settled(req, {"state": "answered", "answer": "yes", "by": "ide", "channel": "ide"}))
    finally:
        remove()
    settled = next(e for e in seen if e["type"] == "approval_settled")
    assert settled["path"] == "Main#1/items[1]"


def test_audit_events_never_contain_the_token(monkeypatch, tmp_path, caplog):
    chan = Recorder("t")
    install(chan)
    audit_file = tmp_path / "audit.jsonl"
    monkeypatch.setenv("MBSE_APPROVAL_AUDIT_FILE", str(audit_file))
    monkeypatch.setenv("MBSE_TIME_SCALE", "0.01")
    seen: list[dict[str, Any]] = []
    remove = current().events.add_sink(seen.append)
    caplog.set_level("INFO", logger="mbse_runtime.audit")

    async def scenario():
        task = asyncio.create_task(asker("Main#1", options=["yes"]))
        await until(lambda: chan.sent)
        request = chan.sent[0]
        approvals.answer(request.id, "no", channel="webhook", by="eve", token=request.token)  # not an option
        approvals.answer(request.id, "yes", channel="webhook", by="eve", token="bad")
        approvals.answer(request.id, "yes", channel="webhook", by="ann", token=request.token)
        approvals.answer(request.id, "yes", channel="webhook", by="eve", token=request.token)
        await task
        await asker("Main#2", timeout=1)
        return request

    try:
        request = asyncio.run(scenario())
    finally:
        remove()
    kinds = [e["type"] for e in seen]
    assert kinds.count("approval_requested") == 2 and "approval_expired" in kinds
    assert kinds.count("approval_rejected") == 3  # not an option, bad token, already settled
    answered = next(e for e in seen if e["type"] == "approval_answered")
    assert answered["by"] == "ann" and answered["channel"] == "webhook" and answered["answer"] == "yes"
    assert answered["key"] == ["Main#1", "n1", 1] and answered["waited"] >= 0
    file_text = audit_file.read_text(encoding="utf-8")
    lines = [json.loads(line) for line in file_text.splitlines()]
    assert [line["type"] for line in lines] == kinds and all(line["at"].endswith("Z") for line in lines)
    for text in (file_text, json.dumps(seen), "\n".join(r.getMessage() for r in caplog.records)):
        assert request.token not in text
    assert request.token not in repr(request)
    assert len([r for r in caplog.records if r.name == "mbse_runtime.audit"]) == len(kinds)


def test_cancelling_an_ask_withdraws_the_request():
    chan = Recorder("t")
    install(chan)

    async def scenario():
        task = asyncio.create_task(asker("Main#1"))
        await until(lambda: chan.sent)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert approvals.pending() == []
        assert approvals.answer(chan.sent[0].id, "x", channel="t") == "settled"

    asyncio.run(scenario())


class Receiver:
    """A local HTTP server that records POSTs and answers 200."""

    def __init__(self) -> None:
        self.posts: list[tuple[dict[str, str], bytes]] = []
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                owner.posts.append(({k.lower(): v for k, v in self.headers.items()}, self.rfile.read(length)))
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/hook"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def test_outbound_webhook_is_signed_and_the_answer_comes_back_by_post(monkeypatch, tmp_path):
    receiver = Receiver()
    monkeypatch.setenv("MBSE_APPROVAL_WEBHOOK_URL", receiver.url)
    monkeypatch.setenv("MBSE_WEBHOOK_PORT", "0")
    monkeypatch.setenv("MBSE_HOOK_SECRET", "s3cret")
    config = tmp_path / "mbse.toml"
    config.write_text('[approvals.webhook]\nsecret_env = "MBSE_HOOK_SECRET"\n', encoding="utf-8")
    monkeypatch.setenv("MBSE_CONFIG", str(config))
    current().settings.reload()

    def post_answer(url: str, payload: dict[str, Any]) -> int:
        return channels.post_json(url, json.dumps(payload).encode(), {})

    async def scenario():
        task = asyncio.create_task(asker("Main#1", channels=["webhook"], options=["yes", "no"], default="no", timeout=600))
        await until(lambda: receiver.posts)
        headers, body = receiver.posts[0]
        payload = json.loads(body)
        assert headers["x-mbse-signature"] == "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
        assert payload["event"] == "requested" and payload["question"] == "run it?" and payload["options"] == ["yes", "no"]
        assert payload["default"] == "no" and payload["name"] == "Exec approval" and payload["node"] == "n1"
        assert payload["key"] == ["Main#1", "n1", 1] and payload["expires_at"].endswith("Z")
        assert payload["answer_url"].endswith("/approvals/" + payload["id"]) and payload["answer_url"].startswith("http://127.0.0.1:")
        status = await asyncio.to_thread(post_answer, payload["answer_url"], {"token": payload["token"], "answer": "yes", "by": "bot"})
        assert status == 200
        result = await task
        await until(lambda: len(receiver.posts) == 2)
        settled = json.loads(receiver.posts[1][1])
        assert settled["event"] == "settled" and settled["outcome"]["answer"] == "yes" and settled["outcome"]["by"] == "bot"
        assert "token" not in settled
        await current().webhooks.stop()
        return result

    try:
        assert asyncio.run(scenario()) == "yes"
    finally:
        receiver.close()


def test_webhook_delivery_failure_is_logged_not_raised(monkeypatch, caplog):
    monkeypatch.setenv("MBSE_APPROVAL_WEBHOOK_URL", "http://127.0.0.1:1/hook")  # nothing listens there
    monkeypatch.setenv("MBSE_WEBHOOK_PORT", "0")
    monkeypatch.setenv("MBSE_TIME_SCALE", "0.01")

    async def scenario():
        try:
            return await asker("Main#1", channels=["webhook"], timeout=5, default="d")
        finally:
            await current().webhooks.stop()

    assert asyncio.run(scenario()) == "d"
    assert any("approval webhook" in r.getMessage() for r in caplog.records)


def test_unknown_channel_is_skipped_with_a_warning(caplog):
    assert asyncio.run(approvals.ask("n1", "A", "q?", channels=["nope"])) is None
    assert any("nope" in r.getMessage() for r in caplog.records)


def test_piped_stdin_answers_an_approval_in_a_subprocess():
    import os
    import subprocess
    import sys
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src"
    code = (
        "import asyncio, json\n"
        "from mbse_runtime import Runtime, approvals\n"
        "with Runtime().activate():\n"
        "    print(json.dumps(asyncio.run(approvals.ask('n', 'A', 'ok?'))))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(src)}
    env.pop("MBSE_APPROVAL", None)
    env.pop("MBSE_IDE", None)
    done = subprocess.run([sys.executable, "-c", code], input="yes\n", capture_output=True, text=True, env=env, timeout=60, check=False)
    assert done.stdout.strip().endswith('"yes"'), done.stderr  # input()'s prompt precedes it, as today
    eof = subprocess.run([sys.executable, "-c", code], input="", capture_output=True, text=True, env=env, timeout=60, check=False)
    assert eof.stdout.strip().endswith("null")
    assert "[approval] no console to ask on - answered None (set MBSE_APPROVAL)" in eof.stderr


@pytest.mark.unchecked_events
def test_hooks_on_event_becomes_an_event_sink():
    got: list[str] = []
    late: list[str] = []

    async def later(event):
        late.append(event["type"])

    current().hooks.use(SimpleNamespace(on_event=lambda e: got.append(e["type"])))
    events.emit("one")
    current().hooks.use(SimpleNamespace(on_event=later))  # replaces the first sink
    events.emit("two")
    current().events.flush_blocking()  # user sinks run on their own threads
    assert got == ["one"] and late == ["two"]  # no running loop: the async hook ran to completion

    async def inside():
        events.emit("three")
        await current().events.flush()

    asyncio.run(inside())
    assert late == ["two", "three"]
    current().hooks.use(None)
    events.emit("four")
    current().events.flush_blocking()
    assert got == ["one"] and late == ["two", "three"]
