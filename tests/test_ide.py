# SPDX-License-Identifier: Apache-2.0
"""The IDE channel and the events file (docs: src/mbse_runtime/protocol/PROTOCOL.md).

Every channel test runs a real loopback connection against `FakeIde`, a small stand-in for the IDE's end of the channel:
it listens, checks the hello and its token, collects the events and sends commands with ids.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from core_support import IDE, undescribed, wire

from mbse_runtime import Activity, ActivityPlan, Key, Manifest, Node, OnSignal, Runtime, RuntimeConfig, Stopped, ide, mcp
from mbse_runtime.clock import POLL
from mbse_runtime.keys import table

TOKEN = "s3cret-token"
SRC = Path(__file__).resolve().parents[1] / "src"
UNDESCRIBED: list[str] = []  # events a FakeIde got that protocol/events.schema.json does not describe


@pytest.fixture(autouse=True)
def channel_events_are_described():
    """The runtimes of these tests are their own (not conftest's), so their events are checked where they arrive."""
    UNDESCRIBED.clear()
    yield
    assert not UNDESCRIBED, "events that events.schema.json does not describe:\n  " + "\n  ".join(UNDESCRIBED[:20])


class FakeIde:
    """The IDE's end: listens on 127.0.0.1:0, accepts one runtime, answers its hello (or closes on a wrong token)."""

    def __init__(self, token: str = TOKEN, *, answer: Any = None) -> None:
        self.token = token
        self.answer = answer  # the hello reply's result (default: protocol 1)
        self.hello: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []
        self.replies: dict[int, dict[str, Any]] = {}
        self.closed = asyncio.Event()
        self._writer: asyncio.StreamWriter | None = None
        self._next = 1
        self._changed = asyncio.Event()

    async def start(self) -> FakeIde:
        self._server = await asyncio.start_server(self._client, "127.0.0.1", 0)
        self.address = f"127.0.0.1:{self._server.sockets[0].getsockname()[1]}"
        return self

    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._writer = writer
        try:
            hello = json.loads(await reader.readline())
            self.hello = hello
            if hello.get("method") != "hello" or hello["params"].get("token") != self.token:
                writer.close()
                return
            result = self.answer if self.answer is not None else {"protocol": ide.PROTOCOL}
            self.send({"jsonrpc": "2.0", "id": hello["id"], "result": result})
            while line := await reader.readline():
                message = json.loads(line)
                if message.get("method") == "event":
                    self.events.append(message["params"])
                    UNDESCRIBED.extend(undescribed(message["params"]))
                elif "id" in message:
                    self.replies[message["id"]] = message
                self._changed.set()
        finally:
            self.closed.set()
            self._changed.set()

    def send(self, message: dict[str, Any]) -> None:
        assert self._writer is not None
        self._writer.write((json.dumps(message) + "\n").encode())

    async def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        request_id, self._next = self._next, self._next + 1
        self.send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}})
        await self.until(lambda: request_id in self.replies)
        return self.replies[request_id]

    async def until(self, condition: Any, timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            self._changed.clear()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"not reached; events: {[e['type'] for e in self.events]}")
            with contextlib.suppress(
                asyncio.TimeoutError
            ):  # woken by a message, or after a moment for a condition outside the channel (a file)
                await asyncio.wait_for(self._changed.wait(), min(remaining, 0.05))

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [event for event in self.events if event["type"] == kind]

    async def drop(self) -> None:
        """The IDE goes away."""
        assert self._writer is not None
        self._writer.close()

    async def stop(self) -> None:
        self._server.close()


def runtime_for(fake: FakeIde | None = None, token: str = TOKEN, **config: Any) -> Runtime:
    environ = {**os.environ, "MBSE_IDE_TOKEN": token, "MBSE_TIME_SCALE": "0"}
    return Runtime(RuntimeConfig(environ=environ, ide=fake.address if fake else None, **config))


def waiting_program(cleaned: list[str], started: asyncio.Event | None = None) -> Manifest:
    """Main: a step that waits until it is cancelled (recording its `finally`); Other: a run per signal "go"."""

    async def wait(state: dict[str, Any]) -> dict[str, Any]:
        if started is not None:
            started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.append("wait")
        return {}

    async def got(state: dict[str, Any]) -> dict[str, Any]:
        return {"log": [f"got {state.get('payload')}"]}

    keys = table([Key("log", [], reducer="append"), Key("payload", None)])
    main = Activity("Main", keys, [Node("wait", wait, id="node_wait")], entries=("wait",))
    other = Activity("Other", keys, [Node("got", got, id="node_got")], entries=("got",))
    plans = (
        ActivityPlan("Main", main, start=True),
        ActivityPlan("Other", other, triggers=(OnSignal("go", payload_key="payload", id="trig_go"),)),
    )
    return Manifest("demo", plans)


# --- encoding -------------------------------------------------------------------------------------------------------


def test_a_small_event_is_one_json_line_as_it_is():
    line, cut = ide.encode({"type": "state", "seq": 3, "run_path": "Main#1", "values": {"x": "é\nline"}})
    assert not cut and "\n" not in line and json.loads(line)["values"] == {"x": "é\nline"}


def test_an_event_over_the_cap_keeps_its_fields_and_cuts_its_largest_values():
    event = {
        "type": "state",
        "seq": 9,
        "run_path": "Main#1",
        "activity": "Main",
        "values": {"small": 1, "big": "x" * 50_000, "nested": {"also": ["y" * 30_000]}},
    }
    line, cut = ide.encode(event, limit=10_000)
    shown = json.loads(line)
    assert cut and len(line.encode()) <= 10_000
    assert (shown["type"], shown["seq"], shown["run_path"], shown["activity"]) == ("state", 9, "Main#1", "Main")
    assert shown["values"]["small"] == 1
    assert shown["values"]["big"]["$truncated"] == 50_002 and shown["values"]["big"]["preview"].startswith('"xxx')
    assert "$truncated" in json.dumps(shown["values"]["nested"])


def test_the_bus_sends_a_big_event_cut_down_with_a_log_warning(monkeypatch):
    monkeypatch.setattr(ide, "MAX_MESSAGE", 64 * 1024)
    seen = wire()
    from mbse_runtime.context import runtime as current

    current().events.emit("state", run_path="Main#1", values={"transcript": "z" * 200_000})
    assert [event["type"] for event in seen] == ["state", "log"]
    assert seen[0]["values"]["transcript"]["$truncated"] == 200_002
    assert seen[1]["level"] == "warning" and "cut down" in seen[1]["message"]


# --- the writer -----------------------------------------------------------------------------------------------------


def test_a_writer_that_falls_behind_drops_only_what_is_not_essential_and_says_how_many():
    async def go():
        gate = asyncio.Event()
        written: list[bytes] = []
        dropped: list[int] = []

        async def write(data: bytes) -> None:
            await gate.wait()
            written.append(data)

        writer = ide.LineWriter(write, max_lines=3, on_drop=dropped.append)
        results = [writer.put(f"line {n}") for n in range(6)]
        results.append(writer.put("must arrive", essential=True))
        await asyncio.sleep(POLL)  # the writer task waits in write(): nothing stalls here
        gate.set()
        assert await writer.flush(5)
        await writer.close()
        return results, b"".join(written).decode().splitlines(), dropped, writer.dropped

    results, lines, dropped, total = asyncio.run(go())
    assert results == [True, True, True, False, False, False, True]
    assert lines == ["line 0", "line 1", "line 2", "must arrive"]
    assert dropped == [3] and total == 3


def test_put_from_another_thread_is_written_in_order():
    async def go():
        written: list[bytes] = []

        async def write(data: bytes) -> None:
            written.append(data)

        writer = ide.LineWriter(write)
        thread = threading.Thread(target=lambda: [writer.put(f"t{n}") for n in range(50)])
        thread.start()
        await asyncio.to_thread(thread.join)
        await asyncio.sleep(0.05)
        await writer.close()
        return b"".join(written).decode().splitlines()

    assert asyncio.run(go()) == [f"t{n}" for n in range(50)]


# --- commands -------------------------------------------------------------------------------------------------------


def test_commands_check_their_params_and_answer_with_errors(monkeypatch):
    from mbse_runtime.context import runtime as current

    rt = current()
    fired: list[Any] = []
    rt.fire["t1"] = fired.append
    assert ide.command(rt, "fire", {"node": "t1", "payload": 5}) == {} and fired == [5]

    def code(method: str, params: Any = None) -> int:
        with pytest.raises(ide.RpcError) as error:
            ide.command(rt, method, params)
        return error.value.code

    assert code("fire", {"node": "nope"}) == ide.CANNOT_FIRE
    assert code("fire", {}) == ide.INVALID_PARAMS
    assert code("answer", {"request": "zz"}) == ide.INVALID_PARAMS  # no answer at all (null would be one)
    assert code("answer", {"request": "zz", "answer": "yes"}) == ide.ANSWER_REJECTED
    assert code("fire", ["not", "an", "object"]) == ide.INVALID_PARAMS
    assert code("dance") == ide.METHOD_NOT_FOUND
    # the debug commands: their payloads are checked, then the debug controller does them (test_debug.py)
    assert ide.CAPABILITIES == {"debug": True}
    for method in ("pause", "step", "step_into"):
        assert code(method, {"run_path": 7}) == ide.INVALID_PARAMS
    assert ide.command(rt, "step", {})["node"] is None and rt.debug.stepping  # nothing held: the next step will be
    assert ide.command(rt, "set_breakpoints", {"nodes": ["a", "b"]}) == {} and rt.debug.breakpoints == {"a", "b"}
    assert code("set_breakpoints", {"nodes": "a"}) == ide.INVALID_PARAMS
    assert set(ide.command(rt, "resume", {})) == {"seq"} and not rt.debug.stepping
    assert ide.command(rt, "stop", {}) == {} and rt.stop_reason == "stop"


def test_an_address_needs_a_host_and_a_port():
    assert ide.parse_address("127.0.0.1:5000") == ("127.0.0.1", 5000)
    for bad in ("127.0.0.1", "127.0.0.1:0", ":5000", "host:port"):
        with pytest.raises(ide.IdeError):
            ide.parse_address(bad)


# --- the channel ----------------------------------------------------------------------------------------------------


def test_hello_names_the_protocol_and_the_runtime_then_events_flow_and_commands_answer():
    cleaned: list[str] = []

    async def go():
        fake = await FakeIde().start()
        rt = runtime_for(fake)
        program = asyncio.create_task(rt.run_program(waiting_program(cleaned)))
        await fake.until(lambda: fake.of("node_started"))
        assert (await fake.request("fire", {"node": "trig_go", "payload": 4}))["result"] == {}
        await fake.until(lambda: any(e["node"] == "node_got" for e in fake.of("node_finished")))
        nope = await fake.request("fire", {"node": "nope"})
        pause = await fake.request("pause")
        unknown = await fake.request("dance")
        stop = await fake.request("stop")
        with pytest.raises(Stopped) as stopped:
            await program
        await fake.until(fake.closed.is_set)
        await fake.stop()
        return fake, nope, pause, unknown, stop, stopped.value

    fake, nope, pause, unknown, stop, stopped = asyncio.run(go())
    hello = fake.hello
    assert hello["jsonrpc"] == "2.0" and hello["id"] == 0 and hello["method"] == "hello"
    params = hello["params"]
    assert params["protocol"] == 1 and params["token"] == TOKEN and params["ir_version"] == 1
    assert params["capabilities"] == {"debug": True} and params["pid"] == os.getpid() and params["runtime_version"]
    assert nope["error"]["code"] == ide.CANNOT_FIRE and nope["error"]["message"] == "nope cannot be fired"
    assert set(pause["result"]) == {"seq"}  # the debug controller holds the next step
    assert unknown["error"]["code"] == ide.METHOD_NOT_FOUND
    assert stop["result"] == {}
    assert stopped.reason == "stop" and cleaned == ["wait"]  # the waiting step's `finally` ran
    kinds = [event["type"] for event in fake.events]
    assert kinds[0] == "run_started" and kinds[-1] == "stopped"
    assert fake.of("stopped")[0]["reason"] == "stop" and fake.of("stopped")[0]["run_path"] == ""
    assert [e["seq"] for e in fake.events] == sorted(e["seq"] for e in fake.events)
    signals = fake.of("signal_sent")
    assert signals and signals[0]["signal"] == "go" and signals[0]["payload"] == 4
    assert {e["run_path"] for e in fake.of("node_started")} == {"Main#1", "Other#1"}
    finished = fake.of("run_finished")
    assert [(e["run_path"], e["error"]) for e in finished] == [("Other#1", None), ("Main#1", "stopped")]


def test_a_wrong_token_closes_the_channel_and_the_runtime_says_why():
    async def go():
        fake = await FakeIde(token="the-right-one").start()
        rt = runtime_for(fake, token="a-wrong-one")
        with pytest.raises(ide.IdeError, match="did not accept this runtime"):
            await rt.run_program(waiting_program([]))
        await fake.stop()

    asyncio.run(go())


def test_another_protocol_is_refused():
    async def go():
        fake = await FakeIde(answer={"protocol": 99}).start()
        with pytest.raises(ide.IdeError, match="protocol 99"):
            await runtime_for(fake).run_program(waiting_program([]))
        await fake.stop()

    asyncio.run(go())


def test_no_ide_listening_is_a_clear_error():
    async def go():
        server = await asyncio.start_server(lambda r, w: None, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        server.close()
        await server.wait_closed()
        rt = Runtime(RuntimeConfig(environ=dict(os.environ), ide=f"127.0.0.1:{port}"))
        with pytest.raises(ide.IdeError, match="cannot reach the IDE"):
            await rt.run_program(waiting_program([]))

    asyncio.run(go())


def test_a_lost_connection_stops_the_runtime_cleanly():
    cleaned: list[str] = []

    async def go():
        fake = await FakeIde().start()
        rt = runtime_for(fake)
        program = asyncio.create_task(rt.run_program(waiting_program(cleaned)))
        await fake.until(lambda: fake.of("node_started"))
        await fake.drop()
        with pytest.raises(Stopped) as stopped:
            await asyncio.wait_for(program, 20)
        await fake.stop()
        return stopped.value

    assert asyncio.run(go()).reason == "disconnected"
    assert cleaned == ["wait"]


def test_a_message_over_the_cap_from_the_ide_is_dropped_and_the_next_one_still_works(monkeypatch):
    monkeypatch.setattr(ide, "MAX_MESSAGE", 4096)
    cleaned: list[str] = []

    async def go():
        fake = await FakeIde().start()
        rt = runtime_for(fake)
        program = asyncio.create_task(rt.run_program(waiting_program(cleaned)))
        await fake.until(lambda: fake.of("node_started"))
        fake.send({"jsonrpc": "2.0", "id": 99, "method": "fire", "params": {"node": "trig_go", "payload": "p" * 10_000}})
        reply = await fake.request("stop")
        with pytest.raises(Stopped):
            await program
        await fake.stop()
        return fake, reply

    fake, reply = asyncio.run(go())
    assert reply["result"] == {} and 99 not in fake.replies and not fake.of("signal_sent")


def test_a_question_waits_for_the_ide_and_an_answer_over_the_channel_settles_it():
    async def go():
        from mbse_runtime import approvals

        async def asking(state: dict[str, Any]) -> dict[str, Any]:
            return {"answer": await approvals.ask("node_ask", "Ask", "Ship it?", options=["yes", "no"])}

        act = Activity("Main", table([Key("answer", "")]), [Node("ask", asking, id="node_ask")], entries=("ask",))
        fake = await FakeIde().start()
        rt = runtime_for(fake)
        program = asyncio.create_task(rt.run_program(Manifest("demo", (ActivityPlan("Main", act, start=True),), askers=("node_ask",))))
        await fake.until(lambda: fake.of("waiting"))
        waiting = fake.of("waiting")[0]
        wrong = await fake.request("answer", {"request": waiting["request"], "answer": "maybe"})
        right = await fake.request("answer", {"request": waiting["request"], "answer": "yes"})
        states = await asyncio.wait_for(program, 20)
        await fake.until(fake.closed.is_set)
        await fake.stop()
        return fake, waiting, wrong, right, states

    fake, waiting, wrong, right, states = asyncio.run(go())
    assert waiting["run_path"] == "Main#1" and waiting["options"] == ["yes", "no"]
    assert wrong["error"]["code"] == ide.ANSWER_REJECTED and wrong["error"]["data"] == {"outcome": "not-an-option"}
    assert right["result"] == {"outcome": "answered"}
    assert states == {"Main": {"answer": "yes"}}
    assert [e["type"] for e in fake.events if e["type"].startswith("approval_")][-1] == "approval_settled"
    assert "stopped" not in [e["type"] for e in fake.events]  # it ended by itself


def test_a_stop_closes_the_runs_mcp_servers(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    script = tmp_path / "srv.py"
    pid_file = tmp_path / "pid.txt"
    script.write_text(
        textwrap.dedent("""
        import os, sys
        from mcp.server.fastmcp import FastMCP
        open(os.environ["PID_FILE"], "w").write(str(os.getpid()))
        app = FastMCP("demo")

        @app.resource("memo://note")
        def note() -> str:
            return "v1"

        app.run("stdio")
    """),
        encoding="utf-8",
    )
    cleaned: list[str] = []

    async def reading(state: dict[str, Any]) -> dict[str, Any]:
        await mcp.mcp_read_resource("demo", "memo://note")
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.append("read")
        return {}

    act = Activity("Main", table([Key("x", 0)]), [Node("read", reading, id="node_read")], entries=("read",))
    servers = {"demo": {"transport": "stdio", "command": sys.executable, "args": [str(script)], "env": {"PID_FILE": str(pid_file)}}}
    manifest = Manifest("demo", (ActivityPlan("Main", act, start=True),), mcp=servers)

    async def go():
        fake = await FakeIde().start()
        environ = {**os.environ, "MBSE_IDE_TOKEN": TOKEN, "MBSE_MCP": "live"}
        rt = Runtime(RuntimeConfig(environ=environ, ide=fake.address))
        program = asyncio.create_task(rt.run_program(manifest))
        await fake.until(lambda: pid_file.exists() and pid_file.read_text())
        await asyncio.sleep(0.5)  # the read is done and the step waits
        await fake.request("stop")
        with pytest.raises(Stopped):
            await asyncio.wait_for(program, 30)
        await fake.stop()

    asyncio.run(go())
    assert cleaned == ["read"]
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 10
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not alive(pid), "the MCP server outlived the stop"


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        tasklist = shutil.which("tasklist")
        assert tasklist is not None
        listed = subprocess.run([tasklist, "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, check=False).stdout
        return str(pid) in listed
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


# --- the events file ------------------------------------------------------------------------------------------------


def test_the_events_file_holds_every_event_of_a_run_one_json_object_per_line(tmp_path):
    path = tmp_path / "events.ndjson"

    async def go():
        async def step(state: dict[str, Any]) -> dict[str, Any]:
            return {"x": 1}

        act = Activity("Main", table([Key("x", 0)]), [Node("a", step, id="node_a")], entries=("a",))
        rt = Runtime(RuntimeConfig(environ=dict(os.environ), events_file=str(path)))
        return await rt.run_program(Manifest("demo", (ActivityPlan("Main", act, start=True),)))

    assert asyncio.run(go()) == {"Main": {"x": 1}}
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [problem for event in events for problem in undescribed(event)] == []
    assert [e["type"] for e in events] == ["run_started", "state", "node_started", "node_finished", "state", "run_finished"]
    assert [e["seq"] for e in events] == [1, 2, 3, 4, 5, 6]
    assert events[1]["values"] == {"x": 0}  # the run's input, through the reducers
    assert events[4]["values"] == {"x": 1} and events[4]["run_path"] == "Main#1"


def test_the_ide_mode_comes_from_the_flag_or_the_environment(monkeypatch):
    assert RuntimeConfig(environ={}).events_live is False
    assert RuntimeConfig(environ={}, ide="127.0.0.1:5").ide_address == "127.0.0.1:5"
    config = RuntimeConfig(environ={"MBSE_IDE": IDE, "MBSE_IDE_TOKEN": "t", "MBSE_EVENTS_FILE": "e.ndjson"})
    assert (config.events_live, config.ide_address, config.ide_token, config.events_path) == (True, IDE, "t", "e.ndjson")
    assert RuntimeConfig(environ={"MBSE_EVENTS_FILE": "e"}, events_file="f").events_path == "f"


# --- a terminal: signals --------------------------------------------------------------------------------------------

PROGRAM = """
import asyncio, sys
from mbse_runtime import Activity, ActivityPlan, Key, Manifest, Node
from mbse_runtime.cli import main
from mbse_runtime.keys import table

async def wait(state):
    print("waiting", file=sys.stderr, flush=True)
    try:
        await asyncio.Event().wait()
    finally:
        print("cleaned up", file=sys.stderr, flush=True)

act = Activity("Main", table([Key("x", 0)]), [Node("wait", wait)], entries=("wait",))
main(Manifest("demo", (ActivityPlan("Main", act, start=True),)), sys.argv[1:])
"""


def stop_signals() -> list[Any]:
    if sys.platform == "win32":
        return [signal.CTRL_BREAK_EVENT]
    return [signal.SIGINT, signal.SIGTERM]


@pytest.mark.parametrize("sent", stop_signals())
def test_a_signal_from_a_terminal_stops_the_program_cleanly_and_it_exits_0(tmp_path, sent):
    script = tmp_path / "program.py"
    script.write_text(PROGRAM, encoding="utf-8")
    events = tmp_path / "events.ndjson"
    env = {key: value for key, value in os.environ.items() if not key.startswith("MBSE_")}
    env.update(PYTHONPATH=str(SRC), MBSE_CONFIG=str(tmp_path / "none.toml"), PYTHONUNBUFFERED="1")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    child = subprocess.Popen(
        [sys.executable, str(script), "--events", str(events)],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=flags,
    )
    lines: list[str] = []
    reader = threading.Thread(target=lambda: lines.extend(child.stderr), daemon=True)
    reader.start()
    try:
        deadline = time.monotonic() + 60
        while not any("waiting" in line for line in lines):
            assert child.poll() is None and time.monotonic() < deadline, "".join(lines)
            time.sleep(0.05)
        child.send_signal(sent)
        code = child.wait(30)
    finally:
        if child.poll() is None:
            child.kill()
    reader.join(5)
    err = "".join(lines)
    assert code == 0, err
    assert "cleaned up" in err and "Stopped." in err
    written = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    assert [problem for event in written for problem in undescribed(event)] == []
    assert (written[-1]["type"], written[-1]["reason"]) == ("stopped", "signal")
