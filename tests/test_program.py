# SPDX-License-Identifier: Apache-2.0
"""A package's program as data (`Manifest`), run by the runtime: start runs, triggers, selection, ⚡ Fire, the
command line (this used to be generated code)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from core_support import IDE

from mbse_runtime import END, Activity, ActivityPlan, After, Every, FileChanged, Key, Manifest, Node, OnSignal, Webhook, cli
from mbse_runtime.clock import POLL
from mbse_runtime.context import runtime as current
from mbse_runtime.keys import table
from mbse_runtime.runner import send_signal


def counter(name: str = "Main", key: str = "payload") -> Activity:
    """An activity whose one step counts its runs and keeps the trigger's payload."""

    def step(state: dict[str, Any]) -> dict[str, Any]:
        return {"n": state["n"] + 1}

    return Activity(
        name, table([Key("n", 0), Key(key, None)]), [Node("count", step, id=f"{name}-count")], edges=[("count", END)], entries=("count",)
    )


def run(manifest: Manifest) -> dict[str, Any]:
    return asyncio.run(current().run_program(manifest))


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setenv("MBSE_TIME_SCALE", "0")


def test_a_plain_program_is_one_unannounced_run(capsys):
    states = run(Manifest("t", (ActivityPlan("Main", counter(), start=True),), plain=True))
    assert states == {"Main": {"n": 1, "payload": None}}
    assert "run 1 started" not in capsys.readouterr().err


def test_a_start_run_and_a_timer_each_run_until_max_runs(monkeypatch, capsys):
    monkeypatch.setenv("MBSE_MAX_RUNS", "3")
    plan = ActivityPlan("Main", counter(), start=True, triggers=(Every(10, payload_key="payload", id="t1", label="tick"),))
    states = run(Manifest("t", (plan,)))
    assert states["Main"]["n"] == 3
    err = capsys.readouterr().err
    assert "[Main] run 1 started" in err and "[Main] run 3 started" in err


def test_after_runs_once_with_its_payload(monkeypatch):
    monkeypatch.setenv("MBSE_MAX_RUNS", "1")
    states = run(Manifest("t", (ActivityPlan("Main", counter(), triggers=(After(5, payload_key="payload"),)),)))
    assert states["Main"] == {"n": 1, "payload": 1}


def test_a_webhook_trigger_runs_on_a_post_and_its_server_stops_after(monkeypatch, capsys):
    monkeypatch.setenv("MBSE_MAX_RUNS", "1")
    rt = current()

    async def go() -> dict[str, Any]:
        listening = asyncio.Event()
        rt.events.add_sink(lambda e: listening.set() if e["type"] == "webhook_listening" else None)

        async def post_when_listening() -> None:
            await asyncio.wait_for(listening.wait(), 5)
            assert rt.webhooks.address is not None
            reader, writer = await asyncio.open_connection(*rt.webhooks.address)
            body = b'{"text": "hi"}'
            writer.write(b"POST /in HTTP/1.1\r\nHost: x\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
            await writer.drain()
            await reader.read()
            writer.close()

        plan = ActivityPlan("Main", counter(), triggers=(Webhook("/in", payload_key="payload"),))
        states, _ = await asyncio.gather(rt.run_program(Manifest("t", (plan,))), post_when_listening())
        return states

    assert asyncio.run(go())["Main"] == {"n": 1, "payload": {"text": "hi"}}
    assert rt.webhooks.address is None
    assert "[webhook] listening on http://127.0.0.1:" in capsys.readouterr().err


def test_a_signal_from_one_activity_triggers_another(monkeypatch):
    monkeypatch.setenv("MBSE_MAX_RUNS", "1")

    async def signal(state: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(POLL)  # the listener subscribed first
        send_signal("go", {"from": "Sender"})
        return {}

    sender = Activity("Sender", table([Key("n", 0)]), [Node("send", signal)], edges=[("send", END)], entries=("send",))
    receiver = ActivityPlan("Receiver", counter("Receiver"), triggers=(OnSignal("go", "payload"),))
    plans = (ActivityPlan("Sender", sender, start=True), receiver)
    states = run(Manifest("t", plans))
    assert states["Receiver"] == {"n": 1, "payload": {"from": "Sender"}}


def test_a_file_trigger_runs_when_a_matching_file_appears(monkeypatch, tmp_path, caplog):
    import logging

    monkeypatch.setenv("MBSE_MAX_RUNS", "1")
    rt = current()

    async def go() -> dict[str, Any]:
        watching = asyncio.Event()

        class WatchReady(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if "[files] watching " in record.getMessage():
                    watching.set()

        handler = WatchReady()
        logger = logging.getLogger("mbse_runtime.model")
        logger.addHandler(handler)
        try:

            async def touch() -> None:
                await asyncio.wait_for(watching.wait(), 5)
                (tmp_path / "new.txt").write_text("x", encoding="utf-8")

            plan = ActivityPlan("Main", counter(), triggers=(FileChanged(str(tmp_path / "*.txt"), "payload"),))
            states, _ = await asyncio.gather(rt.run_program(Manifest("t", (plan,))), touch())
            return states
        finally:
            logger.removeHandler(handler)

    with caplog.at_level("WARNING", logger="mbse_runtime.model"):
        state = asyncio.run(go())["Main"]
    assert state["n"] == 1 and state["payload"].endswith("new.txt")
    assert f"[files] watching {tmp_path / '*.txt'}" in caplog.text  # on the mbse_runtime logger tree, not stderr


def test_the_selected_activity_runs_alone(monkeypatch):
    monkeypatch.setenv("MBSE_ACTIVITY", "B")
    plans = (ActivityPlan("A", counter("A"), start=True), ActivityPlan("B", counter("B"), start=True))
    assert run(Manifest("t", plans)) == {"B": {"n": 1, "payload": None}}


def test_a_called_activity_runs_by_itself_only_when_selected_alone(monkeypatch):
    """An activity that is only called never starts on its own, also when selected (`python -m <pkg> <activity>`); with
    `alone` (the IDE's dry run of the diagram on screen) one without triggers runs once."""
    from mbse_runtime import Runtime
    from mbse_runtime.config import RuntimeConfig

    def alone(manifest: Manifest, activity: str) -> dict[str, Any]:
        rt = Runtime(RuntimeConfig(activity=activity, alone=True))
        return asyncio.run(rt.run_program(manifest))

    plans = (ActivityPlan("A", counter("A"), start=True), ActivityPlan("B", counter("B")))
    assert run(Manifest("t", plans)) == {"A": {"n": 1, "payload": None}, "B": {"n": 0, "payload": None}}
    monkeypatch.setenv("MBSE_ACTIVITY", "B")
    assert run(Manifest("t", plans)) == {"B": {"n": 0, "payload": None}}  # the command line: not run
    assert alone(Manifest("t", plans), "B") == {"B": {"n": 1, "payload": None}}
    monkeypatch.setenv("MBSE_MAX_RUNS", "1")
    timed = (ActivityPlan("B", counter("B"), triggers=(After(5, payload_key="payload"),)),)
    assert alone(Manifest("t", timed), "B") == {"B": {"n": 1, "payload": 1}}  # one with a trigger runs on it, not at the start too


def test_alone_the_other_activities_only_listen_for_signals():
    """The IDE's dry run of one diagram: a Send Signal of it starts the listener's own run in another activity; that
    activity's start run and timer do not run."""
    from mbse_runtime import Runtime
    from mbse_runtime.config import RuntimeConfig

    heard: list[Any] = []

    def listen(state: dict[str, Any]) -> dict[str, Any]:
        heard.append(state["payload"])
        return {"n": state["n"] + 1}

    def send(state: dict[str, Any]) -> dict[str, Any]:
        send_signal("go", 7)
        return {"n": state["n"] + 1}

    listener = Activity(
        "A",
        table([Key("n", 0), Key("payload", None)]),
        [Node("listen", listen, id="A-listen")],
        edges=[("listen", END)],
        entries=("listen",),
    )
    sender = Activity("B", table([Key("n", 0)]), [Node("send", send, id="B-send")], edges=[("send", END)], entries=("send",))
    plans = (
        ActivityPlan("A", listener, start=True, triggers=(OnSignal("go", payload_key="payload"), Every(10))),
        ActivityPlan("B", sender),
    )
    rt = Runtime(RuntimeConfig(activity="B", alone=True, environ={"MBSE_MAX_RUNS": "1", "MBSE_TIME_SCALE": "0"}))
    assert asyncio.run(rt.run_program(Manifest("t", plans))) == {"B": {"n": 1}}
    assert heard == [7]  # one run, by the signal: not at the start, not by the timer


def test_a_live_run_fills_the_fire_table(monkeypatch, capsys):
    from mbse_runtime import program

    monkeypatch.setenv("MBSE_IDE", IDE)  # an IDE run; the channel itself is not opened (program.run, not run_program)
    monkeypatch.setenv("MBSE_MAX_RUNS", "1")
    plan = ActivityPlan("Main", counter(), start=True, triggers=(Every(60, id="timer"), Webhook("/w", id="hook"), OnSignal("s", id="sig")))
    manifest = Manifest("t", (plan,), askers=("approve",), signal_waits={"wait": "s"})

    async def go():
        return await program.run(current(), manifest)

    asyncio.run(go())
    assert set(current().fire) == {"timer", "hook", "sig", "approve", "wait"}
    capsys.readouterr()


def test_a_fire_before_the_program_ran_is_run_1_before_any_timer(monkeypatch, capsys):
    """The IDE's dry run: ⚡ Fire pressed before Play (`load {fire}`) starts the first run, even beside an Every
    trigger that would otherwise run at once."""
    from mbse_runtime import program

    monkeypatch.setenv("MBSE_IDE", IDE)
    monkeypatch.setenv("MBSE_MAX_RUNS", "1")
    plans = (
        ActivityPlan("Clock", counter("Clock"), triggers=(Every(60, id="timer"),)),
        ActivityPlan("Inbox", counter("Inbox"), triggers=(Every(60, id="tick"), Webhook("/w", payload_key="payload", id="hook"))),
    )

    async def go():
        rt = current()
        rt.fire_first = ("hook", "hello")
        return await program.run(rt, Manifest("t", plans))

    states = asyncio.run(go())
    assert states["Inbox"] == {"n": 1, "payload": "hello"}  # the message's run, not the tick's (the budget is one run)
    capsys.readouterr()


def test_the_steps_before_the_first_run_run_first(capsys):
    order: list[str] = []
    plan = ActivityPlan("Main", counter(), start=True)
    run(Manifest("t", (plan,), before=(lambda: order.append("before"),), plain=True))
    assert order == ["before"]


def test_the_command_line_becomes_the_configuration(tmp_path, capsys):
    toml = tmp_path / "mbse.toml"
    toml.write_text("", encoding="utf-8")
    manifest = Manifest("pkg", (ActivityPlan("Agent Loop", counter(), module="agent_loop"),), root=str(tmp_path))
    config = cli.parse(manifest, ["agent_loop", "--model", "openai/x", "--max-llm-calls", "4", "--config", str(toml)], environ={"A": "1"})
    assert (config.activity, config.default_model, config.max_llm_calls, config.config_path) == ("Agent Loop", "openai/x", 4, str(toml))
    assert config.default_webhook_port == 8765 and dict(config.environ) == {"A": "1"} and config.package_root == str(tmp_path)
    assert cli.parse(manifest, ["Agent Loop"], environ={}).activity == "Agent Loop"
    with pytest.raises(SystemExit) as unknown:
        cli.parse(manifest, ["nope"], environ={})
    assert unknown.value.code == 2
    assert "unknown activity 'nope'; choose one of: agent_loop" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.parse(manifest, ["--config", str(tmp_path / "missing.toml")], environ={})


def test_main_runs_the_program_and_prints_its_state(monkeypatch, capsys, tmp_path):
    from core_support import logging_restored

    monkeypatch.chdir(tmp_path)
    manifest = Manifest("pkg", (ActivityPlan("Main", counter(), start=True),), plain=True, root=str(tmp_path))
    with logging_restored():
        cli.main(manifest, [])
    assert json.loads(capsys.readouterr().out) == {"n": 1, "payload": None}


def test_the_hooks_file_of_the_manifest_is_loaded(tmp_path, capsys):
    hooks = Path(tmp_path) / "hooks.py"
    hooks.write_text("RUNS = []\n\ndef on_run_start(run):\n    RUNS.append(run.path)\n", encoding="utf-8")
    run(Manifest("t", (ActivityPlan("Main", counter(), start=True),), hooks=str(hooks), plain=True))
    assert current().hooks.get("RUNS") == ["Main#1"]
