# SPDX-License-Identifier: Apache-2.0
"""The warm process: `python -m mbse_runtime --ide HOST:PORT` connects first and runs the
package a `load` command names; `finished` is the program's last event."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest
from ir_support import code_step, tiny_model
from ir_support import write_package as write_package_files
from test_ide import TOKEN, FakeIde

from mbse_runtime import ide, warm

SRC = Path(__file__).resolve().parents[1] / "src"


def write_package(root: Path, name: str, *, trap: bool = False) -> None:
    """A package of one activity: a «code» step `score` (its user module fails on import when `trap`), then `twice`."""
    body = "raise RuntimeError('user code was imported')\n" if trap else "def score():\n    return 2\n"
    twice = "def twice(state):\n    return {'score': state['score'] * 2}\n"
    steps = [code_step("s1", "score", outputs=[("score", "score")]), code_step("s2", "twice", form="state")]
    model = tiny_model(name, steps, [("s1", "s2")], ("score",))
    offline_json = {"answers": {"s1": ["5"]}, "steps": {"s1": {"outputs": [["score", 0, False]]}}}
    write_package_files(root, name, model, {"score": body, "twice": twice}, offline_json)


def finished(fake: FakeIde, count: int = 1):
    return lambda: len(fake.of("finished")) >= count


def test_a_warm_process_runs_each_load_on_a_fresh_runtime_and_reports_how_it_ended(tmp_path, capsys):
    write_package(tmp_path / "a", "warm_one", trap=True)
    write_package(tmp_path / "b", "warm_two")

    async def go() -> tuple[int, list[dict]]:
        fake = await FakeIde().start()
        serving = asyncio.ensure_future(warm.serve(fake.address, TOKEN, {}, reuse=True))
        await fake.until(lambda: fake.hello is not None)
        assert fake.hello["params"]["capabilities"] == {"debug": True, "load": True, "reuse": True}
        assert (await fake.request("step"))["error"]["code"] == ide.NOT_LOADED  # nothing loaded yet
        assert (await fake.request("load", {"package": "warm_one", "path": "nowhere"}))["error"]["code"] == ide.INVALID_PARAMS
        # dry: the trapped user module is never imported, its step answers 5 from offline.json
        assert (await fake.request("load", {"package": "warm_one", "path": str(tmp_path / "a"), "mode": "dry"}))["result"] == {}
        await fake.until(finished(fake))
        # live: the real code runs (2), in a runtime of its own; the first package is forgotten
        await fake.request("load", {"package": "warm_two", "path": str(tmp_path / "b"), "mode": "live"})
        await fake.until(finished(fake, 2))
        await fake.request("stop")
        code = await asyncio.wait_for(serving, 5)
        await fake.stop()
        return code, fake.of("finished")

    code, ends = asyncio.run(go())
    assert code == 0
    assert [(e["code"], e["states"]) for e in ends] == [(0, {"Main": {"score": 5}}), (0, {"Main": {"score": 4}})]
    assert "warm_one" not in sys.modules and "warm_two" not in sys.modules
    printed = capsys.readouterr().out  # a live run prints its end state as `python -m <pkg>` does; a dry run only reports it
    assert '"score": 4' in printed and '"score": 5' not in printed


def test_the_warm_process_steps_a_dry_run_from_its_first_step(tmp_path):
    write_package(tmp_path, "warm_step", trap=True)

    async def go(fake: FakeIde) -> list[dict]:
        serving = asyncio.ensure_future(warm.serve(fake.address, TOKEN, {}, reuse=True))
        await fake.until(lambda: fake.hello is not None)
        await fake.request("load", {"package": "warm_step", "path": str(tmp_path), "mode": "dry", "stepping": True})
        for node in ("s1", "s2"):
            await fake.until(lambda node=node: any(e["node"] == node for e in fake.of("paused")))
            assert (await fake.request("step"))["result"]["node"] == node
        await fake.until(finished(fake))
        await fake.request("stop")
        await asyncio.wait_for(serving, 5)
        await fake.stop()
        return fake.events

    async def main() -> list[dict]:
        return await go(await FakeIde().start())

    events = asyncio.run(main())
    end = [e for e in events if e["type"] == "finished"]
    assert end == [{**end[0], "code": 0, "states": {"Main": {"score": 5}}, "message": ""}]
    assert end[0]["clock"] == 0  # the dry run's virtual clock
    assert events[-1]["type"] == "finished"


def test_the_next_load_is_taken_once_finished_is_out_and_a_late_stop_keeps_the_process(tmp_path):
    """The IDE hands a reused process to the next run on `finished`; the program may still be clearing away then."""

    class Finished:
        wired = True

    host = warm.WarmHost("127.0.0.1:9", {}, reuse=True)
    host.rt = Finished()  # type: ignore[assignment]
    with pytest.raises(ide.RpcError):
        host.command("load", {"package": "next_one", "path": str(tmp_path)})  # still running: refused
    host.ending = True
    assert host.command("stop", None) == {} and not host.closed.is_set()  # sent as it finished: nothing to stop
    assert host.command("load", {"package": "next_one", "path": str(tmp_path)}) == {}
    assert host.loading == 1 and host.loads.get_nowait().package == "next_one"


def test_a_load_may_name_the_activity_to_run_alone(tmp_path):
    load = warm.Load.of({"package": "p", "path": str(tmp_path), "activity": "Double", "pace": 0.5})
    assert (load.activity, load.pace) == ("Double", 0.5)
    config = warm.WarmHost("127.0.0.1:9", {}, reuse=True)._config({}, True, None, load.activity)
    assert (config.selected_activity, config.alone) == ("Double", True)
    for bad in (3, ""):
        with pytest.raises(ide.RpcError):
            warm.Load.of({"package": "p", "path": str(tmp_path), "activity": bad})


def test_a_load_may_carry_a_fire_made_before_the_program_ran(tmp_path):
    load = warm.Load.of({"package": "p", "path": str(tmp_path), "fire": {"node": "hook", "payload": {"text": "hi"}}})
    assert load.fire == ("hook", {"text": "hi"})
    assert warm.Load.of({"package": "p", "path": str(tmp_path)}).fire is None
    for bad in ("hook", {"payload": 1}, {"node": ""}):
        with pytest.raises(ide.RpcError):
            warm.Load.of({"package": "p", "path": str(tmp_path), "fire": bad})


@pytest.mark.parametrize("args", [["--ide"], ["--ide", "127.0.0.1:9", "--more"]])
def test_the_command_line_of_the_warm_process(args):
    run = subprocess.run(
        [sys.executable, "-m", "mbse_runtime", *args],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PYTHONPATH": str(SRC)},
    )
    assert run.returncode == 2 and "--ide HOST:PORT" in run.stderr


def test_a_warm_process_runs_one_program_and_exits_with_its_code(tmp_path):
    write_package(tmp_path, "warm_once")

    async def go() -> tuple[int, list[dict]]:
        fake = await FakeIde().start()
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "mbse_runtime",
            "--ide",
            fake.address,
            env={**os.environ, "PYTHONPATH": str(SRC), "MBSE_IDE_TOKEN": TOKEN},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        await fake.until(lambda: fake.hello is not None)
        await fake.request("load", {"package": "warm_once", "path": str(tmp_path), "mode": "live"})
        code = await asyncio.wait_for(process.wait(), 30)
        await fake.stop()
        return code, fake.events

    code, events = asyncio.run(go())
    assert code == 0
    assert next(e for e in events if e["type"] == "finished")["states"] == {"Main": {"score": 4}}
