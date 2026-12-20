# SPDX-License-Identifier: Apache-2.0
"""Initial-value evaluation order, cycle detection, and persistence across runs."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from ir_support import envelope, tiny_model

from mbse_runtime import compose, runner, scheduler
from mbse_runtime.graph import Activity, Node
from mbse_runtime.ir.load import IrError, build, check
from mbse_runtime.keys import Key, init_order, initial_reads, table
from mbse_runtime.runtime import Runtime, RuntimeConfig


class FileStore:
    """Minimal JSON file-backed StateStore for testing runner restarts."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._requests: dict[str, dict[str, Any]] = {}

    def _read(self) -> dict[str, Any]:
        if not self._path.exists():
            return {}
        return json.loads(self._path.read_text(encoding="utf-8"))

    def load_activity(self, activity: str, session: str = "") -> dict[str, Any] | None:
        data = self._read().get(f"{session}:{activity}")
        return None if data is None else copy.deepcopy(data)

    def save_activity(self, activity: str, state: dict[str, Any], session: str = "") -> None:
        all_data = self._read()
        all_data[f"{session}:{activity}"] = copy.deepcopy(state)
        self._path.write_text(json.dumps(all_data), encoding="utf-8")

    def put_request(self, request_id: str, data: dict[str, Any]) -> None:
        self._requests[request_id] = copy.deepcopy(data)

    def remove_request(self, request_id: str) -> None:
        self._requests.pop(request_id, None)

    def requests(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(data) for data in self._requests.values()]


def _key_row(
    name: str,
    *,
    default: Any = None,
    per_run: bool = False,
    shared: bool = False,
    initial: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": name,
        "default": default,
        "reducer": "last",
        "window": 0,
        "per_run": per_run,
        "shared": shared,
    }
    if initial is not None:
        row["initial"] = initial
    return row


def _pass_step(node_id: str = "n1", name: str = "noop") -> dict[str, Any]:
    return envelope("pass", id=node_id, name=name, title=name.capitalize())


def _build_activity(keys: list[dict[str, Any]], *, expressions: Any = None, tmp_path: Path) -> Activity:
    model = tiny_model("pkg", [_pass_step()], [], ())
    model["activities"][0]["keys"] = keys
    check(model)
    manifest = build(model, package="pkg", folder=str(tmp_path), expressions=expressions)
    act = manifest.activities[0].activity
    assert isinstance(act, Activity)
    return act


# --- 1. Topological order, tie breaking, cycles, and self-references -------------------------------------------------


def test_initial_values_run_in_dependency_order_and_preserve_declaration_order_on_ties(tmp_path: Path) -> None:
    order_log: list[str] = []

    def e_1(s: Mapping[str, Any]) -> int:
        order_log.append("a")
        return int(s["c"]) * 10

    def e_2(s: Mapping[str, Any]) -> int:
        order_log.append("b")
        return 1

    def e_3(s: Mapping[str, Any]) -> int:
        order_log.append("c")
        return int(s["b"]) + 2

    def e_4(s: Mapping[str, Any]) -> int:
        order_log.append("d")
        return 99

    exprs = SimpleNamespace(e_1=e_1, e_2=e_2, e_3=e_3, e_4=e_4)
    # Declaration order: a (reads c), b (none), c (reads b), d (none).
    # Tie-breaking: b -> c -> a (index 0) before d (index 3).
    act = _build_activity(
        [
            _key_row("a", initial={"kind": "expr", "id": "e_1", "reads": ["c"], "source": "c * 10"}),
            _key_row("b", initial={"kind": "expr", "id": "e_2", "reads": [], "source": "1"}),
            _key_row("c", initial={"kind": "expr", "id": "e_3", "reads": ["b"], "source": "b + 2"}),
            _key_row("d", initial={"kind": "expr", "id": "e_4", "reads": [], "source": "99"}),
        ],
        expressions=exprs,
        tmp_path=tmp_path,
    )
    assert act.init_order == ("b", "c", "a", "d")
    rt = Runtime(RuntimeConfig(environ={}))
    final = asyncio.run(scheduler.run_activity(rt, act, {}))
    assert order_log == ["b", "c", "a", "d"]
    assert (final["a"], final["b"], final["c"], final["d"]) == (30, 1, 3, 99)


def test_initial_reads_handles_calc_and_record_from_keys(tmp_path: Path) -> None:
    act = _build_activity(
        [
            _key_row(
                "summary",
                initial={
                    "kind": "calc",
                    "name": "template",
                    "inputs": {
                        "text": {"kind": "lit", "value": "Topic: {{topic}}"},
                        "values": {"kind": "record_from_keys", "keys": [{"kind": "key", "key": "topic"}]},
                    },
                },
            ),
            _key_row("topic", initial={"kind": "lit", "value": "graphs"}),
        ],
        tmp_path=tmp_path,
    )
    assert act.init_order == ("topic", "summary")
    rt = Runtime(RuntimeConfig(environ={}))
    final = asyncio.run(scheduler.run_activity(rt, act, {}))
    assert final["summary"] == "Topic: graphs"


def test_loader_rejects_self_reference_and_dependency_cycles(tmp_path: Path) -> None:
    exprs = SimpleNamespace(
        e_1=lambda s: int(s["a"] or 0) + 1,
        e_2=lambda s: int(s["b"] or 0) + 1,
        e_3=lambda s: int(s["c"] or 0) + 1,
    )
    with pytest.raises(IrError, match=r"Main: initial value cycle: a -> a"):
        _build_activity(
            [_key_row("a", initial={"kind": "expr", "id": "e_1", "reads": ["a"], "source": "a + 1"})],
            expressions=exprs,
            tmp_path=tmp_path,
        )

    with pytest.raises(IrError, match=r"Main: initial value cycle: a -> b -> a"):
        _build_activity(
            [
                _key_row("a", initial={"kind": "expr", "id": "e_2", "reads": ["b"], "source": "b + 1"}),
                _key_row("b", initial={"kind": "expr", "id": "e_1", "reads": ["a"], "source": "a + 1"}),
            ],
            expressions=exprs,
            tmp_path=tmp_path,
        )

    # Non-cycle node 'lead' depends on cycle b -> c -> b: error reports the exact cycle b -> c -> b
    with pytest.raises(IrError, match=r"Main: initial value cycle: b -> c -> b"):
        _build_activity(
            [
                _key_row("lead", initial={"kind": "key", "key": "b"}),
                _key_row("b", initial={"kind": "expr", "id": "e_3", "reads": ["c"], "source": "c + 1"}),
                _key_row("c", initial={"kind": "expr", "id": "e_2", "reads": ["b"], "source": "b + 1"}),
            ],
            expressions=exprs,
            tmp_path=tmp_path,
        )


def test_record_from_keys_all_depends_on_other_initialized_keys() -> None:
    reads = initial_reads({"kind": "record_from_keys", "all": True}, all_keys=("x", "y"))
    assert reads == {"x", "y"}
    order = init_order(
        [
            {"name": "snapshot", "initial": {"kind": "record_from_keys", "all": True}},
            {"name": "seed", "initial": {"kind": "lit", "value": 7}},
        ]
    )
    assert order == ("seed", "snapshot")


# --- 2. per_run: false vs per_run: true across multiple runs ---------------------------------------------------------


def test_persistent_initial_keeps_run1_value_while_per_run_initial_recomputes() -> None:
    calls_a = 0
    calls_b = 0

    def init_a(_state: Mapping[str, Any]) -> int:
        nonlocal calls_a
        calls_a += 1
        return 10

    def init_b(state: Mapping[str, Any]) -> int:
        nonlocal calls_b
        calls_b += 1
        return int(state["a"]) + 1

    seen_b: list[int] = []

    def step(state: dict[str, Any]) -> dict[str, Any]:
        seen_b.append(state["b"])
        return {"a": state["a"] + 5}

    act = Activity(
        "Main",
        table(
            [
                Key("a", None, per_run=False, shared=False, initial=init_a),
                Key("b", None, per_run=True, shared=False, initial=init_b),
            ]
        ),
        [Node("step", step)],
        entries=("step",),
        init_order=("a", "b"),
    )
    rt = Runtime(RuntimeConfig(environ={}))
    r = runner.ActivityRunner(rt, "Main", act, announce=False)

    async def go() -> None:
        await r.run()
        await r.run()

    asyncio.run(go())
    assert calls_a == 1
    assert calls_b == 2
    assert seen_b == [11, 16]
    assert r.state["a"] == 20
    assert r.state["b"] == 16


# --- 3. FileStore restart & newly added persistent initial key -------------------------------------------------------


def test_persistent_initial_survives_filestore_restart_and_initializes_new_key(tmp_path: Path) -> None:
    store_path = tmp_path / "state.json"
    calls_a = 0

    def init_a(_state: Mapping[str, Any]) -> int:
        nonlocal calls_a
        calls_a += 1
        return 100

    def bump_a(state: dict[str, Any]) -> dict[str, Any]:
        return {"a": state["a"] + 1}

    act_v1 = Activity(
        "Main",
        table([Key("a", None, per_run=False, shared=False, initial=init_a)]),
        [Node("bump", bump_a)],
        entries=("bump",),
        init_order=("a",),
    )
    rt1 = Runtime(RuntimeConfig(environ={}), store=FileStore(store_path))
    r1 = runner.ActivityRunner(rt1, "Main", act_v1, announce=False)
    asyncio.run(r1.run())
    assert calls_a == 1
    assert r1.state["a"] == 101

    # Restart with a second runner on the same FileStore, adding a new per_run=False key `c`
    calls_c = 0

    def init_c(state: Mapping[str, Any]) -> int:
        nonlocal calls_c
        calls_c += 1
        return int(state["a"]) * 2

    act_v2 = Activity(
        "Main",
        table(
            [
                Key("a", None, per_run=False, shared=False, initial=init_a),
                Key("c", None, per_run=False, shared=False, initial=init_c),
            ]
        ),
        [Node("bump", bump_a)],
        entries=("bump",),
        init_order=("a", "c"),
    )
    rt2 = Runtime(RuntimeConfig(environ={}), store=FileStore(store_path))
    r2 = runner.ActivityRunner(rt2, "Main", act_v2, announce=False)

    async def go_v2() -> None:
        await r2.run()
        await r2.run()

    asyncio.run(go_v2())
    assert calls_a == 1  # never recomputed across restart
    assert calls_c == 1  # initialized once on Run 1 after restart, then persisted
    assert r2.state["a"] == 103
    assert r2.state["c"] == 202  # computed from a=101 on Run 1 of v2, kept on Run 2


# --- 4. Failed Run 1 does not poison store; explicit write of None IS preserved -------------------------------------


def test_failed_first_run_does_not_poison_filestore_with_none(tmp_path: Path) -> None:
    store_path = tmp_path / "state.json"
    calls_a = 0
    should_fail = True

    def init_a(_state: Mapping[str, Any]) -> str:
        nonlocal calls_a
        calls_a += 1
        return "computed"

    def work(state: dict[str, Any]) -> dict[str, Any]:
        if should_fail:
            raise RuntimeError("boom")
        return {"seen": state["a"]}

    act = Activity(
        "Main",
        table(
            [
                Key("a", None, per_run=False, shared=False, initial=init_a),
                Key("seen", None, per_run=False, shared=False),
            ]
        ),
        [Node("work", work)],
        entries=("work",),
        init_order=("a",),
    )

    rt1 = Runtime(RuntimeConfig(environ={}), store=FileStore(store_path))
    r1 = runner.ActivityRunner(rt1, "Main", act, announce=False)
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(r1.run())
    assert calls_a == 1
    saved = FileStore(store_path).load_activity("Main")
    assert saved is not None and "a" not in saved

    # Restart after failure: `a` was never persisted, so it computes cleanly on Run 1
    should_fail = False
    rt2 = Runtime(RuntimeConfig(environ={}), store=FileStore(store_path))
    r2 = runner.ActivityRunner(rt2, "Main", act, announce=False)
    asyncio.run(r2.run())
    assert calls_a == 2
    assert r2.state["a"] == "computed"
    assert r2.state["seen"] == "computed"


def test_explicit_write_of_none_on_successful_run_is_preserved_on_next_run(tmp_path: Path) -> None:
    store_path = tmp_path / "state.json"
    calls_a = 0
    seen_values: list[Any] = []

    def init_a(_state: Mapping[str, Any]) -> str:
        nonlocal calls_a
        calls_a += 1
        return "initial"

    def clear_on_first(state: dict[str, Any]) -> dict[str, Any]:
        seen_values.append(state["a"])
        return {"a": None}

    act = Activity(
        "Main",
        table([Key("a", None, per_run=False, shared=False, initial=init_a)]),
        [Node("clear", clear_on_first)],
        entries=("clear",),
        init_order=("a",),
    )

    rt1 = Runtime(RuntimeConfig(environ={}), store=FileStore(store_path))
    r1 = runner.ActivityRunner(rt1, "Main", act, announce=False)

    async def two_runs() -> None:
        await r1.run()
        await r1.run()

    asyncio.run(two_runs())
    assert calls_a == 1
    assert seen_values == ["initial", None]
    assert r1.state["a"] is None

    # Also preserved across a restarted runner loading the FileStore
    rt2 = Runtime(RuntimeConfig(environ={}), store=FileStore(store_path))
    r2 = runner.ActivityRunner(rt2, "Main", act, announce=False)
    asyncio.run(r2.run())
    assert calls_a == 1
    assert seen_values == ["initial", None, None]


# --- 5. compose.call always computes fresh callee locals ------------------------------------------------------------


def test_compose_call_always_computes_fresh_callee_locals() -> None:
    calls = 0

    def init_local(state: Mapping[str, Any]) -> str:
        nonlocal calls
        calls += 1
        return f"{state['x']}#{calls}"

    callee = Activity(
        "Callee",
        table(
            [
                Key("x", "", per_run=False, shared=False, read_only=True),
                Key("tag", None, per_run=False, shared=False, initial=init_local),
            ]
        ),
        [Node("id", lambda s: {})],
        entries=("id",),
        init_order=("tag",),
    )
    results: list[str] = []

    async def caller_step(state: dict[str, Any]) -> dict[str, Any]:
        _, first = await compose.call(callee, state, args={"x": "a"})
        _, second = await compose.call(callee, state, args={"x": "b"})
        results.extend([first["tag"], second["tag"]])
        return {}

    caller = Activity("Caller", table([]), [Node("go", caller_step)], entries=("go",))
    rt = Runtime(RuntimeConfig(environ={}))
    asyncio.run(scheduler.run_activity(rt, caller, {}))
    assert calls == 2
    assert results == ["a#1", "b#2"]
