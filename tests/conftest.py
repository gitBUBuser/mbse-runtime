# SPDX-License-Identifier: Apache-2.0
"""Every test runs on a runtime of its own: nothing in mbse_runtime is module-level, so there is nothing to reset.

The `rt` fixture builds a fresh `Runtime` and makes it the current one for the test, so the thin helpers step code
calls (`ask`, `call_llm`, `call` ...) find it, also inside `asyncio.run`. It reads `os.environ` itself, so
`monkeypatch.setenv` in a test reaches it. No developer's own mbse.toml and no MBSE_* variable of the shell leak in.

Every event the test's runtime emits is checked against `mbse_runtime/protocol/events.schema.json`, as it goes on the
wire: an event the schema does not describe fails the test. A test of the bus itself, with made-up events, is marked
`unchecked_events`. An event whose values were cut down (over the message limit) is not checked.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from core_support import undescribed

from mbse_runtime import Runtime, RuntimeConfig


@pytest.fixture(autouse=True)
def rt(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Runtime]:
    for name in list(os.environ):
        if name.startswith("MBSE_") and name != "MBSE_TIME_SCALE":
            monkeypatch.delenv(name)
    monkeypatch.setenv("MBSE_CONFIG", str(tmp_path / "no-mbse.toml"))  # never a developer's own mbse.toml
    runtime = Runtime(RuntimeConfig(environ=os.environ))
    problems: list[str] = []
    if request.node.get_closest_marker("unchecked_events") is None:

        def check(event: dict[str, Any]) -> None:
            problems.extend(undescribed(event))

        runtime.events.add_sink(check)
    with runtime.activate():
        yield runtime
    runtime.approvals.close()
    if problems:
        pytest.fail("events that events.schema.json does not describe:\n  " + "\n  ".join(problems[:20]), pytrace=False)
