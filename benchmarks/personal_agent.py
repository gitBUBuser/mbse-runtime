# SPDX-License-Identifier: Apache-2.0
"""The runtime's own overhead: the Personal Agent port, offline, with scripted answers (no model, server or wait).

    python benchmarks/personal_agent.py            compare with benchmarks/baseline.json
    python benchmarks/personal_agent.py --record   write the baseline

Not a test: timings depend on the machine, so compare numbers from one machine only.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import platform
import statistics
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE.parent / "tests")]

import personal_agent_port as port  # noqa: E402
import pytest  # noqa: E402

from mbse_runtime import scheduler  # noqa: E402
from mbse_runtime.llm import clients  # noqa: E402

RUNS = 30


def measure() -> dict[str, dict[str, float]]:
    fixture = HERE.parent / "tests" / "fixtures" / "personal_agent_dry_run.json"
    measured: dict[str, dict[str, float]] = {}
    for scenario in json.loads(fixture.read_text(encoding="utf-8"))["scenarios"]:
        times = []
        for _ in range(RUNS):
            with pytest.MonkeyPatch.context() as patch:
                answers = port.Answers(scenario["answers"])
                answers.install(patch)
                patch.setenv("MBSE_APPROVAL", scenario["approval"])
                clients.set_client(port.AnsweringClient(answers))
                started = time.perf_counter()
                asyncio.run(scheduler.run_activity(port.AGENT_LOOP, dict(scenario["inputs"])))
                times.append(time.perf_counter() - started)
        measured[scenario["name"]] = {"ms": round(statistics.median(times) * 1000, 2), "steps": len(scenario["expected"]["steps"])}
    return measured


def main() -> None:
    os.environ["MBSE_TIME_SCALE"] = "0"
    path = HERE / "baseline.json"
    record = "--record" in sys.argv[1:]
    baseline = {} if record or not path.exists() else json.loads(path.read_text(encoding="utf-8"))["scenarios"]
    now = measure()
    for name, entry in now.items():
        before = baseline.get(name, {}).get("ms")
        change = f"  ({entry['ms'] / before:.2f} x baseline)" if before else ""
        print(f"{name:40} {entry['steps']:3} steps {entry['ms']:8.2f} ms{change}")
    if record:
        about = {"python": platform.python_version(), "system": platform.system(), "median_of": RUNS}
        path.write_text(json.dumps({**about, "scenarios": now}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
