# SPDX-License-Identifier: Apache-2.0
"""Run in a process of its own by test_quality.py: what must hold for a whole program.

offline   the Personal Agent port, every fixture scenario (with PYTHONASYNCIODEBUG=1 asyncio reports a blocked loop)
live      first use of LiteLLM and of the MCP SDK: imported before the loop runs, or off its thread
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import pathlib
import sys
import threading
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]


def offline() -> None:
    import personal_agent_port as port
    import pytest

    from mbse_runtime import Runtime, scheduler

    scenarios = json.loads((HERE / "fixtures" / "personal_agent_dry_run.json").read_text(encoding="utf-8"))["scenarios"]

    async def run_all() -> None:
        for scenario in scenarios:
            with pytest.MonkeyPatch.context() as patch:
                answers = port.Answers(scenario["answers"])
                answers.install(patch)
                patch.setenv("MBSE_APPROVAL", scenario["approval"])
                rt = Runtime()  # every scenario on a runtime of its own
                rt.llm.set_client(port.AnsweringClient(answers))
                with rt.activate():
                    await scheduler.run_activity(rt, port.AGENT_LOOP, dict(scenario["inputs"]))

    asyncio.run(run_all())
    print(json.dumps({"scenarios": len(scenarios)}))


class ImportWatch:
    """A meta path finder that only records where a module was first imported: on the running loop's thread or not."""

    def __init__(self) -> None:
        self.on_loop: dict[str, bool] = {}

    def find_spec(self, name: str, path: object = None, target: object = None) -> None:
        if name in ("litellm", "mcp.client.stdio") and name not in self.on_loop:
            try:
                asyncio.get_running_loop()
                running = True
            except RuntimeError:
                running = False
            self.on_loop[name] = running and threading.current_thread() is threading.main_thread()


def live() -> None:
    os.environ.update(MBSE_LLM="live", MBSE_MCP="live", LITELLM_LOCAL_MODEL_COST_MAP="True")
    watch = ImportWatch()
    sys.meta_path.insert(0, watch)

    from mbse_runtime import Runtime, RuntimeConfig, cli, ide, llm, mcp
    from mbse_runtime.program import Manifest

    report: dict[str, object] = {}
    rt = Runtime(RuntimeConfig(environ=dict(os.environ)))

    async def run_runtime(manifest: Manifest, *, connection: ide.IdeConnection | None = None) -> dict[str, dict[str, Any]]:
        report["llm_before_loop"] = "litellm" in sys.modules
        report["frozen"] = gc.get_freeze_count() > 0
        rt.mcp.configure({"gone": {"transport": "stdio", "command": "mbse-no-such-program", "args": []}})
        with rt.activate():
            try:
                await mcp.mcp_read_resource("gone", "x://y")  # the SDK loads, then the server fails to start
            except mcp.McpError:
                report["mcp_failed_to_start"] = True
        return {"Main": {"helpers": bool(llm.call_llm)}}

    rt.run_program = run_runtime
    cli.run(rt, Manifest("probe", (), llm={}))  # a program with agents: LiteLLM is preloaded and the heap frozen
    print(json.dumps({**report, "imported_on_loop": watch.on_loop}))


if __name__ == "__main__":
    {"offline": offline, "live": live}[sys.argv[1]]()
