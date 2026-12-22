# SPDX-License-Identifier: Apache-2.0
"""What one runtime runs with: `RuntimeConfig`, resolved from the command line, the environment and mbse.toml.

Precedence, for every value that more than one source can give: the command line (`cli.main` fills the explicit
fields), then the environment, then mbse.toml (through `Settings`), then the model's default. Nothing is ever written
back to `os.environ`.

`environ` is the mapping the environment values are read from. `cli.main` hands in a snapshot (`dict(os.environ)`),
so a program's configuration is fixed when it starts. Tests may hand in `os.environ` itself, so `monkeypatch.setenv`
still reaches the runtime they built.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

CLI_WEBHOOK_PORT = 8765  # `python -m <pkg>`: the documented default port of webhook triggers and approval answers


DEFAULT_HOOK_WORKERS = 4


def default_step_workers() -> int:
    """The threads of the step executor when nothing says otherwise: the standard library's own default for threads."""
    return min(32, (os.cpu_count() or 1) + 4)


def _environment() -> Mapping[str, str]:
    return os.environ


@dataclass(frozen=True)
class RuntimeConfig:
    """The inputs of one `Runtime`. The explicit fields are the command line's; the properties resolve each value from
    them, the environment and its default.

    environ: where environment values are read (see the module docstring).
    config_path: `--config`: the mbse.toml to read (wins over MBSE_CONFIG and the package's own mbse.toml).
    package_root: the folder that holds the package's pyproject.toml and mbse.toml (None: the working directory).
    activity: `python -m <pkg> <activity>`: run only that activity (else MBSE_ACTIVITY, else every activity).
    alone: the selected activity runs once at the start even when it has no start run of its own (it is only called),
        and the other activities' signal triggers stay wired (their listeners run as their own runs; nothing else of
        them starts): single-activity run mode (`load {activity}`). The command line never sets it.
    default_model: `--model` (else MBSE_DEFAULT_MODEL, else mbse.toml `models.default`, else the model's).
    max_llm_calls: `--max-llm-calls`: the process's model-call budget, 0 = none (else MBSE_MAX_LLM_CALLS).
    webhook_port: the port of the webhook server (else MBSE_WEBHOOK_PORT, else `default_webhook_port`).
    default_webhook_port: 0 for a runtime built in code (tests, embedding: a free port, no collisions); the command
        line passes 8765.
    ide: `--ide HOST:PORT`: the address of the IDE channel (else MBSE_IDE). The IDE listens there before it
        starts Python; its one-time token comes in MBSE_IDE_TOKEN (never on the command line).
    events_file: `--events PATH`: write every event as one JSON line to this file (else MBSE_EVENTS_FILE).
    code: `--code scripted`: user code answers from the model's dry-run answers instead of running (else MBSE_CODE;
        the IDE's dry run): the package is loaded with its user code scripted, never imported (`ir.load`).
    breakpoints: `--breakpoints ID,ID`: node ids (or step names) a run pauses before, besides what the IDE sets through
        `set_breakpoints` (the model no longer carries any: the IDE launches a live run with them).
    step_workers: threads for the user's sync steps and sync `@tool`s (else MBSE_STEP_WORKERS, else mbse.toml
        `limits.step_workers`, else `default_step_workers()`).
    hook_workers: threads for sync hooks and user event sinks (else MBSE_HOOK_WORKERS, else mbse.toml
        `limits.hook_workers`, else 4).
    clock: "virtual": model time jumps to the next due wait instead of passing (else MBSE_CLOCK; the IDE's dry run,
        see `clock`).
    """

    environ: Mapping[str, str] = field(default_factory=_environment)
    config_path: str | None = None
    package_root: str | None = None
    activity: str | None = None
    alone: bool = False
    default_model: str | None = None
    max_llm_calls: int | None = None
    webhook_port: int | None = None
    default_webhook_port: int = 0
    ide: str | None = None
    events_file: str | None = None
    code: str | None = None
    breakpoints: tuple[str, ...] = ()
    clock: str | None = None
    step_workers: int | None = None
    hook_workers: int | None = None

    # --- the environment ---------------------------------------------------------------------------------------

    def env(self, name: str, default: str | None = None) -> str | None:
        """An environment value; unset and "" both give `default`."""
        value = self.environ.get(name)
        return default if value is None or value == "" else value

    def _number(self, name: str, default: float, parse: Any = float) -> Any:
        value = self.env(name)
        if value is None:
            return default
        try:
            return parse(value)
        except ValueError:
            return default

    def _seconds(self, name: str, default: float) -> float:
        """A number of seconds above zero from the environment; an invalid value is an error naming the variable."""
        value = self.env(name)
        if value is None:
            return default
        try:
            seconds = float(value)
        except ValueError:
            seconds = math.nan
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{name} must be a number of seconds above 0, not {value!r}")
        return seconds

    # --- typed values ------------------------------------------------------------------------------------------

    @property
    def time_scale(self) -> float:
        """MBSE_TIME_SCALE: 1 = real time, 0.1 = ten times faster, 0 = no waiting."""
        return max(0.0, float(self._number("MBSE_TIME_SCALE", 1.0)))

    @property
    def llm_mode(self) -> str:
        """MBSE_LLM: "live" (also its older name "claude"), "fake", or "offline" (anything else, unset included)."""
        mode = self.env("MBSE_LLM", "") or ""
        return "live" if mode in ("live", "claude") else "fake" if mode == "fake" else "offline"

    @property
    def code_timeout(self) -> float:
        """MBSE_CODE_TIMEOUT: the seconds a patched «code» step's code may run (default 10)."""
        return self._number("MBSE_CODE_TIMEOUT", 10.0)

    @property
    def code_mode(self) -> str:
        """--code, else MBSE_CODE: "scripted" (user code answers from the dry-run answers) or "run" (anything else)."""
        mode = self.code or self.env("MBSE_CODE", "") or ""
        return "scripted" if mode == "scripted" else "run"

    @property
    def clock_mode(self) -> str:
        """The clock, else MBSE_CLOCK: "virtual" (time jumps to the next due wait) or "real" (anything else)."""
        mode = self.clock or self.env("MBSE_CLOCK", "") or ""
        return "virtual" if mode == "virtual" else "real"

    @property
    def mcp_live(self) -> bool:
        """MBSE_MCP=live: all MCP I/O reaches the real servers - Read Resource, Call Tool, prompts and the tools a model is
        offered (else offline stubs)."""
        return self.env("MBSE_MCP") == "live"

    @property
    def max_runs(self) -> int:
        """MBSE_MAX_RUNS: runs per activity before its runner is done; 0 = no limit."""
        return int(self._number("MBSE_MAX_RUNS", 0, int))

    @property
    def process_llm_calls(self) -> int:
        """The process's model-call budget: --max-llm-calls, else MBSE_MAX_LLM_CALLS; 0 = none."""
        if self.max_llm_calls is not None:
            return max(0, self.max_llm_calls)
        return max(0, int(self._number("MBSE_MAX_LLM_CALLS", 0, int)))

    @property
    def approval_preset(self) -> str | None:
        """MBSE_APPROVAL: the answer to every question, given at once (None = ask). "" is an answer too (None)."""
        return self.environ.get("MBSE_APPROVAL")

    @property
    def ide_address(self) -> str | None:
        """Where the IDE channel listens: --ide, else MBSE_IDE; None = no IDE (a run from a terminal)."""
        return self.ide or self.env("MBSE_IDE")

    @property
    def ide_token(self) -> str:
        """MBSE_IDE_TOKEN: the one-time token the IDE gave this process; the first message of the channel carries it."""
        return self.env("MBSE_IDE_TOKEN", "") or ""

    @property
    def events_live(self) -> bool:
        """An IDE is attached (`ide_address`): it shows the events, answers the questions and sends the commands."""
        return self.ide_address is not None

    @property
    def events_path(self) -> str | None:
        """The event log file: --events, else MBSE_EVENTS_FILE; None = none."""
        return self.events_file or self.env("MBSE_EVENTS_FILE")

    @property
    def requirements_warn(self) -> bool:
        """MBSE_REQUIREMENTS=warn: a violated requirement is reported, not raised (unless the step is strict)."""
        return self.env("MBSE_REQUIREMENTS") == "warn"

    @property
    def selected_activity(self) -> str | None:
        """The activity to run alone: the command line's, else MBSE_ACTIVITY; None = every activity."""
        return self.activity or self.env("MBSE_ACTIVITY")

    @property
    def fake_llm_script(self) -> str:
        """MBSE_FAKE_LLM: the JSON file of scripted turns (`MBSE_LLM=fake`)."""
        return self.env("MBSE_FAKE_LLM", "") or ""

    @property
    def mcp_start_timeout(self) -> float:
        """MBSE_MCP_START_TIMEOUT: seconds an MCP server may take to start (default 60). Zero, negative, non-finite and
        non-numeric values are rejected."""
        return self._seconds("MBSE_MCP_START_TIMEOUT", 60.0)

    @property
    def mcp_call_timeout(self) -> float:
        """MBSE_MCP_TIMEOUT: seconds a single MCP RPC call may take (default 60). Zero, negative, non-finite and
        non-numeric values are rejected."""
        return self._seconds("MBSE_MCP_TIMEOUT", 60.0)

    @property
    def llm_timeout(self) -> float:
        """MBSE_LLM_TIMEOUT: default timeout in seconds for a live LLM call (default `llm.defaults.TIMEOUT_S`, 120)."""
        from mbse_runtime.llm.defaults import TIMEOUT_S  # here, not at the top: importing the configuration loads no LLM layer

        return float(self._number("MBSE_LLM_TIMEOUT", TIMEOUT_S))

    def webhook_port_in_force(self) -> int:
        """The webhook server's port: the explicit one, else MBSE_WEBHOOK_PORT, else the default (0 = any free port)."""
        if self.webhook_port is not None:
            return self.webhook_port
        return int(self._number("MBSE_WEBHOOK_PORT", self.default_webhook_port, int))

    def settings_file(self) -> str:
        """The mbse.toml to read: --config, else MBSE_CONFIG, else the package's own, else ./mbse.toml."""
        if self.config_path:
            return self.config_path
        env = self.env("MBSE_CONFIG")
        if env:
            return env
        return os.path.join(self.package_root or os.getcwd(), "mbse.toml")

    def cli_value(self, setting: str) -> tuple[bool, Any]:
        """A setting the command line gives (`models.default` from --model): (given, value)."""
        if setting == "models.default" and self.default_model:
            return True, self.default_model
        if setting == "limits.step_workers" and self.step_workers is not None:
            return True, self.step_workers
        if setting == "limits.hook_workers" and self.hook_workers is not None:
            return True, self.hook_workers
        return False, None
