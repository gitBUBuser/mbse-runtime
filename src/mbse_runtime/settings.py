# SPDX-License-Identifier: Apache-2.0
"""Settings without editing generated files: the command line wins, then an environment variable, then `mbse.toml`,
then the model's value (the one the description passes). Every value that differs from the model's is recorded as an
override, listed when a run starts ("models.default = 'openai/gpt-5' from mbse.toml").

One `Settings` belongs to one `Runtime`. The file is `RuntimeConfig.settings_file()` (--config, MBSE_CONFIG, the
package's own mbse.toml, ./mbse.toml), read once per path; `reload(path)` pins another. A missing file is no
settings, an unreadable or invalid one raises ValueError naming the file. Secrets never go in the file: a setting
names an environment variable instead (`secret_env = "..."`).

Dotted names follow the file's tables (a table or key name may itself contain dots; the longest match wins):

    models.default                       default model, "provider/model" (LiteLLM names)
    models.agents.<agent title>          model of one agent
    models.fallbacks                     a list: every agent's fallback models; or a table of lists by agent title
    budgets.llm_calls_per_run            per-run budgets (absent = none)
    budgets.tokens_per_run
    budgets.cost_per_run                 USD
    limits.llm_concurrency               parallel model calls (absent = unlimited)
    limits.map_concurrency               parallel items of a map / team
    limits.step_workers                  threads for the user's sync steps and tools (default min(32, CPUs + 4))
    limits.hook_workers                  threads for sync hooks and user event sinks (default 4)
    checks.call_types                    error (default) | warn | off: a call step's arguments and results against the types the called activity declares
    approvals.channels                   ["console", "ide", "webhook", "<custom>"] (or "a,b")
    approvals.timeout                    seconds or "30s" / "30m" / "2h"; absent = wait forever
    approvals.on_timeout                 "default" | "fail": overrides each step's own rule
    approvals.audit_file                 JSONL file the approval audit events are appended to
    approvals.webhook.url                where requests and settlements are POSTed
    approvals.webhook.secret_env         name of the env var holding the HMAC secret that signs those POSTs
    approvals.webhook.answer_base        public base URL for the answer link (default: the local server)
    mcp.servers.<key>                    table: command / args / env (stdio) or url / headers (http), per server
    log.level                            DEBUG, INFO, WARNING (default), ERROR
"""

from __future__ import annotations

import copy
import importlib
import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

try:
    import tomllib as _tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    _tomllib = importlib.import_module("tomli")
tomllib: Any = _tomllib

if TYPE_CHECKING:
    from mbse_runtime.config import RuntimeConfig

log = logging.getLogger("mbse_runtime.settings")

_SECRET_HINTS = ("key", "secret", "token", "password")


def _lookup(data: Any, parts: list[str]) -> tuple[bool, Any]:
    """Walks dotted parts through nested tables; a key may contain dots, so longer keys are tried first."""
    if not parts:
        return True, data
    if not isinstance(data, dict):
        return False, None
    for size in range(len(parts), 0, -1):
        key = ".".join(parts[:size])
        if key in data:
            found, value = _lookup(data[key], parts[size:])
            if found:
                return True, value
    return False, None


def _is_secret(name: str) -> bool:
    lowered = name.lower()
    last = lowered.rsplit(".", 1)[-1]
    # a URL often is the credential (incoming webhooks); headers and environments hold them
    return any(hint in lowered for hint in _SECRET_HINTS) or last.endswith("url") or last in ("env", "headers")


def _masked(name: str, value: Any) -> Any:
    if _is_secret(name):
        return "<hidden>"
    return {key: _masked(f"{name}.{key}", item) for key, item in value.items()} if isinstance(value, dict) else value


def read_file(path: str) -> dict[str, Any] | None:
    """An mbse.toml's tables; None when there is no such file; ValueError when it cannot be read."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"cannot read settings file {path}: {error}") from error


class Settings:
    """The settings of one runtime: mbse.toml, the environment and the command line, with the overrides recorded."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._overrides: list[str] = []
        self._data: dict[str, Any] | None = None
        self._target: str | None = None  # the path _data was read for
        self._pinned: str | None = None  # a path given to reload(): wins over the configured file
        self._path: str | None = None  # the file that actually exists and was read

    # --- the file ----------------------------------------------------------------------------------------------

    def _wanted(self) -> str:
        return self._pinned or self.config.settings_file()

    def _load(self) -> dict[str, Any]:
        target = self._wanted()
        if self._data is not None and target == self._target:
            return self._data
        data = read_file(target)
        self._path = target if data is not None else None
        self._data, self._target = (data or {}), target
        return self._data

    def loaded_path(self) -> str | None:
        """The mbse.toml that was read, None when there is none."""
        self._load()
        return self._path

    def reload(self, path: str | None = None) -> None:
        """Reads mbse.toml again: from `path` (which then stays in force), else the configured file. Clears the
        recorded overrides. A broken file raises and does not stay in force."""
        before = self._pinned
        self._overrides.clear()
        self._data = None
        self._pinned = path
        try:
            self._load()
        except ValueError:
            self._pinned = before
            raise

    # --- values ------------------------------------------------------------------------------------------------

    def _record(self, name: str, value: Any, source: str) -> None:
        shown = "<hidden>" if _is_secret(name) else repr(_masked(name, value))
        line = f"{name} = {shown} from {source}"
        if line not in self._overrides:
            self._overrides.append(line)

    def record(self, name: str, value: Any, source: str) -> None:
        """Records an override that did not come through `setting` (e.g. an MCP server taken from mbse.toml)."""
        self._record(name, value, source)

    def setting(self, name: str, *, env: str | None = None, model: Any = None, parse: Callable[[str], Any] = str) -> Any:
        """The effective value of a setting: the command line's, else `env` (parsed with `parse`) when that variable
        is set and not empty, else the mbse.toml value at the dotted `name`, else `model`. A result that differs
        from `model` is recorded in `overrides()`."""
        given, value = self.config.cli_value(name)
        if given:
            if value != model:
                self._record(name, value, "the command line")
            return value
        if env is not None:
            raw = self.config.env(env)
            if raw is not None:
                value = parse(raw)
                if value != model:
                    self._record(name, value, env)
                return value
        found, value = _lookup(self._load(), name.split("."))
        if found:
            if isinstance(value, str) and parse is not str:
                try:
                    value = parse(value)
                except ValueError:
                    log.warning("mbse.toml: %s = %r is not valid here; ignored", name, value)
                    return model
            if value != model:
                self._record(name, value, "mbse.toml")
            return value
        return model

    def lookup(self, name: str) -> tuple[bool, Any]:
        """Whether mbse.toml has a value at the dotted `name`, and a copy of it (records no override)."""
        found, value = _lookup(self._load(), name.split("."))
        return found, copy.deepcopy(value) if found else None

    def table(self, name: str) -> dict[str, Any]:
        """A whole mbse.toml table (e.g. "mcp.servers"), {} when absent or not a table."""
        found, value = self.lookup(name)
        return value if found and isinstance(value, dict) else {}

    def overrides(self) -> list[str]:
        """One human-readable line per override recorded so far."""
        return list(self._overrides)
