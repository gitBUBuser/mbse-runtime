# SPDX-License-Identifier: Apache-2.0
"""What an MCP server is started or reached with: environment variables and request headers.

A server's description holds `env` (literal values), `env_from` (names of environment variables), `headers_from`
(header name -> the name of an environment variable) and `timeouts`; an `mbse.toml` entry adds a `deployment` layer
over them. Names, never secret values, are in the description: `build` reads a name's value from the runtime's
environment only when a server is started or fetched, never in a dry run or for a server nothing uses.

The child's environment is built in this order, a later layer replacing an earlier name (names compare case-insensitively,
as the Windows environment does), except `PYTHONPATH`, whose later parts are appended so a script can always import the
runtime: 1. the launch variables the runtime itself needs (`launch_env`), 2. `env` literals, 3. `env_from` names (the
description's, then the deployment's), 4. the deployment's `env` literals. Headers: `headers`, `headers_from`, the
deployment's `headers_from`, then its `headers`; the last layer wins. A value is used exactly as written or read: it is
never filled from run data.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_HEADER = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+\Z")
TIMEOUT_FIELDS = ("start_s", "call_s")


class LaunchError(ValueError):
    """A launch setting is invalid, or a name it needs is not set. The message names the server and the setting, never a value."""


@dataclass(frozen=True)
class Launch:
    """The environment and headers one server is started with, and the values read from names (to be hidden)."""

    env: dict[str, str]
    headers: dict[str, str]
    secrets: tuple[str, ...]


def positive_seconds(value: Any, where: str) -> float:
    """`value` as a finite number of seconds above zero; anything else is a `LaunchError` naming `where`."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise LaunchError(f"{where} must be a number above 0 (seconds)")
    return float(value)


def check(key: str, spec: Mapping[str, Any]) -> None:
    """Rejects an invalid description of a server's launch settings: zero, negative or non-finite timeouts, an invalid or
    duplicate (case-insensitive) variable or header name."""
    where = f"MCP server {key!r}"
    for table in ("env", "headers", "headers_from", "timeouts"):
        if table in spec and not isinstance(spec[table], Mapping):
            raise LaunchError(f"{where}: {table} must be a table of names and values")
    if "env_from" in spec and (isinstance(spec["env_from"], str) or not isinstance(spec["env_from"], (list, tuple))):
        raise LaunchError(f"{where}: env_from must be a list of environment variable names")
    for name, value in (spec.get("timeouts") or {}).items():
        if name not in TIMEOUT_FIELDS:
            raise LaunchError(f"{where}: unknown timeout {name!r} (use start_s or call_s)")
        positive_seconds(value, f"{where}: timeouts.{name}")
    names = [*(spec.get("env") or {}), *(spec.get("env_from") or ())]
    for name in names:
        if not isinstance(name, str) or not name or "=" in name or "\0" in name or name != name.strip():
            raise LaunchError(f"{where}: {name!r} is not a valid environment variable name")
    for name in spec.get("env_from") or ():
        if not _NAME.match(name):
            raise LaunchError(f"{where}: env_from name {name!r} is not an environment variable name")
    _unique(names, f"{where}: environment variable")
    headers = spec.get("headers_from") or {}
    for header, name in headers.items():
        if not _HEADER.match(header):
            raise LaunchError(f"{where}: {header!r} is not a valid header name")
        if not isinstance(name, str) or not _NAME.match(name):
            raise LaunchError(f"{where}: header {header} must name an environment variable")
    for header in spec.get("headers") or {}:
        if not _HEADER.match(header):
            raise LaunchError(f"{where}: {header!r} is not a valid header name")
    _unique([*headers, *(spec.get("headers") or {})], f"{where}: header")


def _unique(names: list[str], what: str) -> None:
    seen: dict[str, str] = {}
    for name in names:
        folded = name.upper()
        if folded in seen:
            raise LaunchError(f"{what} {name!r} is set twice (names compare without case)")
        seen[folded] = name


def timeouts(connection: Mapping[str, Any], default_start: float, default_call: float) -> tuple[float, float]:
    """(start, call) seconds: the deployment value, else the description's, else the defaults given (the environment's)."""
    layers = [(connection.get("deployment") or {}).get("timeouts") or {}, connection.get("timeouts") or {}]

    def pick(field: str, default: float) -> float:
        for layer in layers:
            if field in layer:
                return positive_seconds(layer[field], f"timeouts.{field}")
        return default

    return pick("start_s", default_start), pick("call_s", default_call)


def _put(table: dict[str, str], name: str, value: str) -> None:
    folded = name.upper()
    existing = next((n for n in table if n.upper() == folded), None)
    if existing is None:
        table[name] = value
    elif folded == "PYTHONPATH":
        table[existing] = os.pathsep.join(part for part in (table[existing], value) if part)
    else:
        del table[existing]
        table[name] = value


def over_http(connection: Mapping[str, Any]) -> bool:
    """Whether the server is reached by its URL (SSE or Streamable HTTP) instead of over a process's standard streams."""
    return str(connection.get("transport", "stdio")).replace("-", "_") != "stdio"


def _environment(connection: Mapping[str, Any], named: Callable[[str, str], str | None]) -> dict[str, str]:
    """The environment layers of the module's docstring, in their order. `named(name, purpose)` reads a name's value."""
    deployment: Mapping[str, Any] = connection.get("deployment") or {}
    env: dict[str, str] = {}
    for layer in (connection.get("launch_env") or {}, connection.get("env") or {}):
        for name, value in layer.items():
            _put(env, name, str(value))
    for name in [*(connection.get("env_from") or ()), *(deployment.get("env_from") or ())]:
        if (value := named(name, "environment variable")) is not None:
            _put(env, name, value)
    for name, value in (deployment.get("env") or {}).items():
        _put(env, name, str(value))
    return env


def _headers(connection: Mapping[str, Any], named: Callable[[str, str], str | None]) -> dict[str, str]:
    """The header layers of the module's docstring, in their order. `named(name, purpose)` reads a name's value."""
    deployment: Mapping[str, Any] = connection.get("deployment") or {}
    headers: dict[str, str] = {}
    for header, value in (connection.get("headers") or {}).items():
        _put(headers, header, str(value))
    for layer in (connection.get("headers_from") or {}, deployment.get("headers_from") or {}):
        for header, name in layer.items():
            if (value := named(name, f"header {header}")) is not None:
                _put(headers, header, value)
    for header, value in (deployment.get("headers") or {}).items():
        _put(headers, header, str(value))
    return headers


def build(key: str, connection: Mapping[str, Any], read: Callable[[str], str | None], *, starts_script: bool = False) -> Launch:
    """The environment and headers for starting or reaching `key`. `read(name)` gives a variable's value (None or "" = not
    set). A name that is not set fails before anything is started, naming every missing variable and what needs it.

    Only what the server uses is built, read and required: the environment when a process is started (a stdio command, or
    with `starts_script` the script of a package server served over HTTP), the headers when it is reached over HTTP. A name
    in the other group is stored, not used: it is never read and never missing."""
    secrets: list[str] = []
    missing: list[str] = []

    def named(name: str, purpose: str) -> str | None:
        value = read(name)
        if value is None or value == "":
            missing.append(f"{name} ({purpose})")
            return None
        secrets.append(value)
        return value

    env = _environment(connection, named) if starts_script or not over_http(connection) else {}
    headers = _headers(connection, named) if over_http(connection) else {}
    if missing:
        raise LaunchError(f"MCP server {key!r} needs {', '.join(missing)}, which {'is' if len(missing) == 1 else 'are'} not set")
    return Launch(env, headers, tuple(dict.fromkeys(secrets)))
