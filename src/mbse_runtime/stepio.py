# SPDX-License-Identifier: Apache-2.0
"""What crossed a step's boundary: the values it read and the values it produced, reported with its `node_finished`.

A step function says what it resolved and produced where it already computes it:

    stepio.inputs(tool=name, arguments=args)      # names -> the values the step read
    stepio.outputs(result=text)                   # names -> the values the step produced
    stepio.note(is_error=True)                    # a fact a helper knows, for the step (or inner step) it runs for

The pipeline then adds `io` to the step's `node_finished`: `{"inputs": {...}, "outputs": {...}, "effect": "read"}`.
`effect` is what the step does outside the run (`graph.Node.effect`: pure, read, write or wait). `io` is reported when
the step fails too (what it had resolved or produced before), for the last attempt only.

Values are copied when they are recorded (a step's code that changes its input afterwards changes nothing in the
report), and only while something listens to the runtime's events: otherwise recording does nothing. Before the event
goes out each value is scrubbed (a connection value of an MCP server, or the value of an environment variable named like
a credential, becomes `[hidden]`) and cut: a value over `VALUE_CAP` bytes of JSON, or what is left over `STEP_CAP`, is
replaced by `{"$truncated": <length>, "preview": "..."}` while its small siblings stay.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import Any

from mbse_runtime import ide
from mbse_runtime.context import FRAME, NODE

VALUE_CAP = 64 * 1024  # bytes of JSON per reported value
STEP_CAP = 256 * 1024  # bytes of JSON per step
HIDDEN = "[hidden]"
MIN_HIDDEN = 6  # shorter values are not hidden: they would match everywhere
CREDENTIAL_WORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH")
AUTH_SCHEMES = ("basic", "bearer", "token", "apikey", "api-key", "digest")  # what may stand before a header's credential
GROUPS = ("inputs", "outputs")


def start() -> dict[str, dict[str, Any]]:
    """An empty record of a step's values."""
    return {"inputs": {}, "outputs": {}}


def recording() -> bool:
    """Whether the running step's values are recorded (the runtime's events have a listener)."""
    info = NODE.get()
    return info is not None and info.io is not None


def inputs(values: Mapping[str, Any] | None = None, /, **named: Any) -> None:
    """Records values the running step read, by name."""
    _record("inputs", values, named)


def outputs(values: Mapping[str, Any] | None = None, /, **named: Any) -> None:
    """Records values the running step produced, by name."""
    _record("outputs", values, named)


def note(**facts: Any) -> None:
    """Records facts a helper knows about the call it makes for the running step (a tool's `is_error`): they become
    outputs of the inner step the helper runs for, when there is one, else of the running step."""
    inner = FRAME.get().inner_step
    if inner is not None:
        inner.notes.update({name: snapshot(value) for name, value in facts.items()})
        return
    _record("outputs", None, facts)


def snapshot(value: Any) -> Any:
    """`value` as plain JSON data, a copy: what the step's code does with it later cannot change the report."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    try:
        return json.loads(json.dumps(value, default=str, ensure_ascii=False))
    except (TypeError, ValueError, RecursionError):
        return repr(value)


def _record(group: str, values: Mapping[str, Any] | None, named: Mapping[str, Any]) -> None:
    info = NODE.get()
    if info is None or info.io is None:
        return
    wanted = {**(values or {}), **named}
    info.io[group].update({str(name): snapshot(value) for name, value in wanted.items()})


def finish(recorded: Mapping[str, Mapping[str, Any]] | None, effect: str | None, rt: Any = None) -> dict[str, Any] | None:
    """The `io` of a finished step's event from its recorded values (`NodeInfo.io`) and its effect, scrubbed and cut;
    None when nobody listened or there is nothing to say."""
    if recorded is None:
        return None
    data: dict[str, Any] = {group: dict(recorded[group]) for group in GROUPS if recorded[group]}
    if effect is not None:
        data["effect"] = effect
    if not data:
        return None
    pattern = _pattern(hidden_values(rt))
    if pattern is not None:
        data = {name: _hide(value, pattern) for name, value in data.items()}
    for group in GROUPS:
        if group in data:
            data[group] = {name: ide.cut(value, VALUE_CAP) for name, value in data[group].items()}
    cut = ide.cut(data, STEP_CAP)
    return cut if isinstance(cut, dict) else data


def hidden_values(rt: Any) -> tuple[str, ...]:
    """What a report never shows: the MCP connection values of the runtime and the values of the environment variables
    that are named like credentials."""
    found: set[str] = set(rt.mcp.hidden_values()) if rt is not None else set()
    found.update(_environment_secrets())
    return tuple(sorted(found, key=len, reverse=True))


_SECRETS: list[tuple[str, ...]] = []  # the environment's credential values, read once per run (the environment is a few hundred names)


def forget_environment() -> None:
    """A run starts: read the environment's credential values again at its first step."""
    _SECRETS.clear()


def _environment_secrets() -> tuple[str, ...]:
    if not _SECRETS:
        _SECRETS.append(
            tuple(
                text
                for name, value in os.environ.items()
                if any(word in name.upper() for word in CREDENTIAL_WORDS)
                for text in secret_texts(value)
            )
        )
    return _SECRETS[0]


def secret_texts(value: str) -> list[str]:
    """The texts that give `value`, a secret, away: the whole of it, each of its lines (a key file is often printed line
    by line) and what follows the name of an authorization scheme (`Bearer <token>`: the token on its own). A text that
    is too short to be hidden is left out."""
    found = [value, *(line.strip() for line in value.splitlines())]
    scheme, _, credential = value.strip().partition(" ")
    if scheme.lower() in AUTH_SCHEMES:
        found.append(credential.strip())
    return [text for text in dict.fromkeys(found) if len(text) >= MIN_HIDDEN]


def connection_values(connection: Mapping[str, Any]) -> list[str]:
    """The texts of one MCP connection that must not be shown: its command, arguments, URL (and the parts of it that
    carry a login), working folder and header values, and the environment and headers of an mbse.toml entry. The
    description's own `env` literals are not credentials and are not listed."""
    found: list[str] = []

    def add(value: Any) -> None:
        if isinstance(value, str) and len(value) >= MIN_HIDDEN:
            found.append(value)

    add(connection.get("command"))
    for argument in connection.get("args") or ():
        add(argument)
    url = connection.get("url")
    add(url)
    if isinstance(url, str):
        _url_parts(url, add)
    add(connection.get("cwd"))
    deployment = connection.get("deployment")
    tables = [connection.get("headers")]  # header values may be credentials; the description's `env` literals are not
    if isinstance(deployment, Mapping):  # mbse.toml's layer is the operator's: it may hold credentials
        tables += [deployment.get("env"), deployment.get("headers")]
    for values in tables:
        if isinstance(values, Mapping):
            for value in values.values():
                add(value)
                for word in str(value).split():  # "Bearer <token>": the token on its own too
                    add(word)
    return found


def _url_parts(url: str, add: Any) -> None:
    from urllib.parse import parse_qsl, urlparse

    try:
        parts = urlparse(url)
    except ValueError:
        return
    add(parts.username)
    add(parts.password)
    for _name, value in parse_qsl(parts.query):
        add(value)
    add(parts.query)


def hide(text: str, values: Iterable[str]) -> str:
    """`text` with each of `values` replaced by `[hidden]`."""
    pattern = _pattern(tuple(sorted(set(values), key=len, reverse=True)))
    return pattern.sub(HIDDEN, text) if pattern is not None else text


@lru_cache(maxsize=16)
def _compiled(values: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile("|".join(re.escape(value) for value in values))


def _pattern(values: tuple[str, ...]) -> re.Pattern[str] | None:
    return _compiled(values) if values else None


def _hide(value: Any, pattern: re.Pattern[str]) -> Any:
    if isinstance(value, str):
        return pattern.sub(HIDDEN, value)
    if isinstance(value, dict):
        return {key: _hide(item, pattern) for key, item in value.items()}
    if isinstance(value, list):
        return [_hide(item, pattern) for item in value]
    return value
