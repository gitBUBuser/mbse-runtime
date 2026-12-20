# SPDX-License-Identifier: Apache-2.0
"""What a step does with the user's code: the helpers every generated module used to carry.

An exporter used to write these as raw Python into each package's `runtime.py` (`_code_update`, `_pin_result`,
`_run_code`, `_code_failed`, the patch safety gate, `_raised_error`). They are runtime code now, ported verbatim (same
rules, same messages); the «code» and «raise» handlers (`mbse_runtime.handlers.code`, `.raise_`) call them.

- `code_update`: the update of a «code» step - a dict of state keys (None = no change), unknown keys dropped with a
  warning, a write to an append key one item;
- `pin_result`: the update of a step with output pins;
- `run_code`: runs the step's function; its own code in this process, or - when its code comes from data (a patch) -
  the patch, once it passed the safety gate, in a separate process; a failure is marked with the code and its inputs;
- `raised_error`: what a «raise» step raises.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from mbse_runtime import context, stepio
from mbse_runtime import keys as keys_mod
from mbse_runtime.errors import CodeRejected
from mbse_runtime.failures import CATEGORIES, attach, make_error

DEFAULT_CODE_TIMEOUT = 10.0  # seconds patched code may run (MBSE_CODE_TIMEOUT)


def code_update(node_name: str, result: Any, keys: Mapping[str, Any], known: frozenset[str] | set[str]) -> dict[str, Any]:
    """The update of a <<code>> step: a dict of state keys (None = no change); a write to an append key is one item.

    `keys`: the step's activity's key table; `known`: every key of every activity (what a step's code may write: keys
    of other activities pass here and are dropped later by the pipeline)."""
    if result is None:
        return {}
    if not isinstance(result, dict):
        raise TypeError(f"{node_name} must return a dict of state keys, not {type(result).__name__}")
    unknown = sorted(str(key) for key in result if key not in known)
    if unknown:
        logging.getLogger("mbse_runtime.model").warning(f"[{node_name}] ignored keys that are not in the state: {', '.join(unknown)}")
    return {key: keys_mod.wrap_write(keys, key, value) for key, value in result.items() if key in known}


def pin_result(node_name: str, result: Any, pins: Mapping[str, str]) -> dict[str, Any]:
    """The update of a step with output pins: one output returns its plain value, several return a dict of the output names."""
    if result is None:
        return {}
    if len(pins) == 1:
        return {next(iter(pins.values())): result}
    if not isinstance(result, dict):
        raise TypeError(
            f"{node_name} has {len(pins)} outputs ({', '.join(pins)}) and must return a dict of them, not {type(result).__name__}"
        )
    missing = sorted(pin for pin in pins if pin not in result)
    if missing:
        sys.stderr.write(f"[{node_name}] did not return: {', '.join(missing)}\n")
    return {key: result[pin] for pin, key in pins.items() if pin in result}


def normalize_code(code: str) -> str:
    """Line-ending normalized source without leading or trailing blank lines."""
    return code.replace("\r\n", "\n").replace("\r", "\n").strip("\n")


_normalize_code = normalize_code


def strip_fences(code: str) -> str:
    """Code as a model writes it, without the ``` fence around it (the dry run's rule)."""
    lines = normalize_code(code).split("\n")
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip("\n")


def code_failed(error: BaseException, code: str, inputs: Mapping[str, Any]) -> None:
    """Marks a failure of a <<code>> step's code with that code, its inputs and the traceback - its error dict reports them."""
    if getattr(error, "mbse_code", None) is not None:
        return
    import traceback

    try:
        attrs: dict[str, Any] = {"mbse_code": code, "mbse_inputs": json.loads(json.dumps(dict(inputs), default=str))}
        if getattr(error, "mbse_traceback", None) is None:
            attrs["mbse_traceback"] = "".join(traceback.format_exception(type(error), error, error.__traceback__)).rstrip()
        attach(error, **attrs)
    except AttributeError:
        pass


def run_code(
    step: str,
    function: Callable[..., Any],
    inputs: Mapping[str, Any],
    code: str,
    patch: str | None = None,
    signature: str = "",
    pins: tuple[str, ...] = (),
    examples: tuple[Any, ...] = (),
    node_id: str = "",
) -> Any:
    """Runs a <<code>> step's function: its own code in this process, or - when its code comes from data - the patch,
    once it passed the safety gate, in a separate process."""
    source = strip_fences(patch) if patch else code
    try:
        patched = _runs_patch(step, source, code, signature, pins, node_id=node_id)
        if patched:
            try:
                return _run_patched(
                    step, source, signature, pins, dict(inputs), examples, node_id=node_id, record_version=patch is not None
                )
            except CodeRejected:
                if patch is not None:
                    stepio.outputs(patched=False)
                raise
        if patch is not None:
            stepio.outputs(patched=False, patch_version="model")
        return function(**inputs)
    except Exception as error:
        code_failed(error, source, inputs)
        raise


async def run_tool_code(
    step: str,
    run: Callable[[dict[str, Any]], Awaitable[Any]],
    inputs: Mapping[str, Any],
    code: str,
    patch: str | None = None,
    signature: str = "",
    pins: tuple[str, ...] = (),
    examples: tuple[Any, ...] = (),
    node_id: str = "",
) -> Any:
    """`run_code` for a tool whose body is a <<code>> step: `run` is the tool's own run (called with the model's
    arguments), the patch runs as a step's does - through the same gate, in a separate process (waited for in the
    step executor) - and a failure is marked with the code and its inputs the same way."""
    source = strip_fences(patch) if patch else code
    try:
        if _runs_patch(step, source, code, signature, pins, node_id=node_id):
            return await context.run_sync(_run_patched, step, source, signature, pins, dict(inputs), examples, node_id, False)
        return await run(dict(inputs))
    except Exception as error:
        code_failed(error, source, inputs)
        raise


def _runs_patch(step: str, source: str, code: str, signature: str, pins: tuple[str, ...], *, node_id: str = "") -> bool:
    """Whether a call runs patched code: its code comes from data and differs from the model's. The dry run never runs
    it: the patch passes the gate's checks that run nothing, then the step's own (scripted) function answers."""
    norm_source = _normalize_code(source)
    if not norm_source or norm_source == _normalize_code(code):
        return False
    from mbse_runtime import offline

    if offline.scripted_code():
        try:
            _gate(step, _patched_function(source, signature), pins, ())
        except CodeRejected as rejected:
            current = context.CURRENT.get()
            attempt = _next_patch_attempt(current, node_id or step)
            _emit_patch_log(
                current,
                level="warning",
                node_id=node_id,
                patch_status="rejected",
                patch_attempt=attempt,
                message=f"fix #{attempt} rejected: {_reject_reason(str(rejected))}",
            )
            raise
        return False
    return True


# --- code from data: the safety gate and the isolated runner ------------------------------------------------------------

_ISOLATED_KEEP_ENV = (
    "SYSTEMROOT",
    "WINDIR",
    "SYSTEMDRIVE",
    "PATH",
    "PATHEXT",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
    "PYTHONUTF8",
    "PYTHONIOENCODING",
)


def _isolated_env() -> dict[str, str]:
    """Minimal environment for isolated patched code: OS essentials only, never provider keys or runtime tokens."""
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        if key.upper() in _ISOLATED_KEEP_ENV:  # an allowlist of exact names: secrets are never on it
            env[key] = value
    env["PYTHONUTF8"] = "1"
    return env


_ISOLATED = r"""
import json, sys, traceback
from typing import Any
sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
request = json.loads(sys.stdin.read())
namespace = {"__name__": "patched", "Any": Any}
try:
    exec(compile("from __future__ import annotations\n" + request["source"], "<patched code>", "exec"), namespace)
    reply = {"result": namespace[request["name"]](**request["inputs"])}
except BaseException as error:
    reply = {"error": type(error).__name__, "message": str(error), "traceback": traceback.format_exc().rstrip()}
sys.stdout.write("\n@@mbse-code " + json.dumps(reply, default=str) + "\n")
"""


def _timeout() -> float:
    current = context.CURRENT.get()
    return current.config.code_timeout if current is not None else DEFAULT_CODE_TIMEOUT


def _patched_function(source: str, signature: str) -> str:
    """Patched code as a function: a whole def as it is, a body under the step's own signature."""
    first = next((line for line in source.split("\n") if line.strip() and not line.lstrip().startswith("#")), "")
    if first.lstrip().startswith(("def ", "async def ")):
        return source
    import textwrap

    return signature + "\n" + textwrap.indent(source, "    ")


def _invoke_isolated(step: str, function_source: str, name: str, inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Runs a patched function in a separate Python process and returns the raw JSON reply dict."""
    import subprocess

    timeout = _timeout()
    request = json.dumps({"source": function_source, "name": name, "inputs": inputs}, default=str)
    try:
        run = subprocess.run(
            [sys.executable, "-I", "-c", _ISOLATED],
            input=request,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=_isolated_env(),
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"the patched code of {step} ran longer than {timeout:g} s") from None
    marker = run.stdout.rfind("\n@@mbse-code ")
    if marker < 0:
        raise RuntimeError(f"the patched code of {step} ended without an answer: {run.stderr.strip()[-500:]}")
    if run.stdout[:marker].strip():
        printed = _scrub_capped(context.CURRENT.get(), run.stdout[:marker].strip())
        logging.getLogger("mbse_runtime.model").warning(printed)  # what the patched code printed
    return json.loads(run.stdout[marker + len("\n@@mbse-code ") :])


def _call_isolated(step: str, function_source: str, name: str, inputs: Mapping[str, Any]) -> Any:
    """Calls a patched function in a separate Python process, with a timeout; its exception is raised here."""
    reply = _invoke_isolated(step, function_source, name, inputs)
    if "error" not in reply:
        return reply["result"]
    error = make_error(reply["error"], reply["message"])
    attach(error, mbse_traceback=reply["traceback"])
    raise error


def _gate(step: str, function_source: str, pins: tuple[str, ...], examples: tuple[Any, ...]) -> str:
    """The safety gate of patched code: it parses, defines only pure functions/imports (no top-level executable
    statements, no async def, no *args/**kwargs), matches the step's inputs, and passes its test cases."""
    import ast

    try:
        tree = ast.parse(function_source)
    except SyntaxError as error:
        raise CodeRejected(f"patched code rejected: syntax error: {error.msg} (line {error.lineno})") from None

    functions: list[ast.FunctionDef] = []
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.AsyncFunctionDef):
            raise CodeRejected("patched code rejected: async functions are not supported")
        if isinstance(node, ast.FunctionDef):
            functions.append(node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        elif index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue  # module docstring only
        else:
            raise CodeRejected(f"patched code rejected: top-level {type(node).__name__} statements are not allowed")

    if not functions:
        raise CodeRejected("patched code rejected: it defines no function")
    arguments = functions[0].args
    if arguments.vararg is not None or arguments.kwarg is not None:
        raise CodeRejected("patched code rejected: *args and **kwargs are not allowed")
    names = [a.arg for a in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]]
    if sorted(names) != sorted(pins):
        raise CodeRejected(
            f"patched code rejected: the patched function takes ({', '.join(names)}), the step's inputs are ({', '.join(pins)})"
        )
    for number, (given, expected) in enumerate(examples, 1):
        try:
            reply = _invoke_isolated(step, function_source, functions[0].name, given)
        except (TimeoutError, OSError, ValueError, RuntimeError) as error:
            raise CodeRejected(f"patched code rejected: test case {number} raised {type(error).__name__}: {error}") from None
        if "error" in reply:
            raise CodeRejected(f"patched code rejected: test case {number} raised {reply['error']}: {reply['message']}") from None
        if reply["result"] != expected:
            raise CodeRejected(f"patched code rejected: test case {number} failed: expected {expected!r}, got {reply['result']!r}")
    return functions[0].name


_PATCH_LOG_MAX_CHARS = 500


def _gate_cache_key(
    node_key: str,
    function_source: str,
    pins: tuple[str, ...],
    examples: tuple[Any, ...],
) -> tuple[str, str, tuple[str, ...], str]:
    return node_key, function_source, tuple(pins), json.dumps(examples, sort_keys=True, default=str)


def _next_patch_attempt(current: Any, node_key: str) -> int:
    if current is None or not hasattr(current, "patch_attempts"):
        return 1
    attempt = current.patch_attempts.get(node_key, 0) + 1
    current.patch_attempts[node_key] = attempt
    return attempt


def _reject_reason(message: str) -> str:
    prefix = "patched code rejected: "
    return message[len(prefix) :] if message.startswith(prefix) else message


def _scrub_capped(current: Any, text: str) -> str:
    """`text` without connection values and credentials, cut to the patch-log cap."""
    scrubbed = stepio.hide(text, stepio.hidden_values(current))
    return scrubbed if len(scrubbed) <= _PATCH_LOG_MAX_CHARS else scrubbed[: _PATCH_LOG_MAX_CHARS - 3] + "..."


def _emit_patch_log(
    current: Any,
    *,
    level: str,
    node_id: str,
    patch_status: str,
    patch_attempt: int,
    message: str,
) -> None:
    if current is None or not hasattr(current, "events"):
        return
    scrubbed = _scrub_capped(current, message)
    extra: dict[str, Any] = {"patch_status": patch_status, "patch_attempt": patch_attempt}
    if node_id:
        extra["node"] = node_id
    current.events.emit("log", run_path=context.run_path(), level=level, message=scrubbed, **extra)


def _run_patched(
    step: str,
    source: str,
    signature: str,
    pins: tuple[str, ...],
    inputs: Mapping[str, Any],
    examples: tuple[Any, ...],
    node_id: str = "",
    record_version: bool = False,
) -> Any:
    """Patched code: through the gate once per runtime/(node, source, pins, examples), then run in a separate process."""
    function_source = _patched_function(source, signature)
    current = context.CURRENT.get()
    cache = current.gated_code if current is not None else None
    versions = current.patch_versions if current is not None else None
    node_key = node_id or step
    key = _gate_cache_key(node_key, function_source, pins, examples)
    name = cache.get(key) if cache is not None else None
    if name is None:
        attempt = _next_patch_attempt(current, node_key)
        try:
            name = _gate(step, function_source, pins, examples)
        except CodeRejected as rejected:
            _emit_patch_log(
                current,
                level="warning",
                node_id=node_id,
                patch_status="rejected",
                patch_attempt=attempt,
                message=f"fix #{attempt} rejected: {_reject_reason(str(rejected))}",
            )
            raise
        if cache is not None:
            cache[key] = name
        if versions is not None:
            versions[key] = attempt
        count = len(examples)
        suffix = f" ({count} {'test' if count == 1 else 'tests'} passed)" if count > 0 else ""
        _emit_patch_log(
            current,
            level="info",
            node_id=node_id,
            patch_status="accepted",
            patch_attempt=attempt,
            message=f"fix #{attempt} accepted{suffix}",
        )
        version = attempt
    else:
        version = versions.get(key, 1) if versions is not None else 1
    if record_version:
        stepio.outputs(patched=True, patch_version=f"fix #{version}")
    return _call_isolated(step, function_source, name, inputs)


# --- <<raise>> ---------------------------------------------------------------------------------------------------------


class RaisedError(Exception):
    """Raised by a <<raise>> step."""


def raised_error(value: Any, type_: str, step: str) -> Exception:
    """What a <<raise>> step raises: the error dict it is handed (its type, message and step kept), or its value as the message."""
    message, origin, category = "raised", step, "python"
    if isinstance(value, dict):
        message = str(value.get("message", value))
        origin = value.get("step") or step
        if value.get("type") in CATEGORIES and value.get("type") != "any":
            category = value["type"]
    elif value is not None:
        message = str(value)
    if type_ in CATEGORIES and type_ != "any":
        category = type_
    elif type_ and type_ != "any":
        error = make_error(type_, message, bases=(RaisedError,), use_builtins=False)
        attach(error, mbse_type=category, mbse_step=origin)
        return error
    error = RaisedError(message)
    attach(error, mbse_type=category, mbse_step=origin)
    return error
