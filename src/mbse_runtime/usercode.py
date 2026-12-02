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
import sys
from typing import Any, Awaitable, Callable, Mapping

from mbse_runtime import context
from mbse_runtime.errors import CodeRejected
from mbse_runtime.failures import CATEGORIES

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
    return {
        key: [value] if key in keys and keys[key].reducer == "append" else value
        for key, value in result.items()
        if key in known
    }


def pin_result(node_name: str, result: Any, pins: Mapping[str, str]) -> dict[str, Any]:
    """The update of a step with output pins: one output returns its plain value, several return a dict of the output names."""
    if result is None:
        return {}
    if len(pins) == 1:
        return {next(iter(pins.values())): result}
    if not isinstance(result, dict):
        raise TypeError(
            f"{node_name} has {len(pins)} outputs ({', '.join(pins)}) and must return a dict of them, "
            f"not {type(result).__name__}"
        )
    missing = sorted(pin for pin in pins if pin not in result)
    if missing:
        print(f"[{node_name}] did not return: {', '.join(missing)}", file=sys.stderr)
    return {key: result[pin] for pin, key in pins.items() if pin in result}


def bound_text(value: Any) -> str | None:
    """A definition from data: its text, or None - the step's own definition - for nothing or an empty text."""
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    return text if text.strip() else None


def strip_fences(code: str) -> str:
    """Code as a model writes it, without the ``` fence around it (the dry run's rule)."""
    lines = code.replace("\r\n", "\n").replace("\r", "\n").strip("\n").split("\n")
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
        error.mbse_code = code  # type: ignore[attr-defined]
        error.mbse_inputs = json.loads(json.dumps(dict(inputs), default=str))  # type: ignore[attr-defined]
        if getattr(error, "mbse_traceback", None) is None:
            error.mbse_traceback = "".join(  # type: ignore[attr-defined]
                traceback.format_exception(type(error), error, error.__traceback__)).rstrip()
    except AttributeError:
        pass


def run_code(step: str, function: Callable[..., Any], inputs: Mapping[str, Any], code: str, patch: str | None = None,
             signature: str = "", pins: tuple[str, ...] = (), examples: tuple[Any, ...] = ()) -> Any:
    """Runs a <<code>> step's function: its own code in this process, or - when its code comes from data - the patch,
    once it passed the safety gate, in a separate process."""
    source = strip_fences(patch) if patch else code
    try:
        if _runs_patch(step, source, code, signature, pins):
            return _run_patched(step, source, signature, pins, dict(inputs), examples)
        return function(**inputs)
    except Exception as error:
        code_failed(error, source, inputs)
        raise


async def run_tool_code(step: str, run: Callable[[dict[str, Any]], Awaitable[Any]], inputs: Mapping[str, Any], code: str,
                        patch: str | None = None, signature: str = "", pins: tuple[str, ...] = (),
                        examples: tuple[Any, ...] = ()) -> Any:
    """`run_code` for a tool whose body is a <<code>> step: `run` is the tool's own run (called with the model's
    arguments), the patch runs as a step's does - through the same gate, in a separate process (waited for in the
    step executor) - and a failure is marked with the code and its inputs the same way."""
    source = strip_fences(patch) if patch else code
    try:
        if _runs_patch(step, source, code, signature, pins):
            return await context.run_sync(_run_patched, step, source, signature, pins, dict(inputs), examples)
        return await run(dict(inputs))
    except Exception as error:
        code_failed(error, source, inputs)
        raise


def _runs_patch(step: str, source: str, code: str, signature: str, pins: tuple[str, ...]) -> bool:
    """Whether a call runs patched code: its code comes from data and differs from the model's. The dry run never runs
    it: the patch passes the gate's checks that run nothing, then the step's own (scripted) function answers."""
    if not source or source == code:
        return False
    from mbse_runtime import offline

    if offline.scripted_code():
        _gate(step, _patched_function(source, signature), pins, ())
        return False
    return True


# --- code from data: the safety gate and the isolated runner (verbatim from the former generated runtime) ----------------

_GATED: dict[str, str] = {}  # patched functions that passed the gate -> their name

_ISOLATED = r'''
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
'''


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


def _call_isolated(step: str, function_source: str, name: str, inputs: Mapping[str, Any]) -> Any:
    """Calls a patched function in a separate Python process, with a timeout; its exception is raised here."""
    import builtins
    import subprocess

    timeout = _timeout()
    request = json.dumps({"source": function_source, "name": name, "inputs": inputs}, default=str)
    try:
        run = subprocess.run([sys.executable, "-I", "-c", _ISOLATED], input=request, capture_output=True,
                             text=True, encoding="utf-8", timeout=timeout)
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"the patched code of {step} ran longer than {timeout:g} s") from None
    marker = run.stdout.rfind("\n@@mbse-code ")
    if marker < 0:
        raise RuntimeError(f"the patched code of {step} ended without an answer: {run.stderr.strip()[-500:]}")
    if run.stdout[:marker].strip():
        logging.getLogger("mbse_runtime.model").warning(run.stdout[:marker].strip())  # what the patched code printed
    reply = json.loads(run.stdout[marker + len("\n@@mbse-code "):])
    if "error" not in reply:
        return reply["result"]
    cls = getattr(builtins, reply["error"], None)
    if not (isinstance(cls, type) and issubclass(cls, Exception)):
        cls = type(reply["error"], (Exception,), {})
    try:
        error = cls(reply["message"])
    except Exception:
        error = type(reply["error"], (Exception,), {})(reply["message"])
    error.mbse_traceback = reply["traceback"]  # type: ignore[attr-defined]
    raise error


def _gate(step: str, function_source: str, pins: tuple[str, ...], examples: tuple[Any, ...]) -> str:
    """The safety gate of patched code: it parses, its function takes the step's inputs, its test cases pass."""
    import ast

    try:
        tree = ast.parse(function_source)
    except SyntaxError as error:
        raise CodeRejected(f"patched code rejected: syntax error: {error.msg} (line {error.lineno})") from None
    functions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not functions:
        raise CodeRejected("patched code rejected: it defines no function")
    arguments = functions[0].args
    names = [a.arg for a in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]]
    if sorted(names) != sorted(pins):
        raise CodeRejected(f"patched code rejected: the patched function takes ({', '.join(names)}), "
                           f"the step's inputs are ({', '.join(pins)})")
    for number, (given, expected) in enumerate(examples, 1):
        try:
            got = _call_isolated(step, function_source, functions[0].name, given)
        except Exception as error:
            raise CodeRejected(f"patched code rejected: test case {number} raised {type(error).__name__}: {error}") from None
        if got != expected:
            raise CodeRejected(f"patched code rejected: test case {number} failed: expected {expected!r}, got {got!r}")
    return functions[0].name


def _run_patched(step: str, source: str, signature: str, pins: tuple[str, ...], inputs: Mapping[str, Any],
                 examples: tuple[Any, ...]) -> Any:
    """Patched code: through the gate once, then run in a separate process."""
    function_source = _patched_function(source, signature)
    name = _GATED.get(function_source)
    if name is None:
        name = _gate(step, function_source, pins, examples)
        _GATED[function_source] = name
    return _call_isolated(step, function_source, name, inputs)


# --- <<raise>> ---------------------------------------------------------------------------------------------------------


class RaisedError(Exception):
    """Raised by a <<raise>> step (UML RaiseExceptionAction)."""


def raised_error(value: Any, type_: str, step: str) -> Exception:
    """What a <<raise>> step raises: the error dict it is handed (its type, message and step kept), or its value as the message."""
    message, origin, category, cls = "raised", step, "python", RaisedError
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
        category, cls = "python", type(type_.rsplit(".", 1)[-1], (RaisedError,), {})
    error = cls(message)
    error.mbse_type = category  # type: ignore[attr-defined]
    error.mbse_step = origin  # type: ignore[attr-defined]
    return error
