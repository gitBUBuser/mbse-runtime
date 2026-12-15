# SPDX-License-Identifier: Apache-2.0
"""A step's results: which of its outputs goes to which key (`"results": [{"key": ..., "param": ..., "path": [...]}]`).

Used by the steps whose outputs are named (`llm_call`, `list_tools`, `call_tool` with a tool handle). The loader checks
each result once: its key is one of the activity's, its output one the step has, and no key is written twice. When the
step runs, each result writes its output to its key (an append key gets it as one item), in order; an output that is
not bound to a key is dropped. A result with a `path` writes the field of the output the path names (dict keys, list
indexes; several results may read several fields of one output), as a call step's results read the called activity's
value (`read_result`, the one reader of a result path); a path the output does not have fails the step.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from mbse_runtime import keys as keys_mod
from mbse_runtime.ir.values import MISSING, PathStep, ValueRefError, read_path

Results = list[tuple[str, str, tuple[PathStep, ...]]]  # (key, output, path)


def ir_error(message: str) -> ValueError:
    """The loader's `IrError` (imported when needed: the loader imports the handlers)."""
    from mbse_runtime.ir.load import IrError

    return IrError(message)


def results(node: Mapping[str, Any], keys: Mapping[str, Any], outputs: Sequence[str]) -> Results:
    """The step's results, checked (see the module docstring)."""
    title = node["title"]
    found: Results = []
    for result in node.get("results") or ():
        key, param = result["key"], result["param"]
        if param not in outputs:
            raise ir_error(f"{title}: has no output {param!r} (it has {', '.join(outputs)})")
        if key not in keys:
            raise ir_error(f"{title}: writes {param} to {key!r}, which is not a key of the activity")
        if any(key == written for written, _, _ in found):
            raise ir_error(f"{title}: writes the key {key!r} twice")
        found.append((key, param, tuple(result.get("path") or ())))
    return found


def read_result(title: str, key: str, param: str, path: tuple[PathStep, ...], value: Any, whose: str) -> Any:
    """A result's value: `value` (the output `param`), or the field of it the result's `path` names. A path the value does
    not have fails the step: "<title>: result 'key' reads param['a'][0], which <whose> does not have"."""
    if not path:
        return value
    found = read_path(value, path)
    if found is MISSING:
        walked = "".join(f"[{step!r}]" for step in path)
        raise ValueRefError(f"{title}: result {key!r} reads {param}{walked}, which {whose} does not have")
    return found


def write(title: str, keys: Mapping[str, Any], bound: Results, values: Mapping[str, Any]) -> dict[str, Any]:
    """The update of these results: each output (a copy of it, or of the field its path names) to its key."""
    return {
        key: keys_mod.wrap_write(keys, key, copy.deepcopy(read_result(title, key, param, path, values[param], "the step's output")))
        for key, param, path in bound
    }
