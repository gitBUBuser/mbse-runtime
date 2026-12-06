# SPDX-License-Identifier: Apache-2.0
"""«code»: the user's function in `steps/`, in two forms.

- `pins`: called with its inputs (`name=value`, each a ValueRef over the state, in declared order) it returns its
  outputs: one output is the plain value, several a dict by pin name (`usercode.pin_result`), written to the keys the
  pins are bound to. With a `patch` the code may come from a key instead: it runs only after the safety gate, in a
  separate process (`usercode.run_code`).
- `state`: called with a copy of the state, returns a dict of the keys to update.

Either way the call goes through `usercode.run_code`, so a failure carries the code, its inputs and the traceback
(its error dict reports them), and the update through `usercode.code_update` (keys no activity has are dropped with a
warning; an append key gets one item). The user's function comes from the code provider: the real one, or in the dry
run the step's scripted answer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from mbse_runtime import usercode
from mbse_runtime.handlers import LoadContext, StepFunction
from mbse_runtime.ir.text import bound_text
from mbse_runtime.ir.values import compile_value


def known_keys(model: Mapping[str, Any]) -> frozenset[str]:
    """Every key of every activity: what a step's code may write (a key of another activity passes and is dropped later)."""
    return frozenset(key["name"] for activity in model["activities"] for key in activity["keys"])


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    title = node["title"]
    function = load.code.function(node["code"])
    source = node["source"]
    keys = load.keys
    known = known_keys(load.model)

    if node["form"] == "state":

        def run_state(state: Mapping[str, Any]) -> dict[str, Any]:
            return usercode.code_update(title, usercode.run_code(title, lambda: function(dict(state)), {}, source), keys, known)

        return run_state

    inputs = [(i["name"], compile_value(i["value"], load.expressions, where=f"{title}: {i['name']}")) for i in node["inputs"]]
    pins = {o["pin"]: o["key"] for o in node["outputs"]}
    patch = node.get("patch")
    patch_spec: tuple[Callable[[Mapping[str, Any]], Any], str, tuple[str, ...], tuple[tuple[Any, Any], ...]] | None = None
    if patch is not None:
        patch_spec = (
            compile_value(patch["value"], load.expressions, where=f"{title}: patch"),
            patch["signature"],
            tuple(patch["pins"]),
            tuple((e["inputs"], e["expected"]) for e in patch["examples"]),
        )

    def run_pins(state: Mapping[str, Any]) -> dict[str, Any]:
        arguments = {name: value(state) for name, value in inputs}
        if patch_spec is None:
            result = usercode.run_code(title, function, arguments, source)
        else:
            patch_value, signature, patch_pins, examples = patch_spec
            result = usercode.run_code(
                title,
                function,
                arguments,
                source,
                patch=bound_text(patch_value(state)),
                signature=signature,
                pins=patch_pins,
                examples=examples,
            )
        if not pins:
            return {}  # no output is written to a key
        return usercode.code_update(title, usercode.pin_result(title, result, pins), keys, known)

    return run_pins
