# SPDX-License-Identifier: Apache-2.0
"""«callActivity»: runs another activity as a nested run and waits for it (`compose.call`).

    {"kind": "call", "activity": "act_2", "args": [{"param": "message", "value": {"kind": "key", "key": "text"}}],
     "results": [{"key": "answer", "param": "result"}], "max_depth": 5, "recursive": false, ...}

The arguments are computed from the state in order; the call returns what the callee changed in the shared keys, and
each result then writes the callee's final value of its parameter to the caller's key (an append key gets it as one
item), in order, over that update. A result with a `path` writes the field of that value the path names (several results
may read several fields of one parameter; `outputs.read_result`); a path the value does not have fails the step. No
argument goes to a key of the callee that has an initial value (`Key.initial`): the loader refuses it. `max_depth` 0 = the export does not manage the callee's `depth`. `activity` null =
nothing to call (the callee is missing, has no steps, or recurses without a limit): the step writes nothing.

The callee is looked up by id when the step runs, not when it is built: an activity may call itself or one the loader
builds after it. Team workers that call an activity run the same step (`step`).

A callee that acts as one step (`acts_as_one_step`) is not a nested run: its body runs as a frame of this step (`compose.call`),
and the call step is the step its model calls, tool calls and approvals act for. Its `answer` (a key of the callee) is the
call step's output, which the step's requirements check. Where each argument comes from (a constant of this step, or
data) goes into the frame, so the model a frame's `llm_call` step reads from a key is this step's own model when the
caller gave a constant (`handlers.llm_call.model_choice`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from mbse_runtime import compose, context, pipeline, stepio, typecheck
from mbse_runtime import keys as keys_mod
from mbse_runtime.handlers import LoadContext, StepFunction
from mbse_runtime.handlers.llm_call import origin_of
from mbse_runtime.handlers.outputs import read_result
from mbse_runtime.ir.values import compile_value


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    return step(node, load)


def step(spec: Mapping[str, Any], load: LoadContext) -> StepFunction:
    """The call of a «callActivity» step or an activity worker (`spec` holds activity, args, results, max_depth and
    recursive)."""
    activity_id = spec["activity"]
    if activity_id is None:

        def nothing(state: Mapping[str, Any]) -> dict[str, Any]:
            return {}

        return nothing

    if activity_id not in {a["id"] for a in load.model["activities"]}:
        from mbse_runtime.ir.load import IrError

        raise IrError(f"{spec['title']} calls activity {activity_id!r}, which the model does not have")
    activities = load.activities  # filled by the loader as it builds; complete before anything runs
    arguments = [
        (arg["param"], compile_value(arg["value"], load.expressions, where=f"{spec['title']}: arguments.{arg['param']}"))
        for arg in spec["args"]
    ]
    results = [(r["key"], r["param"], tuple(r.get("path") or ())) for r in spec["results"]]
    keys = load.keys
    options: dict[str, Any] = {"max_depth": spec["max_depth"], "recursive": spec["recursive"]}
    checks = _boundary_checks(spec, load)
    callee_spec = next(a for a in load.model["activities"] if a["id"] == activity_id)
    parameters = [k["name"] for k in callee_spec.get("keys", ()) if k.get("read_only", False)]
    started = {k["name"] for k in callee_spec.get("keys", ()) if k.get("initial") is not None}
    for arg in spec["args"]:
        if arg["param"] in started:
            from mbse_runtime.ir.load import IrError

            raise IrError(f"{spec['title']} passes {arg['param']!r} to {callee_spec['name']}, which starts that key at its initial value")
    frame_callee = bool(callee_spec.get("acts_as_one_step", False))
    answer = callee_spec.get("answer") if frame_callee else None

    async def call(state: Mapping[str, Any]) -> dict[str, Any]:
        args = {param: value(state) for param, value in arguments}
        _record_inputs(args, activities[activity_id], state, options)
        _check_arguments(spec["title"], checks, args)
        given: dict[str, Any] = {}
        if frame_callee:
            caller = context.current_frame()
            given["origins"] = _origins(spec["args"], parameters, caller.origins if caller is not None else None)
        update, final = await compose.call(activities[activity_id], state, args=args, **given, **options)
        if answer is not None:
            pipeline.set_output(final.get(answer))  # the answer the step's requirements check
        stepio.outputs(results={param: final.get(param) for _key, param, _path in results})
        if update:
            stepio.outputs(shared=dict(update))  # what the call changed in the shared keys
        if answer is not None:
            stepio.outputs(answer=final.get(answer))
        _check_results(spec["title"], checks, results, final)
        for key, param, path in results:
            value = read_result(spec["title"], key, param, path, final.get(param), "the called activity's value")
            update[key] = keys_mod.wrap_write(keys, key, value)
        return update

    return call


def _record_inputs(args: Mapping[str, Any], callee: Any, state: Mapping[str, Any], options: Mapping[str, Any]) -> None:
    """What the call hands over (`stepio`): the arguments, the shared keys of the callee it reads, the recursion depth."""
    if not stepio.recording():
        return
    stepio.inputs(arguments=args)
    shared = {name: state[name] for name, key in callee.keys.items() if key.shared and name in state}
    if shared:
        stepio.inputs(shared=shared)
    if options["max_depth"] > 0:
        stepio.inputs(depth=int(state.get(compose.DEPTH, 0)) + 1 if options["recursive"] else 0)


def _origins(args: list[Mapping[str, Any]], parameters: list[str], outer: Mapping[str, str] | None) -> dict[str, str]:
    """Where each in parameter of the callee comes from: a parameter left at its default is the callee's own constant; an
    argument is a constant of this step, or data (`outer`: the origins of the keys when this step is inside a frame)."""
    return {**dict.fromkeys(parameters, "own"), **{arg["param"]: origin_of(arg["value"], outer) for arg in args}}


# --- the boundary's type checks (`typecheck`) ---------------------------------------------------------------------------


class _Checks:
    """The callee's name and the check of each of its declared key types, by key name (untyped keys have none)."""

    def __init__(self, callee: str, by_key: dict[str, Callable[[Any], str | None]]) -> None:
        self.callee = callee
        self.by_key = by_key


def _boundary_checks(spec: Mapping[str, Any], load: LoadContext) -> _Checks:
    callee = next(a for a in load.model["activities"] if a["id"] == spec["activity"])
    names = load.model.get("data_types", {})
    wanted = {arg["param"] for arg in spec["args"]} | {r["param"] for r in spec["results"]}
    by_key: dict[str, Callable[[Any], str | None]] = {}
    for key in callee.get("keys", ()):
        check = typecheck.compile_type(key.get("type"), names) if key.get("name") in wanted else None
        if check is not None:
            by_key[key["name"]] = check
    return _Checks(callee.get("name", spec["activity"]), by_key)


def _check_arguments(step: str, checks: _Checks, args: Mapping[str, Any]) -> None:
    """Each argument against the type its parameter (a key of the callee) declares."""
    rt = context.runtime()
    for param, value in args.items():
        if param in checks.by_key:
            typecheck.check_boundary(rt, step, "argument", param, param, checks.callee, checks.by_key[param], value)


def _check_results(step: str, checks: _Checks, results: list[tuple[str, str, Any]], final: Mapping[str, Any]) -> None:
    """Each result (the callee's final value of its parameter) against the type that parameter declares."""
    rt = context.runtime()
    for key, param, _path in results:  # a result with a path: the whole value of the parameter is checked, then the path is read
        if param in checks.by_key:
            typecheck.check_boundary(rt, step, "result", param, key, checks.callee, checks.by_key[param], final.get(param))
