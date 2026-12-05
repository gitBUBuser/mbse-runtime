# SPDX-License-Identifier: Apache-2.0
"""A lead with «delegate» workers: its team, run by `compose.run_team`.

    {"kind": "team", "process": "map", "lead": {AgentConfig}, "workers": [{Worker}, ...], "over": "spawn",
     "item_key": "subtask", "max_rounds": null, "max_steps": 10, "pins": false, "tool_run": false, ...}

What a team is, built here from the IR:
- a wrapper per worker: runs the worker's own step (an agent turn, a called activity or a nested team) and answers the
  lead `{"node", "worker", "output"[, "item"]}` in `team_results`; outside a map the worker's writes also go into the
  team's state and `team_updates`; in a map they are dropped, except a pinned agent's, which go to `team_pins`;
- the lead's aggregation: its instructions, then "Team results:" and the team lines (a map's sorted by item, then team
  order), one model call (plain: the answer to the lead's key, the model is called even when nothing is stored;
  structured: one field per pin), plus a map's collected pins;
- a hierarchical lead's supervisor: offline (the runtime's LLM mode is not live) or at max rounds each worker once, in
  team order; live, the model picks the next worker or FINISH;
- the `Team` and the step: `run_team`, then `merge_updates` of what the team wrote.

The lead's instructions (persona and prompt, placeholders filled) and the agent workers' turns come from the agent
handler (`handlers.agent.instructions` / `handlers.agent.turn`).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any

from mbse_runtime import compose, context, llm
from mbse_runtime.graph import Node
from mbse_runtime.handlers import LoadContext, StepFunction

RESULTS = "\n\nTeam results:\n"
LEAD_THIS_TEAM = "\n\nYou lead this team:\n"
RESULTS_SO_FAR = "\n\nResults so far:\n"
CHOOSE = "\n\nReply with the name of the worker to delegate to next, or FINISH when the goal is met."


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    team = build_team(node, load)

    async def lead(state: Mapping[str, Any]) -> dict[str, Any]:
        final = await compose.run_team(team, state)
        return compose.merge_updates(final.get("team_updates", []))

    return lead


def build_team(spec: Mapping[str, Any], load: LoadContext) -> compose.Team:
    """The `compose.Team` of a team step or a nested team worker (`spec` holds the team's fields)."""
    from mbse_runtime.handlers import agent  # the agent handler; imported here so this module loads without it

    process = spec["process"]
    is_map = process == "map"
    title = spec["title"]  # the lead's name: its model calls, LLM tables and offline answers
    lead_config = spec["lead"]
    workers = spec["workers"]
    order = {w["name"]: w["title"] for w in workers}  # node -> name, in team order
    instructions = agent.instructions(lead_config, load, title=title)
    nodes = [Node(w["name"], _wrapper(w, spec, load, agent), title=w["title"], id=w["id"]) for w in workers]

    supervisor = None
    if process == "hierarchical":
        if spec.get("max_rounds") is None:
            raise ValueError(f"team {spec['name']}: a hierarchical team needs max_rounds")
        supervisor = _supervisor(title, instructions, order, _members(workers), spec["max_rounds"], lead_id=spec["id"])
    options: dict[str, Any] = {}
    if is_map:
        # " " is no key: without a list key nothing is mapped, without an item key the workers see only the team's data
        options = {"over": spec.get("over") or " ", "item_key": spec.get("item_key") or " "}
    return compose.Team(
        spec["name"],
        process,
        workers=nodes,
        aggregate=_aggregate(title, lead_config, instructions, order, is_map, spec["pins"], load, lead_id=spec["id"]),
        supervisor=supervisor,
        pins=spec["pins"],
        tool_run=spec["tool_run"],
        max_steps=spec["max_steps"],
        **options,
    )


# --- the workers ---------------------------------------------------------------------------------------------------


def _output_key(config: Mapping[str, Any]) -> str:
    """An agent's output key (`OutputKeyOf`): its first pin's key, else the key its answer goes to."""
    output = config["output"]
    pins = output.get("pins") or []
    if pins:
        return next((pin["key"] for pin in pins if pin["key"]), "")
    return output.get("key") or ""


def _has_pins(config: Mapping[str, Any]) -> bool:
    return bool(config["output"].get("pins"))


def _wrapper(worker: Mapping[str, Any], spec: Mapping[str, Any], load: LoadContext, agent: Any) -> StepFunction:
    """A worker's turn in its team: its own step, then its answer to the lead (and, outside a map, its writes)."""
    from mbse_runtime.handlers import call as call_handler

    kind = worker["kind"]
    is_map = spec["process"] == "map"
    who = {"node": worker["name"], "worker": worker["title"]}
    keys = load.keys  # the lead's visible keys
    if kind == "call":
        if worker["activity"] is None:  # nothing to call: it answers nothing, in every process

            def idle(state: Mapping[str, Any]) -> dict[str, Any]:
                return {"team_results": [{**who, "output": ""}]}

            return idle
        own = call_handler.step(worker, load)
        key = (worker.get("output") or "").strip()
        output = _call_output(key, keys) if key else None
        pinned = False
    else:
        config = worker["agent"] if kind == "agent" else worker["lead"]
        # a nested team: the worker leads a team of its own
        own = agent.turn(config, load, title=worker["title"], node_id=worker["id"]) if kind == "agent" else build(worker, load)
        key = _output_key(config)
        output = _agent_output(key, keys) if key and key in keys else None
        pinned = is_map and _has_pins(config)

    async def work(state: Mapping[str, Any]) -> dict[str, Any]:
        update = await _awaited(own, state)
        result = {**who, "output": "" if output is None else _text(output(state, update))}
        if is_map:
            result["item"] = state.get("team_item", 0)
        if not is_map:
            return {**update, "team_updates": [update], "team_results": [result]}
        if not pinned:
            return {"team_results": [result]}  # parallel: the answer goes to the supervisor only
        return {"team_results": [result], "team_pins": [{"item": result["item"], "node": worker["name"], "update": update}]}

    return work


def _call_output(key: str, keys: Mapping[str, Any]) -> Callable[[Mapping[str, Any], Mapping[str, Any]], Any]:
    """An activity worker reports its key: an append key's whole list (the team's, then the call's new items)."""
    if key in keys and keys[key].reducer == "append":
        return lambda state, update: (state.get(key) or []) + (update.get(key) or [])
    return lambda state, update: update.get(key, state.get(key))


def _agent_output(key: str, keys: Mapping[str, Any]) -> Callable[[Mapping[str, Any], Mapping[str, Any]], Any]:
    """An agent worker reports what it wrote to its key: an append key's last item."""
    if keys[key].reducer == "append":
        return lambda state, update: (update.get(key) or [None])[-1]
    return lambda state, update: update.get(key)


def _text(value: Any) -> str:
    return "" if value is None else str(value)


async def _awaited(fn: StepFunction, state: Mapping[str, Any]) -> dict[str, Any]:
    result = fn(state)
    if inspect.isawaitable(result):
        result = await result
    return result if result is not None else {}


def _members(workers: list[Mapping[str, Any]]) -> str:
    """How a hierarchical lead's prompt introduces its workers (`Teams.Introduce`): `- Name (role: R; goal: G)`."""
    return "\n".join("- " + _intro(w) for w in workers)


def _intro(worker: Mapping[str, Any]) -> str:
    if "intro" in worker:
        return worker["intro"]
    if worker["kind"] == "call":
        return worker["title"]
    persona = (worker["agent"] if worker["kind"] == "agent" else worker["lead"])["persona"]
    details = [f"{label}: {persona[part].strip()}" for label, part in (("role", "role"), ("goal", "goal")) if persona[part].strip()]
    return f"{worker['title']} ({'; '.join(details)})" if details else worker["title"]


# --- the lead's turns ----------------------------------------------------------------------------------------------


def _supervisor(
    title: str,
    instructions: Callable[[Mapping[str, Any]], str],
    order: Mapping[str, str],
    members: str,
    max_rounds: int,
    *,
    lead_id: str,
) -> StepFunction:
    async def supervisor(state: Mapping[str, Any]) -> dict[str, Any]:
        results = state.get("team_results", [])
        if len(results) >= max_rounds or context.runtime().config.llm_mode != "live":
            # the limit, or offline: each worker once, in team order - as the IDE's dry run
            return {"team_next": compose.next_in_order(state, order, max_rounds)}
        prompt = instructions(state)
        prompt += LEAD_THIS_TEAM + members
        prompt += RESULTS_SO_FAR + compose.team_lines(results)
        prompt += CHOOSE
        reply = await llm.call_llm(title, prompt, state, node_id=lead_id)  # the lead's model and answers by id
        return {"team_next": compose.pick_worker(reply, order)}

    return supervisor


def _aggregate(
    title: str,
    config: Mapping[str, Any],
    instructions: Callable[[Mapping[str, Any]], str],
    order: Mapping[str, str],
    is_map: bool,
    pins: bool,
    load: LoadContext,
    *,
    lead_id: str,
) -> StepFunction:
    keys = load.keys
    output = config["output"]
    structured = output["mode"] == "structured"
    schema = output.get("schema")
    if structured:  # one write per pin whose key the lead sees
        writes = [(pin["key"], pin["pin"]) for pin in output.get("pins") or [] if pin["key"] and pin["key"] in keys]
        stores = True
    else:  # the answer to the lead's key, if it sees it
        key = _output_key(config)
        writes = [(key, "")] if key and key in keys else []
        stores = bool(writes)
    append = {key for key, _ in writes if keys[key].reducer == "append"}
    collects = is_map and pins
    positions = {name: index for index, name in enumerate(order)}

    def by_item(entry: Mapping[str, Any]) -> tuple[Any, int]:
        return entry.get("item", 0), positions[entry["node"]]

    async def aggregate(state: Mapping[str, Any]) -> dict[str, Any]:
        results = state.get("team_results", [])
        if is_map:
            results = sorted(results, key=by_item)
        prompt = instructions(state)
        prompt += RESULTS + compose.team_lines(results)
        if structured:
            fields = await llm.call_llm_structured(title, prompt, state, schema, node_id=lead_id)
        else:
            fields = {"": await llm.call_llm(title, prompt, state, node_id=lead_id)}  # called even when nothing is stored
        update = {key: [fields[pin]] if key in append else fields[pin] for key, pin in writes}
        collected = None
        if collects:
            ordered = sorted(state.get("team_pins", []), key=lambda p: (p["item"], positions[p["node"]]))
            collected = compose.collect_pins([pin["update"] for pin in ordered])  # the workers' pins, per item
        if stores:
            return {**update, "team_updates": [collected, update] if collected is not None else [update]}
        return {"team_updates": [collected]} if collected is not None else {}

    return aggregate
