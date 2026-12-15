# SPDX-License-Identifier: Apache-2.0
"""«signal» (send a signal) and a wait inside a flow (an accept event with an incoming flow).

A signal is delivered to every trigger and wait listening now; nothing is buffered, so a signal sent before a wait
starts is missed. A wait for a signal emits the same `waiting` event as before, then writes the payload to its key
(an append key gets it as one item). A time wait sleeps the model seconds on the runtime's clock (virtual in a dry
run); `none` (an invalid time, an event that only works as a trigger) does not wait.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mbse_runtime import context
from mbse_runtime import keys as keys_mod
from mbse_runtime.handlers import LoadContext, StepFunction, reads_only
from mbse_runtime.ir.values import compile_value


def build_send(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    signal = node["signal"]
    payload = compile_value(node["payload"], load.expressions, where=f"{node['title']}: payload") if node["payload"] else None

    async def send_signal(state: Mapping[str, Any]) -> dict[str, Any]:
        # a send runs on the event loop, where the queues of those who listen live
        context.runtime().signals.send(signal, payload(state) if payload is not None else None)
        return {}

    return send_signal


def build_wait(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    event = node["event"]
    if event == "signal":
        signal, node_id, key = node["signal"], node["id"], node.get("key")
        keys = load.keys

        @reads_only
        async def wait_for_signal(state: Mapping[str, Any]) -> dict[str, Any]:
            rt = context.runtime()
            rt.events.emit("waiting", node=node_id, signal=signal, **context.placed())
            payload = await rt.signals.next(signal)
            return keys_mod.write_entry(keys, key, payload)

        return wait_for_signal
    if event == "time":
        seconds = float(node["seconds"])

        @reads_only
        async def wait_for_time(state: Mapping[str, Any]) -> dict[str, Any]:
            await context.runtime().clock.sleep(seconds)
            return {}

        return wait_for_time

    @reads_only
    async def no_wait(state: Mapping[str, Any]) -> dict[str, Any]:
        return {}

    return no_wait
