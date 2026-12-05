# SPDX-License-Identifier: Apache-2.0
"""One step pipeline (a cross-cutting feature is one more layer) and one Frame record (a new capability is one field)."""

from __future__ import annotations

import dataclasses

from core_support import activity, fails, run, writes

from mbse_runtime import context, pipeline, scheduler
from mbse_runtime.graph import Catch, Node


def test_the_layers_are_in_their_documented_order():
    assert [layer.__name__ for layer in pipeline.LAYERS] == [
        "step_limit",
        "debug_gate",
        "state_event",
        "hooks",
        "finished_events",
        "catch",
        "route",
        "commit",
        "retry",
        "work",
        "requirements",
    ]


def test_a_new_layer_applies_to_every_step_including_failed_and_caught_ones(monkeypatch):
    seen = []

    async def audit(run_, step, inner):  # e.g. tracing or a checkpoint: one function, every node kind gets it
        try:
            await inner()
        finally:
            seen.append((step.node.name, step.error is not None))

    monkeypatch.setattr(pipeline, "LAYERS", [*pipeline.LAYERS[:3], audit, *pipeline.LAYERS[3:]])
    nodes = [writes("a"), Node("b", fails(ValueError("no")), catch=(Catch(("any",), "h"),)), writes("h")]
    out = run(activity(nodes, ("a", "b"), entries=("a",)))
    assert out["log"] == ["a", "h"]
    assert seen == [("a", False), ("b", True), ("h", False)]


def test_the_frame_is_one_context_variable_and_each_view_resets_only_its_field():
    run_token = context.RUN.set("run")
    node_token = context.NODE.set("node")
    assert context.FRAME.get().run == "run" and context.FRAME.get().node == "node"
    context.RUN.reset(run_token)  # out of order on purpose: only RUN goes back
    assert (context.RUN.get(), context.NODE.get()) == (None, "node")
    context.NODE.reset(node_token)
    assert dataclasses.replace(context.FRAME.get(), runtime=None) == context.Frame()  # the test's runtime is active
    assert scheduler.ACTIVITY.get() is None and context.ITEM.get() is None
