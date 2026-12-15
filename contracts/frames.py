# SPDX-License-Identifier: Apache-2.0
"""Frames: a call of an activity that acts as one step is not a nested run; its steps are inner steps of the calling step."""

from __future__ import annotations

from dataclasses import replace

from contracts.calls import ANY, callee, caller, calling
from contracts.case import Group
from contracts.support import Probe, S
from mbse_runtime.graph import Activity, Retry

cases = Group("frames")
IN = "in"
FRAME = {"run_path": "A#1", "node": "a", "path": "A#1/a#1"}


@cases.case(
    "a call of an activity that acts as one step reports its steps as inner steps and opens no run",
    rule="a frame is a place, not a run: its steps report node events with the frame (the calling step and the frame's path), "
    "and its writes to shared keys reach the caller as a call's do",
    final={"log": [IN, "i", "j", "b"]},
    ran={"a": 1, "i": 1, "j": 1, "b": 1},
    events=[
        {"type": "node_started", "node": "a", "run_path": "A#1", "frame": None},
        {"type": "node_started", "node": "i", "run_path": "A#1/a#1", "frame": FRAME},
        {"type": "node_started", "node": "j", "run_path": "A#1/a#1", "frame": FRAME},
        {"type": "node_started", "node": "b", "run_path": "A#1", "frame": None},
    ],
    exact=True,
)
def _(p: Probe) -> Activity:
    inner = callee([S(p, "i"), S(p, "j")], ("i", "j"), acts_as_one_step=True)
    return caller([calling(p, "a", inner), S(p, "b")], ("a", "b"))


@cases.case(
    "a retry of the calling step is a new turn of the frame",
    rule="the frame's path counts the calling step's turns at its place from 1: a retry is a new turn",
    ran={"i": 2, "a": 2},
    events=[
        {"type": "node_started", "node": "i", "run_path": "A#1/a#1"},
        {"type": "step_retrying", "node": "a", "attempt": 1},
        {"type": "node_started", "node": "i", "run_path": "A#1/a#2"},
    ],
)
def _(p: Probe) -> Activity:
    inner = callee([S(p, "i")], acts_as_one_step=True)
    outer = calling(p, "a", inner, retry=Retry(2, 0.0, 1.0, ("any",)))

    async def once_failing(state: dict[str, object]) -> dict[str, object]:
        p.tries["a"] += 1
        update = await outer.fn(state)
        if p.tries["a"] == 1:
            raise ValueError("a failed")
        return update

    return caller([replace(outer, fn=once_failing)])


@cases.case(
    "a failure inside a frame names the calling step and the inner step's path",
    rule="an inner step's failure is the calling step's: its title is the error's step, the error's path is the inner step's",
    final={"error": {"type": "python", "message": "i failed", "step": "Call", "attempts": 1, "path": "A#1/a#1/i"}},
    ran={"h": 1},
)
def _(p: Probe) -> Activity:
    inner = callee([S(p, "i", title="Inner", fail=ValueError)], acts_as_one_step=True)
    return caller([calling(p, "a", inner, title="Call", catch=ANY), S(p, "h")])


@cases.case(
    "a frame's steps count against the frame activity's own step limit",
    rule="every run counts its own steps against its own limit; a frame is run by its own activity and counts one step for its caller",
    final={"log": [IN, "s1", "s2", "s3", "b"]},
    ran={"a": 1, "s1": 1, "s2": 1, "s3": 1, "b": 1},
)
def _(p: Probe) -> Activity:
    inner = callee([S(p, "s1"), S(p, "s2"), S(p, "s3")], ("s1", "s2"), ("s2", "s3"), entries=("s1",), max_steps=3, acts_as_one_step=True)
    return caller([calling(p, "a", inner), S(p, "b")], ("a", "b"), max_steps=2)
