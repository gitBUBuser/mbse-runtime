# SPDX-License-Identifier: Apache-2.0
"""Try regions (SysML interruptible regions): a clause that names a region cancels every other flow inside it."""

from __future__ import annotations

from contracts.case import Group
from contracts.support import Probe, S, act, fork, join
from mbse_runtime.graph import Activity, Catch, Region

cases = Group("regions")
IN = "in"
REGION = (Catch(("any",), "h", region="r"),)


def region(*nodes: str) -> list[Region]:
    return [Region("r", frozenset(nodes))]


@cases.case(
    "a failing step cancels the running flow of its region and goes on at its handler",
    rule="every other task in the region is cancelled (its writes never made); region_cancelled lists the flows cut off",
    final={"log": [IN, "a", "h"], "error": {"type": "python", "message": "f failed", "step": "f", "attempts": 1}},
    ran={"a": 1, "h": 1},
    events=[
        {"type": "error_caught", "node": "f", "region": "r"},
        {"type": "region_cancelled", "node": "f", "region": "r", "cancelled": ["g"]},
    ],
)
def _(p: Probe) -> Activity:
    nodes = [S(p, "a"), fork("fk"), S(p, "f", fail=ValueError, catch=REGION), S(p, "g", delay=0.05), S(p, "g2"), S(p, "h")]
    return act(nodes, ("a", "fk"), ("fk", "f"), ("fk", "g"), ("g", "g2"), regions=region("f", "g", "g2"))


@cases.case(
    "a flow outside the region is not touched",
    rule="only flows inside the region are cancelled",
    final={"log": [IN, "outside", "h"]},
    ran={"h": 1, "outside": 1},
    events=[{"type": "region_cancelled", "cancelled": []}],
)
def _(p: Probe) -> Activity:
    nodes = [fork("fk"), S(p, "outside", delay=0.03), S(p, "f", fail=ValueError, catch=REGION), S(p, "h")]
    return act(nodes, ("fk", "outside"), ("fk", "f"), entries=("fk",), regions=region("f"))


@cases.case(
    "a cancelled branch never reaches a join outside the region, which then never fires",
    rule="the cut-off flow arrives nowhere; the join is left short and the run ends with a warning",
    final={"log": [IN, "h"]},
    ran={"h": 1},
    events=[{"type": "log", "level": "warning", "message": "join 'j' never fired: 1 of 2 flows arrived"}],
)
def _(p: Probe) -> Activity:
    nodes = [fork("fk"), S(p, "f", fail=ValueError, catch=REGION), S(p, "g", delay=0.05), S(p, "g2"), S(p, "h"), join("j"), S(p, "z")]
    edges = [("fk", "f"), ("fk", "g"), ("g", "g2"), ("g2", "j"), ("h", "j"), ("j", "z")]
    return act(nodes, *edges, entries=("fk",), regions=region("g", "g2"))


@cases.case(
    "an entry that fails and is the only flow in its region cancels nothing",
    rule="the failing step's own flow goes on to the handler; region_cancelled names no one",
    final={"log": [IN, "h"], "error": {"type": "python", "message": "e failed", "step": "e", "attempts": 1}},
    ran={"h": 1},
    events=[{"type": "region_cancelled", "node": "e", "region": "r", "cancelled": []}],
)
def _(p: Probe) -> Activity:
    return act([S(p, "e", fail=ValueError, catch=REGION), S(p, "h")], entries=("e",), regions=region("e"))


@cases.case(
    "a step's own clause comes before its region's",
    rule="the export lists a step's own exception flows first, then its try regions; a region's clause then never fires",
    final={"log": [IN, "own"]},
    ran={"own": 1},
    events=[{"type": "error_caught", "node": "f", "goto": ["own"], "region": None}],
)
def _(p: Probe) -> Activity:
    clauses = (Catch(("ValueError",), "own"), Catch(("any",), "h", region="r"))
    return act([S(p, "f", fail=ValueError, catch=clauses), S(p, "own"), S(p, "h")], entries=("f",), regions=region("f"))
