# The router's three exclusive guards after the model call: no calls, calls with rounds left, calls in the last round.
from collections.abc import Mapping
from typing import Any


def e_1(s: Mapping[str, Any]) -> bool:  # not calls
    return not s["calls"]


def e_2(s: Mapping[str, Any]) -> bool:  # calls and round < max_rounds
    return bool(s["calls"]) and s["round"] < s["max_rounds"]


def e_3(s: Mapping[str, Any]) -> bool:  # calls and round >= max_rounds
    return bool(s["calls"]) and s["round"] >= s["max_rounds"]
