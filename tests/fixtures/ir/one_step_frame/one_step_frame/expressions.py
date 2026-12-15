# The tool loop router's three exclusive guards (e_1 to e_3), then the requirement rule on the answer (e_4).
from collections.abc import Mapping
from typing import Any


def e_1(s: Mapping[str, Any]) -> bool:  # not calls
    return not s["calls"]


def e_2(s: Mapping[str, Any]) -> bool:  # calls and round < max_rounds
    return bool(s["calls"]) and s["round"] < s["max_rounds"]


def e_3(s: Mapping[str, Any]) -> bool:  # calls and round >= max_rounds
    return bool(s["calls"]) and s["round"] >= s["max_rounds"]


def e_4(s: Mapping[str, Any]) -> bool:  # output == "done"
    return s["output"] == "done"
