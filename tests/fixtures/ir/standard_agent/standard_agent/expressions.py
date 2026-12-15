# The routers' guards (e_1 to e_5: the tool loop's three are exclusive), then the requirement rule on the answer (e_6).
from collections.abc import Mapping
from typing import Any


def e_1(s: Mapping[str, Any]) -> bool:  # use_tools
    return bool(s["use_tools"])


def e_2(s: Mapping[str, Any]) -> bool:  # structured_output
    return bool(s["structured_output"])


def e_3(s: Mapping[str, Any]) -> bool:  # not calls
    return not s["calls"]


def e_4(s: Mapping[str, Any]) -> bool:  # calls and round < max_rounds
    return bool(s["calls"]) and s["round"] < s["max_rounds"]


def e_5(s: Mapping[str, Any]) -> bool:  # calls and round >= max_rounds
    return bool(s["calls"]) and s["round"] >= s["max_rounds"]


def e_6(s: Mapping[str, Any]) -> bool:  # isinstance(output, str) and output.startswith("Bees")
    return isinstance(s["output"], str) and s["output"].startswith("Bees")
