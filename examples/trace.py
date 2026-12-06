# SPDX-License-Identifier: Apache-2.0
"""Prints a run's steps from its events file (`--events PATH`): one line per step, with what it wrote or how it failed.

    python trace.py events.jsonl [model.json]

Steps are shown by their titles from model.json (default: the one package folder next to the events file).
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path


def short(value: object, width: int = 48) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def titles(model_path: Path) -> dict[str, str]:
    model = json.loads(model_path.read_text(encoding="utf-8"))
    nodes = [node for activity in model["activities"] for node in activity["nodes"]]
    return {**{node["name"]: node["title"] for node in nodes}, **{node["id"]: node["title"] for node in nodes}}


def main(events_path: str, model_path: str | None = None) -> None:
    events = [json.loads(line) for line in Path(events_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if model_path is None:
        (found,) = Path(events_path).resolve().parent.glob("*/model.json")
        model_path = str(found)
    names = titles(Path(model_path))
    pending: str | None = None  # the step whose writes the next state event shows
    for event in events:
        kind = event["type"]
        if kind == "error_caught":
            targets = ", ".join(names.get(str(goto), str(goto)) for goto in event["goto"])
            print(f"{'':<28} caught -> {targets}")
        elif kind == "node_finished":
            title = names.get(event["node"], event["node"])
            if event["error"]:
                print(f"{title:<28} failed: {short(event['error'], 60)}")
                pending = None
            else:
                print(title)
                pending = title
        elif kind == "state" and pending is not None:
            for key, value in event["values"].items():
                print(f"{'':<28} {key} = {short(value)}")
            pending = None
        elif kind == "flow" and event["kind"] in ("flow_final", "activity_final"):
            print(names.get(event["node"], "End"))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:])
