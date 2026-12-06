# SPDX-License-Identifier: Apache-2.0
"""One builder for minimal IR packages: hand-written `model.json` packages on disk, for every
test that needs a package rather than a handler on its own.

    model = tiny_model("pkg", [code_step("n1", "first", outputs=[("n", "n")]), ...], [("n1", "n2")], ("n", "text"))
    write_package(tmp_path, "pkg", model, {"first": "def first():\n    return 5\n"}, offline_json={...})
    monkeypatch.syspath_prepend(str(tmp_path))
    manifest = load("pkg", scripted=True)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parents[1] / "src"


def envelope(kind: str, **fields: Any) -> dict[str, Any]:
    return {"kind": kind, "id": f"id_{fields.get('name', 'x')}", "name": "x", "title": "X", "category": "python", "guard": True, **fields}


def code_step(
    node_id: str,
    name: str,
    *,
    title: str | None = None,
    form: str = "pins",
    inputs: list[dict[str, Any]] | None = None,
    outputs: Sequence[tuple[str, str]] = (),
    module: str | None = None,
    function: str | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """A «code» node (step `name`) calling `steps.<module or name>.<function or name>`; `outputs` are (pin, key) pairs."""
    return envelope(
        "code",
        id=node_id,
        name=name,
        title=title or name.capitalize(),
        code={"module": f"steps.{module or name}", "function": function or name},
        form=form,
        inputs=inputs or [],
        outputs=[{"pin": pin, "key": key} for pin, key in outputs],
        source="return None",
        **fields,
    )


def key_of(key: str) -> dict[str, Any]:
    return {"kind": "key", "key": key}


def read_step(node_id: str, name: str, capability: str, uri: str, key: str, **fields: Any) -> dict[str, Any]:
    fields = {"bindings": {}, **fields}
    return envelope(
        "read_resource", id=node_id, name=name, title=name.capitalize(), source={"capability": capability}, uri=uri, key=key, **fields
    )


def capability(cap_id: str, kind: str, name: str, **fields: Any) -> dict[str, Any]:
    """A tool / resource / prompt of `capabilities/<name>.py`."""
    return {"id": cap_id, "kind": kind, "name": name, "code": {"module": f"capabilities.{name}", "function": name}, **fields}


def agent_config(**fields: Any) -> dict[str, Any]:
    base = {
        "instructions": None,
        "instructions_from": None,
        "persona": {"role": "", "goal": "", "backstory": ""},
        "model": None,
        "model_from": None,
        "fallbacks": None,
        "context": [{"kind": "persona", "role": "system"}, {"kind": "instructions", "role": "system"}],
        "tools": [],
        "mcp_servers": [],
        "output": {"mode": "plain", "key": None},
    }
    base.update(fields)
    return base


def agent_step(node_id: str, title: str, **config: Any) -> dict[str, Any]:
    return envelope("agent", id=node_id, name=title.lower(), title=title, category="llm", agent=agent_config(**config))


def tiny_model(
    name: str, nodes: list[dict[str, Any]], edges: list[tuple[str, str]], key_names: tuple[str, ...], **top: Any
) -> dict[str, Any]:
    """A model of one activity `Main` (starting at its first node). A key named `log` appends; the others keep the last."""
    return {
        "generated_by": "test",
        "ir_version": 1,
        "name": name,
        "project": "Tiny",
        "plain": True,
        "single": None,
        "requirement_line": None,
        "default_model": None,
        "mcp": {},
        "capabilities": [],
        "data_types": {},
        "blocks": [],
        "block_checks": [],
        "activities": [
            {
                "id": "act",
                "name": "Main",
                "module": "main",
                "description": "",
                "start": True,
                "max_steps": 20,
                "keys": [
                    {
                        "name": k,
                        "default": None if k != "log" else [],
                        "reducer": "append" if k == "log" else "last",
                        "window": 0,
                        "per_run": True,
                        "shared": False,
                    }
                    for k in key_names
                ],
                "entries": [nodes[0]["id"]],
                "nodes": nodes,
                "edges": [{"from": a, "to": b} for a, b in edges],
                "regions": [],
                "triggers": [],
            }
        ],
        **top,
    }


def write_package(
    root: Path,
    name: str,
    model: dict[str, Any],
    steps: Mapping[str, str] | None = None,
    offline_json: dict[str, Any] | None = None,
    *,
    capabilities: Mapping[str, str] | None = None,
    hooks: str | None = None,
    prompts: Mapping[str, str] | None = None,
) -> None:
    """`<root>/<name>/` with its model.json, `steps/<module>.py` and `capabilities/<module>.py` (user code, as typed),
    an offline.json when given, `hooks.py` when given, `prompts/<path>` (an agent's instructions, as typed) and a small
    `expressions.py` (`e_1`, `e_2`)."""
    package = root / name
    for folder in ("steps", "capabilities"):
        (package / folder).mkdir(parents=True, exist_ok=True)
        (package / folder / "__init__.py").write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    for folder, modules in (("steps", steps or {}), ("capabilities", capabilities or {})):
        for module, text in modules.items():
            (package / folder / f"{module}.py").write_text(textwrap.dedent(text), encoding="utf-8")
    for path, text in (prompts or {}).items():
        (package / "prompts" / path).parent.mkdir(parents=True, exist_ok=True)
        (package / "prompts" / path).write_text(text, encoding="utf-8")
    (package / "model.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    if offline_json is not None:
        (package / "offline.json").write_text(json.dumps(offline_json), encoding="utf-8")
    if hooks is not None:
        (package / "hooks.py").write_text(textwrap.dedent(hooks), encoding="utf-8")
    (package / "expressions.py").write_text(
        "def e_1(s):\n    return s.get('n') is not None and s.get('n') > 3\n\ndef e_2(s):\n    return s.get('output') is None\n",
        encoding="utf-8",
    )


def run_module(
    package: str, root: Path, *args: str, module: str | None = None, check_exit: bool = True
) -> subprocess.CompletedProcess[str]:
    """`python -m <package>` (or `python -m mbse_runtime <package>`) in `root`, without the shell's MBSE_* variables."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("MBSE_")}
    env["PYTHONPATH"] = str(SRC)
    command = [sys.executable, "-m", module or package, *([package] if module else []), *args]
    done = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    if check_exit:
        assert done.returncode == 0, done.stderr
    return done
