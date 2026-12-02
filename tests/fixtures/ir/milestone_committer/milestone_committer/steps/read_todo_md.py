# Created by the IDE - yours to edit; a re-export never overwrites this file
from __future__ import annotations


# <<code>> Read TODO.md: its inputs are bound to state keys, its outputs are written to keys.


def read_todo_md(repo_root: str) -> str:
    from pathlib import Path

    path = Path(repo_root) / "TODO.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""
