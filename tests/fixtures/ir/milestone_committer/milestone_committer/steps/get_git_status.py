# Created by the IDE - yours to edit; a re-export never overwrites this file
from __future__ import annotations

from typing import Any


# <<code>> Get git status: its inputs are bound to state keys, its outputs are written to keys.


def get_git_status() -> dict[str, Any]:
    import subprocess

    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout

    root = git("rev-parse", "--show-toplevel").strip()
    return {
        "changed_files": git("-C", root, "status", "--porcelain").splitlines(),
        "diff_summary": git("-C", root, "diff", "--stat", "HEAD"),
        "repo_root": root,
    }
