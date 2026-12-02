# Created by the IDE - yours to edit; a re-export never overwrites this file
from __future__ import annotations


# <<code>> Commit changes: its inputs are bound to state keys, its outputs are written to keys.


def commit_changes(commit_message: str, repo_root: str) -> str:
    import subprocess

    def git(*args):
        return subprocess.run(["git", "-C", repo_root, *args], capture_output=True, text=True, check=True).stdout

    git("add", "-A")
    git("commit", "-m", commit_message)
    return git("rev-parse", "HEAD").strip()
