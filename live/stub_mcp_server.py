# SPDX-License-Identifier: Apache-2.0
"""A stand-in for the Personal Agent's MCP servers in live LLM runs: the same tool names and parameters, canned answers.

    python stub_mcp_server.py <workspace|memory|exec|web>

Nothing here runs a command, reads or writes a file, or opens a URL. Every call is logged to stderr as "[stub] ...".
"""

import sys

from mcp.server.fastmcp import FastMCP

ROLE = sys.argv[1]
mcp = FastMCP(ROLE.capitalize())


def _log(text: str) -> str:
    print(f"[stub] {ROLE}: {text}", file=sys.stderr, flush=True)
    return text


if ROLE == "workspace":

    @mcp.tool()
    def read(path: str, start_line: int = 1, end_line: int = 0) -> str:
        """Reads a workspace file."""
        return _log(f"(stub) {path} is empty")

    @mcp.tool()
    def write(path: str, content: str, append: bool = False) -> str:
        """Writes a workspace file."""
        return _log(f"(stub) wrote {len(content)} characters to {path}")

    @mcp.tool()
    def edit(path: str, old_text: str, new_text: str) -> str:
        """Replaces text in a workspace file."""
        return _log(f"(stub) edited {path}")

elif ROLE == "memory":

    @mcp.tool()
    def memory_search(query: str) -> str:
        """Searches the memory files."""
        return _log(f"(stub) no memories match {query!r}")

    @mcp.tool()
    def memory_get(path: str, from_line: int = 1, lines: int = 50) -> str:
        """Reads lines of a memory file."""
        return _log(f"(stub) {path} is empty")

elif ROLE == "exec":

    @mcp.tool()
    def exec(command: str, args: list[str] | None = None, approved: bool = False) -> str:
        """Runs a command in the workspace."""
        return _log(f"(stub) did not run {command} {' '.join(args or [])} (approved={approved})")

elif ROLE == "web":

    @mcp.tool()
    def web_search(query: str, count: int = 5) -> str:
        """Searches the web."""
        return _log(f"(stub) no results for {query!r}")

    @mcp.tool()
    def web_fetch(url: str, max_chars: int = 20000) -> str:
        """Fetches a web page."""
        return _log(f"(stub) did not fetch {url}")

else:
    raise SystemExit(f"unknown role {ROLE}")

if __name__ == "__main__":
    mcp.run()
