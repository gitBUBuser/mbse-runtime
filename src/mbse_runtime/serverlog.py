# SPDX-License-Identifier: Apache-2.0
"""What the process of an MCP server prints, cut into lines for this process's stderr (`[mcp <key>] <line>`).

A server may print anything: a very long line, or one that never ends. The reader must go on reading all the same (a pipe
nobody reads fills up, and the server then waits in its next `print`), and it must not hold what it reads without end. So
`Lines` keeps at most `LINE_LIMIT` bytes of a line; a longer one is shown by its first `LONG_LINE_SHOWN` characters.
Values that must not be shown are left out before a line is cut, so a cut never leaves a part of one.
"""

from __future__ import annotations

from collections.abc import Callable

CHUNK = 64 * 1024  # bytes read at a time
LINE_LIMIT = 64 * 1024  # bytes kept of one line
LONG_LINE_SHOWN = 4 * 1024  # characters shown of a line over the limit
CUT = " ... (the rest of this line is not shown)"


class Lines:
    """Bytes in, whole lines out. `shown(line)` leaves out what must not be shown."""

    def __init__(self, shown: Callable[[str], str]) -> None:
        self._shown = shown
        self._line = bytearray()
        self._over = False  # the line is longer than what is kept of it

    def feed(self, data: bytes) -> list[str]:
        """The lines that `data` ends."""
        *ended, rest = data.split(b"\n")
        lines: list[str] = []
        for part in ended:
            self._keep(part)
            lines.append(self._take())
        self._keep(rest)
        return lines

    def end(self) -> list[str]:
        """The output ended: its last line, when that had no line end."""
        return [self._take()] if self._line else []

    def _keep(self, part: bytes) -> None:
        room = LINE_LIMIT - len(self._line)
        self._line += part[:room]
        self._over = self._over or len(part) > room

    def _take(self) -> str:
        text = self._shown(self._line.decode("utf-8", "replace").rstrip())
        if self._over:
            text = text[:LONG_LINE_SHOWN] + CUT
        self._line.clear()
        self._over = False
        return text
