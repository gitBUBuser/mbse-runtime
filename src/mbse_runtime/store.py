# SPDX-License-Identifier: Apache-2.0
"""The state that outlives one run: `StateStore`, and `MemoryStore`, the one a `Runtime` starts with.

What it holds today:
- an activity's state between its runs (`ActivityRunner` loads it when a run starts and saves it when the run's input
  is applied and when the run ends): the keys that are not `per_run` survive from one run to the next;
- the approval requests that wait for a person (`ApprovalBroker` puts a request when it asks and removes it when it
  is answered, expired or withdrawn), recorded as plain data.

The broker keeps its futures in memory whatever the store is. A durable store (SQLite, later) could rebuild the
requests from `requests()` after a restart; nothing does that yet.

This is groundwork: the `session` argument is where per-session state (a checkpointer per
conversation) will hang. Every caller passes "" now, and `MemoryStore` keeps sessions apart already. Not implemented
now: sessions, durable approvals, any store but the memory one. A store is handed over as `Runtime(config, store=...)`.

Values go in and come out as deep copies, so a caller never shares an object with the store.
"""

from __future__ import annotations

import copy
from typing import Any, Protocol


class StateStore(Protocol):
    """Where the state that outlives one run is kept (see the module docstring)."""

    def load_activity(self, activity: str, session: str = "") -> dict[str, Any] | None:
        """The saved state of an activity (a copy), None when nothing was saved."""
        ...

    def save_activity(self, activity: str, state: dict[str, Any], session: str = "") -> None:
        """Saves the state of an activity (a copy is kept)."""
        ...

    def put_request(self, request_id: str, data: dict[str, Any]) -> None:
        """Records a pending approval request."""
        ...

    def remove_request(self, request_id: str) -> None:
        """Forgets a request (answered, expired or withdrawn); an unknown id changes nothing."""
        ...

    def requests(self) -> list[dict[str, Any]]:
        """The recorded requests (copies), oldest first."""
        ...


class MemoryStore:
    """A `StateStore` in this process's memory: gone when the process ends."""

    def __init__(self) -> None:
        self._activities: dict[tuple[str, str], dict[str, Any]] = {}
        self._requests: dict[str, dict[str, Any]] = {}

    def load_activity(self, activity: str, session: str = "") -> dict[str, Any] | None:
        state = self._activities.get((session, activity))
        return None if state is None else copy.deepcopy(state)

    def save_activity(self, activity: str, state: dict[str, Any], session: str = "") -> None:
        self._activities[(session, activity)] = copy.deepcopy(state)

    def put_request(self, request_id: str, data: dict[str, Any]) -> None:
        self._requests[request_id] = copy.deepcopy(data)

    def remove_request(self, request_id: str) -> None:
        self._requests.pop(request_id, None)

    def requests(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(data) for data in self._requests.values()]
