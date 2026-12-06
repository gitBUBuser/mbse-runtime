# SPDX-License-Identifier: Apache-2.0
"""The approval audit trail of one runtime: every request, answer, expiry and rejection goes to the event bus, the
"mbse_runtime.audit" logger and (setting `approvals.audit_file`) one JSON line in a file. It never carries the token."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections import deque
from typing import TYPE_CHECKING, Any

from mbse_runtime.approvals.request import ApprovalRequest, utc_now
from mbse_runtime.clock import POLL

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.approvals")
audit_log = logging.getLogger("mbse_runtime.audit")


class Audit:
    def __init__(self, rt: Runtime) -> None:
        self._rt = rt
        self._lock = threading.Lock()
        self._pending: deque[tuple[str, str]] = deque()
        self._writing = False

    def record(self, kind: str, request: ApprovalRequest, **data: Any) -> None:
        """One audit event to the sinks, the audit logger and (off the event loop) the audit file."""
        record: dict[str, Any] = {"request": request.id, "key": list(request.key), "node": request.node, "name": request.name, **data}
        self._rt.events.emit(kind, run_path=request.key[0], **record)
        line = json.dumps({"type": kind, "at": utc_now(), **record}, default=str)
        audit_log.info(line)
        path = self._rt.settings.setting("approvals.audit_file", env="MBSE_APPROVAL_AUDIT_FILE")
        if not path:
            return
        target = str(path)
        try:
            asyncio.get_running_loop()
            on_loop = True
        except RuntimeError:
            on_loop = False
        if not on_loop:
            self._append(target, line)
            return
        with self._lock:
            self._pending.append((target, line))
            if self._writing:
                return
            self._writing = True
        try:
            self._rt.hook_executor.submit(self._drain)
        except RuntimeError:
            self._drain()

    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._pending:
                    self._writing = False
                    return
                target, line = self._pending.popleft()
            self._append(target, line)

    def _append(self, path: str, line: str) -> None:
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError as error:
            log.warning("approval audit file %s: %s", path, error)

    async def flush(self, timeout: float = 5.0) -> None:
        """Waits until queued audit-file appends have finished."""
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            with self._lock:
                if not self._pending and not self._writing:
                    return
            await asyncio.sleep(POLL)
