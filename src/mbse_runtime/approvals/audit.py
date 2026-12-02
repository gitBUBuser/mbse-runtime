# SPDX-License-Identifier: Apache-2.0
"""The approval audit trail of one runtime: every request, answer, expiry and rejection goes to the event bus, the
"mbse_runtime.audit" logger and (setting `approvals.audit_file`) one JSON line in a file. It never carries the token."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from mbse_runtime.approvals.request import ApprovalRequest, utc_now

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.approvals")
audit_log = logging.getLogger("mbse_runtime.audit")


class Audit:
    def __init__(self, rt: Runtime) -> None:
        self._rt = rt

    def record(self, kind: str, request: ApprovalRequest, **data: Any) -> None:
        """One audit event to the sinks, the audit logger and the audit file."""
        record: dict[str, Any] = {"request": request.id, "key": list(request.key), "node": request.node, "name": request.name, **data}
        self._rt.events.emit(kind, run_path=request.key[0], **record)
        line = json.dumps({"type": kind, "at": utc_now(), **record}, default=str)
        audit_log.info(line)
        path = self._rt.settings.setting("approvals.audit_file", env="MBSE_APPROVAL_AUDIT_FILE")
        if path:
            try:
                with open(str(path), "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            except OSError as error:
                log.warning("approval audit file %s: %s", path, error)
