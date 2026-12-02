# SPDX-License-Identifier: Apache-2.0
"""The answer tokens of one runtime: an HMAC over the request id and its expiry, with a secret that lives as long as
the runtime (tokens do not survive a restart)."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Any


class Tokens:
    def __init__(self) -> None:
        self._secret = secrets.token_bytes(32)

    def sign(self, request_id: str, expires_at: float | None) -> str:
        message = f"{request_id}.{'' if expires_at is None else repr(float(expires_at))}".encode()
        return hmac.new(self._secret, message, hashlib.sha256).hexdigest()

    @staticmethod
    def matches(expected: str, token: Any) -> bool:
        """Whether `token` is the request's own (compared in constant time)."""
        if not isinstance(token, str) or not token.isascii():
            return False
        return hmac.compare_digest(token.encode(), expected.encode())
