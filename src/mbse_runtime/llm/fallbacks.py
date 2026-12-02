# SPDX-License-Identifier: Apache-2.0
"""The runtime's own fallback chain: an agent's model, then its fallback models while the failure is one the agent falls
back on. LiteLLM's Router fallbacks are not used (parity with the dry run, and a visible log line on stderr)."""

from __future__ import annotations

import sys


def trigger(error: BaseException) -> str | None:
    """Which provider failure this is: rate-limit, overloaded, server-error or timeout (None = no fallback applies).
    Reads LiteLLM's exception classes (RateLimitError, InternalServerError, ServiceUnavailableError, Timeout,
    APIConnectionError, ...) by name and status code, and so also the classes of the fake LLM's `!error` answers."""
    names = {cls.__name__ for cls in type(error).__mro__}
    status = getattr(error, "status_code", None)
    if "RateLimitError" in names or status == 429:
        return "rate-limit"
    if "OverloadedError" in names or status == 529 or "overloaded_error" in str(error):
        return "overloaded"
    if "APIConnectionError" in names:  # LiteLLM's carries status 500, but a connection that fails is a timeout here
        return "timeout"
    if "InternalServerError" in names or "ServiceUnavailableError" in names or (isinstance(status, int) and status >= 500):
        return "server-error"
    if isinstance(error, (TimeoutError, ConnectionError)) or any("Timeout" in name for name in names):
        return "timeout"
    return None


def falls_back(triggers: tuple[str, ...], node_name: str, chain: list[str], error: BaseException, attempt: int) -> bool:
    """Whether the agent tries its next model after this failure (`triggers`: the failures it falls back on); says so
    on stderr when it does."""
    found = trigger(error)
    if attempt + 1 >= len(chain) or found is None or ("any" not in triggers and found not in triggers):
        return False
    print(f"[{node_name}] {chain[attempt]} failed ({found}): {error} - falling back to {chain[attempt + 1]}", file=sys.stderr)
    return True

