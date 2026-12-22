# SPDX-License-Identifier: Apache-2.0
"""Helpers the generated FastMCP server scripts (`servers/*.py`) import.

A server script is a standalone program started with the runtime's own interpreter, so it may import `mbse_runtime`.
Its Python helper text used to be copied into every script by the exporter; it lives here once, and is tested here.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import unquote


def decoded_uri(function: Callable[..., Any]) -> Callable[..., Any]:
    """For a resource function whose URI has `{placeholders}`, below its `@mcp.resource(...)` line: each text parameter
    arrives as the text that was filled in. A client percent-encodes what it puts into the address, and FastMCP hands the
    part over as it stands."""

    def decoded(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
        def plain(value: Any) -> Any:
            return unquote(value) if isinstance(value, str) else value

        return [plain(value) for value in args], {name: plain(value) for name, value in kwargs.items()}

    if inspect.iscoroutinefunction(function):

        @functools.wraps(function)
        async def read_later(*args: Any, **kwargs: Any) -> Any:
            given, named = decoded(args, kwargs)
            return await function(*given, **named)

        return read_later

    @functools.wraps(function)
    def read_now(*args: Any, **kwargs: Any) -> Any:
        given, named = decoded(args, kwargs)
        return function(*given, **named)

    return read_now


def install_subscriptions(mcp: Any, hook: Callable[[], Callable[[str], Any] | None] | None = None) -> Callable[[str], Awaitable[None]]:
    """MCP resource subscriptions: clients subscribe with `resources/subscribe`; the server code calls
    the returned `notify_resource_updated(uri)` when a resource changed and every subscriber gets
    `notifications/resources/updated` (and re-reads it).

    `hook()` returns the server code's optional `on_subscribe(uri)` (or None); it runs on each subscription, sync or
    async, e.g. to start a background task that produces the updates. It is looked up on every subscription, so the
    function may be defined after the install."""
    from pydantic import AnyUrl  # safe: only a FastMCP server runs this, and `mcp` requires pydantic (not a runtime dependency)

    subscribers: dict[str, set[Any]] = {}

    @mcp._mcp_server.subscribe_resource()
    async def _subscribe(uri: Any) -> None:
        """A client subscribed: it is notified whenever notify_resource_updated(uri) is called."""
        subscribers.setdefault(str(uri), set()).add(mcp._mcp_server.request_context.session)
        function = hook() if hook is not None else None
        if function is not None:
            result = function(str(uri))
            if inspect.isawaitable(result):
                await result

    @mcp._mcp_server.unsubscribe_resource()
    async def _unsubscribe(uri: Any) -> None:
        subscribers.get(str(uri), set()).discard(mcp._mcp_server.request_context.session)

    async def notify_resource_updated(uri: str) -> None:
        """Call when a resource changed: every subscribed client gets notifications/resources/updated."""
        from anyio import BrokenResourceError, ClosedResourceError

        for session in list(subscribers.get(uri, set())):
            try:
                await session.send_resource_updated(AnyUrl(uri))
            except (OSError, RuntimeError, ValueError, BrokenResourceError, ClosedResourceError):
                subscribers[uri].discard(session)  # the client went away

    return notify_resource_updated
