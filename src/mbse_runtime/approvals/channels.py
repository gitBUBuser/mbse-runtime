# SPDX-License-Identifier: Apache-2.0
"""The built-in channels besides the console: "ide" (the `waiting` event; answers come back through the runner's control
channel) and "webhook" (POSTs the request to `approvals.webhook.url`, with an answer link to the runtime's own server);
and which channels a request goes to."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import http.client
import json
import logging
import urllib.parse
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from mbse_runtime.approvals.request import ApprovalRequest, iso

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.approvals")


class IdeChannel:
    name = "ide"

    def __init__(self, rt: Runtime) -> None:
        self._rt = rt

    async def send(self, request: ApprovalRequest) -> bool:
        events = self._rt.events
        if not events.live:
            return False
        events.emit(
            "waiting",
            run_path=request.key[0],
            node=request.node,
            question=request.question,
            request=request.id,
            options=list(request.options),
            expires=request.expires_at,
            calls=list(request.calls),
            **({"path": request.path} if request.path else {}),
        )
        return True

    async def settled(self, request: ApprovalRequest, outcome: dict[str, Any]) -> None:
        self._rt.events.emit(
            "approval_settled",
            run_path=request.key[0],
            request=request.id,
            node=request.node,
            state=outcome.get("state"),
            answer=outcome.get("answer"),
            by=outcome.get("by", ""),
            channel=outcome.get("channel", ""),
            **({"path": request.path} if request.path else {}),
            **({"then": outcome["then"]} if "then" in outcome else {}),
            **({"default": outcome["default"]} if "default" in outcome else {}),
        )


def post_json(url: str, body: bytes, headers: dict[str, str]) -> int:
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("only http(s) URLs are allowed")
    target = parts.path or "/"
    if parts.query:
        target = f"{target}?{parts.query}"
    conn: http.client.HTTPConnection = (
        http.client.HTTPSConnection(parts.hostname, parts.port, timeout=10)
        if scheme == "https"
        else http.client.HTTPConnection(parts.hostname, parts.port, timeout=10)
    )
    try:
        conn.request("POST", target, body=body, headers={"Content-Type": "application/json", **headers})
        response = conn.getresponse()
        response.read()
        return int(response.status)
    finally:
        conn.close()


def host_of(url: str) -> str:
    """What may be logged of a webhook URL: its host. The path and query often are the secret."""
    try:
        return urllib.parse.urlsplit(url).hostname or "<no host>"
    except ValueError:
        return "<invalid URL>"


class WebhookChannel:
    name = "webhook"

    def __init__(self, rt: Runtime) -> None:
        self._rt = rt

    def _url(self) -> str | None:
        url = self._rt.settings.setting("approvals.webhook.url", env="MBSE_APPROVAL_WEBHOOK_URL")
        return str(url) if url else None

    async def _deliver(self, url: str, payload: dict[str, Any]) -> bool:
        body = json.dumps(payload, default=str).encode()
        headers: dict[str, str] = {}
        secret_env = self._rt.settings.setting("approvals.webhook.secret_env")
        if secret_env:
            secret = self._rt.config.env(str(secret_env), "") or ""
            if not secret:
                log.warning("approvals.webhook.secret_env names %s, which is not set: refusing unsigned approval webhook", secret_env)
                return False
            headers["X-Mbse-Signature"] = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        try:
            status = await asyncio.to_thread(post_json, url, body, headers)
            if status >= 400:
                log.warning("approval webhook at %s answered HTTP %s", host_of(url), status)
                return False
            return True
        except (http.client.HTTPException, OSError, ValueError) as error:  # delivery failures never crash the run; caller sees False
            log.warning("approval webhook at %s failed: %s", host_of(url), type(error).__name__)  # the error text can quote the URL
            return False

    async def send(self, request: ApprovalRequest) -> bool:
        url = self._url()
        if url is None:
            log.warning("approval channel webhook: approvals.webhook.url is not set")
            return False
        server = self._rt.webhooks
        if not await server.ensure_serving():  # the answer link points at our own server
            return False
        base = self._rt.settings.setting("approvals.webhook.answer_base", env="MBSE_APPROVAL_WEBHOOK_ANSWER_BASE") or server.base_url()
        payload = {
            "event": "requested",
            "id": request.id,
            "token": request.token,
            "answer_url": f"{str(base).rstrip('/')}/approvals/{request.id}",
            "question": request.question,
            "options": list(request.options),
            "default": request.default,
            "expires_at": iso(request.expires_at),
            "node": request.node,
            "name": request.name,
            "key": list(request.key),
        }
        return await self._deliver(url, payload)

    async def settled(self, request: ApprovalRequest, outcome: dict[str, Any]) -> None:
        url = self._url()
        if url is None:
            return
        payload = {
            "event": "settled",
            "id": request.id,
            "key": list(request.key),
            "node": request.node,
            "name": request.name,
            "outcome": {k: outcome.get(k) for k in ("state", "answer", "by", "channel")},
        }
        await self._deliver(url, payload)


def channel_names(rt: Runtime, explicit: Sequence[str] | None) -> list[str]:
    """The channels a request goes to: the ask's own, else setting `approvals.channels`, else ["ide"] in live runs and
    ["console"] otherwise."""
    names: Any = list(explicit) if explicit else None
    if not names:
        names = rt.settings.setting("approvals.channels", env="MBSE_APPROVAL_CHANNELS")
    if isinstance(names, str):
        names = [part.strip() for part in names.split(",")]
    if not names:
        names = ["ide"] if rt.events.live else ["console"]
    result: list[str] = []
    for raw in names:
        name = str(raw).strip()
        if name and name not in result:
            result.append(name)
    return result
