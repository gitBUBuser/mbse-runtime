# SPDX-License-Identifier: Apache-2.0
"""Secrets never reach the log or the overrides event."""

from __future__ import annotations

import asyncio
import logging

from mbse_runtime.approvals import channels
from mbse_runtime.context import runtime as current

SECRET = "T000-very-secret"


def test_overrides_hide_urls_headers_and_environments():
    current().settings.record("approvals.webhook.url", f"https://hooks.example/{SECRET}", "mbse.toml")
    current().settings.record("mcp.servers.files", {"command": "run", "env": {"X": SECRET}, "headers": {"A": SECRET}}, "mbse.toml")
    lines = " ".join(current().settings.overrides())
    assert SECRET not in lines
    assert "run" in lines  # what is not secret is still shown


def test_a_failed_webhook_delivery_logs_only_the_host(monkeypatch, caplog):
    def broken(url, body, headers):
        raise ValueError(f"cannot post to {url}")

    monkeypatch.setattr(channels, "post_json", broken)
    with caplog.at_level(logging.WARNING):
        asyncio.run(channels.WebhookChannel(current())._deliver(f"https://hooks.example/{SECRET}?t={SECRET}", {}))
    assert SECRET not in caplog.text
    assert "hooks.example" in caplog.text
