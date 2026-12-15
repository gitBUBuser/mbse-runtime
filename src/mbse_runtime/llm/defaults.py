# SPDX-License-Identifier: Apache-2.0
"""The defaults of a model call, in one table: what an agent or an `llm_call` step uses when it sets none.

Every reader takes them from here: `LlmTables.max_tool_rounds`, `CallSettings`, the live client's timeout and the
runtime configuration's `llm_timeout`. Producers that display these defaults can cross-check their values
against this file.
"""

from __future__ import annotations

MAX_ROUNDS = 10
"""Model calls per tool loop of an agent turn."""

MAX_OUTPUT_TOKENS = 16000
"""Output tokens per answer."""

TIMEOUT_S = 120.0
"""Seconds per live model call, unless MBSE_LLM_TIMEOUT sets another."""
