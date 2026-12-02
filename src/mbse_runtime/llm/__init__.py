# SPDX-License-Identifier: Apache-2.0
"""The LLM and tool layer: one `LLMClient` interface (LiteLLM live, echo and fake offline), the agent helpers, the tool
loop and its approval gate, fallback models, usage and budgets.

Each runtime has its own layer (`Runtime.llm`, `config.LlmLayer`): the description's tables (`Manifest.llm`), the
client, the budgets. Generated steps call `call_llm`, `call_llm_with_tools` and `call_llm_structured` (all async) and
`bind_model`; they find the layer through the running step's runtime. `litellm` is imported on the first live call
only (or before the event loop starts: `cli.main`).
"""

from __future__ import annotations

from mbse_runtime.llm.agent import call_llm, call_llm_structured, call_llm_with_tools
from mbse_runtime.llm.clients import make_client
from mbse_runtime.llm.config import LlmLayer, LlmTables, bind_model, normalize_model
from mbse_runtime.llm.litellm_client import LiteLLMClient
from mbse_runtime.llm.offline import ECHO_LIMIT, EchoClient, FakeClient
from mbse_runtime.llm.protocol import LlmCall, LLMClient, Reply, ToolCall, ToolRequest, Usage

__all__ = [
    "ECHO_LIMIT",
    "EchoClient",
    "FakeClient",
    "LLMClient",
    "LiteLLMClient",
    "LlmCall",
    "LlmLayer",
    "LlmTables",
    "Reply",
    "ToolCall",
    "ToolRequest",
    "Usage",
    "bind_model",
    "call_llm",
    "call_llm_structured",
    "call_llm_with_tools",
    "make_client",
    "normalize_model",
]
