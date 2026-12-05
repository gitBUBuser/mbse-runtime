# SPDX-License-Identifier: Apache-2.0
"""Which client a runtime uses, from `RuntimeConfig.llm_mode`.

`live` (MBSE_LLM=live, or its older name `claude`) -> LiteLLMClient, `fake` -> FakeClient (the turns scripted in
MBSE_FAKE_LLM), anything else (unset included) -> ScriptedClient when the model has agents with dry-run answers, else
EchoClient.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from mbse_runtime.llm.litellm_client import LiteLLMClient
from mbse_runtime.llm.offline import EchoClient, FakeClient, ScriptedClient
from mbse_runtime.llm.protocol import LLMClient

if TYPE_CHECKING:
    from mbse_runtime.config import RuntimeConfig
    from mbse_runtime.offline import Offline


def make_client(
    config: RuntimeConfig, extra_for: Callable[[str], dict[str, Any]] | None = None, offline: Offline | None = None
) -> LLMClient:
    """The client for this configuration; `extra_for(agent)`: the provider options a live call passes unchanged;
    `offline`: the runtime's dry-run answers."""
    mode = config.llm_mode
    if mode == "live":
        return LiteLLMClient(extra_for)
    if mode == "fake":
        return FakeClient(path=config.fake_llm_script)
    if offline is not None and offline.data.agents:
        return ScriptedClient(offline)
    return EchoClient()
