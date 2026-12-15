# SPDX-License-Identifier: Apache-2.0
"""Which client a runtime uses, from `RuntimeConfig.llm_mode`.

`live` (MBSE_LLM=live, or its older name `claude`) -> LiteLLMClient, `fake` -> FakeClient (the turns scripted in
MBSE_FAKE_LLM), anything else (unset included) -> ScriptedClient when the model has dry-run answers (`answers`
or `llm_calls`; a step without any still echoes), else EchoClient.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from mbse_runtime.llm.config import CallSettings
from mbse_runtime.llm.litellm_client import LiteLLMClient
from mbse_runtime.llm.offline import EchoClient, FakeClient, ScriptedClient
from mbse_runtime.llm.protocol import LLMClient

if TYPE_CHECKING:
    from mbse_runtime.config import RuntimeConfig
    from mbse_runtime.offline import Offline


def make_client(
    config: RuntimeConfig,
    extra_for: Callable[[str, str], dict[str, Any]] | None = None,
    offline: Offline | None = None,
    settings_for: Callable[[str, str], CallSettings] | None = None,
) -> LLMClient:
    """The client for this configuration; `extra_for(agent, acting)`: the provider options a live call passes unchanged;
    `settings_for(agent, acting)`: the output tokens,
    timeout and strictness a live call uses (dry-run clients ignore them); `offline`: the runtime's dry-run answers."""
    mode = config.llm_mode
    if mode == "live":
        return LiteLLMClient(extra_for, settings_for)
    if mode == "fake":
        return FakeClient(path=config.fake_llm_script)
    if offline is not None and (offline.data.answers or offline.data.llm_calls):
        return ScriptedClient(offline)
    return EchoClient()
