# SPDX-License-Identifier: Apache-2.0
"""The LLM layer of one runtime (`LlmLayer`): the tables the model hands over, the client, which model each agent
runs on, and the budgets.

The description passes its tables through `Manifest.llm` (`configure(...)`; the calls merge). Precedence of the
values settings can change (`Settings.setting`): the command line, the environment, `mbse.toml`, then the model's.
A model bound from data (`bind_model`) wins over all of them; it lives in a context variable, so it holds for the
rest of the agent step's own task only.

The tables of a model.json program are keyed by the agents' node ids (`titles` maps each id to its
title); mbse.toml still names agents by title (`models.agents."Main agent"`, `models.fallbacks."Main agent"`), which
applies to every agent with that title - a title that several agents share is logged as a warning when the settings are
read. Older generated code keys the tables by title and passes no ids: a key that is no id is its own title.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mbse_runtime.context import FrameField
from mbse_runtime.llm.budget import Budget
from mbse_runtime.llm.protocol import LLMClient

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

# An empty default model: a cheap GPT model for now. The IDE has the same value:
# change both.
DEFAULT_MODEL = "openai/gpt-4o-mini"
Rule = tuple[str, tuple[str, ...], str]  # (mode "always" | "unknown", allowlist globs, memory key)
PROVIDER_FAILURES = ("rate-limit", "overloaded", "server-error", "timeout")  # what `fallbacks.trigger` reports

_BOUND: FrameField[Mapping[str, str]] = FrameField("bound_models")  # bind_model (a field of the Frame)

log = logging.getLogger("mbse_runtime.llm")


@dataclass
class LlmTables:
    """What the model hands the LLM layer (see `LlmLayer.configure`). Agents are keyed by node id (`titles`),
    or by title in older generated code."""

    default_model: str = ""
    titles: dict[str, str] = field(default_factory=dict)
    max_tool_rounds: int = 10
    agent_models: dict[str, str] = field(default_factory=dict)
    fallbacks: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = field(default_factory=dict)
    tool_approvals: dict[str, Rule] = field(default_factory=dict)
    server_approvals: dict[str, Rule] = field(default_factory=dict)
    failing_tools: tuple[str, ...] = ()
    memory_keys: dict[str, bool] = field(default_factory=dict)
    agent_extra: dict[str, dict[str, Any]] = field(default_factory=dict)


def bind_model(agent: str, model: str) -> None:
    """An agent's model from data, set by the agent's step right before its model call; "" = its own. `agent`: its node
    id (its title in older generated code). It wins over mbse.toml and the environment, for the rest of that
    step's task only (concurrent runs each see their own)."""
    bound = dict(_BOUND.get())
    if model:
        bound[agent] = model
    else:
        bound.pop(agent, None)
    _BOUND.set(bound)


def normalize_model(model: str) -> str:
    """LiteLLM's `provider/model` form: a bare `claude-*` name is read as `anthropic/claude-*`."""
    model = model.strip()
    if model.startswith("claude-"):
        return "anthropic/" + model
    return model


class LlmLayer:
    """The model tables, the client, the model choice and the budgets of one runtime."""

    def __init__(self, rt: Runtime) -> None:
        self._rt = rt
        self.tables = LlmTables()
        self.configured = False  # the description handed tables over: some agent may run (only then are models read)
        self.budget = Budget(rt)
        self._client: LLMClient | None = None

    # --- tables --------------------------------------------------------------------------------------------------

    def configure(
        self,
        *,
        default_model: str | None = None,
        titles: dict[str, str] | None = None,
        agent_models: dict[str, str] | None = None,
        fallbacks: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] | None = None,
        tool_approvals: dict[str, Rule] | None = None,
        server_approvals: dict[str, Rule] | None = None,
        failing_tools: tuple[str, ...] | list[str] | None = None,
        memory_keys: dict[str, bool] | None = None,
        agent_extra: dict[str, dict[str, Any]] | None = None,
        max_tool_rounds: int | None = None,
    ) -> None:
        """Hands the model's tables to the LLM layer. Every argument is optional; tables merge into what earlier calls set.

        default_model: the model of an agent with none of its own ("" = openai/gpt-4o-mini); --model,
            MBSE_DEFAULT_MODEL and mbse.toml override it.
        titles: agent node id -> its title (mbse.toml names agents by title). An agent key not listed here is
            its own title (older generated code).
        agent_models: agent (node id, or name) -> its own model (only agents whose model is not the default).
        fallbacks: agent (node id, or name) -> (fallback models, triggers); triggers are "rate-limit", "overloaded",
            "server-error", "timeout" or "any".
        tool_approvals / server_approvals: tool (capability id, or name) / MCP server key -> (mode, allowlist globs,
            memory key).
        failing_tools: tools (capability ids, or names) whose failure fails the agent's step (tagged category `tool`).
        memory_keys: state key -> True when it has an append reducer. The "allow always" memory keys of the approvals;
            a key not listed here is not written.
        agent_extra: agent (node id, or name) -> provider options passed to the model call unchanged (e.g.
            {"temperature": 0}).
        max_tool_rounds: model calls per agent turn that has tools (default 10).
        """
        tables = self.tables
        self.configured = True
        if default_model is not None:
            tables.default_model = default_model
        if max_tool_rounds is not None:
            tables.max_tool_rounds = max_tool_rounds
        if titles:
            tables.titles.update(titles)
        if agent_models:
            tables.agent_models.update(agent_models)
        if fallbacks:
            tables.fallbacks.update(fallbacks)
        if tool_approvals:
            tables.tool_approvals.update(tool_approvals)
        if server_approvals:
            tables.server_approvals.update(server_approvals)
        if failing_tools:
            tables.failing_tools = tuple(dict.fromkeys([*tables.failing_tools, *failing_tools]))
        if memory_keys:
            tables.memory_keys.update(memory_keys)
        if agent_extra:
            tables.agent_extra.update(agent_extra)

    # --- the client ----------------------------------------------------------------------------------------------

    def client(self) -> LLMClient:
        """The runtime's client, created on first use from `RuntimeConfig.llm_mode`: live -> LiteLLM, fake -> the
        scripted turns of MBSE_FAKE_LLM, anything else -> the dry-run answers of the agents that have them, else the echo."""
        if self._client is None:
            from mbse_runtime.llm.clients import make_client

            self._client = make_client(self._rt.config, self.extra_for, self._rt.offline)
        return self._client

    def set_client(self, replacement: LLMClient | None) -> None:
        """Uses another client from now on (tests, an embedding program); None = pick again from the configuration."""
        self._client = replacement

    # --- which model ---------------------------------------------------------------------------------------------

    def default_model(self) -> str:
        """The model of an agent with none of its own: --model, MBSE_DEFAULT_MODEL, mbse.toml `models.default`, the
        model's default."""
        value = self._rt.settings.setting("models.default", env="MBSE_DEFAULT_MODEL", model=self.tables.default_model or DEFAULT_MODEL)
        return value or DEFAULT_MODEL

    def title_of(self, agent: str) -> str:
        """An agent's title (what mbse.toml names it by): from `titles` for a node id, else the key itself."""
        return self.tables.titles.get(agent, agent)

    def ids_of(self, title: str) -> list[str]:
        """The node ids of the agents with this title (none: the title is no agent of a model.json program)."""
        return [agent for agent, named in self.tables.titles.items() if named == title]

    def model_for(self, agent: str) -> str:
        """The model an agent (node id, or title) runs on: the one its binding gave, else mbse.toml
        `models.agents."<title>"` or its own, else the default. As written (not normalized): the chain's switch line
        prints it so."""
        bound = _BOUND.get().get(agent)
        if bound:
            return bound
        own = self._rt.settings.setting(f"models.agents.{self.title_of(agent)}", model=self.tables.agent_models.get(agent))
        return own or self.default_model()

    def fallback_models(self, agent: str) -> tuple[str, ...]:
        """An agent's fallback models. mbse.toml wins over the model: `models.fallbacks` as a table names them per agent
        title (`"Main agent" = [...]`), as a list for every agent (`fallbacks = [...]`); TOML allows one form or the other."""
        settings = self._rt.settings
        own = self.tables.fallbacks.get(agent, ((), ()))[0]
        found, configured = settings.lookup("models.fallbacks")
        if found and isinstance(configured, dict):
            value = settings.setting(f"models.fallbacks.{self.title_of(agent)}", model=own)
        elif found and isinstance(configured, (list, str)):
            value = settings.setting("models.fallbacks", model=own)
        else:
            value = own
        if isinstance(value, str):
            value = (value,)
        return tuple(value or ())

    def fallback_triggers(self, agent: str) -> tuple[str, ...]:
        """The failures an agent falls back on: the model's triggers, or every provider failure when only mbse.toml gave
        the agent fallback models."""
        models, triggers = self.tables.fallbacks.get(agent, ((), ()))
        return triggers if models else PROVIDER_FAILURES

    def model_chain(self, agent: str) -> list[str]:
        """The models an agent tries in order: its own, then its fallback models."""
        return [self.model_for(agent), *self.fallback_models(agent)]

    def extra_for(self, agent: str) -> dict[str, Any]:
        extra = self.tables.agent_extra
        return dict(extra.get(agent) or extra.get(self.title_of(agent)) or {})

    def read_settings(self) -> None:
        """The models the agents run on, read when a run starts so that an override of them is listed then: the default
        model, every agent with a model or fallbacks of its own, and every agent mbse.toml names."""
        if not self.configured:
            return
        settings = self._rt.settings
        self.default_model()
        named = {*settings.table("models.agents"), *settings.table("models.fallbacks")}
        for title in sorted(named):
            ids = self.ids_of(title)
            if len(ids) > 1:
                log.warning(
                    "mbse.toml names the agent %r, a title %d agents share (%s): it applies to each of them",
                    title,
                    len(ids),
                    ", ".join(ids),
                )
        agents = {*self.tables.agent_models, *self.tables.fallbacks}
        agents |= {agent for title in named for agent in (self.ids_of(title) or [title])}
        for agent in sorted(agents):
            self.model_for(agent)
            self.fallback_models(agent)
        found, configured = settings.lookup("models.fallbacks")
        if found and isinstance(configured, (list, str)):  # the list form applies to agents the tables do not name too
            settings.setting("models.fallbacks", model=())
