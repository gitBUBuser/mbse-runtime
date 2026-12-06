# SPDX-License-Identifier: Apache-2.0
"""The user-code provider: how the IR's `UserCode` references (`steps.x` / `capabilities.y`) become
callables. One interface, two implementations, so no handler ever asks whether this is a dry run:

    function(ref)       a «code» step's function, called with its inputs (or a copy of the state);
    tool(capability)    a tool as a `ToolSpec` an agent's tool loop can call, with the IR's precomputed `parameters`;
    resource(capability) / prompt(capability)   `callable(**params) -> str`.

- live: imports `<package>.<module>` and returns the user's function (the user's own code runs);
- scripted (MBSE_CODE=scripted, the IDE's dry run): never imports user code; every callable answers from the dry-run
  answers in offline.json (`offline.ScriptedCode` / `ScriptedTool` / `ScriptedResource` / `ScriptedPrompt`): a «code»
  step with none changes nothing, a tool, resource or prompt gives the dry run's stub text.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from mbse_runtime.toolspec import ToolSpec


class CodeProvider(Protocol):
    def function(self, ref: Mapping[str, str]) -> Callable[..., Any]:
        """The callable for `{"module": "steps.x", "function": "x"}`."""
        ...

    def tool(self, capability: Mapping[str, Any]) -> ToolSpec:
        """The tool of a `kind: "tool"` capability."""
        ...

    def resource(self, capability: Mapping[str, Any]) -> Callable[..., Any]:
        """The function of a `kind: "resource"` capability: called with the URI template's parameters, returns text."""
        ...

    def prompt(self, capability: Mapping[str, Any]) -> Callable[..., Any]:
        """The function of a `kind: "prompt"` capability: called with its arguments, returns text."""
        ...


class LiveCode:
    def __init__(self, package: str) -> None:
        self.package = package

    def function(self, ref: Mapping[str, str]) -> Callable[..., Any]:
        module = importlib.import_module(f"{self.package}.{ref['module']}")
        return getattr(module, ref["function"])

    def tool(self, capability: Mapping[str, Any]) -> ToolSpec:
        """The user's function (`@tool`-decorated or plain) as a ToolSpec named as the model names it; the IR's
        precomputed `parameters` and `description` replace the ones read from the signature when it has them."""
        function = self.function(capability["code"])
        if isinstance(function, ToolSpec):
            spec = function
        else:
            from mbse_runtime.tools import build

            spec = build(function)
        changes: dict[str, Any] = {"name": capability["name"], "metadata": dict(spec.metadata)}
        if capability.get("description") is not None:
            changes["description"] = capability["description"]
        if capability.get("parameters"):
            changes["parameters"] = dict(capability["parameters"])
        return dataclasses.replace(spec, **changes)

    def resource(self, capability: Mapping[str, Any]) -> Callable[..., Any]:
        return self.function(capability["code"])

    def prompt(self, capability: Mapping[str, Any]) -> Callable[..., Any]:
        return self.function(capability["code"])


class ScriptedCode:
    """The dry run's user code: nothing of the package's `steps` or `capabilities` is imported."""

    def __init__(self, package: str) -> None:
        self.package = package

    def function(self, ref: Mapping[str, str]) -> Callable[..., Any]:
        from mbse_runtime import offline

        return offline.ScriptedCode(f"{self.package}.{ref['module']}", ref["function"])

    def tool(self, capability: Mapping[str, Any]) -> ToolSpec:
        from mbse_runtime import offline

        return offline.ScriptedTool(
            capability["name"],
            _answers(capability),
            description=capability.get("description") or "",
            parameters=capability.get("parameters"),
        )

    def resource(self, capability: Mapping[str, Any]) -> Callable[..., Any]:
        from mbse_runtime import offline

        function = capability["code"]["function"]
        return offline.ScriptedResource(function, capability.get("uri") or function, _answers(capability))

    def prompt(self, capability: Mapping[str, Any]) -> Callable[..., Any]:
        from mbse_runtime import offline

        function = capability["code"]["function"]
        return offline.ScriptedPrompt(function, function, _answers(capability))


def _answers(capability: Mapping[str, Any]) -> str:
    """The node whose dry-run answers the capability gives (one with none gives the stub)."""
    return str(capability.get("answers") or capability["id"])


def code_provider(package: str, scripted: bool) -> CodeProvider:
    return ScriptedCode(package) if scripted else LiveCode(package)
