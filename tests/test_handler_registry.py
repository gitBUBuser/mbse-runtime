# SPDX-License-Identifier: Apache-2.0
"""The handler registry of a runtime (`handlers.HandlerRegistry`, `Runtime.handlers`): the node kinds its programs are built from."""

from __future__ import annotations

from types import MappingProxyType

import pytest

from mbse_runtime import Runtime
from mbse_runtime.handlers import HANDLERS, DuplicateKindError, HandlerRegistry, builder_of, passthrough


def test_two_runtimes_in_one_process_have_registries_of_their_own():
    first, second = Runtime(), Runtime()
    first.handlers.register("custom", passthrough.build)
    assert "custom" in first.handlers and "custom" not in second.handlers and "custom" not in HANDLERS
    assert set(second.handlers) == set(HANDLERS)


def test_a_kind_registered_twice_is_an_error_naming_it():
    registry = HandlerRegistry()
    registry.register("custom", passthrough.build)
    with pytest.raises(DuplicateKindError, match="'custom'"):
        registry.register("custom", passthrough.build)
    with pytest.raises(DuplicateKindError, match="'agent'"):
        registry.register("agent", passthrough.build)


def test_the_built_in_table_is_read_only_and_lookups_keep_their_error():
    assert isinstance(HANDLERS, MappingProxyType)
    with pytest.raises(ValueError, match="no handler for node kind 'nope'"):
        builder_of("nope")
    with pytest.raises(ValueError, match="no handler for node kind 'nope'"):
        HandlerRegistry().builder_of("nope")
