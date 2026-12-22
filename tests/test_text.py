# SPDX-License-Identifier: Apache-2.0
"""The one rule that fills URI templates and turns values into text, on a shared corpus (`data/text_corpus.json`), and
the steps and agent context that use it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mbse_runtime import Runtime, context, failures
from mbse_runtime.offline import ScriptedResource
from mbse_runtime.text import UnfilledPlaceholder, fill_uri, uri_pattern, value_text

CORPUS = json.loads((Path(__file__).parent / "data" / "text_corpus.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CORPUS["fill"], ids=lambda case: case["name"])
def test_a_template_is_filled_or_names_what_nothing_fills(case: dict[str, Any]) -> None:
    if "expect" in case:
        assert fill_uri(case["uri"], case["values"]) == case["expect"]
        return
    with pytest.raises(UnfilledPlaceholder) as raised:
        fill_uri(case["uri"], case["values"])
    expected = f"the value of {{{case['dots']}}} would turn" if "dots" in case else f"nothing fills {{{case['unfilled']}}}"
    assert expected in str(raised.value)
    assert failures.category(raised.value, "python") == "tool" and raised.value.mbse_retry is False


@pytest.mark.parametrize("case", CORPUS["text"], ids=lambda case: repr(case["value"]))
def test_a_value_as_text(case: dict[str, Any]) -> None:
    assert value_text(case["value"]) == case["expect"]


def test_a_placeholder_stands_for_one_part_unless_it_opens_the_template() -> None:
    assert uri_pattern("d://{a}/p").fullmatch("d://x%2Fy/p")
    assert not uri_pattern("d://{a}").fullmatch("d://x/y")
    assert uri_pattern("{uri}").fullmatch("docs://a/b")


def test_a_function_resource_stub_fills_the_address_as_a_server_read_does(rt: Runtime) -> None:
    token = context.CURRENT.set(rt)
    try:
        assert ScriptedResource("user", "docs://h/{userId}", None)(user_id="a b") == "[read docs://h/a%20b]"
    finally:
        context.CURRENT.reset(token)
