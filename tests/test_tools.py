# SPDX-License-Identifier: Apache-2.0
"""The `@tool` decorator: schema from the signature and the docstring (pinned in test_tool_schemas.py), sync and async
functions, arguments checked with jsonschema and passed as the function declares them."""

from __future__ import annotations

import asyncio
import enum
import threading
from typing import Any, TypedDict

import jsonschema
import pytest
from pydantic import BaseModel

from mbse_runtime import context
from mbse_runtime.context import runtime as current
from mbse_runtime.llm.tool_call import call_tool
from mbse_runtime.tools import tool
from mbse_runtime.toolspec import ToolSpec, check_arguments


class Ticket(BaseModel):
    id: int
    title: str = ""


class Address(TypedDict, total=False):  # the generated types.py writes a «dataType» so
    street: str
    zip: int


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


_EMPTY_TICKETS: list[Ticket] = []
_EMPTY_META: dict[Any, Any] = {}


@tool
def search(
    query: str,
    limit: int = 5,
    tags: list[str] | None = None,
    ticket: Ticket | None = None,
    tickets: list[Ticket] = _EMPTY_TICKETS,
    flag: bool = False,
    ratio: float = 1.5,
    meta: dict = _EMPTY_META,
) -> str:
    """Searches the index.

    A second paragraph.

    Args:
        query: what to look for
        limit: the most results,
            as a number
        tags: filter tags
        flag (bool): a switch

    Returns:
        the hits
    """
    return f"{query}:{limit}:{tags}:{ticket}:{flag}"


def run(coro):
    return asyncio.run(coro)


def test_a_tool_is_a_toolspec_with_the_functions_name():
    assert isinstance(search, ToolSpec)
    assert search.name == "search"


def test_the_description_is_the_docstring_without_its_args_section():
    assert search.description == "Searches the index.\n\nA second paragraph.\n\nReturns:\n    the hits"


def test_the_schema_follows_the_signature():
    schema = search.parameters
    assert schema["type"] == "object" and schema["required"] == ["query"]
    assert list(schema["properties"]) == ["query", "limit", "tags", "ticket", "tickets", "flag", "ratio", "meta"]
    properties = schema["properties"]
    assert properties["query"] == {"type": "string", "description": "what to look for"}
    assert properties["limit"] == {"type": "integer", "default": 5, "description": "the most results, as a number"}
    assert properties["tags"]["anyOf"] == [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]
    assert properties["tags"]["default"] is None
    assert properties["flag"] == {"type": "boolean", "default": False, "description": "a switch"}
    assert properties["ratio"] == {"type": "number", "default": 1.5}
    assert properties["meta"] == {"type": "object", "additionalProperties": True, "default": {}}


def test_pydantic_models_are_inlined_without_refs_or_titles():
    properties = search.parameters["properties"]
    ticket = {"type": "object", "properties": {"id": {"type": "integer"}, "title": {"type": "string", "default": ""}}, "required": ["id"]}
    assert properties["ticket"]["anyOf"] == [ticket, {"type": "null"}]
    assert properties["tickets"] == {"type": "array", "items": ticket, "default": []}
    assert "$defs" not in str(search.parameters) and "$ref" not in str(search.parameters)


def test_a_tool_without_parameters_has_an_empty_object_schema():
    @tool
    async def noargs() -> str:
        """Does nothing."""
        return "y"

    assert noargs.parameters == {"type": "object", "properties": {}}
    assert noargs.description == "Does nothing."


def test_name_and_description_can_be_given():
    @tool(name="find", description="Finds things.")
    def search_things(q: str) -> str:
        """Ignored."""
        return q

    @tool("lookup")
    def other(q: str) -> str:
        """Looks up."""
        return q

    assert (search_things.name, search_things.description) == ("find", "Finds things.")
    assert (other.name, other.description) == ("lookup", "Looks up.")


def test_a_sync_tool_runs_in_a_worker_thread_with_the_context():
    seen: dict = {}

    @tool
    def where() -> str:
        """Reports its thread and run."""
        seen["thread"] = threading.current_thread() is not threading.main_thread()
        seen["run"] = context.run_path()
        return "ok"

    async def go():
        context.RUN.set(context.RunInfo("Act#4", "Act"))
        return await where.ainvoke({})

    assert run(go()) == "ok"
    assert seen == {"thread": True, "run": "Act#4"}


def test_an_async_tool_is_awaited_and_reads_the_run_state():
    @tool
    async def count() -> str:
        """Counts."""
        return str(len(context.run_state().get("items", [])))

    async def go():
        context.NODE.set(context.NodeInfo("n", "n", "n1", {"items": [1, 2, 3]}))
        return await count.ainvoke({})

    assert run(go()) == "3"


def test_arguments_are_checked_without_coercion_and_a_mismatch_is_what_the_model_reads():
    got: dict = {}

    @tool
    def take(n: int, label: str = "x", ratio: float = 1.5) -> str:
        """Takes."""
        got.update(n=n, label=label, ratio=ratio)
        return "ok"

    assert run(take.ainvoke({"n": 3})) == "ok"
    assert got == {"n": 3, "label": "x", "ratio": 1.5}  # the defaults filled
    for wrong, text in (
        ({"n": "3"}, "'3' is not of type 'integer'"),
        ({}, "'n' is a required property"),
        ({"n": True}, "True is not of type 'integer'"),
        ({"n": 1, "label": 2}, "2 is not of type 'string'"),
    ):
        with pytest.raises(jsonschema.ValidationError, match=text):
            run(take.ainvoke(wrong))
        # the model reads it as an activity tool's: both kinds go through toolspec.check_arguments
        told = run(call_tool(current(), "A", {"take": take}, "take", wrong))
        with pytest.raises(jsonschema.ValidationError) as same:
            check_arguments(wrong, take.parameters)
        assert told == f"Tool 'take' failed: {same.value}"


def test_a_typed_dict_arrives_as_a_dict_and_a_pydantic_model_as_its_class():
    got: dict = {}

    @tool
    def take(ticket: Ticket, address: Address, tickets: list[Ticket] = [], maybe: Ticket | None = None) -> str:  # noqa: B006
        """Takes."""
        got.update(ticket=ticket, address=address, tickets=tickets, maybe=maybe)
        return "ok"

    run(take.ainvoke({"ticket": {"id": 7}, "address": {"zip": 1}, "tickets": [{"id": 1}], "maybe": {"id": 2, "title": "t"}}))
    assert got == {"ticket": Ticket(id=7), "address": {"zip": 1}, "tickets": [Ticket(id=1)], "maybe": Ticket(id=2, title="t")}
    assert type(got["address"]) is dict
    run(take.ainvoke({"ticket": {"id": 7}, "address": {}, "maybe": None}))
    assert got["maybe"] is None and got["tickets"] == []
    with pytest.raises(jsonschema.ValidationError):
        run(take.ainvoke({"ticket": {"title": "no id"}, "address": {}}))
    with pytest.raises(jsonschema.ValidationError):
        run(take.ainvoke({"ticket": {"id": 1}, "address": {"zip": "1"}}))


def test_enums_tuples_and_sets_arrive_as_their_type():
    got: dict = {}

    @tool
    def take(color: Color, pair: tuple[int, str], tags: set[str], either: int | Color = 0) -> str:
        """Takes."""
        got.update(color=color, pair=pair, tags=tags, either=either)
        return "ok"

    run(take.ainvoke({"color": "blue", "pair": [1, "a"], "tags": ["x", "y"], "either": "red"}))
    assert got == {"color": Color.BLUE, "pair": (1, "a"), "tags": {"x", "y"}, "either": Color.RED}
    run(take.ainvoke({"color": "red", "pair": [2, "b"], "tags": [], "either": 5}))
    assert got["either"] == 5
    with pytest.raises(jsonschema.ValidationError):
        run(take.ainvoke({"color": "green", "pair": [1, "a"], "tags": []}))


def test_only_given_arguments_are_passed_so_the_functions_own_defaults_apply():
    @tool
    def fresh(items: list[str] | None = None) -> str:
        """Fresh."""
        return repr(items)

    assert run(fresh.ainvoke({})) == "None"
    assert run(fresh.ainvoke({"items": ["a"], "unknown": 1})) == "['a']"


def test_the_tool_is_still_callable_like_the_function():
    assert search("x", limit=2) == "x:2:None:None:False"

    @tool
    async def a(q: str) -> str:
        """A."""
        return q

    assert run(a("y")) == "y"
    assert a.__wrapped__.__name__ == "a"


def test_a_plain_function_tool():
    @tool
    def plain(a: int) -> int:
        """Adds one."""
        return a + 1

    assert plain.description == "Adds one."
    assert plain.parameters["properties"] == {"a": {"type": "integer"}}
    assert run(plain.ainvoke({"a": 1})) == 2


def test_a_missing_docstring_gives_an_empty_description():
    @tool
    def bare(a: int) -> int:
        return a

    assert bare.description == ""


# --- pydantic is not a dependency ------------------------------------------------------------

BLOCKED_RUN = """
import runpy, sys

tried = []


class NoPydantic:
    def find_spec(self, name, path=None, target=None):
        if name == "pydantic" or name.startswith("pydantic."):
            tried.append(name)
            raise ImportError("pydantic is blocked in this test")
        return None


sys.meta_path.insert(0, NoPydantic())
import mbse_runtime  # noqa: E402,F401

sys.argv = ["mbse_runtime", "notool_pkg"]
try:
    runpy.run_module("mbse_runtime", run_name="__main__")
except SystemExit as stop:
    assert not stop.code, stop.code
assert not tried and not [m for m in sys.modules if m.split(".")[0] == "pydantic"], tried
print("NO-PYDANTIC-OK", file=sys.stderr)
"""


def test_importing_the_runtime_and_an_offline_run_with_a_tool_never_import_pydantic(tmp_path):
    """A tiny package whose agent calls a `@tool` with a TypedDict parameter runs (user code live, the LLM offline) in a
    Python where importing pydantic fails."""
    import json
    import os
    import subprocess
    import sys

    from ir_support import SRC, agent_step, capability, tiny_model, write_package

    tool_code = '''
        from pathlib import Path
        from typing import TypedDict

        from mbse_runtime.tools import tool


        class Where(TypedDict, total=False):
            city: str


        @tool
        def search(query: str, where: Where, limit: int = 5) -> str:
            """Searches."""
            Path("tool_ran.txt").write_text(f"{query}:{where}:{limit}", encoding="utf-8")
            return "found"
        '''
    model = tiny_model(
        "notool_pkg",
        [agent_step("a1", "Finder", tools=[{"kind": "capability", "id": "cap_search"}], output={"mode": "plain", "key": "text"})],
        [],
        ("text",),
    )
    model["capabilities"] = [capability("cap_search", "tool", "search", description="Searches.")]
    calls = json.dumps([{"name": "search", "args": {"query": "bees", "where": {"city": "Lund"}}}])
    write_package(
        tmp_path,
        "notool_pkg",
        model,
        capabilities={"search": tool_code},
        offline_json={
            "answers": {"a1": [f"!calls {calls} => done"]},
            "agents": {"Finder": "a1"},
            "capabilities": {},
            "servers": {},
            "steps": {},
        },
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("MBSE_")}
    env["PYTHONPATH"] = str(SRC)
    done = subprocess.run(
        [sys.executable, "-c", BLOCKED_RUN],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert done.returncode == 0 and "NO-PYDANTIC-OK" in done.stderr, done.stderr
    assert json.loads(done.stdout)["text"] == "done"
    assert (tmp_path / "tool_ran.txt").read_text(encoding="utf-8") == "bees:{'city': 'Lund'}:5"
