# SPDX-License-Identifier: Apache-2.0
"""The JSON Schema `@tool` reads from a signature (without pydantic). The pinned schemas are what
pydantic's `create_model(...).model_json_schema()` gave before (inlined `$ref`s, no `title`s, keys in the same order),
except where it had no answer: an annotation it could not write (`Opaque`) crashed the decorator, and is no constraint
now; `bytes` (pydantic: `{"type": "string", "format": "binary"}`) is no constraint too, as a JSON string never arrives as
bytes and the runtime does not coerce."""

from __future__ import annotations

import enum
import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypedDict

import pytest
from pydantic import BaseModel

from mbse_runtime.tools import tool


class Ticket(BaseModel):
    id: int
    title: str = ""


class Inner(BaseModel):
    n: int


class Outer(BaseModel):
    inner: Inner
    many: list[Inner] = []


class Address(TypedDict, total=False):
    street: str
    zip: int


class Point(TypedDict):
    x: float
    y: float


class Person(TypedDict):
    name: str
    home: Address
    tags: list[str]


class Doc(TypedDict, total=False):
    """<<dataType>> Doc"""

    text: str


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


class Shade(enum.Enum):
    """Shades."""

    DARK = "dark"


class Level(enum.IntEnum):
    LOW = 1
    HIGH = 2


class Opaque:
    pass


_EMPTY_TICKETS: list[Ticket] = []
_EMPTY_META: dict[Any, Any] = {}
_EMPTY_INTS: set[int] = set()
_EMPTY_DICTS: list[dict[str, Any]] = []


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

    Args:
        query: what to look for
        limit: the most results,
            as a number
        tags: filter tags
        flag (bool): a switch
    """
    return ""


@tool
def scalars(a: str, b: int, c: float, d: bool, e: None = None, f: Any = None, g=3, h=None) -> str:
    """S."""
    return ""


@tool
def collections(
    a: list,
    b: list[int],
    c: dict[str, int],
    d: dict[str, Any],
    e: list[list[str]],
    f: tuple[int, str],
    g: tuple[int, ...],
    h: tuple[str, ...] = (),
) -> str:
    """C."""
    return ""


@tool
def unions(
    a: int | None,
    b: str | None = None,
    c: int | str = 1,
    d: int | str | None = None,
    e: Literal["x", "y"] = "x",
    f: Literal[1, 2, 3] = 1,
    g: Literal["a"] | None = None,
    h: list[int] | None = None,
) -> str:
    """U."""
    return ""


@tool
def typed(addr: Address, pt: Point, addrs: list[Address] = [], maybe: Address | None = None) -> str:  # noqa: B006
    """T."""
    return ""


@tool
def models(o: Outer, t: Ticket | None = None) -> str:
    """M."""
    return ""


@tool
def odd(c: Color = Color.RED, y: bytes = b"") -> str:
    """O."""
    return ""


@tool
def opaque(x: Opaque, y: int = 1) -> str:
    """Opaque."""
    return ""


@tool
def more(
    a: Literal[1, "a"],
    b: Literal[True],
    c: tuple,
    d: Any | None = None,
    e: Level = Level.LOW,
    f: Person | None = None,
    g: Sequence[str] = (),
    h: Mapping[str, int] = {},
    i: set[int] = _EMPTY_INTS,
    j: float = 2,
    k: list[dict[str, Any]] = _EMPTY_DICTS,
) -> str:
    """More."""
    return ""


@tool
def documented(d: Doc, s: Shade, ds: list[Doc] = [], e: tuple[()] = ()) -> str:  # noqa: B006
    """D."""
    return ""


@tool
def noargs() -> str:
    """N."""
    return ""


TICKET = {"properties": {"id": {"type": "integer"}, "title": {"default": "", "type": "string"}}, "required": ["id"], "type": "object"}
ADDRESS = {"properties": {"street": {"type": "string"}, "zip": {"type": "integer"}}, "type": "object"}
INNER = {"properties": {"n": {"type": "integer"}}, "required": ["n"], "type": "object"}
DOC = {"description": "<<dataType>> Doc", "properties": {"text": {"type": "string"}}, "type": "object"}

PINNED = {
    "search": {
        "properties": {
            "query": {"type": "string", "description": "what to look for"},
            "limit": {"default": 5, "type": "integer", "description": "the most results, as a number"},
            "tags": {
                "anyOf": [{"items": {"type": "string"}, "type": "array"}, {"type": "null"}],
                "default": None,
                "description": "filter tags",
            },
            "ticket": {"anyOf": [TICKET, {"type": "null"}], "default": None},
            "tickets": {"default": [], "items": TICKET, "type": "array"},
            "flag": {"default": False, "type": "boolean", "description": "a switch"},
            "ratio": {"default": 1.5, "type": "number"},
            "meta": {"additionalProperties": True, "default": {}, "type": "object"},
        },
        "required": ["query"],
        "type": "object",
    },
    "scalars": {
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "integer"},
            "c": {"type": "number"},
            "d": {"type": "boolean"},
            "e": {"default": None, "type": "null"},
            "f": {"default": None},
            "g": {"default": 3},
            "h": {"default": None},
        },
        "required": ["a", "b", "c", "d"],
        "type": "object",
    },
    "collections": {
        "properties": {
            "a": {"items": {}, "type": "array"},
            "b": {"items": {"type": "integer"}, "type": "array"},
            "c": {"additionalProperties": {"type": "integer"}, "type": "object"},
            "d": {"additionalProperties": True, "type": "object"},
            "e": {"items": {"items": {"type": "string"}, "type": "array"}, "type": "array"},
            "f": {"maxItems": 2, "minItems": 2, "prefixItems": [{"type": "integer"}, {"type": "string"}], "type": "array"},
            "g": {"items": {"type": "integer"}, "type": "array"},
            "h": {"default": [], "items": {"type": "string"}, "type": "array"},
        },
        "required": ["a", "b", "c", "d", "e", "f", "g"],
        "type": "object",
    },
    "unions": {
        "properties": {
            "a": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "b": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
            "c": {"anyOf": [{"type": "integer"}, {"type": "string"}], "default": 1},
            "d": {"anyOf": [{"type": "integer"}, {"type": "string"}, {"type": "null"}], "default": None},
            "e": {"default": "x", "enum": ["x", "y"], "type": "string"},
            "f": {"default": 1, "enum": [1, 2, 3], "type": "integer"},
            "g": {"anyOf": [{"const": "a", "type": "string"}, {"type": "null"}], "default": None},
            "h": {"anyOf": [{"items": {"type": "integer"}, "type": "array"}, {"type": "null"}], "default": None},
        },
        "required": ["a"],
        "type": "object",
    },
    "typed": {
        "properties": {
            "addr": ADDRESS,
            "pt": {"properties": {"x": {"type": "number"}, "y": {"type": "number"}}, "required": ["x", "y"], "type": "object"},
            "addrs": {"default": [], "items": ADDRESS, "type": "array"},
            "maybe": {"anyOf": [ADDRESS, {"type": "null"}], "default": None},
        },
        "required": ["addr", "pt"],
        "type": "object",
    },
    "models": {
        "properties": {
            "o": {
                "properties": {"inner": INNER, "many": {"default": [], "items": INNER, "type": "array"}},
                "required": ["inner"],
                "type": "object",
            },
            "t": {"anyOf": [TICKET, {"type": "null"}], "default": None},
        },
        "required": ["o"],
        "type": "object",
    },
    "odd": {"properties": {"c": {"enum": ["red", "blue"], "type": "string", "default": "red"}, "y": {}}, "type": "object"},
    "opaque": {"properties": {"x": {}, "y": {"default": 1, "type": "integer"}}, "required": ["x"], "type": "object"},
    "more": {
        "properties": {
            "a": {"enum": [1, "a"]},
            "b": {"const": True, "type": "boolean"},
            "c": {"items": {}, "type": "array"},
            "d": {"anyOf": [{}, {"type": "null"}], "default": None},
            "e": {"enum": [1, 2], "type": "integer", "default": 1},
            "f": {
                "anyOf": [
                    {
                        "properties": {"name": {"type": "string"}, "home": ADDRESS, "tags": {"items": {"type": "string"}, "type": "array"}},
                        "required": ["name", "home", "tags"],
                        "type": "object",
                    },
                    {"type": "null"},
                ],
                "default": None,
            },
            "g": {"default": [], "items": {"type": "string"}, "type": "array"},
            "h": {"additionalProperties": {"type": "integer"}, "default": {}, "type": "object"},
            "i": {"default": [], "items": {"type": "integer"}, "type": "array", "uniqueItems": True},
            "j": {"default": 2, "type": "number"},
            "k": {"default": [], "items": {"additionalProperties": True, "type": "object"}, "type": "array"},
        },
        "required": ["a", "b", "c"],
        "type": "object",
    },
    "documented": {
        "properties": {
            "d": DOC,
            "s": {"description": "Shades.", "enum": ["dark"], "type": "string"},
            "ds": {"default": [], "items": DOC, "type": "array"},
            "e": {"default": [], "maxItems": 0, "minItems": 0, "type": "array"},
        },
        "required": ["d", "s"],
        "type": "object",
    },
    "noargs": {"properties": {}, "type": "object"},
}


TOOLS = [search, scalars, collections, unions, typed, models, odd, opaque, more, documented, noargs]


@pytest.mark.parametrize("spec", TOOLS, ids=lambda spec: spec.name)
def test_the_schema_of_a_signature_is_pinned_key_order_included(spec):
    assert json.dumps(spec.parameters) == json.dumps(PINNED[spec.name])


class Node(TypedDict):
    name: str
    children: list[Node]


class Tree(BaseModel):
    name: str
    children: list[Tree] = []


def test_a_recursive_typed_dict_or_model_is_no_constraint_inside_itself():
    @tool
    def walk(node: Node, tree: Tree) -> str:
        """W."""
        return ""

    properties = walk.parameters["properties"]
    assert properties["node"]["properties"]["children"] == {"items": {}, "type": "array"}
    assert properties["tree"]["properties"]["children"] == {"default": [], "items": {}, "type": "array"}


def test_an_annotation_that_cannot_be_resolved_is_no_constraint():
    def later(x: NotDefinedAnywhere, y: int = 2) -> str:  # noqa: F821
        """L."""
        return ""

    assert tool(later).parameters == {"properties": {"x": {}, "y": {"default": 2, "type": "integer"}}, "required": ["x"], "type": "object"}
