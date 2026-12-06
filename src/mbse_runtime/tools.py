# SPDX-License-Identifier: Apache-2.0
"""The `@tool` decorator: a Python function becomes a `ToolSpec` an agent can call.

    @tool
    def search(query: str, limit: int = 5) -> str:
        '''Searches the index.

        Args:
            query: what to look for
            limit: the most results
        '''

The JSON Schema of the arguments comes from the signature's type hints, read here without pydantic: `str`, `int`,
`float`, `bool`, `None`, `Any` (no constraint), `list[T]` / `Sequence[T]`, `tuple[...]`, `set[T]`, `dict[str, T]` /
`Mapping`, `X | None` / `Optional` / `Union`, `Literal[...]`, `Enum`s, `TypedDict`s (the package's `types.py`), defaults
(a parameter without one is required) and the Google-style `Args:` section of the docstring, whose texts become the
parameters' descriptions. A class with `model_json_schema()` (a pydantic model, when the user installed pydantic) gives its
own schema; any other annotation is no constraint. `$ref`s are inlined and `title`s dropped, as the OpenAI tool format
has it. The tool's description is the docstring without its `Args:` section.

The model's arguments are checked against that schema with `jsonschema` (`toolspec.check_arguments`, as an activity
called as a tool is; no coercion: `"5"` for an `int` is an error the model reads back). Only the given arguments are
passed, so the function's own defaults fill the rest; an argument the schema does not name is dropped. A pydantic model,
an `Enum`, a `tuple` or a `set` arrives as its class (`model_validate`, duck-typed). Both sync and async functions work
(a sync one runs in a worker thread, so it never blocks the event loop). The result is a `ToolSpec` that can still be
called like the function.
"""

from __future__ import annotations

import collections.abc
import enum
import inspect
import logging
import re
import sys
import types
import typing
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Union

from mbse_runtime import context
from mbse_runtime.toolspec import ToolSpec, check_arguments

log = logging.getLogger("mbse_runtime.tools")

_SECTIONS = ("args", "arguments", "parameters", "params", "returns", "return", "raises", "yields", "example", "examples", "note", "notes")
_HEADER = re.compile(r"^(\w+):\s*$")


_ARGS = ("args", "arguments", "parameters", "params")


def _split_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """The docstring's text without its Args section, and the Args section's `name: description` entries."""
    text: list[str] = []
    descriptions: dict[str, str] = {}
    section = ""
    current = ""
    entry_indent = -1
    for line in inspect.cleandoc(doc).splitlines():
        header = _HEADER.match(line) if not line.startswith((" ", chr(9))) else None
        if header and header.group(1).lower() in _SECTIONS:
            section = header.group(1).lower()
            current, entry_indent = "", -1
            if section not in _ARGS:
                text.append(line)
        elif section in _ARGS:
            indent = len(line) - len(line.lstrip())
            entry = re.match(r"^\s+\*{0,2}(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$", line)
            if entry and (entry_indent < 0 or indent <= entry_indent):
                entry_indent = indent
                current = entry.group(1)
                descriptions[current] = entry.group(2).strip()
            elif line.strip() and current:
                descriptions[current] = (descriptions[current] + " " + line.strip()).strip()
        else:
            text.append(line)
    return chr(10).join(text).strip(), descriptions


def _inline(schema: Any, defs: dict[str, Any], expanding: tuple[str, ...] = ()) -> Any:
    """Resolves `$ref`s into the schema and drops `title` keys, as the OpenAI tool format has it (a `$ref` met again
    inside its own expansion, a recursive type, becomes no constraint)."""
    if isinstance(schema, dict):
        if "$ref" in schema:
            name = schema["$ref"].rsplit("/", 1)[-1]
            rest = {k: v for k, v in schema.items() if k != "$ref"}
            if name in expanding:
                return _inline(rest, defs, expanding)
            return _inline({**defs.get(name, {}), **rest}, defs, (*expanding, name))
        return {key: _inline(value, defs, expanding) for key, value in schema.items() if key != "title" or not isinstance(value, str)}
    if isinstance(schema, list):
        return [_inline(item, defs, expanding) for item in schema]
    return schema


# --- the JSON Schema of a type hint ----------------------------------------------------------------------------------

_SCALARS: dict[Any, str] = {str: "string", bool: "boolean", int: "integer", float: "number", type(None): "null", None: "null"}
_UNIONS: tuple[Any, ...] = (Union, getattr(types, "UnionType", Union))
_LISTS = (list, collections.abc.Sequence, collections.abc.MutableSequence, collections.abc.Iterable, collections.abc.Collection)
_SETS = (set, frozenset, collections.abc.Set, collections.abc.MutableSet)
_DICTS = (dict, collections.abc.Mapping, collections.abc.MutableMapping)


def _json_type(value: Any) -> str:
    """The JSON type of a literal value ("" for one JSON has no type for)."""
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "null" if value is None else ""


def _described(schema: dict[str, Any], cls: Any) -> dict[str, Any]:
    """A named type's schema with its own docstring as `description` (as pydantic wrote it), keys in order."""
    doc = cls.__dict__.get("__doc__")
    if isinstance(doc, str) and inspect.cleandoc(doc) and inspect.cleandoc(doc) != "An enumeration.":
        schema = {**schema, "description": inspect.cleandoc(doc)}
    return dict(sorted(schema.items()))


def _is_model(annotation: Any) -> bool:
    """A class with `model_json_schema()` and `model_validate()`: a pydantic model, recognised without importing pydantic."""
    return (
        inspect.isclass(annotation)
        and callable(getattr(annotation, "model_json_schema", None))
        and callable(getattr(annotation, "model_validate", None))
    )


def _model_schema(annotation: Any) -> dict[str, Any]:
    """A model's own schema, its `$ref`s inlined and its titles dropped."""
    try:
        raw = annotation.model_json_schema()
    except (TypeError, ValueError, AttributeError, RuntimeError):  # a model whose schema cannot be made: no constraint
        return {}
    if not isinstance(raw, dict):
        return {}
    return _inline({k: v for k, v in raw.items() if k != "$defs"}, raw.get("$defs", {}))


def _typed_dict_hints(cls: Any) -> dict[str, Any]:
    try:
        return typing.get_type_hints(cls)
    except (
        NameError,
        TypeError,
        AttributeError,
        SyntaxError,
        ValueError,
    ):  # a field annotation that cannot be resolved here: that field is any value
        return {name: Any for name in getattr(cls, "__annotations__", {})}


def _is_enum(annotation: Any) -> bool:
    return inspect.isclass(annotation) and issubclass(annotation, enum.Enum)


def _named(annotation: Any) -> bool:
    """A type pydantic wrote as a `$ref` (a model, a TypedDict, an Enum): a default goes after its schema's keys."""
    return _is_model(annotation) or typing.is_typeddict(annotation) or _is_enum(annotation)


def _fixed_tuple(args: tuple[Any, ...]) -> bool:
    """`tuple[int, str]` (one item type per place), not `tuple[int, ...]` or a bare `tuple`."""
    return bool(args) and not (len(args) == 2 and args[1] is Ellipsis)


def _uniform_json_type(values: Sequence[Any]) -> str | None:
    kinds = {_json_type(value) for value in values}
    if len(kinds) == 1 and "" not in kinds:
        return kinds.pop()
    return None


def _typed_dict_schema(annotation: Any, seen: tuple[Any, ...]) -> dict[str, Any]:
    hints = _typed_dict_hints(annotation)
    required = getattr(annotation, "__required_keys__", frozenset())
    schema: dict[str, Any] = {
        "properties": {name: schema_of(hint, (*seen, annotation)) for name, hint in hints.items()},
        "type": "object",
    }
    if any(name in required for name in hints):
        schema["required"] = [name for name in hints if name in required]
    return _described(schema, annotation)


def _enum_schema(annotation: Any) -> dict[str, Any]:
    values = [member.value for member in annotation]
    enum_schema: dict[str, Any] = {"enum": values}
    if uniform := _uniform_json_type(values):
        enum_schema["type"] = uniform
    return _described(enum_schema, annotation)


def _literal_schema(args: tuple[Any, ...]) -> dict[str, Any]:
    literal: dict[str, Any] = {"const": args[0]} if len(args) == 1 else {"enum": list(args)}
    if uniform := _uniform_json_type(args):
        literal["type"] = uniform
    return dict(sorted(literal.items()))


def _tuple_schema(annotation: Any, origin: Any, args: tuple[Any, ...], seen: tuple[Any, ...]) -> dict[str, Any]:
    if args == ((),):  # `tuple[()]` before Python 3.11
        args = ()
    if _fixed_tuple(args) or (origin is tuple and not args and annotation is not tuple):  # `tuple[int, str]`, `tuple[()]`
        places = {"prefixItems": [schema_of(a, seen) for a in args]} if args else {}
        return {"maxItems": len(args), "minItems": len(args), **places, "type": "array"}
    return {"items": schema_of(args[0] if args else Any, seen), "type": "array"}


def _container_schema(annotation: Any, origin: Any, args: tuple[Any, ...], seen: tuple[Any, ...]) -> dict[str, Any]:
    container = origin or annotation
    if container is tuple:
        return _tuple_schema(annotation, origin, args, seen)
    if container in _LISTS:
        return {"items": schema_of(args[0] if args else Any, seen), "type": "array"}
    if container in _SETS:
        return {"items": schema_of(args[0] if args else Any, seen), "type": "array", "uniqueItems": True}
    if container in _DICTS:
        value = args[1] if len(args) == 2 else Any
        return {"additionalProperties": True if value is Any else schema_of(value, seen), "type": "object"}
    return {}


def schema_of(annotation: Any, seen: tuple[Any, ...] = ()) -> dict[str, Any]:
    """The JSON Schema of a type hint; an annotation it does not know is no constraint (`{}`), never an error."""
    try:
        if annotation in seen:  # a TypedDict inside itself
            return {}
        if annotation in _SCALARS:
            return {"type": _SCALARS[annotation]}
    except TypeError:  # an unhashable annotation
        return {}
    if _is_model(annotation):
        return _model_schema(annotation)
    if typing.is_typeddict(annotation):
        return _typed_dict_schema(annotation, seen)
    if _is_enum(annotation):
        return _enum_schema(annotation)
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in _UNIONS:
        return {"anyOf": [schema_of(arg, seen) for arg in args]}
    if origin is Literal:
        return _literal_schema(args)
    return _container_schema(annotation, origin, args, seen)


def _jsonable(value: Any) -> tuple[bool, Any]:
    """A default as the schema can carry it (an Enum as its value, a tuple or set as a list); (False, None): not JSON."""
    if isinstance(value, enum.Enum):
        return _jsonable(value.value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return True, value
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_jsonable(item) for item in value]
        return all(ok for ok, _ in items), [item for _, item in items]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        entries = {key: _jsonable(item) for key, item in value.items()}
        return all(ok for ok, _ in entries.values()), {key: item for key, (_, item) in entries.items()}
    model_dump = getattr(value, "model_dump", None)
    if _is_model(type(value)) and callable(model_dump):
        try:
            return _jsonable(model_dump(mode="json"))
        except (TypeError, ValueError, AttributeError, RuntimeError):
            return False, None
    return False, None


# --- the arguments as the function's types ---------------------------------------------------------------------------


def _as_declared(annotation: Any, value: Any) -> Any:
    """A checked argument as its annotation declares it: a pydantic model (`model_validate`, duck-typed), an Enum, a tuple
    or a set, also inside lists, dicts and unions. Anything else stays the JSON value as it came (no coercion)."""
    if value is None:
        return None
    if _is_model(annotation):
        return value if isinstance(value, annotation) else annotation.model_validate(value)
    if _is_enum(annotation):
        return annotation(value)
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in _UNIONS:
        options = [arg for arg in args if arg is not type(None)]
        for option in options:  # the option the value is one of (the schema accepted one of them)
            if len(options) == 1 or _accepts(option, value):
                try:
                    return _as_declared(option, value)
                except (TypeError, ValueError, KeyError, AttributeError) as error:
                    log.debug("union option %r rejected value: %s", option, error)
                    continue
        return value
    container = origin or annotation
    if isinstance(value, list):
        if container is tuple:
            if _fixed_tuple(args) and args != ((),):
                return tuple(_as_declared(arg, item) for arg, item in zip(args, value, strict=False))
            return tuple(_as_declared(args[0], item) for item in value) if args else tuple(value)
        if container in _SETS:
            items = [_as_declared(args[0], item) for item in value] if args else value
            return frozenset(items) if container is frozenset else set(items)
        if container in _LISTS and args:
            return [_as_declared(args[0], item) for item in value]
    if isinstance(value, dict) and container in _DICTS and len(args) == 2:
        return {key: _as_declared(args[1], item) for key, item in value.items()}
    return value


def _accepts(option: Any, value: Any) -> bool:
    """Whether a JSON value is one of a union's option: the option's schema accepts it."""
    import jsonschema

    try:
        return bool(jsonschema.Draft202012Validator(schema_of(option)).is_valid(value))
    except (jsonschema.SchemaError, jsonschema.ValidationError, TypeError, ValueError):
        return False


# --- the tool --------------------------------------------------------------------------------------------------------


@dataclass
class FunctionTool(ToolSpec):
    """A `ToolSpec` made from a function; calling it calls the function."""

    func: Callable[..., Any] | None = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.func is None:
            raise RuntimeError(f"tool {self.name!r} has no bound function")
        return self.func(*args, **kwargs)

    @property
    def __wrapped__(self) -> Callable[..., Any]:
        if self.func is None:
            raise RuntimeError(f"tool {self.name!r} has no bound function")
        return self.func


def _hints(func: Callable[..., Any]) -> dict[str, Any]:
    try:
        if sys.version_info < (3, 11) and inspect.isfunction(func):
            # Python 3.10's get_type_hints turns `x: T = None` into Optional[T] (3.11 dropped that), which would change the
            # schema: read the annotations of a stand-in without defaults.
            return typing.get_type_hints(types.SimpleNamespace(__annotations__=func.__annotations__, __globals__=func.__globals__))
        return typing.get_type_hints(func)
    except (
        NameError,
        TypeError,
        AttributeError,
        SyntaxError,
        ValueError,
    ):  # an annotation that cannot be resolved here: that parameter is any value
        hints: dict[str, Any] = {}
        for name, parameter in inspect.signature(func).parameters.items():
            annotation = parameter.annotation
            if isinstance(annotation, str):
                try:
                    resolved = typing.get_type_hints(
                        types.SimpleNamespace(__annotations__={name: annotation}, __globals__=getattr(func, "__globals__", {}))
                    )
                    annotation = resolved.get(name, Any)
                except (NameError, TypeError, AttributeError, SyntaxError, ValueError):
                    annotation = Any
            if annotation is not inspect.Parameter.empty:
                hints[name] = annotation
        return hints


def parameters_of(
    func: Callable[..., Any], descriptions: dict[str, str] | None = None, hints: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The JSON Schema object of a function's parameters (`*args` / `**kwargs` are left out), with `descriptions`."""
    hints = _hints(func) if hints is None else hints
    properties: dict[str, Any] = {}
    required: list[str] = []
    for parameter_name, parameter in inspect.signature(func).parameters.items():
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        annotation = hints.get(parameter_name, Any)
        prop = schema_of(annotation)
        if parameter.default is inspect.Parameter.empty:
            required.append(parameter_name)
        else:
            ok, default = _jsonable(parameter.default)
            if ok:  # a default JSON cannot carry stays the function's own
                prop = {**prop, "default": default} if _named(annotation) else dict(sorted({**prop, "default": default}.items()))
        if descriptions and (desc := descriptions.get(parameter_name)):
            prop = {**prop, "description": desc}
        properties[parameter_name] = prop
    return {"properties": properties, **({"required": required} if required else {}), "type": "object"}


def build(func: Callable[..., Any], name: str | None = None, description: str | None = None) -> FunctionTool:
    """The tool of a function (what `@tool` does)."""
    doc_text, param_docs = _split_docstring(func.__doc__ or "")
    hints = _hints(func)
    parameters = parameters_of(func, param_docs, hints)
    names = list(parameters["properties"])
    tool_name = name or func.__name__
    tool_description = description if description is not None else doc_text

    async def run(args: dict[str, Any]) -> Any:
        given = check_arguments(args, parameters)
        kwargs = {key: _as_declared(hints.get(key, Any), given[key]) for key in names if key in given}
        return await context.call_fn(func, **kwargs)

    return FunctionTool(tool_name, tool_description, parameters, run, func=func)


def tool(*args: Any, name: str | None = None, description: str | None = None) -> Any:
    """`@tool`, `@tool("name")` or `@tool(name=..., description=...)`."""
    if len(args) == 1 and callable(args[0]):
        return build(args[0], name, description)
    if len(args) == 1 and isinstance(args[0], str):
        name = args[0]
    elif args:
        raise TypeError("tool() takes a function, or a name")

    def decorate(func: Callable[..., Any]) -> FunctionTool:
        return build(func, name, description)

    return decorate
