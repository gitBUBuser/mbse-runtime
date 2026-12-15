# Contributing

This project is a work in progress under active development, so expect things to move. Issues and pull requests are
welcome. For a larger change, open an issue first so the design can be agreed before you write the code.

## Setup

Python 3.10 or newer with [`uv`](https://docs.astral.sh/uv/). From the repository root:

```
uv sync
```

This creates `.venv/` and installs the runtime in editable mode along with its optional extras (`llm`, `mcp`, `test`), `pydantic`, `ruff`, and `basedpyright`. `pydantic` is not a dependency of the runtime, but some tests check that tools with pydantic-model parameters still work.

## Checks

Every change keeps these green. CI runs them on Linux and Windows with Python 3.10 to 3.13, offline and without secrets.

```
uv run pytest                  # the whole suite, including the contract cases
uv run ruff check .
uv run ruff format --check .
uv run basedpyright
```

Tests may not be skipped in CI. `uv sync` installs the extras above so that the tests for MCP and pydantic run.

## How the code is organised

Read [`ARCHITECTURE.md`](ARCHITECTURE.md) for how a run works, and [`CONTRACT.md`](CONTRACT.md) for the rules every
change follows: Python 3.10 compatibility, no blocking calls on the event loop, lazy imports of `litellm` and `mcp`,
no module-level state, and the areas of the package.

## Behaviour: the contract suite

[`contracts/`](contracts/README.md) states what a run does as rules, and gives a case for each rule (run by
`tests/test_contracts*.py`). A change of behaviour changes or adds a case and names the rule it follows.
`contracts/README.md` describes how to add a case for a new feature.

## Changing the schemas

`src/mbse_runtime/ir/schema.json` (the IR, `model.json`) and `src/mbse_runtime/protocol/events.schema.json` with
`PROTOCOL.md` (the IDE channel) are contracts with other programs:

- **Additive only.** Add optional fields and new kinds. Do not remove or rename a field or a kind, or change what it
  means. A model that does not use a new feature must produce the same `model.json` as before.
- **The version.** A change to the IR or the protocol bumps the minor version in `src/mbse_runtime/_version.py`
  (0.2 to 0.3). Exported packages ask for one minor series (`mbse-runtime>=X.Y,<X.Y+1`), so they never run on a runtime
  that reads their model differently. A change that would break existing models needs a new `ir_version` (or protocol
  number) instead, and a discussion first.
- **Events.** A new event kind or field goes into both `PROTOCOL.md` and `events.schema.json`. The tests check every
  event they see against the schema (`tests/conftest.py`). A step inside a loop or for_each region adds its place
  (`path`, `round`, `rounds`, `item`) to its events through the scheduler's `_emit`; an event emitted elsewhere for a
  running step adds `context.placed()`.
- **Handlers.** A new node kind gets its schema definition, its handler in `src/mbse_runtime/handlers/`, its contract
  case and its entry in `ir/regions.WRITES` (the keys it may write; a test checks that every kind of the schema has one).

## Style

- Line length is 140, and the lint is `ruff check .`. Every Python file starts with
  `# SPDX-License-Identifier: Apache-2.0`, then `from __future__ import annotations` after the docstring.
- One test file per area (`tests/test_<area>.py`). Async code is tested with plain `asyncio.run(...)` inside sync
  tests.
- Docstrings and comments say what the code does and why. Keep them in plain English.

## License of contributions

The project is licensed under the [Apache License 2.0](LICENSE). By sending a contribution you agree that it is
licensed under Apache-2.0 as well (inbound = outbound, Apache-2.0 section 5). There is no separate CLA or DCO sign-off.
