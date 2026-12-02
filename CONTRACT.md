# mbse_runtime: the build contract

`mbse_runtime` runs activity models described as data (`model.json`). A model editor (the IDE) produces `model.json`,
exports it as a Python package and drives runs over the IDE channel; nothing here depends on how it does that. This
file states the rules every change follows and how the parts meet. [`ARCHITECTURE.md`](ARCHITECTURE.md) walks through
a run; [`CONTRIBUTING.md`](CONTRIBUTING.md) says how to set up, test and send a change.

## Sources of truth
- **The semantics contract** (what a run does): [`contracts/`](contracts/README.md), cases written from the rules and run
  by `tests/test_contracts*.py`; `contracts/README.md` says how to add a case.
- **The IR**: `src/mbse_runtime/ir/schema.json` (the contract with whatever produces `model.json`), `ir/load.py`,
  `handlers/`. The hand-written golden `tests/fixtures/ir/milestone_committer` is what a producer writes for one model.
- **The IDE channel**: `src/mbse_runtime/protocol/PROTOCOL.md` and `protocol/events.schema.json`.
- **The dry run** is this runtime offline: `MBSE_CODE=scripted`, the virtual clock, `offline.py`.

## Rules
1. **The contract first.** Behave as `contracts/` says; a change of behaviour changes a case, with its rule named.
   User-facing stderr lines (`[approval] …`, `[webhook] listening …`, `[Gateway] run 1 started`, the fallback switch
   line, requirement lines) stay byte-identical: tools that drive the runtime compare them.
2. **No LangGraph, no LangChain** import anywhere in the package (`tests/test_shared.py` checks).
3. **Python 3.10.** No 3.11+ features without a fallback: no `asyncio.TaskGroup`, no `ExceptionGroup` / `except*`,
   no `tomllib` (use `tomli` on 3.10), no `typing.Self`. Start modules with `from __future__ import annotations`.
4. **Async and never blocking.** Every network or subprocess wait is awaited. The runtime runs a *sync* step function
   in a worker thread with the context copied, so sync nodes never block the loop.
5. **Lazy heavy imports.** `litellm` and `mcp` are imported on first live use only; offline runs and tests of other
   areas must not load them.
6. **Logging** through `logging.getLogger("mbse_runtime.<area>")`. Never print secrets (approval tokens, API keys).
7. **No module-level state.** Everything a program's runs share belongs to its `Runtime`. Infrastructure is
   handed its runtime (`__init__(self, rt)`, `run_activity(rt, ...)`); only the thin helpers step code calls read
   `context.CURRENT` (through `context.runtime()`). Nothing reads `os.environ` except `RuntimeConfig` (through its
   `environ`), and nothing writes it. Importing a module runs nothing.
8. **Tests:** pytest, one file per area (`tests/test_<area>.py`), plain `asyncio.run(...)` inside sync tests (no
   pytest-asyncio). No skipped tests in CI. `ruff check .` must pass.
9. **Schemas change additively.** `ir/schema.json` and `protocol/events.schema.json` gain fields and kinds; they do not
   lose or rename them within a version (CONTRIBUTING.md).

## The areas
| Modules | What |
|---|---|
| `runtime`, `config`, `program`, `cli` | the container (`Runtime`), `RuntimeConfig`, the `Manifest` and its triggers, the command line |
| `errors`, `context`, `events`, `clock`, `keys`, `toolspec`, `_version`, `__init__` | shared primitives; additive changes only |
| `ide`, `protocol/` (`PROTOCOL.md`, `events.schema.json`) | the IDE channel (hello, commands, a lost connection stops the runtime), the events file, the bounded writer; the protocol and the event schema |
| `ir/`, `handlers/` | loading `model.json`: validation, one handler per node kind, the user-code provider |
| `graph`, `scheduler`, `pipeline`, `failures`, `compose` | descriptions, token flow, the step pipeline, reducers, scoped state, retry / handlers, try regions, `call`, `map` and teams, step limit, node events |
| `debug`, `offline`, `warm` | breakpoints and stepping, the dry run's answers, the warm process |
| `approvals/` (broker, channels, console, tokens, audit), `webhooks`, `settings`, `hooks`, `logs` | the approval broker and channels, the HTTP server, `mbse.toml`, `<pkg>/hooks.py`, logging setup |
| `runner`, `store` | `ActivityRunner`, `every`, `after`, `on_event`, `supervise`, what ⚡ Fire does (`fire_*`), run events; the state store |
| `llm/`, `tools` | `LLMClient` + LiteLLM / Echo / Fake clients, the agent helpers, the tool loop and tool gate, structured output, fallbacks, usage and budgets, the `@tool` decorator |
| `mcp`, `fastmcp` | MCP client sessions (one per server per run), `load_mcp_tools`, `mcp_read_resource`, `mcp_get_prompt`, `mcp_call_tool`, offline stubs; helpers for generated FastMCP servers |

## How the parts meet
- **The runtime** (`runtime.Runtime`): one per program. It owns `config` (`RuntimeConfig`), `settings`, `events`
  (`EventBus`), `hooks`, `clock`, `llm` (`LlmLayer`: tables, client, budget), `approvals` (`ApprovalBroker`),
  `webhooks` (`WebhookServer`), `mcp` (`McpManager`), `signals` (`SignalBus`), `requirements`, the `runners`, the
  live `fire` table and `stopped_runs`. `run_program(manifest)` activates it and runs `program.run`; `load(manifest)`
  hands over the tables without running anything.
- **The package** holds its program as `model.json`. `cli.main("<package>")` loads it (`ir.load.load`: validate against
  `ir/schema.json`, compile through `handlers/` into a `program.Manifest` of activities, triggers, LLM and MCP tables
  and the hooks file), parses the command line into a `RuntimeConfig` and runs it. Tests and embeddings may pass a
  `Manifest` built in code.
- **Runs and nodes** (`context`): the scheduler sets `RUN` (a `RunInfo` with the run path and the top-level run's
  `RunResources`) and `NODE` (a `NodeInfo` per attempt). A top-level `run_activity` creates the resources and closes
  them at the end, failed runs too; `call` / `map` create child `RunInfo`s that share them. Anything per run (MCP
  sessions, tool listings, budget counters) lives in `RunResources.values` and registers a closer.
- **Helper updates** (`NodeInfo.extra`): helpers add updates on the node's behalf (the tool gate's "allow always"
  memory); the scheduler merges `{**update, **extra}` through the reducers when the node returns.
- **Run path** format: see `context.RunInfo`. Approval requests are keyed by `(path, node id, call number)`.
- **Events** (`rt.events.emit`): `{type, seq, run_path, ...}`, protocol 1. Every kind and field is in
  `protocol/PROTOCOL.md` and `protocol/events.schema.json`: a new kind or field goes into both, and the tests check every
  event against the schema (`tests/conftest.py`, `tests/test_protocol.py`). The IDE reads them over the channel;
  `--events PATH` writes them to a file. Nested runs and team workers emit them too, under their run path.
- **Stopping** (`rt.stop(reason)`): the IDE's `stop`, a lost IDE connection and the terminal's signals cancel the
  program's root task; `stopped {reason}` is the last event and `run_program` raises `errors.Stopped`.
- **The scheduler entry point** `scheduler.run_activity(rt, activity, state, *, entry, path, info)`: the
  runner's only way to run an activity.
- **Budget stops**: `errors.BudgetExceeded` (the process budget `MBSE_MAX_LLM_CALLS`) ends the program: "Stopped: ...",
  exit 3. Its subclass `RunBudgetExceeded` (`llm_calls_per_run`, `tokens_per_run`, `cost_per_run`) ends only the run:
  `ActivityRunner.run` catches it, prints `[<name>] run <n> stopped: <message>`, emits `run_finished` with the kept state
  and an `error` field, calls `on_run_end` with the error, counts the run for `MBSE_MAX_RUNS` and takes the next firing.
  `rt.stopped_runs` lists the stopped runs: `cli.run` prints the results as usual and then exits 3. `run_activity`
  without a runner lets the exception propagate.
- **Approvals** (`rt.approvals`; the step helpers `approvals.ask / answer / answer_node / pending`): the «approval»
  step and the tool gate ask; the IDE's `answer` command and the webhook route answer, with the token for the route.
  A request carries `calls`: the model ids of the call and team steps the asking run was started from, outermost first
  (`RunInfo.calls`, set by `compose.call` / `map_items`). The IDE channel's `waiting` event names them (`calls`), and
  `approval_settled` / `approval_rejected` report every settlement, from any channel, by request id.
- **Webhooks** (`rt.webhooks.register / paths / serve`): the program registers trigger paths and serves. A runtime built
  in code binds port 0 unless one is configured; `python -m <pkg>` uses 8765. `rt.webhooks.address` is the bound one.
- **Tools** (`toolspec.ToolSpec`): `@tool` functions, MCP tools and activity-tools all become `ToolSpec`s.
- **Settings** (`rt.settings.setting / table / lookup / overrides / reload`) and **hooks** (`rt.hooks.load_file / get
  / call`): read and called by every area through its runtime. Precedence: the command line, the environment
  (`RuntimeConfig.environ`), mbse.toml, the model. `Runtime.read_settings()` reads every lazily read setting before
  the first run, so the `overrides` lines (and event) name the models, budgets, limits and approval settings in force
  before `run_started`.
- **Time** (`rt.clock.sleep / scaled`; the step helpers `clock.sleep / scaled`): every model wait is scaled by the
  runtime's time scale (MBSE_TIME_SCALE).
