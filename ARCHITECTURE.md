# How mbse_runtime works

## The 30-Second Overview

A model editor (the IDE) exports a model as a Python package, and `mbse_runtime` runs it. The package holds the model as data,
`model.json` (`ir/schema.json` is its contract). `ir/load.py` validates it and compiles it into a `Manifest`: each
activity (an `Activity` holding `Node`s, edges, routes and a key table), with each step's function built by the handler
of its kind (`handlers/`), how each one starts (a run at startup, the triggers), the model's LLM tables, the MCP servers
and the hooks file. One `Runtime` owns everything the program's runs share. It runs one activity run per trigger firing and
keeps each activity's state in memory between runs. At the end it prints the final states as JSON on stdout. Along
the way it writes human-readable lines to stderr. Its events go to the IDE over the IDE channel (a loopback
socket, `ide.py`) in a live run, and to a file with `--events PATH`. The protocol and the event schema are
`protocol/PROTOCOL.md` and `protocol/events.schema.json` inside the package.

The runtime owns its semantics (the token flow, `contracts/`). The IDE's dry run is this runtime offline
(`offline.py`, `warm.py`, `debug.py`, the virtual clock in `clock.py`, user code scripted by `ir/code.py`): there is no
second engine to agree with.

## Execution Flow (Start to Finish)

```
python -m <pkg> [activity]
  __main__ --> cli.main("<pkg>")          ir.load.load: model.json -> validate -> handlers -> Manifest
  |                                        command line -> RuntimeConfig; Runtime(config)
  |            cli.run                     logs.setup, preload LiteLLM (live, with agents), asyncio.run
  |
  Runtime.run_program(manifest)           activate (context.CURRENT); one root task inside ide.attached
  |   (the IDE channel: connect, hello; the events file); program.run:
  |   prepare: llm.configure(LLM tables), mcp.configure, hooks.load_file
  |   one ActivityRunner per activity, triggers wired, webhook server task, supervise(runner, [jobs])
  |
  trigger fires:  every / after (timer)   on_event <- queue <- POST /path | send_signal | IDE "fire"
  |
  ActivityRunner.run(payload)     lock, MBSE_MAX_RUNS, per-run keys, payload -> runner.state
  |
  scheduler.run_activity -> _Run.go       the token loop (_Run._loop: wait for the first step task to finish)
  |   a token reaches a step --> _task(token, node) --> pipeline.run_step(LAYERS)
  |       step limit, debug gate, hooks, retry, work: fn(deep copy of the token's state) -> update
  |       commit (a record of the writes), route(token state) -> targets
  |       failure: retry -> Catch clause -> handler target | raise out of the run
  |       (inside fn: call / run_team / approvals.ask / call_llm* / mcp_*)
  |   control nodes (fork, join, merge, finals) are passed by the scheduler itself
  |   until no step runs and no token can move
  |
  final state -> runner.state, run_finished event, next firing ...
  |
  every runner done (MBSE_MAX_RUNS) -> cli.run prints the JSON states -> exit code
```

**1. Startup.** The package's `__main__.py` hands the package name to `cli.main`, which calls `ir.load.load`: it reads
`model.json`, checks it against `ir/schema.json` (`IrError` lists every problem; exit 1), builds each step through
the loader's handler registry (`handlers.HandlerRegistry`, kind -> builder; one per `Runtime`: `Runtime.handlers`, passed as
`ir.load.load(..., handlers=rt.handlers)`; a load without one gets a fresh registry of the built-in kinds) and returns the `Manifest`. With `--code scripted` (the dry run) user code is never imported.
Importing the package runs nothing. `cli.parse` turns the command line into a `RuntimeConfig`: the activity, `--model`,
`--max-llm-calls`, `--config`, a snapshot of the environment, the package's folder (its mbse.toml) and the webhook port
8765. Nothing is written back to `os.environ`. `cli.run` sets up logging, imports LiteLLM before the event loop starts
if this is a live run with agents (see Gotchas), and calls `asyncio.run(rt.run_program(manifest))`. `run_program` makes
the runtime current (`context.CURRENT`, which every task started inside inherits) and runs `program.run`, which first
hands the runtime the model's LLM tables (`rt.llm.configure`), the MCP servers (`rt.mcp.configure`, merging in
`mbse.toml`'s `[mcp.servers.<key>]`) and the hooks file (`rt.hooks.load_file`, a module of this runtime's own).

**2. Wiring the triggers** (`program.run`). One `ActivityRunner(rt, ...)` per activity. For each selected activity
(`RuntimeConfig.selected_activity`) it builds the jobs: its start run (`ActivityPlan.start`), `every` / `after` for a
time trigger, and `on_event` on a queue for an event trigger: a webhook path registered with `rt.webhooks`, a signal
from `rt.signals`, a file watcher, or a resource subscription or poll. With any webhook path registered it serves
`rt.webhooks` as a task, and it `supervise`s each activity's jobs. With the IDE attached (`--ide`) it also fills
`rt.fire` (node id -> `fire` command handlers). The client's commands arrive on the channel's reader task, on the loop, and
`ide.command` runs each one (`fire`, `answer`, `resume`, `stop`). An activity that is only called by other
activities gets a runner but no jobs. A plain program (`Manifest.plain`: one activity, no triggers or waits) is one
unannounced run.

**3. A firing becomes a run.** `every` runs at once and then every N seconds (scaled by `MBSE_TIME_SCALE`). `after`
runs once. `on_event` takes items off a queue, which a webhook POST (answered 202 once queued), `send_signal` or the
IDE's `fire` fills. `ActivityRunner.run` takes the runner's lock, so runs of one activity never overlap: events wait
their turn, or with `skip=True` they are dropped. It refuses once `MBSE_MAX_RUNS` runs are done. From the second run
on it resets the `per_run` keys, then writes the trigger's payload into the state through `keys.apply_payload` (an
append key gets the payload as one item). It calls `on_run_start`, emits `run_started` and hands
`scheduler.run_activity` a copy of the state and a run path such as `Gateway#7`. The state never leaves memory: a
restart starts from the defaults.

**4. The token loop** (`scheduler._Run`; the module docstring has the rules). A top-level run gets a `RunInfo` with fresh
`RunResources`. Those are closed in a `finally`, failed runs included, and they hold the MCP sessions and the per-run LLM
counters. `execute` sets the context variables `RUN` and `ACTIVITY`, which the helpers below read. A run starts one token
per entry; a token carries its own state, its lineage (the forks it came out of) and its history (its writes):

- a step runs as a task as soon as a token reaches it, through the pipeline's layers (`pipeline.py`, see below). An async function is awaited. A sync one runs in the default
  thread pool with the context copied (`call_fn`), because a sync step must never block the loop. It gets a deep copy of
  its token's state and returns the keys it writes; keys the activity does not have are dropped, and anything a helper
  put in `NodeInfo.extra` is merged in;
- the update is applied to the token, then the step's route (if it has one) runs on the token's state;
- control nodes are passed at once: a fork copies the token onto each edge, a merge passes every token on, a join waits
  for one token per incoming edge from one fork and continues with the replay of the branches' writes in the fork's
  branch order, a flow final ends its token, an activity final ends the run and cancels the others;
- two writes to a plain `last` key in parallel branches raise `ParallelWriteError` at the join or the run's end.

The run ends when no step runs and no token can move (tokens left in a join's queues count as ended, with a warning).
`max_steps` is counted per run by the pipeline's `step_limit` layer: every step that starts counts one (a router too; a
control node and a retry never), in every round of a loop region and every item of a for_each region (the region, its
rounds and its head never count). The step that would start beyond it raises `StepLimitError`, outside every clause.

**Loop and for_each regions** (`loops.py`, `graph.Region.loop` / `for_each`). A region of an activity may repeat its
body: a loop one round after the other (entered at its head merge; an edge back to the head is the next round, an edge
that leaves is its way out), a for_each once per item of a list (one after the other, or side by side as the branches of
one fork, at most `concurrency` at once). The scheduler hands a flow to `loops.Regions` when it crosses a region's edge
(`crossing`) and lets the regions settle after each move (`settle`): a round or item ends once none of its flows runs a
step, its flows are gathered as a join gathers them, and the next round or item starts, or the flow goes on at the way
out. A flow inside regions carries its place (`context.Place`: `loop#2`, `tool_calls[0]`), which its steps' events
report (`path`, `round`, `rounds`, `item`) and where the runs and agent turns it starts begin; a place is never a run.
When the last round goes back, `when_rounds_run_out` decides: `fail` raises `RoundsExhausted` (category
`rounds-exhausted`) through the region's own clauses, `return_last` logs a `warn_rounds` warning and goes on. A for_each's
own keys (`item_key`, `index_key`, `locals`) are the item's: their writes are dropped from the replay when the for_each
ends, so they hold what they held before; in a parallel for_each they are the only plain keys a step may write
(`check_write` at run time, `ir/regions.check_parallel_writes` at load). The round count (`Rounds`, the `max_rounds`
check and default, the `ran_out` warning) is one implementation that an agent's tool loop (`llm/agent.py`) shares.

Every step goes through the same pipeline (`pipeline.LAYERS`). Each layer wraps the ones below it (`await inner()`),
so a layer sees both the way in and the way out:

```mermaid
flowchart TB
    token(["a token reaches a step"]) --> L1
    L1["step_limit<br/>counts the step against max_steps"] --> L2
    L2["debug_gate<br/>held at a breakpoint or while stepping"] --> L3
    L3["state_event<br/>the step's state event, after it ends"] --> L4
    L4["hooks<br/>on_node_start / on_node_end"] --> L5
    L5["finished_events<br/>node_finished / error_caught"] --> L6
    L6["catch<br/>exception flows: Catch clauses, try regions"] --> L7
    L7["route<br/>decision guards on the new state"] --> L8
    L8["commit<br/>apply the writes to the token"] --> L9
    L9["retry<br/>Retry: wait, then run the attempt again"] --> L10
    L10["work<br/>the handler's fn on a deep copy of the state"] --> L11
    L11["requirements<br/>check the output; a violation fails the attempt"]
```

A cross-cutting feature (tracing, a checkpoint, a cost cap) is one more layer in that list, and every node kind gets it.

**5. A step fails** (`pipeline.py` layers `retry` and `catch`, `failures.py`). An `Exception` is tagged where it is first raised: its
category (`llm`, `tool`, `timeout`, `python`, ...) and its step go onto the exception object as `mbse_type` and
`mbse_step`. That way it keeps both when it leaves a called activity. Then comes the `Retry`, if its `on` matches:
the wait is `interval x backoff^(n-1)` model seconds, at most 128 real seconds. After that, the `Catch` clauses are
tried in order. A matching clause writes the error dict to its key, continues at its `goto` and emits `error_caught`; a clause with a
`region` also cancels every other flow in that try region (`region_cancelled`; a running sync step's writes are
dropped). A route that fails is its own category, `routing`, which clauses may catch but a retry never repeats. If
no clause matches, the failure cancels the other step tasks and leaves the run at once, and the caller's step (for a call) gets its own retry and clauses. `BaseException`s
(`BudgetExceeded`, `CancelledError`) are not failures: they pass through every retry and clause.

```mermaid
flowchart TD
    fail(["a step raises an Exception"]) --> tag["tag it: mbse_type (category), mbse_step"]
    tag --> rq{"Retry's on<br/>matches, attempts left?"}
    rq -- yes --> wait["wait interval × backoff^(n-1)<br/>(model seconds, max 128 s real)"] --> again["run the attempt again"]
    rq -- no --> cq{"a Catch clause<br/>matches? (in order)"}
    cq -- yes --> write["write the error dict to its key,<br/>emit error_caught"]
    write --> region{"clause has<br/>a region?"}
    region -- yes --> cancel["cancel the region's other flows<br/>(region_cancelled)"] --> goto
    region -- no --> goto["continue at the clause's goto"]
    cq -- no --> out["cancel the run's other steps,<br/>leave the run"]
    out --> caller{"nested run<br/>(a call)?"}
    caller -- yes --> callerstep["the caller's step fails:<br/>its own retry and clauses"]
    caller -- no --> runfail["run_finished with the error;<br/>the program ends (exit 1)"]
```

**6. Calls and teams** (`compose.py`). A `<<callActivity>>` step calls `call(CALLEE, state, args=...)`. The callee
starts with the caller's values of its shared keys, its own locals and parameters at their defaults, then `args`. It
runs as a nested run (`Gateway#7/agent_loop`): it shares the top-level run's resources and counts its own steps against its own
`max_steps` (the call is one step of the caller), and its events (`run_started`, node events, `state`, `run_finished`) carry its own run path. `call` returns
`(update, final)`, where `update` holds only what changed, with
append keys cut down to their new items. A team step calls `run_team`, a small loop of its own with extra keys
(`team_results`, `team_updates`, ...); each lead and worker turn counts against `Team.max_steps`. A `map` team fans out through `map_items`, with one task
per item and worker, a run path such as `.../sessions_spawn[2]/sub_agent_session`, and an optional
`limits.map_concurrency` semaphore. Workers have no retry or clauses of their own (a failure belongs to the team
step), but each turn emits `node_started` / `node_finished` with `team`, under its item's run path.

**7. An approval waits** (`approvals.ask`). An `<<approval>>` step, or the tool gate, awaits `ask(...)`. Setting
`MBSE_APPROVAL` answers it at once. Otherwise `ask` creates a request with a random id, a deterministic key
`(run path, node id, call number)` and an HMAC token, prints `[approval] <name>: <question>`, writes an audit record
and sends the request to its channels. Offline that is the console (`input()` on a daemon thread). In a live run it is
the IDE (a `waiting` event). The `webhook` channel POSTs the request and starts the HTTP server for the answer. Only
the asking step's task waits on a future; its siblings and other runs keep going. The answer comes in on the loop
thread, from the IDE's `answer` command, from `POST /approvals/<id>` with the token, or from the console. If no channel
can answer and nothing expires, the default answers at once. A wait for a person restarts nothing: it
is part of its step.

**8. An LLM call** (`llm/agent.py` -> `llm/engine.py`). The agent handler (`handlers/agent.py`) calls `call_llm`,
`call_llm_with_tools` or `call_llm_structured`. Those build OpenAI-shaped messages (the instructions as `system`, the
data as JSON in the user message) and call `engine.invoke`, the agents' form of `engine.call`, the one model call:

- `budget.starting` counts the call, or raises once a budget is used up;
- the agent's model chain is worked out: a bound model, then `mbse.toml`, then the model's own, then the default;
- each model attempt calls the `before_llm` hook, holds a `limits.llm_concurrency` slot and calls `client().complete`;
- a provider failure that matches the agent's fallback triggers prints the switch line and tries the next model;
- `budget.done` adds the usage and emits `llm_usage`.

The tool loop makes at most the agent's own `max_rounds` model calls (else the layer's `max_tool_rounds`, default 10). A
model call's `max_tokens` is the agent's own `max_output_tokens`, else 16000; its `timeout` is the agent's own `timeout_s`,
else `MBSE_LLM_TIMEOUT`, else 120 seconds; the agent's `provider_options` win over both. The defaults are one table,
`llm/defaults.py`. With the agent's
`strict_schema`, a structured answer's schema is sent in strict mode, in the shape strict providers need
(`llm.schema.strict`: every field required, no other fields, no defaults).
A team lead's own calls read none of these. Each tool call goes through the `before_tool` hook, then
the tool gate, which may ask a person, then `ToolSpec.ainvoke`. A `@tool` function and an activity called as a tool
check the model's arguments the same way, `toolspec.check_arguments` (`jsonschema` against the tool's `parameters`, no
coercion); `tools.py` writes a `@tool`'s schema from its type hints itself, so pydantic is not a runtime dependency (a
pydantic model parameter still works when the user installed it: its `model_json_schema` / `model_validate` are used
duck-typed). A tool failure, a mismatched argument too, goes back to the model as text, unless the tool is listed in
`failing_tools`. MCP tools use one session per server per top-level run. The tool gate and `failing_tools` are looked up per server (`server_tool_approvals`, `server_failing_tools`; a tool with a server never reads the bare-name tables), and the call text the gate allowlists and remembers names the server (`docs_fs/search query=x`). A tool's `isError` reply reaches the tool loop as a `ToolErrorReply`: the model is told its text, and it fails the step only under `fail_step` or the server's `failing_tools`; a direct Call Tool step always fails as `tool`. A timeout is `timeout`, an SDK or transport failure `tool` with the server named, a lost connection retires the server for the run, and a cancellation passes through (`mcp.py`). An agent turn reports its tool listing, model calls, tool calls and round-exhaustion warning as frame-tagged inner events (`llm/trace.py`, `protocol/PROTOCOL.md` 3.5) without firing node hooks or holding at debug gates; the `llm_usage` of a model call inside one carries that inner step's `frame` and `path`.

The same parts are steps of their own, for a model that builds its agent from them:

- `list_tools` (`handlers/list_tools.py`) lists tools as an agent does (`handlers/toolset.py`: capability and activity
  tools, then the MCP servers' tools) and writes them as tool handles (`llm/handles.py`): JSON values that only the
  run's `list_tools` steps make, checked wherever they are used.
- `llm_call` (`handlers/llm_call.py`) makes one model call through `engine.call` with its messages from data
  (`llm/messages.py`: the state's message shape, or OpenAI's; on the wire, each message's parts joined with a blank
  line, as the agent's text) and its options (`tool_choice`, `temperature`, `max_tokens`, ...), which reach the client
  through `llm.protocol.in_flight()`. It writes the reply, its text, its tool calls, why it stopped, the structured
  fields, the usage, the model that answered and the reasoning text, as its `results` name them. It never runs a tool.
- `call_tool` with a tool handle (`handlers/tool_call.py`) runs one tool call through `llm/tool_call.py`, the one
  implementation the agent's tool loop uses (hook, gate, the texts the model is told), and writes the result and the tool
  message. A `call_tool` step without a handle calls its tool as before, without the hook or the gate.

The model calls and the approvals act for `context.acting_step()`, today the running step.

**9. Shutdown** (`cli.run`). A runner sets `done` after `MBSE_MAX_RUNS` runs, and `supervise` cancels its
remaining trigger jobs (a listener would wait forever). Without `MBSE_MAX_RUNS`, a triggered program runs until it is
stopped. When every supervised activity is done, `program.run` cancels the server and returns the states. `cli.run`
prints them as JSON, then the `Requirements: {...}` line. Exit codes:

| How it ended | Exit code |
|---|---|
| normally | 0 |
| stopped: the IDE's `stop`, a lost IDE, Ctrl+C, SIGTERM, Ctrl+Break (prints `Stopped.`) | 0 |
| process budget `MBSE_MAX_LLM_CALLS` (prints `Stopped: ...`) | 3 |
| some run was cut by a per-run budget (results still printed) | 3 |
| a provider key is not set, or the IDE cannot be reached (one line, no traceback) | 1 |
| any other uncaught failure (traceback) | 1 |
| unknown activity or a bad flag on the command line | 2 |

An uncaught failure in any one run ends the whole program, every activity included, because `supervise` re-raises it.

**Stopping** (`Runtime.stop`). `run_program` runs the program as one root task. The IDE's `stop`, a lost
IDE connection and SIGINT / SIGTERM / SIGBREAK (`cli` installs the handlers; the first one restores the defaults)
cancel it, so every `finally` runs and each run's MCP servers are closed. A cancelled run emits `run_finished` with
error `"stopped"`, `stopped {reason}` is the last event, and `run_program` raises `Stopped`. A second signal is not
caught: it interrupts a shutdown that hangs (a sync step still running in its thread).

## Key Moving Parts

- **`runtime.py`**: the container, `Runtime`: what it owns, `activate`, `run_program`, `load`, the overrides listed at the
  first run. **`config.py`**: `RuntimeConfig`, every value from the command line, the environment and its default.
- **`ir/`**: the IR loader. `schema.json` (the contract), `load.py` (validate, compile, `Manifest`; ids to names, routes
  from guarded edges, triggers, LLM tables), `values.py` (ValueRef: `key`, `lit`, `expr`, `calc`, `prompt_file`,
  `record_from_keys`, compiled once), `calc.py` (the pure calculations `template` and `compose_messages`), `text.py`
  (`{{key}}` / `{{Block.prop}}` placeholders, filled by `expand` in one pass: a filled value is never expanded again), `code.py` (the user-code provider, one interface with two implementations: live imports the
  user's `steps` / `capabilities` modules; scripted, `MBSE_CODE=scripted`, never imports them and answers from the dry run's data).
  **`handlers/`**: one builder per node kind, `build(node, load) -> fn`, registered in `handlers/__init__.py` (`builtin_kinds`; `HANDLERS` is the immutable view of those built-ins, and
  `Runtime.handlers.register(kind, builder)` adds an embedder's own kind; a kind registered twice is `DuplicateKindError`); a handler
  returns only the keys it writes. `team.py` imports the worker handlers (`handlers.agent`, `handlers.call`) directly, not through the
  registry, so replacing the "call" kind does not change team workers. **A new node kind is a schema entry, a handler and one registry line.**
  **Read-only kinds:** a step function marked `@reads_only` never changes, nor hands to user code, a value of the state it gets,
  so `pipeline.work` runs it on the token's own state and deep-copies its update instead (a tool loop no longer copies the whole
  `messages` list for every model call and tool call). The flagged kinds are `pass`, `router`, `wait`, `approval`, `read_resource`,
  `get_prompt`, `list_tools`, `llm_call` and `call_tool` (handle form). `call` is not flagged: `compose.call` hands the callee the
  caller's own state objects (shared keys, `key` arguments), so the step keeps its copy. A step that holds a ValueRef of kind `expr`
  anywhere (nested ones too) is never flagged at load: expressions are user code and get the state itself.
  `tests/test_reads_only.py` runs every flagged kind and pins the list.
  **Call boundary type checks** (`typecheck.py`): a `call` step's arguments and results are checked against the callee key's declared
  type (`Key.type`); a key with no type, `Any`, or text that is not a type is never checked, a named type is checked as a dict only.
  A mismatch is `CallTypeError` (category `python`). Setting `checks.call_types` / `MBSE_CHECK_CALL_TYPES`: `error` (default) | `warn`
  (a warning `log` event) | `off`. Map, team and as-tool calls are not checked yet.
- **`program.py`**: the `Manifest`, `ActivityPlan` and the triggers (`Every`, `After`, `Webhook`, `OnSignal`,
  `FileChanged`, `ResourceChanged`), and `run`: the wiring. **`cli.py`**: the command line.
- **`graph.py` / `keys.py`**: the description: steps (`Node`), control nodes (`Control`: fork, join, merge, flow
  final, activity final), every edge, routes for decisions, try, loop and for_each regions (`Region`, `Loop`, `ForEach`;
  `Activity.scopes` / `around` / `gates` derive where each region is entered and left). `Activity.__post_init__` refuses
  implicit forks, merges, joins and decisions; a `Key` carries its reducer (`last`, `append`, `merge`), `window`,
  `per_run`, `shared`, `read_only` and its `initial` value (computed by `keys.start` when a run, call or frame starts,
  after the arguments). `Activity.init_order` is the order in which keys with an `initial` are computed (dependencies
  first; a cycle or an unknown key is an `IrError` at load). `Activity.baselines` maps a persistent key bound to a step's
  code or an agent's instructions to a `PatchBaseline` (the model's text and its hash), for the stale-fix guard below.
  `Node.effect` is what a step does outside the run (`pure`, `read`, `write`, `wait`); `handlers.EFFECTS` holds the
  built-in kinds' answers and `HandlerRegistry.register(kind, builder, effect=...)` an embedder's.
  **Shared plain key:** when two steps bind the same plain key, only the first step's baseline is tracked (behaviour
  kept; the model checker warns about it).
- **`scheduler.py`**: token flow only: tokens, forks, joins (replay in branch order), merges, finals, region
  cancellation, the end of a run. It hands every step to the pipeline, and a flow that crosses a loop's or for_each's
  edge to **`loops.py`** (`Regions`: rounds, items, places, the policies when rounds run out; `Rounds` / `ran_out`, the
  round count the agent's tool loop shares).
- **`pipeline.py`**: how one step runs, as `LAYERS` (step limit, debug gate, state event, hooks, `node_finished` with `io` or
  `error_caught`, catch, route, commit, retry, work, and requirements). **A cross-cutting feature is one more layer**:
  checkpointing, tracing, cost caps.
- **`stepio.py`**: what crossed a step's boundary. A step function records the values it read and produced
  (`stepio.inputs` / `outputs` / `note`); the pipeline adds them as `io` (with `effect`) to `node_finished`, also when the
  step failed. Values are copied when recorded, scrubbed (connection values, credential-like environment values) and then
  size-capped; it is the one owner of that scrubbing (`mcp.py` and `usercode.py` reuse it).
- **`usercode.py`**: patched user code. A patch passes a gate (syntax, imports, the step's examples) and runs in a separate
  isolated Python process (`-I`, a small allowlisted environment, a timeout); scripted dry runs never execute it. The gate
  emits `log` events with `patch_status` (`accepted`, `rejected`, `dropped_drift`) and `patch_attempt`, scrubbed and cut
  to 500 characters; the step's `io` carries `patch_version`. What the patched code printed to stdout is scrubbed and
  capped the same way (`_scrub_capped`).
- **Stale-fix guard** (`runner.py`): a persistent key that holds a patched text is saved with the hash of the model text
  it was patched against, in the store entry `<activity>__baselines` (a name the loader reserves via
  `_reject_reserved_names`). When the state is loaded, a kept value that differs from the current model text is dropped,
  and reset to the model text with a `dropped_drift` log, unless its recorded hash equals the current one (a missing hash
  counts as a mismatch). The hash is recorded for every such key on every save, also while the value still equals the model
  text.
- **`context.py`**: one `Frame` record per context (the runtime, run, node, activity, map item, bound models,
  structured usage, the model call in flight, the inner step that runs) in one context variable; `CURRENT`, `RUN`, `NODE`, `ACTIVITY`, ... are `FrameField` views of it.
  **A new per-run capability is one more field**. `RunResources`.
- **`compose.py`**, **`runner.py`** (`ActivityRunner`, the triggers' jobs, `SignalBus`),
  **`approvals/`** (`broker`, `channels`, `console`, `tokens`, `audit`) + **`webhooks.py`** (one HTTP server per
  runtime, for webhook triggers and approval answers).
- **`llm/`**: `config.py` the `LlmLayer` (the model's tables, the client, which model an agent runs on), `clients.py`
  picks the client from `MBSE_LLM`: `live` = LiteLLM, `fake` = the `MBSE_FAKE_LLM` script, else the scripted client
  (dry-run answers) or echo (`offline.py`); `engine.py` the one model call, `agent.py` the agent helpers and the tool
  loop, `tool_call.py` the one tool call, `gate.py` the tool approvals, `messages.py` messages as data, `handles.py`
  tool handles, `defaults.py` the call defaults, `trace.py` inner step events, `budget.py` the budgets and the
  concurrency limit.
- **`mcp.py`**: the `McpManager`, sessions (`ServerConnection`: one owner task, `rpc` names the outcome of every call), the one
  listing of a server's tools (all pages, once per run), the one decoded tool reply, a resource watcher's own server, and
  offline stubs that return the dry run's strings. `launch.py` builds the environment and headers a server is started or
  reached with, `serverlog.py` cuts what its process prints into lines (bounded, scrubbed), `procguard.py` ends children
  with the runtime, `interface.py` is a server's stored interface.
- **`tools.py` / `toolspec.py`**: `@tool` and `ToolSpec`, the one shape of a tool the agent's tool loop calls (a `@tool`
  function, an activity called as a tool, an MCP tool, a scripted one). `toolspec.check_arguments` checks the model's
  arguments against the tool's JSON Schema, in the dialect the schema names (`toolspec.dialect`).
- **The dry run's parts** (it is this runtime offline): `offline.py` (the dry-run answers from `offline.json` and the
  scripted code / LLM / MCP; `compile_line` / `compile_entries` read a step's replies, `Offline.script_for` finds whose
  replies a model call takes), `clock.py` (the virtual clock: waits jump to the next timer), `debug.py` (breakpoints and
  stepping: the gate in the pipeline; a frame's inner steps are held only when Step into enters the frame or an inner
  breakpoint is set), `warm.py` (a warm process that loads programs over the channel). Protocol: `protocol/PROTOCOL.md` section 7.
- **`failures.py` / `errors.py`**: error categories, `catches` (clause and retry matching), `StepLimitError`,
  `ParallelWriteError`.
- **Executors** (`runtime.py`, `context.run_sync`): a runtime owns two `ThreadPoolExecutor`s, created on first use and shut
  down (`wait=False`, queued work cancelled) when `run_program` ends or `Runtime.close()` is called, so two runtimes never share
  threads. `step_executor` (`mbse-step`, setting `limits.step_workers` / `MBSE_STEP_WORKERS`, default `min(32, CPUs + 4)`)
  runs the user's sync steps and sync `@tool`s; `hook_executor` (`mbse-hook`, `limits.hook_workers` / `MBSE_HOOK_WORKERS`,
  default 4) runs sync hooks and user event sinks. User code never runs on asyncio's default executor, which stays free
  for the runtime's own blocking helpers (file I/O, LiteLLM's import, the SDK imports).
- **Hooks and sinks** (`hooks.py`, `events.py`): an async hook is awaited on the loop, a sync one runs on the hook executor with
  the context copied; a failing hook is logged and the run goes on (`before_tool` / `before_llm` propagate). Sinks come
  in two kinds. `EventBus.add_sink` is internal (the IDE writer, test recorders): called inline in `emit`, so quick. `add_user_sink`
  is for user code (the `on_event` hook): each sink has its own lane (a queue plus one worker), so it sees the events in
  emission order and never slows `emit`. When the program ends, `flush` waits up to 2 s for the lanes, then drops what is left
  with a warning.
- **`store.py`**: `StateStore` (a `Protocol`) and `MemoryStore`, the default of `rt.store` (`Runtime(config, store=...)`). It holds an
  activity's state between runs (`ActivityRunner` seeds its first run from it and saves after the input is applied and after
  each run) and the pending approval requests as data (`put_request` / `remove_request`; the broker keeps its futures). It is
  the groundwork for per-session state (the `session` argument) and for durable approvals; neither exists yet.
- **`settings.py` / `hooks.py` / `events.py`**: `Settings`, `Hooks` and `EventBus`: every area reads settings, calls
  hooks and emits events through its runtime's.
- **`ide.py`**: the IDE channel (`IdeConnection`: connect, hello, the commands, a lost connection stops the runtime), the
  events file, the bounded writer (`LineWriter`) and the truncation of large values. **`protocol/`**: `PROTOCOL.md`
  and `events.schema.json`, package data that ships in the wheel. Every event a test emits is checked against the
  schema (`tests/conftest.py`), and `tests/test_protocol.py` keeps the source, the schema and `PROTOCOL.md` in step.

## Gotchas & Sharp Edges

**The contract suite is the spec.** `contracts/` holds the runtime's own semantics contract: cases whose expectations are
written from the rules (`contracts/README.md`), not recorded from another engine. `tests/test_contracts.py`,
`tests/test_contract_limits.py` and `tests/test_contract_properties.py` run it in the normal pytest run. A change that
breaks a case changes the rule: say so in the commit and in `contracts/README.md`. Add a case there for every new
flow-semantics rule.

**One engine.** The dry run is the runtime itself. Tools that drive it read events (`--events PATH`, the IDE channel),
not stderr text.

**`ir/schema.json` is the API.** A producer (the IDE's IR compiler) writes `model.json` against it and may generate its
own records from it. The hand-written golden `tests/fixtures/ir/milestone_committer` is what such a producer writes for
one model, and the runtime's tests run it. Change the schema additively (CONTRIBUTING.md). An exported package ships
this runtime as a wheel and asks for `mbse-runtime>=0.2,<0.3`; `model.json` carries `ir_version`, and the loader
refuses another one.

**One runtime, no module-level state**. Everything the old module globals held belongs to a `Runtime`:
the `fire` handler table, the runners and the stopped runs, the approval broker with its HMAC secret (tokens die with the
runtime), the settings and their overrides, the hooks module, the event sinks, the LLM tables, client and budget totals,
the MCP connections, the webhook routes and server, the signal listeners, the requirement results. Two runtimes in one
process share nothing (`tests/test_runtime.py`), and each test builds its own (`tests/conftest.py`). Infrastructure is
handed its runtime; only the thin helpers step code calls (`call_llm*`, `ask`, `call`, `run_team`, `send_signal`,
`mcp_*`, `verify_requirement`, `clock.sleep`) read `context.CURRENT`, which a thread or an HTTP callback would not
inherit. A step's sync function runs in a worker thread with the context copied, so it still finds it.

**Set once, read later.** A runtime's LLM client is picked from `MBSE_LLM` on its first use. `rt.llm.configure` merges
into what earlier calls set and never replaces it. Settings are cached per file path, so editing `mbse.toml` during a
run has no effect (a new runtime reads it again), and `rt.settings.reload` clears the recorded overrides. When a runner's first run starts, an
offline run prints each override once as `[settings] <line>` on stderr; a live run gets them as the `overrides` event
instead. A model bound from data (`llm.bind_model`) lives in a context variable, so it holds for the rest of that
agent step's task only.

**Events never go to stdout.** stdout carries the final JSON states, stderr everything meant for people; a host client
typically surfaces both as log output, so a stray `print()` in a step ends up there. Events go over the IDE channel or into the events
file. Each is encoded once and put on every wire's bounded queue (10,000 lines or 64 MiB), which a writer task drains:
a slow IDE loses events that are not essential (a `log` event counts them), never the run's time. Internal sinks
run inline (keep them quick); user sinks and sync hooks run on the hook executor, so a slow `on_event` or `on_node_end`
hook never stalls the loop.

**Threads and cancellation.** One event loop runs everything. Sync step functions and sync `@tool`s run in the runtime's step
executor (`context.run_sync`); the default thread pool is left to LiteLLM's import, the webhook POSTs and the MCP SDK import. When a sibling fails,
the scheduler (and `gather_or_cancel` for a map team's items) cancels the other tasks, but a sync step already in a thread runs to the end: its side
effects happen, and its update is dropped. Cancelling an `ask` withdraws the request. MCP sessions are owned by a dedicated task each, because the SDK's anyio cancel scopes
must be exited by the task that entered them. LiteLLM is imported before the loop starts and frozen out of the garbage
collector (`gc.freeze`). Imported on the loop, it stalls everything for seconds, and its collections pause the loop
for over 100 ms. `test_quality.py` fails if anything blocks the loop for 100 ms.

**A step works on a copy.** A step gets a deep copy of its token's state (a route too), and only the keys it returns
are written, through the reducers. A change made in place to a nested value is lost; return the keys instead. Parallel
branches never see each other's writes before a join.

**Smaller traps.**

- A route that raises is a failure of category `routing` of its step: its clauses may catch it, a retry never runs the
  step again for it.
- Routes run directly on the loop, not in a thread, on a copy of the token's state.
- `mbse.toml`'s `models.fallbacks` is either a list (every agent) or a table by agent title; TOML allows one form. An
  agent whose fallback models come only from `mbse.toml` falls back on every provider failure; otherwise the model's
  triggers decide.
- `RunBudgetExceeded` subclasses `BudgetExceeded`, so the order of the `except` clauses in `ActivityRunner.run` and
  `main` matters.
- `on_node_start` and `on_node_end` hooks fire in nested runs and for team workers, and so do node events (under the
  nested run's path). Clients can inspect nested runs independently of the root run.
- A call to an activity with `acts_as_one_step` opens a frame (`context.ActingFrame`), not a nested run: no `on_run_start`
  / `on_run_end` fire for it, and its inner steps fire `on_node_start` / `on_node_end` only when `hooks.py` sets
  `INNER_STEPS = True`. The acting step (`context.acting()`) is the nearest enclosing step whose activity does not act
  as one step; its state, run path, place, model budgets and usage serve the frame. `llm/trace.py` builds the inner
  event shape for frames and for an agent's synthesized turn alike. A model call in a frame takes the acting step's
  `mbse.toml` extras and settings under its own (`LlmLayer.extra_for` / `call_settings`), and a region's warning or
  failure in a frame names the acting step. A frame reports a state snapshot at entry and when a round or item begins.
  Subsequent writes carry the path they changed. `tests/test_standard_agent.py` compares the model requests and step
  events of a frame written as the agent's body with those of the synthesized agent turn.

## Where to Look First

1. **The package's `model.json`**: the activities with their nodes, edges, guards, triggers and the agents' contexts.
   `ir/load.py` shows how each field becomes a graph object. It answers most "why did it go there" questions.
2. **`scheduler.py`, `_Run.go` / `_loop` and `_Run._task`**, then **`pipeline.py`** (`LAYERS`): the token loop, and a node's
   step limit, retry and clause handling.
   `--events events.ndjson` writes `node_started` / `node_finished` / `state` for every step to a file.
3. **`program.py`, `run`; `runner.py`, `ActivityRunner.run`; `cli.py`, `run`**: why a run did or did not start, the
   per-run reset, the budget stop, the exit code.
4. **`approvals/broker.py`, `ask`**: a run that seems to hang is usually waiting here. Set `MBSE_APPROVAL=yes` (or another
   answer) to answer every question at once.
5. **`llm/engine.py`, `call`** (`invoke` for the agents), with `llm/agent.py`: model choice, fallbacks, budgets and the tool loop.
   `MBSE_LLM=fake` with an `MBSE_FAKE_LLM` script replays agent turns offline.

Set `MBSE_TIME_SCALE=0` to skip every wait, and `MBSE_LOG_LEVEL=DEBUG` to see the runtime's own logging.
