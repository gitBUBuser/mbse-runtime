# The IDE channel and its events, protocol 1

How a running `mbse_runtime` program talks to the IDE, and the events it reports. The same events go to the
events file of a terminal run. The machine-readable schema of the events is [`events.schema.json`](events.schema.json),
next to this file. Both ship inside the runtime's wheel.

Code: `mbse_runtime/ide.py` (the runtime's end), `mbse_runtime/events.py` (the event bus). The IDE's end is the
IDE's own; this document is all it relies on.

A session at a glance (one run, stepped once, then stopped):

```mermaid
sequenceDiagram
    participant IDE
    participant RT as mbse_runtime (python -m pkg)

    IDE->>IDE: listen on 127.0.0.1 (a free port)
    IDE->>RT: start process with --ide 127.0.0.1:PORT, MBSE_IDE_TOKEN in the environment
    RT->>IDE: connect
    RT->>IDE: hello {protocol: 1, token, runtime_version, ir_version, pid, capabilities}
    IDE-->>RT: result {protocol: 1}

    RT-)IDE: event run_started {run_path: "Main#1", state}
    RT-)IDE: event node_started / state / node_finished ...
    RT-)IDE: event paused {node, reason: "breakpoint", held}
    IDE->>RT: step
    RT-->>IDE: result {node, seq}
    RT-)IDE: event node_started ... node_finished
    RT-)IDE: event waiting {question, request, options}
    IDE->>RT: answer {request, answer}
    RT-->>IDE: result {outcome: "answered"}
    RT-)IDE: event approval_settled, ..., run_finished

    IDE->>RT: stop
    RT-->>IDE: result {}
    RT-)IDE: event stopped {reason: "stop"}
    RT->>RT: every finally runs, MCP servers close, exit 0
```

Requests (`->>`) get a result (`-->>`); events (`-)`) are notifications and get none.

## 1. Transport

- **Who listens.** The IDE listens on `127.0.0.1:<free port>` before it starts Python, and passes `--ide 127.0.0.1:<port>`
  on the command line and a one-time token in `MBSE_IDE_TOKEN`. The token never goes on the command line and is
  never logged. `MBSE_IDE` may stand in for `--ide`.
- **Framing.** Newline-delimited JSON (UTF-8), one [JSON-RPC 2.0](https://www.jsonrpc.org/specification) message per line.
- **Size.** One message is at most 16 MiB (`ide.MAX_MESSAGE`), both ways. The IDE skips a longer line and reports it.
  The runtime never sends one (see 3.3).
- **One runtime per channel.** The IDE accepts one connection and stops listening.
- stdout and stderr are plain human-readable log text. Nothing on them is protocol, and stdin is not read.

## 2. Hello

The runtime connects and sends one request:

```json
{"jsonrpc": "2.0", "id": 0, "method": "hello",
 "params": {"protocol": 1, "token": "<MBSE_IDE_TOKEN>", "runtime_version": "0.1.0", "ir_version": 1,
            "pid": 4242, "capabilities": {"debug": false}}}
```

| Field | Meaning |
| --- | --- |
| `protocol` | This document's version: `1`. |
| `token` | The token the IDE gave. A wrong one: the IDE closes the connection without a reply. |
| `runtime_version` | The runtime's version (`mbse_runtime.__version__`). |
| `ir_version` | The version of the model IR (`model.json`) this runtime reads; it refuses a package exported as any other. |
| `pid` | The Python process. |
| `capabilities.debug` | Whether `pause`, `step`, `step_into` and `set_breakpoints` work: `true` since the debug controller. |

The IDE replies `{"jsonrpc": "2.0", "id": 0, "result": {"protocol": 1}}`. For another protocol it replies with error
`-32600` and closes. The runtime waits 30 s for the reply (`ide.HELLO_TIMEOUT`). If no reply comes, or the IDE cannot be
reached, the program exits with code 1 and one line on stderr.

## 3. Events

### 3.1 Envelope

Each event is a notification:

```json
{"jsonrpc": "2.0", "method": "event", "params": {"type": "node_started", "seq": 3, "run_path": "Main#1", "activity": "Main", "node": "outer"}}
```

Every event has these three fields; the rest depends on `type` (3.4):

| Field | Meaning |
| --- | --- |
| `type` | What happened. |
| `seq` | Counts the runtime's events from 1, in the order they were emitted. A gap means events were dropped (3.3). |
| `run_path` | The run the event belongs to; `""` for the program's own events (`overrides`, `webhook_listening`, `log`, `stopped`). |
| `clock` | Only on the virtual clock (`MBSE_CLOCK=virtual`, the dry run): the model time in seconds since the program started. It jumps to the next due wait once nothing else can run, but not while a step is held, the program is stepping or a person is asked; then `step` with nothing held lets it make one jump. |

### 3.2 Run paths

- A top-level run is `<activity>#<n>`: `Gateway#7` is the seventh run of the activity `Gateway`.
- A call step's run adds the step's name: `Gateway#7/agent_loop`. Calls nest: `Gateway#7/agent_loop/plan`.
- A team worker's turn for map item *i* adds `<team step>[<i>]/<worker step>`: `Main#1/lead[0]/worker`. The worker's
  own `node_started` / `node_finished` and the run it calls (if it is a call) share that path.
- An agent's turn is a frame (3.5): its inner steps are reported under `<the acting step's run path>/<its name>#<n>`,
  n counting that step's turns at that run path from 1 (a retry or another pass is a new turn): `Main#1/main_agent#1`.
  A round of its tool loop adds `loop#<k>` (from 1), a tool call of that round `tool_calls[<i>]` (from 0, in the
  reply's order): `Main#1/main_agent#1/loop#2/tool_calls[0]`.
- A step inside a loop or for_each region of its activity runs at a place: the run path plus one segment per pass it
  is in, outermost first. Round *k* of the loop `loop` adds `loop#<k>` (from 1), item *i* of the for_each `tool_calls`
  adds `tool_calls[<i>]` (from 0): `Main#1/loop#2/tool_calls[0]`. A call, an agent turn or a team step started there
  begins at that place: `Main#1/loop#2/check` (a call), `Main#1/loop#2/main_agent#1` (a turn; turns are counted per
  place).
- The first segment is the top-level run. A path with a `/` is nested. `#<n>` counts runs, turns or rounds from 1;
  `[<i>]` numbers items from 0.

Path segments are the steps' names in the exported code (Python identifiers). The `node` fields are the model's node ids,
but an inner step's (3.5).

A call to an activity that "acts as one step" (`acts_as_one_step` in the IR) opens a frame too, with the same path
shape: `<place>/<calling step's name>#<n>`, n counting that step's turns at that place from 1 (a retry is a new turn).
The callee's steps are reported as inner steps (3.5), not as a nested run. A run may still begin below a frame's place
(an activity a step in the frame calls as a tool or an ordinary call): it is an ordinary run with `run_started` and
`run_finished`, and an activity a legacy agent turn calls as a tool runs below that turn's inner `call_tool` step
(`Main#1/assistant#1/loop#1/tool_calls[0]/call_tool`). The step limit of a frame is the frame's own activity's
(`max_steps`), counted over its inner steps; the calling step counts 1 for its caller.

A frame's path and the paths below it name places inside a step, not runs: no `run_started` or `run_finished` opens or
closes them, and only events with `frame` carry them. A reader that keeps runs by path must not open one for them;
clients group inner steps by their `frame` object rather than parsing path strings.

Rounds and items of a region are places too, not runs. The events of a step at such a place keep the run's own
`run_path` and add `path` (the place), `round` and `rounds` (the innermost loop's round and most rounds) and `item` (the
innermost for_each's item), as they apply: `node_started`, `node_finished`, `state`, `flow`, `step_retrying`,
`error_caught` and `region_cancelled` carry all four, `waiting`, `llm_usage` (without `frame`) and `paused` (and its
`held` entries) carry `path`. A reader that ignores them sees the steps of every round and item as steps of the run. A
region itself is not a step: it reports only its writes (`state`), its head's `flow`, its rounds' warning (`log`) and
its own failures (`error_caught`, `region_cancelled`). Every step that starts in a round or an item counts against the
run's step limit (`max_steps`), in every round and every item; the region, its rounds and its head never count.

Nested events are reported, not followed: the IDE keeps state and running steps per run path. It does not switch
diagrams on its own (following a call is what Step into does).

### 3.3 Delivery

- **Order.** Events are written in `seq` order. A writer task sends them, so emitting never waits for the IDE.
- **Back-pressure.** The channel's queue holds at most 10,000 lines or 64 MiB. When it is full, events that are not
  essential are dropped and counted, and a `log` warning says how many. The essential ones are never dropped:
  `run_started`, `run_finished`, `waiting`, `approval_settled`, `paused`, `overrides`, `error`, `stopped` and `finished`.
- **Inner steps.** The events of an agent turn's inner steps (3.5) are not essential: under back-pressure they may be
  dropped like any other, so a reader takes a `node_finished` whose `node_started` it never saw. The events file never
  drops them.
- **Large values.** An event that would be over the limit goes out with its largest values replaced by
  `{"$truncated": <length of the value's JSON>, "preview": "<its first 200 characters>"}`. A `log` warning names the
  event. `type`, `seq` and `run_path` are never cut. The schema describes events that were not cut. The values of a
  step's `io` (3.4) are cut before that, each at 64 KiB of JSON and the whole `io` at 256 KiB, with the same marker, so
  one big value never hides the rest.
- **The events file.** `--events PATH` (or `MBSE_EVENTS_FILE`) writes the same events to a file, one JSON object per
  line, without the JSON-RPC envelope. A file never drops an event; large values are cut the same way.

### 3.4 Event types

`activity` is the name of the activity whose diagram the step is on. For a team worker's own step, that is the team
step's activity, not the activity the worker calls.

**Runs**

| Type | Fields | When |
| --- | --- | --- |
| `run_started` | `activity`, `calls` (the call steps on the way, outermost first; `[]` for a top-level run), `state` (the input). Top-level only: `run` (its number), `trigger` (the trigger's node id, or `""`); a run a signal started also `signal` (its name) and `sent_by`: the Send Signal step that sent it, `{run_path, node}`, or `null` (a `fire` command or code outside a step). | A run starts. |
| `run_finished` | `activity`, `state` (the end state), `error`: `null`, `"stopped"` (the program was stopped), `"cancelled"` (a nested run cut short by its caller) or the failure's message. After an activity final, `cancelled`: the ids of the nodes whose flows it dropped or whose running steps it cancelled, sorted. Top-level only: `run`. | A run ends, also when it failed or was stopped. A failed top-level run keeps its state from before the run. |
| `state` | `activity` and `values`. A place (3.2) adds `path`, `round`, `rounds`, `item` as applicable. A frame adds `frame` and marks an entry snapshot with `snapshot: true` (3.5). | Reports a top-level run's input, writes by a step or join, and changes at region boundaries. A frame also reports the full state when its body, a round or an item begins. |

**Steps**

| Type | Fields | When |
| --- | --- | --- |
| `node_started` | `activity`, `node`; a team worker's turn also `team` (the team step's name). A `call_tool` step with a tool handle (`call`): `tool`, `args`, `server`, `tool_id` (as an inner step's, 3.5; those that are set). An agent turn's inner step (3.5): `frame`, and as they apply `round`, `rounds`, `item`, `tool`, `args`, `server`, `tool_id`. A step inside a loop or for_each region (3.2): `path`, and as they apply `round`, `rounds`, `item`. | A step starts (while a step may be held, once it passed its gate). A frame's non-decision steps pass the gate only when the frame was entered (`step_into` or an inner breakpoint). |
| `node_finished` | `activity`, `node`, `keys` (written), `error` (`null` or the message), `duration` (seconds); `team` as above; `next` (not on a team worker's turn): the steps the flow goes on to, by node id, `__end__` for the end of the flow (a failure that no clause catches: none); a caught failure's are its handler's. A step that reports what it did adds it when it succeeds (fields that are not set are left out): a `list_tools` step `tools` (the names of the tools it listed); an `llm_call` step `text` and `tool_calls` (a plain call) or `fields` (a call with a `response_format`), and `stop_reason` (`end`, `tool_calls` or `max_tokens`); a `call_tool` step with a tool handle `tool`, `result` (what the model is told) and `approval` (as an inner step's, 3.5); inside a frame (3.5) its `error` is also set when the model is told of a failure and the step goes on. An inner step (3.5): `frame`, `keys` is `[]`, no `next`, and as they apply `round`, `rounds`, `item`, `tool`, `tools`, `text`, `tool_calls`, `fields`, `stop_reason`, `result`, `approval`. `io`: what crossed the step's boundary (below). A step inside a loop or for_each region: `path`, `round`, `rounds`, `item` as for `node_started`. | A step ends. |
| `step_retrying` | `activity`, `node`, `attempt` (the one that failed), `attempts` (allowed), `error_type` (the class name only: a message may quote a secret); at a place, `path`, `round`, `rounds`, `item` as they apply. | A retry is about to wait and run the step again. |
| `error_caught` | `activity`, `node`, `error`, `error_type`, `attempts`, `goto` (the steps the handler goes to), `key` (where the error dict is written, or `null`), `region` (the try region it cancels, or `null`); at a place, `path`, `round`, `rounds`, `item` as they apply. A loop's or for_each's own failure: `node` is the region's id, `attempts` 1. | A step's exception flow caught its failure, or a loop's or for_each's own clause caught the region's (its rounds ran out with `fail`: `RoundsExhausted`, category `rounds-exhausted`; or an input it cannot use, category `python`). |
| `region_cancelled` | `activity`, `node`, `region`, `cancelled`: the ids of the nodes whose flows it dropped or whose running steps it cancelled, sorted; at a place, `path`, `round`, `rounds`, `item` as they apply. | A caught failure cancelled a try region: every other flow in it stopped (in the catching flow's round or item, when the try region lies inside a loop or for_each). Also: a caught failure whose handler lies outside a loop or for_each stopped that pass (`region` is the loop or for_each, `path` the round or item it was caught in): its other flows stopped, items not yet started never start, a for_each writes no results, and the item's own keys hold what they held before it. |
| `flow` | `activity`, `node` (the control node's id), `kind` (`fork`, `join`, `merge`, `flow_final` or `activity_final`), `next` (the nodes the flows go on to, by node id; `[]` for a final); at a place, `path`, `round`, `rounds`, `item` as they apply (a loop's head sends one each round). | A token passes a control node. A join sends it when it fires. |
| `paused` | `activity`, `node` (the step held), `reason`: `breakpoint` or `step` (the program is stepping), `held`: every step held now, `[{run_path, activity, node}]`, of every run; a step held at a place (3.2) adds `path`, and a step inside a frame (3.5) adds `frame`, `round`, `rounds`, `item` as applicable, to the event and to its `held` entry. | A step is held before it starts, and nothing released is still running (section 4.1); again after `focus`. |
| `idle` | none. | The dry run (virtual clock): after `step`, `step_into`, `resume` or a `load`, the program is quiet with nothing held, nothing running and no wait due. It waits for an event: a `fire`, an `answer`, a webhook. |

**Waits and approvals**

| Type | Fields | When |
| --- | --- | --- |
| `waiting` | `node`, and either `signal` (a wait for a signal), `seconds` (a wait for time, in model seconds; with `until`, the model time it ends at, on the virtual clock only) or the question: `question`, `request` (its id), `options`, `expires` (epoch seconds, or `null`: waits until answered), `calls` (the call steps on the way); at a place (3.2) also `path`. | A step waits. A question is sent only while the IDE is attached. |
| `approval_requested` | `request`, `key` (`[run_path, node, n]`), `node`, `name` (the step's name in the model), `question`, `options`, `channels`, `expires` (ISO 8601 UTC, or `null`), `default`. | A question was asked (audit). |
| `approval_answered` | `request`, `key`, `node`, `name`, `answer`, `by`, `channel`, `waited` (seconds). | It was answered (audit). |
| `approval_expired` | `request`, `key`, `node`, `name`, `waited`, `default` (the answer it got), `fail` (whether expiry fails the step). | No answer in time (audit). |
| `approval_rejected` | `request`, `key`, `node`, `name`, `reason` (`not-an-option`, `bad-token`, `expired`, `settled`), `channel`, `by`. | An answer did not count; the question still waits unless it was settled. |
| `approval_settled` | `request`, `node`, `state` (`answered` or `expired`), `answer`, `by`, `channel`; at a place (3.2) also `path`; when expired, `then` (`default`: the step answers `default`; `fail`: it fails with `ApprovalTimeout`, which a retry or a handler may take). | The question is off the list, wherever it was answered. |
| `signal_sent` | `signal`, `payload`, `listeners` (how many got it); `node`: the step that sent it (absent when code outside a step did). | A signal was sent; nothing is buffered. |

**What crossed a step's boundary (`io`)**

`node_finished.io` is `{"inputs": {...}, "outputs": {...}, "effect": "..."}`: `inputs` names the values the step read
(resolved), `outputs` the values it produced (before its key writes, so a step that fails keeps what it had produced),
`effect` what the step does outside the run: `pure` (only computes), `read` (reads from outside the run, safe to
repeat), `write` (can change things outside the run) or `wait` (waits for a person, a signal or time). Every part is
optional: a step that runs other steps (`call`, `agent`, `team`) has no `effect`, a control node has no `io`, a step
that recorded nothing has none. It is reported whether the step succeeds or fails (what was resolved before the
failure), for the last attempt only (`step_retrying` marks the earlier ones), and only while something receives the
events. Environment values, settings values and the connection fields of MCP servers (`command`, `args`, `url`, `env`,
`headers`, `cwd`) are never in it: they read `[hidden]`. The names, by kind of step:

| Step | `effect` | `inputs` | `outputs` |
| --- | --- | --- | --- |
| pass | `pure` | | |
| router, any step with guarded flows out | `pure` | | `route`: `{chosen, guards: [{to, source, held, reads}]}`, the guards evaluated in drawing order |
| assign | `pure` | | one entry per assigned key (its last value) |
| code (pins) | `write` | one entry per input pin; `patch` (the replacement code, when it differs from the model baseline) | one entry per output pin; `patched` (whether the replacement ran; only when the step has one), `patch_version` (`"model"` or `"fix #N"`; only when the step has one) |
| code (state) | `write` | `state` | `update`: what the code returned |
| raise | `pure` | `value`, `error_type` | |
| approval | `wait` | `question`, `options`, `default`, `timeout`, `channels` (those the step sets) | `answer`, `answered_by`, `channel`, `waited` (seconds), `timed_out`, `effective_timeout` (model seconds, or `null`) |
| wait (signal) | `wait` | `signal` | `payload` |
| wait (time) | `wait` | `seconds` | `until` (virtual clock only) |
| send_signal | `write` | `signal`, `payload` | `listeners` |
| call | | `arguments`, `shared` (the callee's shared keys it reads), `depth` | `results` (by parameter), `shared` (what it changed), `answer` (an activity that acts as one step) |
| agent | | | `answer`, or `fields` (a structured answer) |
| llm_call | `read` | `model` (the one the step chose, or `null`), `messages`, `tools` (names), `options`, `response_schema` | `text` or `fields`, `tool_calls` (`name`, `args`), `stop_reason`, `model_used`, `usage`, `reasoning` |
| list_tools | `read` | `tools`, `mcp_servers` (what it lists from; server instance keys only) | `tools` (`name`, `source`) |
| call_tool (tool handle) | `write` | `tool`, `arguments`, `server`, `tool_id`, `call_id` | `result`, `message`, `error`, `approval`; an MCP tool also `is_error`, `content_kinds`, `lossy` |
| call_tool (direct) | `write` | `server` or `capability`, `tool`, `arguments` | `result`; an MCP tool also `is_error`, `content_kinds`, `lossy` |
| read_resource | `read` | `server` or `capability`, `uri` or `parameters` | `text`, `size`; an MCP server also `content_kinds`, `lossy` |
| get_prompt | `read` | `server` or `capability`, `prompt`, `arguments` | `text`; an MCP server also `roles`, `lossy` |

`lossy` is true when flattening a result to text dropped content (an image, audio, a link, a blob). The inner steps of an
agent turn (3.5) report `io` too, built from what they report: `list_tools` (`tools`), the model calls (`text`,
`tool_calls`, `stop_reason`, `fields`) and `call_tool` (`tool`, `arguments`, `server`, `tool_id`; `result`, `approval`,
`error`, and the MCP facts above). An MCP server that fails to start fails the step with a message that names the server
and leaves the connection values out (`[hidden]`).

**Models, checks and the program**

| Type | Fields | When |
| --- | --- | --- |
| `llm_usage` | `node` (the running step's id), `step` (the agent's name, or an `llm_call` step's title); the program's totals so far: `calls`, `input_tokens`, `output_tokens`, `cached_tokens`, `cost`; `call` (this call's `input_tokens`, `output_tokens`, `cached_tokens`, `cost`); `model`; `context` (what the model was given: `[{"role", "text"}]` message by message; for an agent of `model.json` its system message and first user message are listed part by part instead, each with `source`: `persona`, `instructions`, `«prompt» name(arg = expr)`, `«resource» uri`, `Input data: <keys>` / `Input data: all data`, `draft`, a `(user)` suffix for a part with the user role, ` via <server>` for an MCP fetch; for an `llm_call` step one entry per message part that has text, `{"role", "source", "text"}`, or `{"role", "text"}` for a part without a source). A call made inside an inner step (3.5) also has `frame` (the inner step's) and `path` (the inner step's run path); `node`, `step` and the run path still name the acting step, which the usage is charged to. A call of a step inside a loop or for_each region (no `frame`) has `path`: the step's place. | A model call finished. |
| `requirement_checked` | `requirement` (its id), `satisfied`, `node` (the step whose output it checked; absent outside a step). | A requirement check ran. |
| `answered` | `node` (whose dry-run answers: a «read», «call» or «getPrompt» step's own, else the tool's, resource's or prompt's), `line` (which one it gave, from 1; the last repeats), `lines`, `uses` (how often it has answered in this program; for a step's own lines, within its for_each item). Such a step also reports `scripted_answer` (`from`: the node or `"stub"`, `line`, `of`) among its `io` outputs. | An offline run took one of the model's dry-run answers (`offline.json`). |
| `overrides` | `lines`: one per setting that differs from the model, with where it came from. | An activity's first run starts and settings differ. |
| `webhook_listening` | `host`, `port`, `paths`. | The webhook server is up. |
| `log` | `level`, `message`; an inner step's warning (3.5) also `frame`, `node`, `round`, `rounds`. A loop region whose rounds ran out with `when_rounds_run_out` `return_last`: `node` `warn_rounds`, `region` (the loop's name), `round` = `rounds` (its most rounds), and `path` when the loop lies inside another loop or for_each: `Tool loop used all 10 rounds: round 11 was not started. The flow goes on with the keys as round 10 left them.` (`used its only round` with one; in a frame the calling step's title instead of the loop's, and `frame`). A dynamic code or instructions patch check or drift guard adds `patch_status` (`accepted`, `rejected`, or `dropped_drift`), `node` (the step or capability id when known), and `patch_attempt` (1-based uncached gate attempt number for `accepted` / `rejected`). | Diagnostic or warning log entry (dropped or cut events, a tool loop or a loop region that ran out of rounds, patch gate and drift outcomes, …). |
| `error` | `message`. | A budget stopped a run or the program. |
| `stopped` | `reason`: `stop` (the IDE's command), `signal` (Ctrl+C, SIGTERM, Ctrl+Break) or `disconnected` (the IDE went away). | The program was stopped. It is the last event, but for the warm process's `finished`. |
| `finished` | `code` (the exit code `python -m <package>` would have: 0, 1 or 3), `states` (each activity's end state, or `null` when the program did not end normally), `message` (`""`, `Stopped.`, `Stopped: <budget>` or the failure). | The warm process (section 7): the loaded program ended. It is the last event of the program. |

Events carry the run's data as it is. Host clients should redact user-supplied secrets (such as provider API keys) before
displaying event payloads, model `context` included.

### 3.5 Inner steps: what an agent's turn does

An agent's turn (an «agent» step, or a team's agent worker) is one step of its activity, but inside it runs a body of
steps of its own: the standard agent's. The steps of that body that do work are reported as `node_started` /
`node_finished` pairs, its inner steps:

- `frame`: `{"run_path", "node", "path"}`, the same on every inner event of one turn. `run_path` and `node` name the
  acting step, the step the turn is (its run path and node id, as its own events name them); `path` is the frame's own
  path (3.2). A reader groups inner steps by `frame` (one group per `path`) and shows them with the acting step.
- `activity` is `StandardAgent`, the body whose steps they are; `node` is one of the ids below, not a node of the model.
- In the tool loop, `round` (from 1) and `rounds` (the model calls the loop may make at most); on a tool call, `item`
  (its place in the reply's calls, from 0).
- `keys` is `[]`: an inner step writes no key. There is no `next`.
A call to an activity that acts as one step opens a frame whose inner steps are the callee's own steps. The `node`
field names the callee's node id and `activity` names the callee. Routers omit step events. `node_finished` lists the
keys the step wrote in `keys`. The frame omits `run_started`, `run_finished`, `flow` and `node_finished.next`.
It emits `state` at entry to the frame, each round and each item, then reports writes as they occur. These events
carry `frame` and `values`. `run_path` is the frame's path or the place inside it, with `round`, `rounds` and `item`
where applicable. An entry has `snapshot: true` and replaces that path's state. Other updates change the named keys.
`step_retrying`, `error_caught` and `region_cancelled` of an inner step carry `frame` too, and an `error` of an inner
step names the calling step and the inner `path`. The caller's own `node_started` / `node_finished` bracket the frame and
carry the answer (the callee's `answer` key, if set) and the usage of every model call inside it. Its steps report what
the table below lists for the same kind of step: a `call_tool` given a tool call (`call`) adds `tool`, `args`, `server`
and `tool_id` on `node_started` and sets `error` when the model is told of a failure; an `llm_call` adds `stop_reason`;
a loop region whose rounds run out names the calling step (`Writer used all 2 rounds: ...`, the warning and the
`RoundsExhausted` failure alike). A callee written as the standard agent's body - these ids, its tool loop a loop region
`loop` around a for_each region `tool_calls` - reports the same inner steps, in the same order, with the same fields
as an agent's turn; only `keys` differs (the keys its steps wrote) and the warning's wording, which is the loop
region's.

Debugging a frame: inner steps have no gate, so a breakpoint on an inner node id is ignored, Step over (and Step into)
does not enter the frame and stops at the next outer step, `held` never lists an inner step, Pause takes effect at the
next outer step, and Stop ends the frame with its run.

| The body's step | `node` | Reported | `node_started` adds | `node_finished` adds |
| --- | --- | --- | --- | --- |
| ListTools | `list_tools` | once per turn that has tools, before the loop | | `tools`: the names the model is offered (capability, activity and MCP tools) |
| LLMCall (text) | `llm_text` | the model call of a turn without tools or a schema | | `text`: the reply, `tool_calls` (`[]`), `stop_reason` (`end`, or `max_tokens` when cut at its output tokens) |
| LLMCall (schema) | `llm_schema` | the model call of a structured turn without tools | | `fields`: the answer's fields, `stop_reason` (`end`) |
| LLMCall (tools) | `llm_tools` | each round's model call | `round`, `rounds` | `round`, `rounds`, `text`, `tool_calls`: the tools the reply asked for, in order, `stop_reason` (`tool_calls`, `end` or `max_tokens`) |
| CallTool | `call_tool` | each tool call of a round, in the reply's order | `round`, `rounds`, `item`, `tool` (the name the model called), `args`, `server` (an MCP tool's), `tool_id` (the capability's, when the tool is one) | `round`, `rounds`, `item`, `tool`, `result` (what the model gets back), `approval` |
| LLMCall (schema, with draft) | `llm_schema_draft` | the structuring call after a tool loop | | `fields`, `stop_reason` (`end`) |

The body's other steps report nothing: FetchContext (`fetch_context`), the store `messages` (its initial value is the
calculation ComposeMessages, `compose_messages`, of the persona, the instructions, the data and the history), the
decisions `has_tools`, `no_tools_structured`, `has_tool_calls` and `tools_structured`, the merges `merge_loop` (the
loop's head), `merge_loop_exit` and `merge_end`, the final node `final`, and the regions `loop` and `tool_calls` (path
segments, 3.2); `warn_rounds` names the warning below.

- **Approval.** `approval` says how a tool call got through the gate or not: `free` (no rule), `allowlist`, `remembered`
  (allowed always before), `once` or `always` (a person allowed it), `denied` (a person did not, or the question's
  default did), `blocked` (the `before_tool` hook), `covered` (the approval step the call names, `covered_by`, answered with its accepted
  answer: the call's own question was skipped, once). It is absent when the call never reached the gate (an unknown tool,
  arguments that are not valid). A direct `call_tool` step reports `tool` and `approval` the same way.
- **Failures.** A tool that fails, an unknown tool or arguments that are not valid set the call's `error`, and the model
  is told so (its `result`). A failure that fails the turn (a model call, a `failing_tools` tool, the tool listing) is
  reported on the inner step, then on the acting step as before; the error (`error_caught`, the key a handler writes)
  names the acting step and has the inner step's `path` (`Main#1/main_agent#1/llm_text`).
- **Model input.** A model call's input and usage are in its `llm_usage`, which arrives between the call's
  `node_started` and `node_finished`. It keeps naming the acting step (its run path, `node` and `step`: the usage is
  the acting step's) and adds the inner step that made the call: `frame` and `path` (that inner step's run path, e.g.
  `Main#1/main_agent#1/loop#2`), so calls that run side by side stay apart. A reader that totals usage reads it as the
  acting step's, as an event without `frame`.
- **Rounds that run out.** When the tool loop has used all its rounds and the last reply still asks for tools, those
  tools are not run, as no model would see their results: no `before_tool` hook, no approval, no `tool_calls[<i>]`
  step. The turn answers with that reply's text (often empty). Then a `log` warning goes out on the frame's path with
  `frame`, `node` `warn_rounds`, `region` `loop` and `round` = `rounds`: `Main agent used all 10 tool rounds: the
  tools the last reply asked for (search, read) were not run, as no model would see their results. The answer is that
  reply's text (empty).` (with one round: `used its only tool round`). A structured turn's ends with `The structuring
  call gets that reply's text (empty) as its draft.` instead.
- **Which turns.** Only an agent's turn (and a call of an activity that acts as one step, above) opens a frame. A plain turn reports one `llm_text`, a structured one one
  `llm_schema`. A team lead's own model calls (its supervisor and the aggregating call) and older generated code that
  calls the model helpers report no inner steps, and their `llm_usage` has no `frame`. An `llm_call`, `list_tools` or
  `call_tool` step of an activity is an ordinary step: it opens no frame.
- **What stays the acting step's.** Inner steps are reported, not scheduled by the outer debugger: the debug controller
  never holds them (Step runs the whole turn, the dry run's pace does not slow them), `on_node_start` and `on_node_end`
  skip them unless `hooks.py` opts in (`INNER_STEPS = True`), and they write no `state`. The events about the acting
  step itself keep its run path and node id: `llm_usage` (which adds `frame` and `path`, above), `waiting`,
  `approval_settled`, `answered`, the acting step's own `step_retrying`, and the approval keys. None of these carry
  `frame` except `llm_usage`. (By contrast, retries, catches, and try-region cancellations of an *inner* step inside a
  frame carry `frame`, as in 3.2.)

A turn with two rounds, whose first asks for `search` and `read` (`frame` is
`{"run_path": "Main#1", "node": "main_agent", "path": "Main#1/main_agent#1"}` on every inner event):

```
node_started   Main#1                                    activity Main, node main_agent
node_started   Main#1/main_agent#1                       activity StandardAgent, node list_tools, frame
node_finished  Main#1/main_agent#1                       list_tools, tools [search, read], keys [], error null
node_started   Main#1/main_agent#1/loop#1                llm_tools, round 1, rounds 10
llm_usage      Main#1                                    node main_agent, step "Main agent", frame, path .../loop#1, context ...
node_finished  Main#1/main_agent#1/loop#1                llm_tools, text "", tool_calls [search, read]
node_started   Main#1/main_agent#1/loop#1/tool_calls[0]  call_tool, item 0, tool search, args {"q": "bees"}
node_finished  Main#1/main_agent#1/loop#1/tool_calls[0]  call_tool, result "3 hits", approval free
node_started   Main#1/main_agent#1/loop#1/tool_calls[1]  call_tool, item 1, tool read, args {"path": "a.md"}
waiting        Main#1                                    node main_agent, question "Main agent wants to call read ..."
approval_settled Main#1                                  node main_agent, answer "allow once"
node_finished  Main#1/main_agent#1/loop#1/tool_calls[1]  call_tool, result "...", approval once
node_started   Main#1/main_agent#1/loop#2                llm_tools, round 2, rounds 10
llm_usage      Main#1                                    node main_agent, frame, path Main#1/main_agent#1/loop#2
node_finished  Main#1/main_agent#1/loop#2                llm_tools, text "Done.", tool_calls []
state          Main#1                                    values {answer: "Done."}
node_finished  Main#1                                    node main_agent, keys [answer], next [...]
```

## 4. Commands

The IDE sends requests with an `id` of its own (the runtime uses `0` for hello). Each one gets a result or an error.

| Method | Params | Result | Errors |
| --- | --- | --- | --- |
| `fire` | `node` (a trigger's, signal wait's or asker's node id), `payload` (optional) | `{}` | `-32010` the node cannot be fired (also: an asker with no question pending) |
| `answer` | `request` (an approval's id), `answer` (any JSON; `null` is an answer) | `{"outcome": "answered"}` | `-32011` with `data.outcome`: `not-an-option`, `unknown`, `settled`, `expired` |
| `stop` | none | `{}` | none; the program stops (section 5) |
| `resume` | `pace` (optional, seconds before each step) | `{"seq"}` | `-32602` bad params |
| `pause` | `run_path` (optional, not used yet) | `{"seq"}` | `-32602` bad params |
| `step` | `run_path` (optional, not used yet) | `{"node": <the step released, or null>, "seq"}` | `-32602` |
| `step_into` | `run_path` (optional, not used yet) | `{"node": <the step released, or null>, "seq"}` | `-32602` |
| `set_breakpoints` | `nodes` (node ids or step names; replaces the set) | `{}` | `-32602` |
| `focus` | `run_path`: a run with a held step; `path` (optional): a specific held place within that run (switches stepping focus among held runs or places) | `{"node": <the step announced>, "seq"}` | `-32602` (also: nothing of that run/place is held) |
| `load` | the warm process only (section 7): `package`, `path`, `mode` (`dry` or `live`), `environ`, `stepping`, `breakpoints`, `pace`, `activity`, `fire` (`{node, payload}`: an initial `fire` request before startup; that trigger's run is run 1, before any timer ticks) | `{}` | `-32602` bad params, `-32012` a program is running |

### 4.1 The debug controller

Every step passes a gate right before it starts, in nested runs too. A step with a breakpoint is held there, and so is
every step while the program is stepping (after `pause`, `step` or `step_into`). The manifest's breakpoints are the
first set; `set_breakpoints` replaces it.

- `resume` releases every held step and stops stepping. A breakpoint still holds a step that reaches it later.
- `step` releases the first held step and steps over it: the runs it starts (a call, a team's workers) run through,
  unless one of their steps has a breakpoint. Then the step counts as stepped into.
- `step_into` releases it too, and the runs it starts are stepped: their first step is held.
- `step` or `step_into` with nothing held keeps stepping: the next step to reach its gate is held. On the virtual
  clock it also lets time make one jump: the next timer fires, or a question's timeout passes.

Stepping follows one run, the focus: the run of the step released last, or the run `focus` picked. `paused` announces
the focus's own held step, else one of a run it started (a call, a team worker), else one of the run that called it,
else the first held step; while the focused run goes on between its steps (not ended, not waiting for a person or a
signal), another run's held step waits. `held` lists them all. A signal is never run inside the step that sends it:
- `step` on a Send Signal sends it. The sender goes on to its next step; each listener's run starts and is held at its
  first step, and is announced once the sender ends or blocks.
- `step_into` on a Send Signal moves the focus to the first listener run it started; that step counts as running until
  each signal it sent has started its run (and that run's first step is held) or was dropped. The sender stays held.

On the virtual clock (the dry run) each `step`, `step_into` and `resume`, and a program loaded, ends in a stop the IDE
can wait for: `paused`, a `waiting`, a top-level `run_finished`, `finished`, or else `idle`. The command's result has
`seq`, the last event sent before it took effect: its stop is the first one after that (a program that moved on by
itself, e.g. after an answer, may have stopped just before the command arrived).

`paused` names the first held step once nothing that was released is still running. A released step that waits for a
person or a signal does not count, and neither does a stepped-into step whose run is held inside it. So the reply to
`step` is the next `paused`, a `waiting` or the end of the program, never an event of the step still running.
Holding a step, at a breakpoint or while stepping, never resets its run's step count.

The code `-32001` (not implemented) is kept for commands a runtime may not have.

**Error codes:** `-32700` not JSON, `-32600` not a request, `-32601` unknown method, `-32602` bad params, `-32603` the
command failed inside the runtime (the message names the exception), `-32001` not implemented, `-32010` cannot fire,
`-32011` answer rejected, `-32012` the warm process has no program loaded (or one runs and another `load` came). A
rejected answer also sends an `approval_rejected` event.

## 5. Stopping

- `stop`, a lost connection (the IDE closed it or died) and SIGINT / SIGTERM / Ctrl+Break all stop the program the
  same way. The root task is cancelled, every `finally` runs, MCP servers are closed, and `stopped {reason}` goes out
  as the last event. The program prints `Stopped.` and exits 0. A second signal is not caught.
- The IDE ends a run within 5 s (its grace period). It sends `stop` and waits for the process to exit. One second
  before the grace period ends it closes the socket (the runtime takes that as `disconnected`), and when it ends it
  kills the process tree. It never sends a console signal: a GUI app has no console of its own.
- **Exit codes:** 0 normally and after a stop. 3 when the program's model-call budget stopped it, or a per-run budget
  cut a run short (the results are still printed). 1 for an IDE that cannot be reached, a provider key that is not set, or any other
  uncaught failure. 2 for a bad command line.

## 6. Versioning

- `protocol` changes only for a change that breaks a reader. New event types, new fields and new commands are additive
  and keep protocol 1.
- Readers ignore event types and fields they do not know. The schema is strict (it names every field and type) so that
  the runtime's tests catch any event the schema does not describe. It ships with the runtime, so a runtime and its
  schema always match.

## 7. The warm process

`python -m mbse_runtime --ide HOST:PORT` (the token in `MBSE_IDE_TOKEN`) connects before there is anything to run. Its
hello says `capabilities.load: true`. Until `load` arrives it has imported only the runtime and connected: no package,
no `mbse.toml`, no LiteLLM. Before that only `load` and `stop` work; the other commands get `-32012`.

`load` names the program:

| Param | Meaning |
| --- | --- |
| `package` | The package's name. |
| `path` | The folder that holds it. It goes first on `sys.path` and becomes the working directory. |
| `mode` | `dry`: the IDE's dry run, with user code scripted (`MBSE_CODE=scripted`) and the virtual clock (`MBSE_CLOCK=virtual`); the LLM and MCP are offline unless `environ` says otherwise. `live`: as `python -m <package>`. |
| `environ` | The environment the program sees, over the process's own: `MBSE_*` settings and, for a live run, provider keys. |
| `stepping` | `true`: the first step is held (the dry run's Step). |
| `breakpoints` | Node ids, besides the manifest's. |
| `pace` | Seconds before each step starts (Play's speed in the dry run), as `resume`'s. |
| `activity` | Run only this activity (its name). It runs once at the start even when other activities only call it (single-activity mode). `python -m <package> <activity>` selects one too, but never starts an activity that is only called. |

The reply `{}` comes at once. The program then runs on the same channel, and `finished` is its last event. The process
then exits with that code, so the next run starts in a fresh process and no user code carries over. LiteLLM is imported
and the heap frozen only for a live run with agents. `--reuse` is for test suites: after `finished` the process waits
for the next `load`, with the package's modules forgotten and a new runtime each time. The next `load` is taken as soon
as `finished` is out (it waits while the program is cleared away); a `stop` sent then has nothing left to stop.
