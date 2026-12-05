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
- stdout and stderr are plain text for the Run Log. Nothing on them is protocol, and stdin is not read.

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
- The first segment is the top-level run. A path with a `/` is nested.

Path segments are the steps' names in the exported code (Python identifiers). The `node` fields are the model's node ids.

Nested events are reported, not followed: the IDE keeps state and running steps per run path. It does not switch
diagrams on its own (following a call is what Step into does).

### 3.3 Delivery

- **Order.** Events are written in `seq` order. A writer task sends them, so emitting never waits for the IDE.
- **Back-pressure.** The channel's queue holds at most 10,000 lines or 64 MiB. When it is full, events that are not
  essential are dropped and counted, and a `log` warning says how many. The essential ones are never dropped:
  `run_started`, `run_finished`, `waiting`, `approval_settled`, `paused`, `overrides`, `error`, `stopped` and `finished`.
- **Large values.** An event that would be over the limit goes out with its largest values replaced by
  `{"$truncated": <length of the value's JSON>, "preview": "<its first 200 characters>"}`. A `log` warning names the
  event. `type`, `seq` and `run_path` are never cut. The schema describes events that were not cut.
- **The events file.** `--events PATH` (or `MBSE_EVENTS_FILE`) writes the same events to a file, one JSON object per
  line, without the JSON-RPC envelope. A file never drops an event; large values are cut the same way.

### 3.4 Event types

`activity` is the name of the activity whose diagram the step is on. For a team worker's own step, that is the team
step's activity, not the activity the worker calls.

**Runs**

| Type | Fields | When |
| --- | --- | --- |
| `run_started` | `activity`, `calls` (the call steps on the way, outermost first; `[]` for a top-level run), `state` (the input). Top-level only: `run` (its number), `trigger` (the trigger's node id, or `""`); a run a signal started also `signal` (its name) and `sent_by`: the Send Signal step that sent it, `{run_path, node}`, or `null` (⚡ Fire, code outside a step). | A run starts. |
| `run_finished` | `activity`, `state` (the end state), `error`: `null`, `"stopped"` (the program was stopped), `"cancelled"` (a nested run cut short by its caller) or the failure's message. After an activity final, `cancelled`: the ids of the nodes whose flows it dropped or whose running steps it cancelled, sorted. Top-level only: `run`. | A run ends, also when it failed or was stopped. A failed top-level run keeps its state from before the run. |
| `state` | `activity`, `values`: the keys written, with their new values. | After a top-level run's input, after each step that wrote something and after a join. Rebuild a run's state from its `run_started` and the `state` events after it. |

**Steps**

| Type | Fields | When |
| --- | --- | --- |
| `node_started` | `activity`, `node`; a team worker's turn also `team` (the team step's name). | A step starts (while a step may be held, once it passed its gate). |
| `node_finished` | `activity`, `node`, `keys` (written), `error` (`null` or the message), `duration` (seconds); `team` as above; `next` (not on a team worker's turn): the steps the flow goes on to, by node id, `__end__` for the end of the flow (a failure that no clause catches: none); a caught failure's are its handler's. | A step ends. |
| `step_retrying` | `activity`, `node`, `attempt` (the one that failed), `attempts` (allowed), `error_type` (the class name only: a message may quote a secret). | A retry is about to wait and run the step again. |
| `error_caught` | `activity`, `node`, `error`, `error_type`, `attempts`, `goto` (the steps the handler goes to), `key` (where the error dict is written, or `null`), `region` (the try region it cancels, or `null`). | A step's exception flow caught its failure. |
| `region_cancelled` | `activity`, `node`, `region`, `cancelled`: the ids of the nodes whose flows it dropped or whose running steps it cancelled, sorted. | A caught failure cancelled a try region: every other flow in it stopped. |
| `flow` | `activity`, `node` (the control node's id), `kind` (`fork`, `join`, `merge`, `flow_final` or `activity_final`), `next` (the nodes the flows go on to, by node id; `[]` for a final). | A token passes a control node. A join sends it when it fires. |
| `paused` | `activity`, `node` (the step held), `reason`: `breakpoint` or `step` (the program is stepping), `held`: every step held now, `[{run_path, activity, node}]`, of every run. | A step is held before it starts, and nothing released is still running (section 4.1); again after `focus`. |
| `idle` | none. | The dry run (virtual clock): after `step`, `step_into`, `resume` or a `load`, the program is quiet with nothing held, nothing running and no wait due. It waits for an event: a `fire`, an `answer`, a webhook. |

**Waits and approvals**

| Type | Fields | When |
| --- | --- | --- |
| `waiting` | `node`, and either `signal` (a wait for a signal) or the question: `question`, `request` (its id), `options`, `expires` (epoch seconds, or `null`: waits until answered), `calls` (the call steps on the way). | A step waits. A question is sent only while the IDE is attached. |
| `approval_requested` | `request`, `key` (`[run_path, node, n]`), `node`, `name` (the step's name in the model), `question`, `options`, `channels`, `expires` (ISO 8601 UTC, or `null`), `default`. | A question was asked (audit). |
| `approval_answered` | `request`, `key`, `node`, `name`, `answer`, `by`, `channel`, `waited` (seconds). | It was answered (audit). |
| `approval_expired` | `request`, `key`, `node`, `name`, `waited`, `default` (the answer it got), `fail` (whether expiry fails the step). | No answer in time (audit). |
| `approval_rejected` | `request`, `key`, `node`, `name`, `reason` (`not-an-option`, `bad-token`, `expired`, `settled`), `channel`, `by`. | An answer did not count; the question still waits unless it was settled. |
| `approval_settled` | `request`, `node`, `state` (`answered` or `expired`), `answer`, `by`, `channel`; when expired, `then` (`default`: the step answers `default`; `fail`: it fails with `ApprovalTimeout`, which a retry or a handler may take). | The question is off the list, wherever it was answered. |
| `signal_sent` | `signal`, `payload`, `listeners` (how many got it). | A signal was sent; nothing is buffered. |

**Models, checks and the program**

| Type | Fields | When |
| --- | --- | --- |
| `llm_usage` | `node` (the running step's id), `step` (the agent's name); the program's totals so far: `calls`, `input_tokens`, `output_tokens`, `cached_tokens`, `cost`; `call` (this call's `input_tokens`, `output_tokens`, `cached_tokens`, `cost`); `model`; `context` (what the model was given: `[{"role", "text"}]` message by message; for an agent of `model.json` its system message and first user message are listed part by part instead, each with `source`: `persona`, `instructions`, `«prompt» name(arg = expr)`, `«resource» uri`, `Input data: <keys>` / `Input data: all data`, `draft`, a `(user)` suffix for a part with the user role, ` via <server>` for an MCP fetch). | A model call finished. |
| `requirement_checked` | `requirement` (its id), `satisfied`, `node` (the step whose output it checked; absent outside a step). | A requirement check ran. |
| `answered` | `node` (whose dry-run answers), `line` (which one it gave, from 1; the last repeats), `lines`, `uses` (how often it has answered in this program). | An offline run took one of the model's dry-run answers (`offline.json`). |
| `overrides` | `lines`: one per setting that differs from the model, with where it came from. | An activity's first run starts and settings differ. |
| `webhook_listening` | `host`, `port`, `paths`. | The webhook server is up. |
| `log` | `level`, `message`. | Something for the Run Log (dropped or cut events, …). |
| `error` | `message`. | A budget stopped a run or the program. |
| `stopped` | `reason`: `stop` (the IDE's command), `signal` (Ctrl+C, SIGTERM, Ctrl+Break) or `disconnected` (the IDE went away). | The program was stopped. It is the last event, but for the warm process's `finished`. |
| `finished` | `code` (the exit code `python -m <package>` would have: 0, 1 or 3), `states` (each activity's end state, or `null` when the program did not end normally), `message` (`""`, `Stopped.`, `Stopped: <budget>` or the failure). | The warm process (section 7): the loaded program ended. It is the last event of the program. |

Events carry the run's data as it is. The IDE hides the provider keys typed into it in everything it shows, a
model's `context` included.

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
| `focus` | `run_path`: a run with a held step (the IDE's run switcher) | `{"node": <the step announced>, "seq"}` | `-32602` (also: nothing of that run is held) |
| `load` | the warm process only (section 7): `package`, `path`, `mode` (`dry` or `live`), `environ`, `stepping`, `breakpoints`, `pace`, `activity`, `fire` (`{node, payload}`: ⚡ Fire pressed before the program ran; that trigger's run is run 1, before any timer ticks) | `{}` | `-32602` bad params, `-32012` a program is running |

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
| `activity` | Run only this activity (its name). It runs once at the start even when other activities only call it: the diagram on screen. `python -m <package> <activity>` selects one too, but never starts an activity that is only called. |

The reply `{}` comes at once. The program then runs on the same channel, and `finished` is its last event. The process
then exits with that code, so the next run starts in a fresh process and no user code carries over. LiteLLM is imported
and the heap frozen only for a live run with agents. `--reuse` is for test suites: after `finished` the process waits
for the next `load`, with the package's modules forgotten and a new runtime each time. The next `load` is taken as soon
as `finished` is out (it waits while the program is cleared away); a `stop` sent then has nothing left to stop.
