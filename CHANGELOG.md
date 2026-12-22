# Changelog

The project has no releases yet. This file summarises what the runtime does so far.

## Unreleased

- Runs activity models described as data: `model.json`, IR version 1, checked against `ir/schema.json` and compiled
  through one handler per node kind.
- Token flow with fork, join, merge, decisions and finals. Typed keys with reducers, per-run and shared state, and a
  deterministic merge of parallel branches. Step limits per activity.
- Failures: retries, exception handlers, try regions and failure categories, each with a defined event trail.
- Steps: user code (pins or whole state), patched code behind a safety gate in a separate process, raise, assign,
  calls of other activities, parallel maps, waits and signals.
- Agents and teams: model calls through LiteLLM with fallbacks, structured output, tool loops with a tool gate,
  context by source, and budgets per run and per process.
- Approvals awaited over the console, the IDE channel, webhooks or custom channels from `hooks.py`, with timeouts and an
  audit file.
- MCP through the official SDK: tools, resources, prompts and resource triggers, with offline stubs.
- Triggers: a run at startup, timers, webhooks, signals and files.
- Offline runs: echo and scripted LLM clients, scripted user code (the dry run) and a virtual clock.
- The IDE channel: a loopback socket protocol with commands (load, fire, answer, stop, pause, resume, stepping,
  breakpoints) and events, specified in `protocol/PROTOCOL.md` and `protocol/events.schema.json`. A warm process keeps
  Python started between runs.
- Loop and for_each regions: a region of an activity repeats its body (rounds until a guard leads out, at most
  `max_rounds`, then `fail` or `return_last`; or once per item of a list, in order or side by side), each round and item a
  place on the steps' events (`path`, `round`, `rounds`, `item`), not a run. An agent's tool loop shares the round count
  and no longer runs the tools the last reply asked for when its rounds run out.
- Composable model and tool steps: `llm_call` (with `tool_choice`, `parallel_tool_calls`, `reasoning_effort`, structured
  `messages`, `model_used`, `reasoning`, fail-closed refusals), `list_tools` (minting unforgeable per-run `ToolSpec`
  handles), and handle-form `call_tool` (in-process, activity, and MCP tools behind one hook/approval/failure pipeline).
- Pure calculations and value sources: `calc` ValueRefs (`template` single-pass expansion everywhere, template-driven
  `compose_messages`), `prompt_file`, `record_from_keys`, `Key.initial` computed local start values, and field-path
  unpacking (`results[].path`) on `call`, `llm_call`, `list_tools`, and `call_tool`.
- Single-step activity frames (`Activity.acts_as_one_step` and `Activity.answer`): calls to framed activities execute as
  inner steps attributed to the calling step (budgets, `mbse.toml` overrides, approvals, requirements, opt-in `INNER_STEPS`
  node hooks) without opening nested runs.
- Offline scripts and unified MCP switch: per-`LLMCall` reply lists (`offline.json` `llm_calls`), enclosing-step answer
  lookup, and unified `MBSE_MCP=live` control across all MCP operations including agent tools.
- Runtime plumbing: per-`Runtime` `HandlerRegistry`, copy-on-write `@reads_only` state skipping for non-mutating steps,
  and call-boundary type checking (`checks.call_types` / `MBSE_CHECK_CALL_TYPES`).
- Read-only keys: a key marked `read_only` in `model.json` (an `in` parameter of an activity) keeps the caller's input; a step's
  write to it (its result, a caught error's key) raises `ReadOnlyKeyError`. A trigger's payload and a call's arguments still set it.
- Settings from `mbse.toml` and the environment, lifecycle hooks in `hooks.py`.
- A semantics contract suite (`contracts/`) that states what a run does as rules.
- An example, `examples/self_healing_import`, that repairs its own Python step and rewrites an agent's instructions
  when a requirement fails, run offline by the tests.
- Step reports: `node_finished` carries `io` (the values a step read and produced, and its `effect`: pure, read, write or
  wait), also when the step fails. Values are scrubbed of connection values and credentials, then size-capped. Steps that
  assign or run code report `set_output`; `raise` reports its category and `error_type`; waits report `until`;
  `signal_sent` names its step and `Signals.send` returns the number of listeners.
- Keys: an `initial` value is computed in dependency order (a cycle or unknown key is refused at load); per-run `false`
  keys persist between runs and `skip_initial` restarts.
- Debugging: Step into enters a called frame, an inner breakpoint holds there, a paused event names the focused path and
  frame, and a frame's state snapshot is sent when it is entered.
- Approvals report their detail and can `fail_on_timeout`.
- Patched code: `log` events with `patch_status` and `patch_attempt` for accepted and rejected fixes, `patch_version` in
  the step's `io`, and a stale-fix guard that drops a kept fix when the model text it was made for has changed (also when
  the fix was never applied and the old model text was kept). An activity may not be named `<other>__baselines`. The
  isolated process's own printed output is scrubbed and cut like the other patch logs.
- Resource addresses are filled by one rule (`text.py`), in every place that reads one. These change behaviour:
  - A `{placeholder}` that nothing fills (no binding, an ambiguous alias, or a value that is absent or null when the
    step runs) now fails the step before any request, as category `tool`, not retried. Until now the text `{name}` was
    requested. So does a value that would turn a part of the address into "." or "..". An empty string is a value.
  - A value that is not a string is written as compact JSON (`true`, `null`, `[1,2]`), in addresses, prompt arguments
    and resource function parameters. A function that parsed the Python form (`True`, `None`) has to change.
  - A filled value is percent-encoded once, as UTF-8 (`:` and `@` stay readable except in the host part; `/` becomes
    `%2F`). A server outside the package whose template takes a path now receives `%2F`.
  - Package servers decode what they receive (`fastmcp.decoded_uri`). Export the client and the server together again:
    a server hosted from an older export receives encoded values. A function that unquotes its argument itself would
    decode twice, which matters only for values containing `%`.
- Dry-run answers per step: a «read», «call» or «getPrompt» step may have lines of its own, which win over those of
  what it uses; in a for_each region or a mapping team item i starts at line i + 1, and the step reports which answer it
  took (`scripted_answer`). A server's stub tool answers a model with the line as text, and `!error: server: <text>`
  rehearses a server's error reply (until now it raised an error class named `server`), with the message a live step
  shows: the server, the tool and the text.
- Stored MCP interface: a server in `model.json` may carry an `interface` (its tools with `description`, `parameters` and
  `output_schema`, annotations, prompts with arguments, resources and resource templates), checked against size, count
  and nesting limits when the model loads (a schema may only refer inside itself). A server with one offers a model
  exactly its stored tools, every call (direct, handle or model) has its arguments checked against the stored schema
  before the effect, a direct call to a tool the interface does not list fails first, and a live listing that differs is a
  single log warning per server per run. Without one, tools are discovered live as before.
- MCP outcomes name their category and the server. A tool's `isError` reply fails a direct Call Tool step as `tool` and
  writes nothing to its key; a model is still told the reply's text (or "MCP tool returned an error with empty content.")
  and it fails the step only under `on_failure: fail_step` or when the tool's own server lists it in `failing_tools`.
  A server start or call that outlasts its timeout is `timeout` (it was `tool`): a retry or handler that names only
  `tool` no longer takes it, so add `timeout` (or use `any`). An SDK or transport failure is a `tool` failure whose
  message names the server and leaves out its command line, URL and credentials. A connection that is lost under a
  call retires the server for the rest of that run ("MCP server <key> stopped: connection lost"); the next top-level run
  starts a fresh one. A stop passes through untouched. An escalated tool failure keeps its own category (`timeout`
  stays `timeout`).
- MCP tool listings are read page by page to the end, once per run. A tool's schema is read in the JSON Schema dialect its
  `$schema` names (draft 4 and later; Draft 2020-12 when it names none), in a stored interface and in a live listing. A
  live tool whose schema is no valid JSON Schema can still be called: its arguments are left to the server to check
  (`arguments_checked: false` on a direct call). A `pattern` that Python cannot read is left to the server too, and so is a
  `$ref` to something outside the schema: no schema makes the runtime fetch an address or open a file. Which schemas a
  stored interface may hold is pinned by `tests/data/schema_corpus.json`.
- Tool rules are kept per MCP server. `LlmLayer.configure` takes two more optional tables, `server_tool_approvals` (server
  key -> tool name -> rule) and `server_failing_tools` (server key -> tool names); a tool of a server follows its own
  server's rules only, so the same tool name on two servers has two rules. `tool_approvals` and `failing_tools` stay
  for capabilities and for callers without a server. The call text that allowlists and "allow always" memory use now
  names the server: `docs_fs/search query=x`. A call remembered under its old text (`search query=x`) asks once more;
  allowlist globs that name the bare tool still match. A server's own annotations can no longer overwrite the `mbse_*`
  tags the runtime puts on a tool.
- A resource trigger on a live MCP server keeps one server (one process on stdio) for its whole life, for the
  subscription and for polling when subscriptions are refused, and it ends with one error when a read fails.
- One gate for every tool call (`llm/tool_call.py: invoke`): the argument check, the `before_tool` hook, the approval gate
  and the call run in that order for an agent's tool loop, a `call_tool` step with a handle and a `call_tool` step that
  names its server or capability. A direct step used to run none of them. A hook that blocks a call, or a person who
  denies it, raises a `tool` failure (`ToolBlocked`, `ToolDenied`; a retry does not ask again). A package with no model
  and no agent still gates its direct calls (the approval tables load without a model client). A direct call to a tool
  with no schema (an offline stub, or a server that does not list it) runs and reports `arguments_checked: false`. A
  retried step keeps an "allow always" answer given by an earlier attempt, so the retried agent turn no longer asks again.
- `call_tool` may name an `approval` step of the same activity and the answer that covers it (`covered_by`). When someone
  answers that step with exactly that text, the call's own tool-rule question is skipped once (the hook, the argument
  check and the allowlist still run); any other answer, a new loop turn, another frame or item, or a second call after the
  same answer asks as usual. The question's default is nobody's answer: when it is used (a timeout, no channel that can
  ask, an `MBSE_APPROVAL` that is not one of the options) it covers nothing, also when it is the accepted text. The call's
  `node_finished` reports `approval: covered` and `covered_by` (the approval step's title). The loader refuses `covered_by` on a call with a handle or on a step that is not an approval of the same activity.
- A direct call writes the approval memory key of its own rule only (the handle form and agents keep writing every
  approval memory key), so a parallel body with an unruled direct call has no write conflict on it.
- MCP launch settings. A server may carry `env` (public literals), `env_from` (names of variables read from the runtime's
  environment) and `headers_from` (header to name) and `timeouts`; `mbse.toml` can add `env`, `headers` and timeouts per
  deployment (later layers replace earlier ones, `PYTHONPATH` appends). A missing name fails before connecting, naming
  the variable and the server. Only what a server uses is read and required: the environment when a process is started,
  the headers when it is reached over HTTP; a name stored for the other one is never read. Resolved values are hidden from
  every event and log, and so are their single lines and the credential after an authorization scheme (`Bearer <token>`).
  The `env` literals of a model are public and are no longer scrubbed; secrets are always names. A local HTTP server now
  gets its built environment, not the whole process environment (with the folder of this runtime on its `PYTHONPATH`, as a
  stdio server has), and its start timeout default is 60 s (was 30 s). An invalid `MBSE_MCP_START_TIMEOUT` or `MBSE_MCP_TIMEOUT` is rejected when configuring, naming the variable. The HTTP client's own limits are never shorter
  than the start and call timeouts. A port that is already in use fails the start; a pinned URL that differs from what is
  listening fails naming the URL. A local server's output, and what a stdio server writes to stderr, appear as
  `[mcp <key>]` lines without the hidden values; of a line over 64 KiB the first 4096 characters are shown. Local servers
  end with the run: a Windows Job object kills their process tree even when the runtime is killed; on other systems they
  are stopped in an orderly way at the end of the run and at interpreter exit, so a hard kill of the runtime can leave a
  child running there.
- A URL set in `mbse.toml` for a server the package starts itself marks a copy hosted elsewhere. When that URL is not on
  this machine nothing is started or probed for it (the client's own connection failure names the server), and an
  `https` URL without a port is probed, where it is on this machine, on port 443 (it was 80). A loopback URL keeps the
  rule above.
