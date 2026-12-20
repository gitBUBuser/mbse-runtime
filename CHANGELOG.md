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
