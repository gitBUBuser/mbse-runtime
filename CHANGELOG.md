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
- Read-only keys: a key marked `read_only` in `model.json` (an `in` parameter of an activity) keeps the caller's input; a step's
  write to it (its result, a caught error's key) raises `ReadOnlyKeyError`. A trigger's payload and a call's arguments still set it.
- Settings from `mbse.toml` and the environment, lifecycle hooks in `hooks.py`.
- A semantics contract suite (`contracts/`) that states what a run does as rules.
- An example, `examples/self_healing_import`, that repairs its own Python step and rewrites an agent's instructions
  when a requirement fails, run offline by the tests.
