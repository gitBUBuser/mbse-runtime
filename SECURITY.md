# Security

## What the runtime does that matters for security

- **It runs code.** A package's `steps/`, `capabilities/` and `hooks.py` are ordinary Python, imported and run in the
  runtime's process with your permissions. Only run packages you trust, as you would any Python program.
- **It can run code that comes from data.** A code step may take its code from the run's state (a patch, for example
  one written by a model). Such code runs only after it has passed a safety gate, and then in a separate Python
  process with a timeout (`MBSE_CODE_TIMEOUT`, 10 seconds by default). The gate is a safeguard, not a sandbox: the
  separate process has your permissions too. Do not let untrusted input reach a patched step on a machine you care
  about.
- **It starts MCP servers and calls tools.** In a live run the model chooses tool calls and their arguments. Use
  approvals (`approval` steps, tool approvals, `before_tool` in `hooks.py`) for anything that acts on the machine or
  the outside world. `live/README.md` shows how to run a model live against stubs first. An `approval` step can answer
  for one later call; the question's default never does, because nobody gave it.
- **What an MCP server says is outside data.** Its tool descriptions and results reach the model. A stored `interface`
  fixes which tools, descriptions and schemas the model is offered; a listing that differs is logged, not applied. A
  reference in a tool's schema is looked up in that schema only: nothing is fetched and no file is opened for it. A server's
  process gets a small environment and the variables its description names, not the runtime's whole one.
- **It listens on the network only on loopback.** The webhook and approval server binds `127.0.0.1`, and answers to
  approvals need the request's token. The IDE channel connects to an address you give and authenticates with a token.
- **Secrets** (API keys, webhook secrets, what an MCP server is started or reached with) are read from environment
  variables that the model or `mbse.toml` names, never from the files themselves. Their values are left out of events and
  logs, a server's own output included. That hides a value where it is written as it is; it cannot see one that a
  server or a tool changed (encoded, cut into parts).

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting on the repository ("Report a
vulnerability" under the Security tab). Describe the problem, how to reproduce it, and the version or commit you used.
You will get an answer as soon as possible. A fix is coordinated with you before anything is made public.

This project is under active development and has no releases: fixes go to the main branch.
