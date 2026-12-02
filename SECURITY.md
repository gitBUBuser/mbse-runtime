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
  the outside world. `live/README.md` shows how to run a model live against stubs first.
- **It listens on the network only on loopback.** The webhook and approval server binds `127.0.0.1`, and answers to
  approvals need the request's token. The IDE channel connects to an address you give and authenticates with a token.
- **Secrets** (API keys, webhook secrets) are read from environment variables named in `mbse.toml`, never from the
  file itself, and are not printed or logged.

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting on the repository ("Report a
vulnerability" under the Security tab). Describe the problem, how to reproduce it, and the version or commit you used.
You will get an answer as soon as possible. A fix is coordinated with you before anything is made public.

This project is under active development and has no releases: fixes go to the main branch.
