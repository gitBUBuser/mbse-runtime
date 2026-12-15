# mbse-runtime

`mbse-runtime` runs activity models that are described as data. A model is a `model.json` file (IR version 1) plus the
Python functions and prompt files it names. The runtime loads the model, checks it against a JSON schema and runs its
activities as tokens that fork, join and merge:

- **Steps:** your Python code, LLM agents and teams of agents, approvals that wait for an answer, MCP tool calls,
  resource reads and prompts, calls of other activities, parallel maps, waits and signals.
- **State:** typed keys with reducers (last, append, merge, ...), per-run or shared state, and a deterministic merge of
  parallel branches.
- **Failures:** retries, exception handlers, try regions and step limits, each with a defined event trail.
- **Triggers:** a run at startup, timers, webhooks, signals, files and MCP resources.
- **LLMs** through [LiteLLM](https://github.com/BerriAI/litellm), so any provider works, with budgets, fallbacks and
  structured output. **MCP** goes through the official SDK.
- **Offline runs:** echo and scripted LLM clients, offline MCP stubs and a virtual clock, so a model can be tried
  without keys or network.

A model editor (an IDE) can produce `model.json`, export it as a package and drive runs over a documented socket
protocol. `model.json` is plain JSON, so other tools can produce it, or you can write it by hand.

**Status: work in progress, under active development.** There are no releases and no packages. The APIs, the IR and
the protocol may all change, and so may the project's name.

## What a model looks like

![The activity "Import": Parse amount, Book and Summary, with a repair loop and a critique loop](docs/images/self-healing-import.png)

When the Python step "Parse amount" fails, its exception flow hands the error to an LLM agent that rewrites the step's
code, and the step runs again with the fix, at most three times before the activity gives up and raises. When the
"Summary" agent's answer violates requirement REQ-LEDGER-1 (at most 60 characters), a critic agent rewrites its
instructions and the summary is tried again, also at most three times. The runtime runs all of this, the loops
included, from the model's `model.json`.

## How it works

```mermaid
flowchart LR
    subgraph pkg["Exported package"]
        model["model.json<br/>(IR v1)"]
        code["steps/, capabilities/<br/>expressions.py, prompts/"]
        cfg["mbse.toml, hooks.py"]
    end

    subgraph rt["mbse_runtime"]
        load["ir.load<br/>validate against schema.json,<br/>build each step with its handler"]
        manifest["Manifest<br/>activities, triggers,<br/>LLM tables, MCP servers"]
        runtime["Runtime<br/>one run per trigger firing"]
        tokens["Token loop<br/>fork / join / merge / finals"]
        pipeline["Step pipeline<br/>limits, debug gate, hooks,<br/>retry, catch, route"]
    end

    subgraph ext["Outside"]
        llm["LLMs via LiteLLM<br/>(or offline answers)"]
        mcp["MCP servers<br/>(or offline stubs)"]
        people["People<br/>(approvals)"]
    end

    model --> load
    code --> load
    cfg --> runtime
    load --> manifest --> runtime --> tokens --> pipeline
    pipeline --> llm
    pipeline --> mcp
    pipeline --> people

    runtime --> stdout["stdout: final states (JSON)"]
    runtime --> events["events: IDE channel<br/>or --events file"]
```

A trigger (a run at startup, a timer, a webhook, a signal, a file or an MCP resource change) starts a run of one
activity. The run moves tokens through the activity's steps and control nodes; each step goes through the same
pipeline, so retries, exception flows, breakpoints and hooks work the same way for every kind of step. The same code
runs offline (scripted answers, a virtual clock) and live.

## Install

Python 3.10 to 3.13, from source:

```
git clone <this repository>
cd <its folder>
pip install -e ".[llm,mcp,test]"
```

The `llm` extra installs LiteLLM, `mcp` installs the MCP SDK and `test` installs pytest. Without `llm` and `mcp`,
offline runs still work.

## Run the example

The model above is in [`examples/self_healing_import`](examples/self_healing_import), laid out as an IDE exports it:

```
self_healing_import/                 the folder you run in (mbse.toml lives here)
  mbse.toml                          settings, all commented out
  self_healing_import/               the package
    model.json                       the activity as data (checked against ir/schema.json)
    expressions.py                   the guards and assignments, e.g. parse_amount_repairs < 3
    steps/parse_amount.py            the Python step: def parse_amount(raw: str) -> float: return float(raw)
    prompts/import_2/*.md            the three agents' instructions
    offline.json                     the agents' answers for offline runs
    hooks.py                         optional callbacks around runs, steps and calls
```

Run it offline. No API key and no network are needed: the agents answer from `offline.json`, or echo their
instructions, and the Python step runs for real.

```
cd examples/self_healing_import
python -m mbse_runtime self_healing_import --events events.jsonl > state.json
python ../trace.py events.jsonl
```

stderr reports the requirement check failing once and then passing:

```
[REQ-LEDGER-1] VIOLATED: A ledger summary fits on one line (at most 60 characters).
[REQ-LEDGER-1] VERIFIED: A ledger summary fits on one line (at most 60 characters).
```

`trace.py` prints the steps from the events file (some lines trimmed):

```
Parse amount                 failed: could not convert string to float: '€1,299.50'
                             caught -> Fix Parse amount
Fix Parse amount
                             parse_amount_fixed_code = return float(raw.replace("€", "").replace(","...
Count parse_amount_repairs
                             parse_amount_repairs = 1
More repairs?
Parse amount
                             amount = 1299.5
Book
                             total = 1299.5
Summary                      failed: REQ-LEDGER-1 violated: A ledger summary fits on one line ...
                             caught -> Critique Summary
Critique Summary
                             summary_instructions = Booked {{amount}}.
Count summary_critiques
                             summary_critiques = 1
More critiques?
Summary
                             summary = [Summary] Booked 1299.5.
End
```

`float("€1,299.50")` fails. The fixer agent's code passes the safety gate, and on the second try "Parse amount" runs
that code in a separate process. The first summary echoes its long instructions and breaks the 60-character
requirement. The critic shortens the instructions, the second summary passes, and the run ends at End. `state.json`
holds the final state, with `"total": 1299.5`.

Two more ways to run it:

- `python -m mbse_runtime self_healing_import --code scripted` is the dry run: no user code is imported, and the
  Python step answers from `offline.json` too.
- `MBSE_LLM=live OPENAI_API_KEY=... python -m mbse_runtime self_healing_import --max-llm-calls 10` calls a real model
  (`openai/gpt-4o-mini`, or the one you pass with `--model`). A real model may write a short summary the first time.

`python -m mbse_runtime self_healing_import --help` lists every flag. `tests/test_examples.py` runs this example, so
the output above stays true.

## Offline and live

| Setting | Effect |
|---|---|
| `MBSE_LLM` | Unset: the offline client (a step with replies in `offline.json` takes them, any other echoes its prompt). `fake`: scripted replies from the JSON file in `MBSE_FAKE_LLM`. `live`: real model calls through LiteLLM (models only: MCP tools are decided by `MBSE_MCP`). |
| `MBSE_MCP=live` | All MCP I/O reaches the real servers: Read Resource, Call Tool, Get Prompt and the tools a model is offered. Otherwise they get offline stubs (a live model then logs one warning that its MCP tools are stubs). |
| `MBSE_CODE=scripted` (or `--code scripted`) | User code is never imported. Code steps answer from the package's `offline.json`. This is the dry run. |
| `MBSE_TIME_SCALE`, `MBSE_MAX_RUNS` | Timer speed (1 is real time, 0 is no waiting), and the number of runs per activity before it is done. |
| `--model PROVIDER/MODEL`, `--max-llm-calls N` | The default model, and a cap on model calls for the whole process (exit 3 when reached). |

When a run starts, every setting that differs from the model's value is logged with its source, for example
`models.default = 'openai/gpt-5' from MBSE_DEFAULT_MODEL`. A live call whose provider key is not set ends the program
with one line, such as `mbse_runtime: OPENAI_API_KEY is not set; the model openai/gpt-4o-mini needs it`, and exit code 1.
Key values are never printed.

## Configuration: `mbse.toml` and `hooks.py`

A package may carry an `mbse.toml` next to it. It can set models and fallbacks per agent, budgets per run, concurrency
limits, approval channels and timeouts, MCP server overrides and the log level. An environment variable wins over the
file, and the file wins over the model. Secrets never go into it: a setting names the environment variable that holds
a secret. [`templates/mbse.toml`](templates/mbse.toml) lists every setting.

`<package>/hooks.py` is optional. The runtime calls its functions around runs, steps, model calls and tool calls, for
logging, redaction or policy (`before_tool` can block a call). [`templates/hooks.py`](templates/hooks.py) lists them.

## The specifications

- The IR: [`src/mbse_runtime/ir/schema.json`](src/mbse_runtime/ir/schema.json) defines what `model.json` may contain.
- The IDE channel: [`src/mbse_runtime/protocol/PROTOCOL.md`](src/mbse_runtime/protocol/PROTOCOL.md) describes the
  socket protocol, its commands and every event. Its machine-readable form is
  [`events.schema.json`](src/mbse_runtime/protocol/events.schema.json).
- The semantics: [`contracts/`](contracts/README.md) states what a run does as rules, with a case for each rule.

Both schemas and `PROTOCOL.md` are package data, so they are installed with the package.

## Further reading

- [`ARCHITECTURE.md`](ARCHITECTURE.md) walks through a run from startup to exit, with the pitfalls.
- [`CONTRACT.md`](CONTRACT.md) gives the rules every change follows and shows how the parts meet.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) covers the dev setup, tests and schema changes. Security issues are handled as
  [`SECURITY.md`](SECURITY.md) describes.
- [`CHANGELOG.md`](CHANGELOG.md) summarises what the runtime does so far.

## License

Apache License 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). This covers the code and the specifications
(`ir/schema.json`, `protocol/PROTOCOL.md`, `protocol/events.schema.json`).
