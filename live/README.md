# Live checks

A live run sends real model calls on your API key. These steps keep it cheap and keep the model away from your machine.

1. Export the model as a package into a folder outside any git repository.
2. Point every MCP server that can act on the machine at `stub_mcp_server.py`, in the export's `mbse.toml`:
   ```toml
   [mcp.servers.exec]
   args = ["<path>/stub_mcp_server.py", "exec"]
   ```
   The agents' MCP tools reach servers only with `MBSE_MCP=live` (`load_mcp_tools`), so run with `MBSE_LLM=live MBSE_MCP=live`.
   The stub stands in for a personal assistant's `workspace`, `memory`, `exec` and `web` servers. A real `exec` server
   could run `python`, `dotnet` or `git` with any arguments the model picks, an `approved` flag on a tool is an argument
   the model can set itself, and `web_fetch` opens any URL. The stub has the same tool names and parameters, but only
   returns canned text, logged as `[stub] ...` on stderr. Also move the package's real `servers/*.py` aside, so that a
   typo in `mbse.toml` fails the run instead of starting them.
3. Give every agent that names its own model one of the provider you are testing (`[models.agents]`). `--model` only sets
   the default.
4. Cap the run: `--max-llm-calls N`, plus `[budgets] llm_calls_per_run` and `tokens_per_run`.
5. Answer approvals with `MBSE_APPROVAL` (`deny` unless the step only acts inside a throwaway repository).
6. A model whose steps run `git add -A` and `git commit` (such as the Milestone Committer, `tests/fixtures/ir`) must run
   only inside a repository created for the run, with `GIT_DIR` / `GIT_WORK_TREE` naming it, `GIT_CEILING_DIRECTORIES`
   set to its parent, an empty `GIT_CONFIG_GLOBAL`, `GIT_CONFIG_NOSYSTEM=1`, and no hooks.

Run: `MBSE_LLM=live MBSE_TIME_SCALE=0 MBSE_MAX_RUNS=1 python -m <package> --model openai/gpt-4o-mini --max-llm-calls 25`.
