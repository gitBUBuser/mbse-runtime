# The semantics contract suite

What a run of an activity does, written from the rules below and from `PROTOCOL.md`'s events. No expectation was
recorded from a run of any engine.

It lives beside `src/` and is not in the wheel (`pyproject.toml` packages `src/` only; `pythonpath = ["src", "."]` makes it
importable from the tests). It checks behaviour through the runtime's public surface only: `scheduler.run_activity`, the
events, the end state and the errors. Nothing here reads scheduler internals, so refactors of the engine do not break it.

## The rules

- **Failures and routes.** A failure is tagged where it is first raised (its category and its step) and keeps that on
  the way out of a called activity. A step is tried as its `Retry` says; then the first matching clause writes the
  error dict to its key and moves the token to its goto (the step's edge does not fire); a region clause also cancels
  every other flow in its try region. No clause: the run fails and every other task is cancelled. A route runs after
  its step succeeded, on the token's new state; a failing route is a `routing` failure that the step's `routing` or
  `any` clauses may catch and its retry never repeats.
- **Token flow.** A run starts one token per entry. A step runs as soon as a token reaches it, and every step passes
  its debug gate right before it starts. A fork sends one token down each edge; a merge passes each token on; a join
  waits for one token per incoming edge from one fork, then continues as one.
- **Branch state.** Each token carries its own copy of the state. Writes are applied through the keys' reducers in
  scope-tree order (the writes before a fork, then branch 0, branch 1, ..., then the writes after the join), never in
  timing order, so a run is repeatable. Two parallel writes of a plain (`last`) key raise `ParallelWriteError`, whatever
  their values.
- **Finals and the end of a run.** A flow final (or a route to `END`) ends its token, and its writes are kept. An
  activity final ends the run and cancels the other tokens; the end state is the reaching token's writes plus those of
  tokens that ended before. A run ends when no step runs and no token can move; tokens left in a join's queues are
  ended tokens, with a warning that names the join.
- **Step limit.** Every step that starts counts 1 against its own run's limit (a router too; a control node and a retry
  never). A call step counts 1 for its caller, and the callee counts its own steps against its own limit. A wait, for a
  person or for the debugger, never resets the count. The step that would start beyond the limit raises
  `StepLimitError`, and no clause of its own catches it.
- **Loops and for_each.** A loop region repeats its body one round after the other: a round ends once none of its
  flows runs a step; a flow back at the head starts the next round, one that leaves goes on at the way out. When the last
  round (`max_rounds`, default 10) goes back, nothing of another round runs: `fail` (the default) raises
  `RoundsExhausted`, which the region's own clauses may catch, and `return_last` warns and leaves as the last round left
  it. A for_each runs its body once per item, one after the other or side by side; a parallel one replays the items'
  writes in item order, and its steps may write a plain key only when it is one of the item's own. The item's own keys
  hold again what they held before once the for_each ends, and its results list each item's value in item order. A
  clause whose handler lies outside stops the pass. Steps count against the step limit in every round and item.
- **Explicit nodes.** Nothing is implicit: a step has one way out and one way in; only a merge or a join takes several
  flows into one node, and only a fork or a router sends one on to several. A description that relies on more is
  refused when it is built, naming the node.

| File | Rules | What it checks |
|---|---|---|
| `flow.py` | token flow, branch state, finals | one token per entry; fork, join, merge; a join that re-arms in a loop; append / merge / plain keys across branches; nested forks; flow final and activity final; a join that never fires |
| `state.py` | branch state | parallel writes of a plain key (equal values too, any timing, nested), merge and windowed keys, unknown keys, sync steps, what a branch sees, read-only keys (an `in` parameter) |
| `routes.py` | failures and routes, explicit nodes | a route runs after its step on its flow's state; routing failures (not retried, caught by `routing` / `any`, a list or nothing is an error) |
| `failures.py` | failures and routes | categories, which clause catches what, clause order, handlers (a fork, a merge), the error dict, retries, `step_retrying` / `error_caught`, a join left short by a failure |
| `regions.py` | failures and routes, token flow | a region clause cancels the other running flows in its region (`region_cancelled`) |
| `loops.py` | loops and for_each, step limit | a loop's rounds, its guard exit and places on the events; rounds that run out (`fail`, caught by the region's clause, `return_last`); the step limit in every round; for_each in order with own keys restored and results; parallel replay order; a plain key written in a parallel item; a clause that leaves a for_each stops its pass |
| `debug.py` | token flow, step limit | breakpoints hold a step at its gate; a wait never resets the step count |
| `limits.py` | step limit | named step-limit cases and the matrix (`tests/test_contract_limits.py`): chain length 1..6 x limit 1..5 x a wait for a person or the debugger at the first / middle / last step x top level / called / caller / team activity worker. A run succeeds iff its own steps are within its own limit |
| `calls.py` | failures and routes, step limit | calls (shared keys back, locals not; failures keep their type and step; own limits; recursion), maps (items, pins), sequential and hierarchical teams, team limits |
| `frames.py` | failures and routes, step limit | a call of an activity that acts as one step is a frame, not a run: its steps are inner steps (`frame` on their node events, no run events), a retry is a new turn, a failure inside names the calling step and the inner path, its steps count against its own limit |
| `graph.py` | explicit nodes | descriptions with an implicit fork, merge, join or decision are refused, naming the node |
| `generate.py` | token flow, branch state, step limit | random explicit series-parallel activities and a sequential reference interpreter (`tests/test_contract_properties.py`): deterministic under any timing, terminates exactly at its step limit, join law (the state equals the sequential run), two parallel writers of one plain key always conflict. Seeds 0..199; `MBSE_CONTRACT_SEEDS=2000` raises it locally |

## Reading a case

A case is data: how to build the activity, what to run it on, what must come out (`case.py` explains the fields). Every case
states its rule in `rule=`. Expectations are exact where they are stated: `ran` is the complete list of steps that completed
and how often; `final` lists the keys it checks; `message` is the exact text of the failure.

## Adding a contract case for a new feature

1. Find the rule: it is one of the rules above, or a rule of the feature's own. If there is none, write it first (here,
   in the same pull request).
2. Write the expectation FROM the rule (what ran, the state, the error text, the events), before you run it.
3. Add about ten lines to the file of its group (or a new group file, added to `catalog.py`):

   ```python
   @cases.case(
       "a join that never fires",
       rule="a short join ends the run with a warning",
       final={"log": ["in", "a"]},
       ran={"a": 1},
       events=[{"type": "log", "level": "warning", "message": "join 'j' never fired: 1 of 2 flows arrived"}],
   )
   def _(p):
       return act([fork("f"), S(p, "a"), S(p, "b"), join("j")], ("f", "a"), ("f", "b"), ("a", "j"), ("b", "j"), entries=("f",))
   ```

   The builders live in `support.py` (`S` a step that logs and counts itself, `fork`, `join`, `merge`, `flow_final`,
   `activity_final`, `act`). A step takes `write`, `fail`, `times`, `delay`, `sync`, `retry`, `catch`, ...; do not add
   another private helper set in a group file.
4. A feature that adds a node kind or a key rule also gets a line in `generate.py` if it can occur in a random model.
5. Run `python -m pytest -q -o addopts="" tests/test_contracts.py`. If a case fails, decide which side is wrong: the runtime
   breaks the rule (fix the runtime), or the expectation misread it (fix the case and say so in the commit).

## Behaviour that differs from superstep engines

The suite was first written against a superstep (Pregel-style) engine. These of its expectations were dropped on purpose:

| Behaviour | Why |
|---|---|
| writes ordered by step name | A superstep quirk. Writes order by fork-edge (branch) order, covered by the fork cases |
| one trigger per superstep | Several flows reaching a step in one superstep ran it once. With tokens each flow runs it (a merge) |
| a source that arrives again in the superstep that fills its join | Superstep join bookkeeping. A join takes one flow per incoming edge and fork frame, see the re-arming loop case |
| a join of one source outlives cancellation | Superstep join bookkeeping; a join inside a region drops its queued flows (`tests/test_regions.py`) |
| a route that returns a list (a fan-out) | Routes choose one target; a list is a runtime error (`routes/a route that returns a list fails at run time`) |
| edges and a route both apply (an implicit fork) | No implicit fork: a router's edges are its choices and its route picks one; a choice that is not one of its edges is a routing failure (`routes.py`) |

Also gone: special error-handler nodes, cancellation flags in the state and a step budget that restarts after a wait.
