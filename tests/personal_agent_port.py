# SPDX-License-Identifier: Apache-2.0
"""The Personal Agent sample's Agent Loop, ported by hand: what the exporter will emit on mbse_runtime.

Line by line the export's activities/agent_loop.py (LangGraph), on the runtime: the acceptance test's activity (a team
map -> a recursive Agent Loop -> Exec approval). `Answers` replays a dry-run scenario through the LLM and MCP seams.
"""

from __future__ import annotations

import builtins
from typing import Any

from mbse_runtime import approvals, mcp, requirements, tools
from mbse_runtime.compose import Team, call, merge_updates, run_team, team_lines
from mbse_runtime.graph import END, Activity, Catch, Control, Node, Region, Retry
from mbse_runtime.keys import Key, table
from mbse_runtime.llm import call_llm, call_llm_structured, call_llm_with_tools
from mbse_runtime.llm import schema as structured
from mbse_runtime.llm.offline import EchoClient
from mbse_runtime.llm.protocol import Reply
from mbse_runtime.toolspec import ToolSpec

SHARED_KEYS = [
    Key("inbound", {}),
    Key("channel", "whatsapp"),
    Key("sender", ""),
    Key("chat", "direct"),
    Key("chat_id", ""),
    Key("mentioned", False),
    Key("text", ""),
    Key("allow_from", ["+46700000001"]),
    Key("session_key", ""),
    Key("answer", ""),
    Key("delivery", ""),
    Key("pairing", ""),
    Key("error", {}),
]
AGENT_LOOP_KEYS = table(
    [
        *SHARED_KEYS,
        Key("history", "", shared=False),
        Key("runtime", "", shared=False),
        Key("reply", "", shared=False),
        Key("spawn", [], shared=False),
        Key("elevated", "", shared=False),
        Key("approval", "", shared=False),
        Key("announcements", "", shared=False),
        Key("subtask", "", shared=False),
        Key("part", "", shared=False),
        Key("rounds", 0, shared=False),
        Key("compaction", "", shared=False),
        Key("persisted", "", shared=False),
        Key("message", "", shared=False),
        Key("session", "", shared=False),
        Key("result", "", shared=False),
        Key("depth", 0, shared=False),
    ]
)
EXEC_APPROVAL = "node_0ac6596ae049"
COMPACTION = "region_482ebbd0a5cc"


@tools.tool
def message(channel: str, to: str, text: str) -> str:
    """Sends a message to someone on a channel (OpenClaw's message tool) - for messages besides the reply.

    Args:
        channel: whatsapp, telegram, discord ...
        to: The recipient
        text: The message
    """
    return f"queued for {to} on {channel} ({len(text)} characters)"


async def load_session(state: dict[str, Any]) -> dict[str, Any]:
    value = await mcp.mcp_read_resource("sessions", "sessions://transcripts/" + str(state.get("session", "")))
    return {"history": value}


def context_near_the_limit(state: dict[str, Any]) -> dict[str, Any]:
    return {}


MEMORY_FLUSH_PROMPT = """Session nearing compaction. Store durable memories now: append what must survive to today's note in memory/ (write with append = true). Reply NO_REPLY.
Transcript: {{history}}"""


async def memory_flush(state: dict[str, Any]) -> dict[str, Any]:
    prompt = MEMORY_FLUSH_PROMPT.replace("{{history}}", str(state.get("history", "")))
    prompt = "Role: Pre-compaction memory flush\n\n" + prompt
    found = await mcp.load_mcp_tools(["memory", "workspace"])
    return {"compaction": await call_llm_with_tools("Memory flush", prompt, state, found)}


COMPACT_THE_HISTORY_PROMPT = """Summarise the older turns of this session in at most 15 lines: decisions, names, dates, open tasks. Keep the last 6 turns verbatim.
Transcript: {{history}}"""


async def compact_the_history(state: dict[str, Any]) -> dict[str, Any]:
    prompt = COMPACT_THE_HISTORY_PROMPT.replace("{{history}}", str(state.get("history", "")))
    prompt = "Role: Compactor\n\n" + prompt
    return {"history": await call_llm("Compact the history", prompt, state)}


def keep_the_history(state: dict[str, Any]) -> dict[str, Any]:
    return {"compaction": "skipped: " + state["error"]["message"]}


def runtime_context_step(session: str, channel: str, depth: int) -> str:
    """steps/runtime_context.py, the user's code; `Answers.install` replaces it as the dry run's answer does."""
    mode = "full" if depth == 0 else "minimal"
    return f"Runtime: channel {channel} · session {session} · prompt mode {mode} (spawn depth {depth})"


def runtime_context(state: dict[str, Any]) -> dict[str, Any]:
    return {"runtime": runtime_context_step(state["session"], state["channel"], state["depth"])}


def count_the_turn(state: dict[str, Any]) -> dict[str, Any]:
    return {"rounds": state["rounds"] + 1, "elevated": "", "spawn": []}


def main_or_sub_agent_session(state: dict[str, Any]) -> dict[str, Any]:
    return {}


AGENT_OUTPUT = {  # the agents' structured answer (a JSON Schema, not a pydantic class)
    "type": "object",
    "title": "AgentOutput",
    "properties": {
        "reply": {"type": "string", "default": ""},
        "spawn": {"type": "array", "items": {}, "default": []},
        "elevated": {"type": "string", "default": ""},
    },
}


WORKSPACE_FILES = ("SOUL.md", "IDENTITY.md", "AGENTS.md", "USER.md", "MEMORY.md")
MAIN_AGENT_PROMPT = """You run in the main session. Use your tools. For a big job, spawn sub-agents (spawn) and continue when they announce. A command off the exec allowlist: name it in elevated and wait for the owner. Reply NO_REPLY when there is nothing to say."""
FALLBACK_MODEL_PROMPT = """The primary model is unavailable; you are the fallback (agents.defaults.model.fallbacks). Same rules: tools, spawn, elevated, NO_REPLY."""
SUB_AGENT_PROMPT = """You are a sub-agent spawned for one task (minimal prompt). Do it with your tools and put the result in reply - a real result, never NO_REPLY. You cannot message anyone: your parent receives your announcement."""


async def _main_session_agent(name: str, prompt: str, state: dict[str, Any]) -> dict[str, Any]:
    parts = [f"# Resource workspace://{f}\n" + await mcp.mcp_read_resource("workspace", f"workspace://{f}") for f in WORKSPACE_FILES]
    parts.append("# Resource skills://index\n" + await mcp.mcp_read_resource("workspace", "skills://index"))
    system = "\n\n".join([*parts, prompt])
    data = {key: state.get(key) for key in ("history", "runtime", "announcements", "message")}
    found = [message, *(await mcp.load_mcp_tools(["workspace", "memory", "exec", "web"]))]
    response = await call_llm_with_tools(name, system, data, found)
    fields = await call_llm_structured(name, system, data, AGENT_OUTPUT, draft=response)
    return {"reply": fields["reply"], "spawn": fields["spawn"], "elevated": fields["elevated"]}


async def main_agent(state: dict[str, Any]) -> dict[str, Any]:
    return await _main_session_agent("Main agent", MAIN_AGENT_PROMPT, state)


async def fallback_model(state: dict[str, Any]) -> dict[str, Any]:
    return await _main_session_agent("Fallback model", FALLBACK_MODEL_PROMPT, state)


async def sub_agent(state: dict[str, Any]) -> dict[str, Any]:
    agents = "# Resource workspace://AGENTS.md\n" + await mcp.mcp_read_resource("workspace", "workspace://AGENTS.md")
    system = agents + "\n\n" + SUB_AGENT_PROMPT
    data = {key: state.get(key) for key in ("runtime", "message")}
    found = await mcp.load_mcp_tools(["workspace", "memory", "exec", "web"])
    response = await call_llm_with_tools("Sub-agent", system, data, found)
    fields = await call_llm_structured("Sub-agent", system, data, AGENT_OUTPUT, draft=response)
    update = {"reply": fields["reply"], "spawn": fields["spawn"], "elevated": fields["elevated"]}
    requirements.verify_requirement(
        "REQ-CLAW-02",
        "A sub-agent always announces a result to its parent: never empty, never NO_REPLY.",
        requirements.holds(lambda: len(response) > 0 and response != "NO_REPLY"),
    )
    return update


def what_next(state: dict[str, Any]) -> dict[str, Any]:
    return {}


async def exec_approval(state: dict[str, Any]) -> dict[str, Any]:
    question = "The agent wants to run `{{elevated}}`, which is not on the exec allowlist. allow-once / deny?"
    question = question.replace("{{elevated}}", str(state.get("elevated", "")))
    answer = await approvals.ask(EXEC_APPROVAL, "Exec approval", question)  # was: interrupt({...}) and a replay
    return {"approval": answer}


def allowed(state: dict[str, Any]) -> dict[str, Any]:
    return {}


async def run_the_approved_command(state: dict[str, Any]) -> dict[str, Any]:
    return {"announcements": await mcp.mcp_call_tool("approved_exec", "run_approved", {"command": state.get("elevated")})}


def denied(state: dict[str, Any]) -> dict[str, Any]:
    return {"announcements": "The owner denied: " + state["elevated"]}


def command_failed(state: dict[str, Any]) -> dict[str, Any]:
    return {"announcements": state["elevated"] + " failed: " + state["error"]["message"]}


async def sub_agent_session(state: dict[str, Any]) -> dict[str, Any]:
    update, final = await call(
        AGENT_LOOP,
        state,
        args={"message": state.get("subtask"), "session": state["session"] + ":subagent"},
        max_depth=5,
        recursive=True,
    )
    update["part"] = final.get("result")  # part = result
    return update


async def sessions_spawn__sub_agent_session(state: dict[str, Any]) -> dict[str, Any]:
    update = await sub_agent_session(state)
    output = update.get("part", state.get("part"))
    result = {"node": "sub_agent_session", "worker": "Sub-agent session", "output": "" if output is None else str(output)}
    return {"team_results": [{**result, "item": state.get("team_item", 0)}]}


SESSIONS_SPAWN_PROMPT = """Each sub-task runs in a sub-agent session one level deeper; collect what each announced, one line each."""
SESSIONS_SPAWN_PERSONA = "Role: Announce\nGoal: Pass on what the sub-agents announced\n\n"


async def sessions_spawn_aggregate(state: dict[str, Any]) -> dict[str, Any]:
    results = sorted(state.get("team_results", []), key=lambda r: r.get("item", 0))
    prompt = SESSIONS_SPAWN_PERSONA + SESSIONS_SPAWN_PROMPT + "\n\nTeam results:\n" + team_lines(results)
    update = {"announcements": await call_llm("sessions_spawn", prompt, state)}
    return {**update, "team_updates": [update]}


SESSIONS_SPAWN_TEAM = Team(
    "sessions_spawn",
    "map",
    max_steps=50,
    workers=[Node("sub_agent_session", sessions_spawn__sub_agent_session, title="Sub-agent session")],
    aggregate=sessions_spawn_aggregate,
    over="spawn",
    item_key="subtask",
)


async def sessions_spawn(state: dict[str, Any]) -> dict[str, Any]:
    final = await run_team(SESSIONS_SPAWN_TEAM, state)
    return merge_updates(final.get("team_updates", []))


def a_sub_agent_failed(state: dict[str, Any]) -> dict[str, Any]:
    return {"announcements": "Sub-agent " + state["error"]["step"] + " failed: " + state["error"]["message"]}


async def persist_the_turn(state: dict[str, Any]) -> dict[str, Any]:
    arguments = {"session": state.get("session"), "user": state.get("message"), "assistant": state.get("reply")}
    return {"persisted": await mcp.mcp_call_tool("sessions", "append_transcript", arguments)}


def return_the_reply(state: dict[str, Any]) -> dict[str, Any]:
    return {"result": state.get("reply")}


def route_after_context_near_the_limit(state: dict[str, Any]) -> str:
    return "memory_flush" if len(state["history"]) > 60000 else "before_runtime_context"


def route_after_main_or_sub_agent_session(state: dict[str, Any]) -> str:
    return "main_agent" if state.get("depth") == 0 else "sub_agent"


def route_after_what_next(state: dict[str, Any]) -> str:
    if state.get("elevated") != "" and state["rounds"] < 8:
        return "exec_approval"
    if 0 < len(state["spawn"]) <= 5 and state["depth"] < 5 and state["rounds"] < 8:
        return "sessions_spawn"
    return "persist_the_turn"


def route_after_allowed(state: dict[str, Any]) -> str:
    return "run_the_approved_command" if state.get("approval") == "allow-once" else "denied"


KEEP = Catch(("any",), "before_keep_the_history", "error", COMPACTION)
LLM_RETRY = ("llm", "timeout")

AGENT_LOOP = Activity(
    "Agent Loop",
    keys=AGENT_LOOP_KEYS,
    entries=("load_session",),
    nodes=[
        Node("load_session", load_session, "Load session", "tool", retry=Retry(2, 0.5, 2, ("tool",))),
        Node("context_near_the_limit", context_near_the_limit, "Context near the limit?", guard=False),
        Node("memory_flush", memory_flush, "Memory flush", "llm", catch=(KEEP,)),
        Node("compact_the_history", compact_the_history, "Compact the history", "llm", catch=(KEEP,)),
        Node("keep_the_history", keep_the_history, "Keep the history", guard=False),
        Node("runtime_context", runtime_context, "Runtime context"),
        Node("count_the_turn", count_the_turn, "Count the turn", guard=False),
        Node("main_or_sub_agent_session", main_or_sub_agent_session, "Main or sub-agent session?", guard=False),
        Node("main_agent", main_agent, "Main agent", "llm", retry=Retry(3, 1, 2, LLM_RETRY), catch=(Catch(LLM_RETRY, "fallback_model"),)),
        Node("fallback_model", fallback_model, "Fallback model", "llm", retry=Retry(2, 1, 2, LLM_RETRY)),
        Node("sub_agent", sub_agent, "Sub-agent", "llm", retry=Retry(3, 1, 2, LLM_RETRY)),
        Node("what_next", what_next, "What next?", guard=False),
        Node("exec_approval", exec_approval, "Exec approval", id=EXEC_APPROVAL),
        Node("allowed", allowed, "Allowed?", guard=False),
        Node(
            "run_the_approved_command",
            run_the_approved_command,
            "Run the approved command",
            "tool",
            catch=(Catch(("tool", "timeout"), "command_failed"),),
        ),
        Node("denied", denied, "Denied", guard=False),
        Node("command_failed", command_failed, "Command failed", guard=False),
        Node("sessions_spawn", sessions_spawn, "sessions_spawn", "llm", catch=(Catch(("any",), "a_sub_agent_failed"),)),
        Node("a_sub_agent_failed", a_sub_agent_failed, "A sub-agent failed", guard=False),
        Control("before_keep_the_history", "merge"),
        Control("before_runtime_context", "merge"),
        Control("before_count_the_turn", "merge"),
        Control("before_what_next", "merge"),
        Node("persist_the_turn", persist_the_turn, "Persist the turn", "tool", retry=Retry(3, 0.5, 2, ("tool",))),
        Node("return_the_reply", return_the_reply, "Return the reply", guard=False),
    ],
    edges=[
        ("load_session", "context_near_the_limit"),
        ("memory_flush", "compact_the_history"),
        ("compact_the_history", "before_runtime_context"),
        ("before_keep_the_history", "keep_the_history"),
        ("keep_the_history", "before_runtime_context"),
        ("before_runtime_context", "runtime_context"),
        ("runtime_context", "before_count_the_turn"),
        ("before_count_the_turn", "count_the_turn"),
        ("count_the_turn", "main_or_sub_agent_session"),
        ("main_agent", "before_what_next"),
        ("fallback_model", "before_what_next"),
        ("sub_agent", "before_what_next"),
        ("before_what_next", "what_next"),
        ("exec_approval", "allowed"),
        ("run_the_approved_command", "before_count_the_turn"),
        ("denied", "before_count_the_turn"),
        ("command_failed", "before_count_the_turn"),
        ("sessions_spawn", "before_count_the_turn"),
        ("a_sub_agent_failed", "before_count_the_turn"),
        ("persist_the_turn", "return_the_reply"),
        ("return_the_reply", END),
        # the routers' ways out (their routes pick one)
        ("context_near_the_limit", "memory_flush"),
        ("context_near_the_limit", "before_runtime_context"),
        ("main_or_sub_agent_session", "main_agent"),
        ("main_or_sub_agent_session", "sub_agent"),
        ("what_next", "exec_approval"),
        ("what_next", "sessions_spawn"),
        ("what_next", "persist_the_turn"),
        ("allowed", "run_the_approved_command"),
        ("allowed", "denied"),
    ],
    routes={
        "context_near_the_limit": route_after_context_near_the_limit,
        "main_or_sub_agent_session": route_after_main_or_sub_agent_session,
        "what_next": route_after_what_next,
        "allowed": route_after_allowed,
    },
    regions=[Region(COMPACTION, frozenset({"memory_flush", "compact_the_history"}))],
    max_steps=60,  # the longest scenario runs 58 steps; a wait for a person no longer restarts the count
)
TITLES = {node.name: node.label for node in AGENT_LOOP.nodes}


# --- a dry-run scenario, replayed ---------------------------------------------------------------------------------

STRUCTURED = ("Main agent", "Fallback model", "Sub-agent")  # one use per attempt, taken by the structured turn
RESOURCES = {**{f"workspace://{name}": name for name in WORKSPACE_FILES}, "skills://index": "Skills index"}
CALLED_TOOLS = {"run_approved": "Run the approved command", "append_transcript": "Persist the turn"}


def expand(value: Any) -> Any:
    """The fixture's {"$repeat": "x", "times": n}: the character repeated n times."""
    if isinstance(value, dict):
        if "$repeat" in value:
            return value["$repeat"] * value["times"]
        return {key: expand(item) for key, item in value.items()}
    return [expand(item) for item in value] if isinstance(value, list) else value


class Answers:
    """A scenario's dry-run answers: the n-th use of a step title gets entry n, the last repeats."""

    def __init__(self, answers: dict[str, list[Any]]) -> None:
        self.answers = expand(answers)
        self.uses: dict[str, int] = {}

    def has(self, title: str) -> bool:
        return bool(self.answers.get(title))

    def use(self, title: str) -> Any:
        entries = self.answers[title]
        number = self.uses.get(title, 0)
        self.uses[title] = number + 1
        answer = entries[min(number, len(entries) - 1)]
        if isinstance(answer, str) and answer.startswith("!error"):
            kind, _, text = answer[len("!error") :].lstrip(": ").partition(":")
            named = getattr(builtins, kind.strip(), None)
            cls = named if isinstance(named, type) and issubclass(named, Exception) else Exception
            raise (TimeoutError if kind.strip() == "timeout" else cls)(text.strip() or kind.strip())
        return answer

    def resource(self, uri: str) -> str:
        title = "Load session" if uri.startswith("sessions://") else RESOURCES.get(uri, "")
        return self.use(title) if self.has(title) else f"[read {uri}]"

    def tool(self, tool: str) -> str:
        title = CALLED_TOOLS.get(tool, "")
        return self.use(title) if self.has(title) else f"[call {tool}]"

    def code(self) -> str:
        return self.use("Runtime context")["runtime"]

    def install(self, monkeypatch: Any) -> None:
        async def read(server: str, uri: str) -> str:
            return self.resource(uri)

        async def run(server: str, tool: str, arguments: dict[str, Any]) -> str:
            return self.tool(tool)

        monkeypatch.setattr(mcp, "mcp_read_resource", read)
        monkeypatch.setattr(mcp, "mcp_call_tool", run)
        if self.has("Runtime context"):
            monkeypatch.setitem(globals(), "runtime_context_step", lambda session, channel, depth: self.code())


class AnsweringClient(EchoClient):
    """The offline echo client, except where the scenario has an answer."""

    def __init__(self, answers: Answers) -> None:
        self.answers = answers

    async def complete(
        self,
        node: str,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec] | None = None,
        *,
        prompt: str | None = None,
        node_id: str = "",
    ) -> Reply:
        if node not in STRUCTURED and self.answers.has(node):
            return Reply(text=self.answers.use(node))
        return await super().complete(node, model, system, messages, tools, prompt=prompt)

    async def complete_structured(
        self,
        node: str,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        *,
        prompt: str | None = None,
        node_id: str = "",
    ) -> dict[str, Any]:
        if self.answers.has(node):
            return structured.answer(schema, self.answers.use(node))  # the schema is a dict
        return await super().complete_structured(node, model, system, messages, schema, prompt=prompt)
