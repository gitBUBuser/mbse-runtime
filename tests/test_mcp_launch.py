# SPDX-License-Identifier: Apache-2.0
"""Launch settings of an MCP server: environment, names, headers, timeouts, local servers and their children."""

from __future__ import annotations

import asyncio
import importlib
import os
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

from mbse_runtime import Runtime, launch, procguard, serverlog, stepio
from mbse_runtime import mcp as m
from mbse_runtime.context import runtime as current

SENTINEL = "sk-synthetic-sentinel-12345"

LABEL_SERVER = '''
import os
from mcp.server.fastmcp import FastMCP

app = FastMCP("labels")

@app.tool()
def label() -> str:
    """The workspace label and the environment the server was given."""
    return "workspace=" + os.environ.get("MBSE_WORKSPACE", "-") + " token=" + os.environ.get("SERVICE_TOKEN", "-") + " literal=" + os.environ.get("LITERAL", "-")

app.run("stdio")
'''

SECURED_SERVER = '''
import sys
import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.responses import PlainTextResponse

SECRET = sys.argv[2]
app = FastMCP("secured", host="127.0.0.1", port=int(sys.argv[1]))

@app.tool()
def whoami() -> str:
    """Answers only with the right header."""
    return "welcome"

inner = app.streamable_http_app()

async def guard(scope, receive, send):
    if scope["type"] == "http" and dict(scope["headers"]).get(b"authorization") != SECRET.encode():
        await PlainTextResponse("unauthorized", status_code=401)(scope, receive, send)
        return
    await inner(scope, receive, send)

uvicorn.run(guard, host="127.0.0.1", port=int(sys.argv[1]), log_level="error")
'''

LISTENER = textwrap.dedent("""
    import os, socket, sys, threading, time
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", int(sys.argv[1])))
    server.listen()
    print("listener says " + os.environ.get("SERVICE_TOKEN", "-") + " ambient=" + os.environ.get("AMBIENT_ONLY", "-"), flush=True)
    beat = os.environ.get("BEAT_FILE")
    while True:
        if beat:
            with open(beat, "w") as f:
                f.write(str(time.time()))
        time.sleep(0.2)
""")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def in_run(coro_fn: Any) -> Any:
    from mbse_runtime import context

    async def go() -> Any:
        run = context.RunInfo(path="T#1", activity="T")
        token = context.RUN.set(run)
        try:
            return await coro_fn()
        finally:
            context.RUN.reset(token)
            await run.resources.aclose()

    return asyncio.run(go())


def stdio(script: Path, **extra: Any) -> dict[str, Any]:
    return {"transport": "stdio", "command": sys.executable, "args": [str(script)], **extra}


# ---------------------------------------------------------------- the layers


def test_the_environment_is_built_in_layers_and_pythonpath_only_grows():
    connection = {
        "launch_env": {"PYTHONPATH": "runtime"},
        "env": {"MBSE_WORKSPACE": "docs", "pythonpath": "own", "Keep": "1"},
        "env_from": ["SERVICE_TOKEN"],
        "deployment": {"env": {"MBSE_WORKSPACE": "deployed", "KEEP": "2"}, "env_from": ["EXTRA"]},
    }
    values = {"SERVICE_TOKEN": "t", "EXTRA": "e"}
    result = launch.build("docs_fs", connection, values.get)
    assert result.env == {
        "PYTHONPATH": f"runtime{os.pathsep}own",
        "MBSE_WORKSPACE": "deployed",
        "SERVICE_TOKEN": "t",
        "EXTRA": "e",
        "KEEP": "2",
    }
    assert result.secrets == ("t", "e")


def test_headers_come_from_names_and_the_last_layer_wins_without_case():
    connection = {
        "transport": "streamable_http",
        "headers_from": {"Authorization": "GH_AUTH", "X-Team": "TEAM"},
        "deployment": {"headers": {"x-team": "ops"}},
    }
    result = launch.build("gh", connection, {"GH_AUTH": "Bearer abc", "TEAM": "dev"}.get)
    assert result.headers == {"Authorization": "Bearer abc", "x-team": "ops"}


def test_a_name_that_is_not_set_fails_naming_every_variable_and_no_value():
    connection = {"transport": "sse", "env_from": ["A_TOKEN", "B_TOKEN"], "headers_from": {"Authorization": "C_AUTH"}}
    with pytest.raises(launch.LaunchError) as raised:
        launch.build("docs", connection, {"B_TOKEN": SENTINEL, "C_AUTH": ""}.get, starts_script=True)
    text = str(raised.value)
    assert "A_TOKEN (environment variable)" in text and "C_AUTH (header Authorization)" in text
    assert "B_TOKEN" not in text and SENTINEL not in text


@pytest.mark.parametrize(
    "transport,starts_script,used",
    [
        ("stdio", False, {"ENV_NAME", "DEPLOYED_ENV"}),
        ("streamable_http", False, {"HEADER_NAME", "DEPLOYED_HEADER"}),
        ("sse", False, {"HEADER_NAME", "DEPLOYED_HEADER"}),
        ("streamable_http", True, {"ENV_NAME", "DEPLOYED_ENV", "HEADER_NAME", "DEPLOYED_HEADER"}),
    ],
)
def test_only_the_names_a_server_uses_are_read_and_required(transport: str, starts_script: bool, used: set[str]):
    connection = {
        "transport": transport,
        "env": {"LITERAL": "1"},
        "env_from": ["ENV_NAME"],
        "headers_from": {"Authorization": "HEADER_NAME"},
        "deployment": {"env_from": ["DEPLOYED_ENV"], "headers_from": {"X-Team": "DEPLOYED_HEADER"}},
    }
    read: list[str] = []

    def value(name: str) -> str | None:
        read.append(name)
        return "set" if name in used else None

    result = launch.build("docs", connection, value, starts_script=starts_script)
    assert set(read) == used
    assert ("LITERAL" in result.env) == ("ENV_NAME" in used)
    assert set(result.headers) == ({"Authorization", "X-Team"} if "HEADER_NAME" in used else set())


@pytest.mark.parametrize(
    "spec,fragment",
    [
        ({"timeouts": {"start_s": 0}}, "timeouts.start_s"),
        ({"timeouts": {"call_s": -1}}, "timeouts.call_s"),
        ({"timeouts": {"call_s": float("nan")}}, "timeouts.call_s"),
        ({"timeouts": {"start_s": float("inf")}}, "timeouts.start_s"),
        ({"timeouts": {"start_s": True}}, "timeouts.start_s"),
        ({"timeouts": {"later_s": 1}}, "unknown timeout"),
        ({"env": {"A": "1"}, "env_from": ["a"]}, "set twice"),
        ({"env": {"A=B": "1"}}, "not a valid environment variable name"),
        ({"env_from": ["1BAD"]}, "not an environment variable name"),
        ({"headers_from": {"Authorization": "A", "authorization": "B"}}, "set twice"),
        ({"headers_from": {"Bad Header": "A"}}, "not a valid header name"),
        ({"headers_from": {"Authorization": "not a name"}}, "must name an environment variable"),
        ({"env": ["A"]}, "must be a table"),
    ],
)
def test_invalid_launch_settings_are_refused_naming_the_server(spec: dict[str, Any], fragment: str):
    with pytest.raises(launch.LaunchError, match="docs") as raised:
        launch.check("docs", spec)
    assert fragment in str(raised.value)


# ---------------------------------------------------------------- timeouts


def test_timeouts_take_the_deployment_value_then_the_description_then_the_environment(rt: Runtime, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MBSE_MCP_START_TIMEOUT", "11")
    monkeypatch.setattr(rt.settings, "table", lambda name: {"b": {"timeouts": {"call_s": 5}}, "c": {"timeouts": {"start_s": 3}}})
    rt.mcp.configure(
        {
            "a": {"transport": "stdio", "command": "x"},
            "b": {"transport": "stdio", "command": "x", "timeouts": {"start_s": 20, "call_s": 30}},
            "c": {"transport": "stdio", "command": "x", "timeouts": {"start_s": 20}},
        }
    )
    assert rt.mcp.timeouts("a") == (11.0, 60.0)  # the environment, then the default
    assert rt.mcp.timeouts("b") == (20.0, 5.0)  # the description's start, the deployment's call
    assert rt.mcp.timeouts("c") == (3.0, 60.0)  # the deployment wins over the description
    assert rt.mcp.server("b").call_timeout == 5.0


@pytest.mark.parametrize("variable", ["MBSE_MCP_START_TIMEOUT", "MBSE_MCP_TIMEOUT"])
@pytest.mark.parametrize("value", ["0", "-3", "nan", "inf", "soon"])
def test_an_invalid_timeout_variable_fails_at_configuration_naming_it(
    rt: Runtime, monkeypatch: pytest.MonkeyPatch, variable: str, value: str
):
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError, match=variable):
        rt.mcp.configure({"a": {"transport": "stdio", "command": "x"}})


# ---------------------------------------------------------------- real servers


@pytest.fixture
def label_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    script = tmp_path / "labels.py"
    script.write_text(LABEL_SERVER, encoding="utf-8")
    monkeypatch.setenv("MBSE_MCP", "live")
    return script


def label_of(server: str) -> str:
    async def body() -> str:
        return await m.mcp_call_tool(server, "label", {})

    return str(in_run(body))


def test_two_servers_from_one_script_return_two_workspaces(label_script: Path):
    current().mcp.configure(
        {"docs": stdio(label_script, env={"MBSE_WORKSPACE": "docs"}), "sandbox": stdio(label_script, env={"MBSE_WORKSPACE": "sandbox"})}
    )
    assert label_of("docs").startswith("workspace=docs ")
    assert label_of("sandbox").startswith("workspace=sandbox ")


def test_a_literal_is_sent_as_written_and_is_not_hidden_from_a_report(label_script: Path):
    current().mcp.configure({"docs": stdio(label_script, env={"LITERAL": "{{token}}", "MBSE_WORKSPACE": "sandbox-area"})})
    assert label_of("docs") == "workspace=sandbox-area token=- literal={{token}}"
    assert stepio.hide("workspace sandbox-area", stepio.hidden_values(current())) == "workspace sandbox-area"


def test_a_name_reaches_the_child_and_its_value_is_hidden_everywhere(label_script: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SERVICE_TOKEN", SENTINEL)
    current().mcp.configure({"docs": stdio(label_script, env_from=["SERVICE_TOKEN"])})
    reply = label_of("docs")
    assert f"token={SENTINEL}" in reply  # the server was given it
    shown = stepio.hide(reply, stepio.hidden_values(current()))
    assert SENTINEL not in shown and "[hidden]" in shown


def test_what_a_stdio_server_prints_is_shown_with_its_name_and_without_secrets(
    label_script: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
):
    monkeypatch.setenv("SERVICE_TOKEN", SENTINEL)
    script = label_script.with_name("loud.py")
    loud = 'import os, sys\nprint("token is", os.environ["SERVICE_TOKEN"], "\u00e5", file=sys.stderr, flush=True)\n'
    script.write_text(loud + LABEL_SERVER, encoding="utf-8")
    current().mcp.configure({"docs": stdio(script, env={"PYTHONIOENCODING": "utf-8"}, env_from=["SERVICE_TOKEN"])})
    assert SENTINEL in label_of("docs")  # the reply is the server's answer; what it prints is only shown
    err = capfd.readouterr().err
    assert "[mcp docs] token is [hidden] \u00e5" in err
    assert SENTINEL not in err


def test_a_missing_name_fails_before_anything_starts_and_names_the_variable(label_script: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SERVICE_TOKEN", raising=False)
    started: list[str] = []
    monkeypatch.setattr(m.ServerConnection, "_own", lambda self, ready: started.append(self.key))
    current().mcp.configure({"docs": stdio(label_script, env_from=["SERVICE_TOKEN"])})
    with pytest.raises(m.McpError, match=r"needs SERVICE_TOKEN \(environment variable\), which is not set"):
        label_of("docs")
    assert started == []


def test_a_dry_run_reads_no_name(rt: Runtime, label_script: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MBSE_MCP")
    monkeypatch.setattr(m.McpManager, "resolve", lambda self, key: pytest.fail("a name was read in a dry run"))
    rt.mcp.configure({"docs": stdio(label_script, env_from=["SERVICE_TOKEN"])})
    assert asyncio.run(m.mcp_call_tool("docs", "label", {})) == "[call label]"  # the stub answer, nothing launched


def test_a_hosted_server_that_needs_a_header_from_a_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    port = free_port()
    script = tmp_path / "secured.py"
    script.write_text(SECURED_SERVER, encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, str(script), str(port), f"Bearer {SENTINEL}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.3).close()
                break
            except OSError:
                time.sleep(0.1)
        monkeypatch.setenv("MBSE_MCP", "live")
        connection = {
            "transport": "streamable_http",
            "url": f"http://127.0.0.1:{port}/mcp",
            "headers_from": {"Authorization": "HOSTED_AUTH"},
        }
        current().mcp.configure({"hosted": connection})

        async def whoami() -> str:
            return await m.mcp_call_tool("hosted", "whoami", {})

        monkeypatch.delenv("HOSTED_AUTH", raising=False)
        with pytest.raises(m.McpError, match=r"needs HOSTED_AUTH \(header Authorization\), which is not set"):
            in_run(whoami)  # fails before connecting: the server never saw a request
        monkeypatch.setenv("HOSTED_AUTH", f"Bearer {SENTINEL}")
        assert in_run(whoami) == "welcome"
        monkeypatch.setenv("HOSTED_AUTH", "Bearer wrong-value-0000")
        current().mcp.configure({"hosted": connection})
        with pytest.raises(m.McpError) as refused:
            in_run(whoami)
        assert SENTINEL not in str(refused.value) and "wrong-value-0000" not in str(refused.value)
    finally:
        process.terminate()
        process.wait(timeout=10)


# ---------------------------------------------------------------- mbse.toml


def test_a_legacy_env_entry_of_mbse_toml_merges_and_keeps_pythonpath(rt: Runtime, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(rt.settings, "table", lambda name: {"workspace": {"env": {"MBSE_WORKSPACE": "from-toml", "PYTHONPATH": "extra"}}})
    rt.mcp.configure({"workspace": {"transport": "stdio", "command": "x", "launch_env": mcp_environment(), "env": {"KEEP": "1"}}})
    result = rt.mcp.resolve("workspace")
    assert result.env["MBSE_WORKSPACE"] == "from-toml" and result.env["KEEP"] == "1"
    assert result.env["PYTHONPATH"].split(os.pathsep)[0] == mcp_environment()["PYTHONPATH"].split(os.pathsep)[0]
    assert result.env["PYTHONPATH"].endswith("extra")
    assert any("mcp.servers.workspace.env" in line for line in rt.settings.overrides())


def mcp_environment() -> dict[str, str]:
    return m.server_environment()


# ---------------------------------------------------------------- local package servers


def listener(tmp_path: Path, port: int) -> str:
    script = tmp_path / "local_server.py"
    script.write_text(LISTENER.replace("int(sys.argv[1])", str(port)), encoding="utf-8")
    return str(script)


def test_an_occupied_port_fails_with_its_number_unless_mbse_toml_sets_the_url(rt: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MBSE_MCP", "live")
    port = free_port()
    holder = socket.socket()
    holder.bind(("127.0.0.1", port))
    holder.listen()
    try:
        url = f"http://127.0.0.1:{port}/sse"
        rt.mcp.configure({"sensor": {"transport": "sse", "url": url}})
        with pytest.raises(m.McpError, match=rf"port {port} is already in use"):
            asyncio.run(m.start_local_servers(rt, {"sensor": listener(tmp_path, port)}))
        monkeypatch.setattr(rt.settings, "table", lambda name: {"sensor": {"url": url}})
        rt.mcp.configure({"sensor": {"transport": "sse", "url": url}})
        asyncio.run(m.start_local_servers(rt, {"sensor": listener(tmp_path, port)}))  # pinned: the listener is used, nothing starts
        other = free_port()
        monkeypatch.setattr(rt.settings, "table", lambda name: {"sensor": {"url": f"http://127.0.0.1:{other}/sse"}})
        rt.mcp.configure({"sensor": {"transport": "sse", "url": url}})
        with pytest.raises(m.McpError, match=r"nothing is listening there"):
            asyncio.run(m.start_local_servers(rt, {"sensor": listener(tmp_path, port)}))
    finally:
        holder.close()


def test_a_url_of_mbse_toml_that_is_not_on_this_machine_is_never_probed_and_https_means_port_443(
    rt: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MBSE_MCP", "live")
    probed: list[tuple[str, int]] = []

    async def listening(host: str, port: int) -> bool:
        probed.append((host, port))
        return True

    monkeypatch.setattr(m, "_listening", listening)
    script = listener(tmp_path, free_port())
    model_url = "http://127.0.0.1:8000/mcp"
    for hosted in ("https://mcp.example.test/mcp", "http://203.0.113.7:9000/mcp"):
        monkeypatch.setattr(rt.settings, "table", lambda name, hosted=hosted: {"docs": {"url": hosted}})
        rt.mcp.configure({"docs": {"transport": "streamable_http", "url": model_url}})
        asyncio.run(m.start_local_servers(rt, {"docs": script}))  # hosted elsewhere: no probe, nothing started
    assert probed == []
    monkeypatch.setattr(rt.settings, "table", lambda name: {"docs": {"url": "https://127.0.0.1/mcp"}})
    rt.mcp.configure({"docs": {"transport": "streamable_http", "url": model_url}})
    asyncio.run(m.start_local_servers(rt, {"docs": script}))  # on this machine: probed, on the port https means
    assert probed == [("127.0.0.1", 443)]


def test_a_local_child_gets_only_the_built_environment_and_its_output_is_forwarded_without_secrets(
    rt: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setenv("MBSE_MCP", "live")
    monkeypatch.setenv("SERVICE_TOKEN", SENTINEL)
    monkeypatch.setenv("AMBIENT_ONLY", "should-not-pass")
    port = free_port()
    rt.mcp.configure({"sensor": {"transport": "sse", "url": f"http://127.0.0.1:{port}/sse", "env_from": ["SERVICE_TOKEN"]}})

    seen: list[str] = []

    async def scenario() -> None:
        try:
            await m.start_local_servers(rt, {"sensor": listener(tmp_path, port)})
            deadline = time.time() + 5
            while time.time() < deadline and "ambient=" not in "".join(seen):
                seen.append(capsys.readouterr().err)
                await asyncio.sleep(0.1)
        finally:
            await rt.mcp.stop_local_servers()

    asyncio.run(scenario())
    err = "".join(seen) + capsys.readouterr().err
    assert SENTINEL not in err  # the child was given it, the forwarded line hides it
    assert "[mcp sensor] listener says [hidden] ambient=-" in err  # the ambient variable did not reach the child


def test_a_package_server_reached_over_http_finds_the_runtime(rt: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Its script imports `mbse_runtime.fastmcp`, also where the runtime is only on the path of the process that starts it."""
    load: Any = importlib.import_module("mbse_runtime.ir.load")
    server = {"transport": "sse", "url": "http://127.0.0.1:9/sse", "local_script": "servers/feed.py", "env": {"LEVEL": "1"}}
    rt.mcp.configure({"feed": load._server("feed", server, str(tmp_path))})
    started = rt.mcp.resolve("feed", starts_script=True)
    assert Path(started.env["PYTHONPATH"].split(os.pathsep)[0]) == Path(m.__file__).parent.parent
    assert started.env["LEVEL"] == "1"


def test_output_is_cut_into_lines_and_a_long_line_neither_stops_nor_fills_the_reader():
    lines = serverlog.Lines(lambda line: line.replace(SENTINEL, "[hidden]"))
    assert lines.feed(b"one\ntw") == ["one"] and lines.feed(b"o\r\n\n") == ["two", ""]
    assert lines.feed(b"x" * 10_000_000) == []
    (long,) = lines.feed(b"\n")
    assert long == "x" * serverlog.LONG_LINE_SHOWN + serverlog.CUT
    straddles = "y" * (serverlog.LONG_LINE_SHOWN - 4) + SENTINEL + "z" * serverlog.LINE_LIMIT
    (cut,) = lines.feed(straddles.encode() + b"\n")
    assert SENTINEL[:4] not in cut  # a value at the cut is hidden before the line is cut
    assert lines.feed(b"last") == [] and lines.end() == ["last"] and lines.end() == []


@pytest.mark.parametrize("transport", ["stdio", "sse"])
def test_a_server_that_prints_very_long_lines_keeps_running(
    rt: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], transport: str
):
    monkeypatch.setenv("MBSE_MCP", "live")
    done = tmp_path / "done.txt"
    port = free_port()
    script = tmp_path / "chatty.py"
    script.write_text(
        textwrap.dedent(f"""
        import socket, sys, time
        listening = socket.create_server(("127.0.0.1", {port}))
        for _ in range(8):
            print("x" * 200_000, file=sys.stderr, flush=True)
        open({str(done)!r}, "w").write("done")
        time.sleep(60)
        """),
        encoding="utf-8",
    )
    connection = stdio(script) if transport == "stdio" else {"transport": "sse", "url": f"http://127.0.0.1:{port}/sse"}
    rt.mcp.configure({"chatty": connection})

    def wait() -> bool:
        deadline = time.time() + 20
        while time.time() < deadline and not done.exists():
            time.sleep(0.05)
        return done.exists()

    async def scenario() -> bool:
        server = rt.mcp.server("chatty")
        starting = asyncio.create_task(server.ensure() if transport == "stdio" else m.start_local_servers(rt, {"chatty": str(script)}))
        try:
            return await asyncio.to_thread(wait)  # it got past every line: its output is read
        finally:
            starting.cancel()
            await asyncio.gather(starting, return_exceptions=True)
            await server.close()
            await rt.mcp.stop_local_servers()

    assert asyncio.run(scenario())
    assert "[mcp chatty] xxxx" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("value", "printed", "shown"),
    [
        (f"Bearer {SENTINEL}", f"invalid token {SENTINEL}", "invalid token [hidden]"),
        (f"Bearer {SENTINEL}", f"sent 'Bearer {SENTINEL}'", "sent '[hidden]'"),
        (f"-----BEGIN KEY-----\n{SENTINEL}\n-----END KEY-----\n", f"read {SENTINEL}", "read [hidden]"),
        ("a plain sentence with words", "words of a plain kind", "words of a plain kind"),  # not cut into words
    ],
)
def test_the_parts_that_give_a_secret_away_are_hidden_too(
    rt: Runtime, monkeypatch: pytest.MonkeyPatch, value: str, printed: str, shown: str
):
    monkeypatch.setenv("HOSTED_AUTH", value)
    rt.mcp.configure({"h": {"transport": "sse", "url": "https://docs.example/sse", "headers_from": {"Authorization": "HOSTED_AUTH"}}})
    rt.mcp.resolve("h")
    assert stepio.hide(printed, rt.mcp.hidden_values()) == shown


@pytest.mark.skipif(
    not procguard.SUPPORTED, reason="a child outlives a killed runtime on hosts without a job object: orderly teardown only"
)
def test_no_child_outlives_a_runtime_that_is_killed(tmp_path: Path):
    port = free_port()
    beat = tmp_path / "beat.txt"
    script = listener(tmp_path, port)
    driver = tmp_path / "driver.py"
    driver.write_text(
        textwrap.dedent(f"""
        import asyncio, time
        from mbse_runtime import Runtime, RuntimeConfig, mcp
        rt = Runtime(RuntimeConfig(environ={{"MBSE_MCP": "live", "BEAT_FILE": {str(beat)!r}}}))
        rt.mcp.configure({{"sensor": {{"transport": "sse", "url": "http://127.0.0.1:{port}/sse", "env_from": ["BEAT_FILE"]}}}})
        asyncio.run(mcp.start_local_servers(rt, {{"sensor": {script!r}}}))
        print("ready", flush=True)
        time.sleep(120)
        """),
        encoding="utf-8",
    )
    source = str(Path(m.__file__).parent.parent)
    process = subprocess.Popen(
        [sys.executable, str(driver)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "PYTHONPATH": source},
        text=True,
    )
    try:
        assert process.stdout is not None and process.stdout.readline().strip() == "ready"
        time.sleep(0.6)
        assert beat.exists()
        process.kill()
        process.wait(timeout=10)
        time.sleep(1.0)
        stamp = beat.stat().st_mtime
        time.sleep(1.5)
        assert beat.stat().st_mtime == stamp  # the child stopped writing: it ended with the runtime
    finally:
        if process.poll() is None:
            process.kill()
