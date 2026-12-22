# SPDX-License-Identifier: Apache-2.0
"""Security, enforcement, concurrency, and resource-leak hardening tests."""

from __future__ import annotations

import asyncio
import json
import pathlib
import sys
import threading
from types import SimpleNamespace
from typing import Any

import jsonschema
import pytest

from mbse_runtime import Runtime, approvals, compose, ide, mcp, usercode, webhooks
from mbse_runtime.approvals.channels import WebhookChannel
from mbse_runtime.config import RuntimeConfig
from mbse_runtime.errors import CodeRejected
from mbse_runtime.graph import Node
from mbse_runtime.ir.load import IrError
from mbse_runtime.ir.load import build as ir_build
from mbse_runtime.ir.values import ValueRefError, compile_value
from mbse_runtime.llm import schema as llm_schema


def _minimal_model(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "ir_version": 1,
        "generated_by": "test",
        "name": "pkg",
        "project": "Test",
        "plain": False,
        "single": None,
        "requirement_line": None,
        "default_model": "openai/gpt-4o-mini",
        "mcp": {},
        "capabilities": [],
        "data_types": {},
        "blocks": [],
        "block_checks": [],
        "activities": [
            {
                "id": "act1",
                "name": "Main",
                "module": "main",
                "start": True,
                "max_steps": 50,
                "keys": [{"name": "mem", "default": [], "reducer": "append", "window": None, "per_run": False, "shared": False}],
                "entries": ["a1"],
                "nodes": [
                    {
                        "id": "a1",
                        "name": "agent1",
                        "title": "Agent 1",
                        "kind": "agent",
                        "category": "llm",
                        "guard": True,
                        "agent": {
                            "instructions": None,
                            "instructions_from": None,
                            "persona": {"role": "", "goal": "", "backstory": ""},
                            "blocks": [],
                            "model": None,
                            "model_from": None,
                            "fallbacks": None,
                            "context": [],
                            "tools": [],
                            "mcp_servers": ["srv1"],
                            "output": {"mode": "plain", "key": None, "pins": None, "schema": None},
                        },
                    }
                ],
                "edges": [],
                "regions": [],
                "triggers": [],
            }
        ],
    }
    base.update(overrides)
    return base


def test_ir_wires_mcp_server_tool_approvals_and_failing_tools(tmp_path: pathlib.Path) -> None:
    model = _minimal_model(
        mcp={
            "srv1": {
                "transport": "stdio",
                "command": "echo",
                "tools": ["danger", "flaky"],
                "tool_approvals": {"danger": {"mode": "unknown", "allow": ["danger x=1"], "memory_key": "mem"}},
                "failing_tools": ["flaky"],
            }
        }
    )
    manifest = ir_build(model, package="pkg", folder=str(tmp_path), scripted=True)
    assert manifest.llm is not None
    assert manifest.llm["server_tool_approvals"] == {"srv1": {"danger": ("unknown", ("danger x=1",), "mem")}}
    assert "tool_approvals" not in manifest.llm  # a server's tool rule is not a bare-name rule of every server
    assert manifest.llm["memory_keys"] == {"mem": True}
    assert manifest.llm["server_failing_tools"] == {"srv1": ("flaky",)}
    assert "a1" in manifest.askers


def test_prompt_reader_blocks_path_traversal(tmp_path: pathlib.Path) -> None:
    pkg_dir = tmp_path / "pkg"
    (pkg_dir / "prompts").mkdir(parents=True)
    (pkg_dir / "prompts" / "ok.md").write_text("hello", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("top-secret", encoding="utf-8")

    ok_model = _minimal_model()
    ok_model["activities"][0]["nodes"][0]["agent"]["instructions"] = "prompts/ok.md"
    ok_model["activities"][0]["nodes"][0]["agent"]["context"] = [{"kind": "instructions", "role": "system"}]
    ir_build(ok_model, package="pkg", folder=str(pkg_dir), scripted=True)

    escape_model = _minimal_model()
    escape_model["activities"][0]["nodes"][0]["agent"]["instructions"] = "../secret.txt"
    escape_model["activities"][0]["nodes"][0]["agent"]["context"] = [{"kind": "instructions", "role": "system"}]
    with pytest.raises(IrError, match="escapes"):
        ir_build(escape_model, package="pkg", folder=str(pkg_dir), scripted=True)

    abs_model = _minimal_model()
    abs_model["activities"][0]["nodes"][0]["agent"]["instructions"] = str(tmp_path / "secret.txt")
    abs_model["activities"][0]["nodes"][0]["agent"]["context"] = [{"kind": "instructions", "role": "system"}]
    with pytest.raises(IrError, match="relative"):
        ir_build(abs_model, package="pkg", folder=str(pkg_dir), scripted=True)


def test_compile_value_blocks_dunder_expression_lookup() -> None:
    ns = SimpleNamespace(e_1=lambda _s: 42, _private=lambda _s: 1)
    assert compile_value({"kind": "expr", "id": "e_1"}, ns)({}) == 42
    for bad in ("__builtins__", "__class__", "_private", "not valid"):
        with pytest.raises(ValueRefError):
            compile_value({"kind": "expr", "id": bad}, ns)


def test_usercode_gate_rejects_top_level_code_varargs_and_async() -> None:
    rt = Runtime()
    with rt.activate():
        with pytest.raises(CodeRejected, match="async"):
            usercode.run_code(
                "s", lambda x: x, {"x": 1}, "return x", patch="async def f(x):\n    return x\n", signature="def f(x):", pins=("x",)
            )
        with pytest.raises(CodeRejected, match="top-level"):
            usercode.run_code(
                "s",
                lambda x: x,
                {"x": 1},
                "return x",
                patch="def f(x):\n    return x\nimport os\nos.getcwd()\n",
                signature="def f(x):",
                pins=("x",),
            )
        with pytest.raises(CodeRejected, match=r"\*args"):
            usercode.run_code(
                "s", lambda x: x, {"x": 1}, "return x", patch="def f(x, *args):\n    return x\n", signature="def f(x):", pins=("x",)
            )
        with pytest.raises(CodeRejected, match=r"\*args"):
            usercode.run_code(
                "s", lambda x: x, {"x": 1}, "return x", patch="def f(x, **kwargs):\n    return x\n", signature="def f(x):", pins=("x",)
            )
    rt.close()


def test_usercode_isolated_scrubs_secrets_and_cache_is_runtime_scoped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "super-secret-openai")
    monkeypatch.setenv("MBSE_IDE_TOKEN", "secret-ide-token")
    monkeypatch.setenv("CUSTOM_SECRET", "top-secret")

    src = "def f(x):\n    import os\n    return [os.environ.get('OPENAI_API_KEY'), os.environ.get('MBSE_IDE_TOKEN'), os.environ.get('CUSTOM_SECRET'), x]\n"
    rt1 = Runtime()
    rt2 = Runtime()
    with rt1.activate():
        res = usercode.run_code("s", lambda x: x, {"x": 7}, "return x", patch=src, signature="def f(x):", pins=("x",))
        assert res == [None, None, None, 7]
        assert len(rt1.gated_code) == 1
        assert len(rt2.gated_code) == 0
        # Different examples must NOT reuse a cached gate result from weaker examples.
        with pytest.raises(CodeRejected, match="test case 1 failed"):
            usercode.run_code(
                "s",
                lambda x: x,
                {"x": 7},
                "return x",
                patch=src,
                signature="def f(x):",
                pins=("x",),
                examples=(({"x": 7}, "wrong"),),
            )
    rt1.close()
    rt2.close()


async def _raw_http(port: int, raw: bytes) -> tuple[int, bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(raw)
    await writer.drain()
    response = await reader.read()
    writer.close()
    await writer.wait_closed()
    head, _, payload = response.partition(b"\r\n\r\n")
    return int(head.split()[1]), payload


def test_webhooks_csrf_header_limits_trailers_queue_full_and_connection_cap() -> None:
    async def scenario() -> None:
        rt = Runtime()
        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
        rt.webhooks.register("/hook", queue)
        port = await rt.webhooks.start(0)
        try:
            # Cross-origin browser CSRF rejected
            code, _ = await _raw_http(
                port, b"POST /hook HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nContent-Length: 2\r\n\r\n{}"
            )
            assert code == 403
            code, _ = await _raw_http(
                port, b"POST /hook HTTP/1.1\r\nHost: 127.0.0.1\r\nSec-Fetch-Site: cross-site\r\nContent-Length: 2\r\n\r\n{}"
            )
            assert code == 403
            # Loopback Origin and curl-style plain text (no Origin, no Content-Type) allowed
            code, _ = await _raw_http(
                port, b"POST /hook HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:8765\r\nContent-Length: 5\r\n\r\nhello"
            )
            assert code == 202
            # QueueFull returns 429
            code, _ = await _raw_http(port, b"POST /hook HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 4\r\n\r\nfull")
            assert code == 429
            assert queue.get_nowait() == "hello"
            # Duplicate-header count bypass rejected (> 100 identical header lines)
            dup = b"".join(b"X-Dup: 1\r\n" for _ in range(webhooks.MAX_HEADERS + 1))
            code, _ = await _raw_http(port, b"POST /hook HTTP/1.1\r\n" + dup + b"Content-Length: 0\r\n\r\n")
            assert code == 400
            # Excess chunked trailers rejected
            trailers = b"".join(b"X-T: 1\r\n" for _ in range(webhooks.MAX_HEADERS + 1))
            code, _ = await _raw_http(port, b"POST /hook HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n" + trailers + b"\r\n")
            assert code == 400
        finally:
            await rt.webhooks.stop()

        # Connection cap returns 503
        capped = webhooks.WebhookServer(rt, max_connections=0)
        capped.register("/hook", queue)
        capped_port = await capped.start(0)
        try:
            code, _ = await _raw_http(capped_port, b"POST /hook HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n")
            assert code == 503
        finally:
            await capped.stop()
            rt.close()

    asyncio.run(scenario())


def test_webhook_channel_fails_closed_on_missing_secret_and_unservable_port(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    cfg = tmp_path / "mbse.toml"
    cfg.write_text('[approvals.webhook]\nurl = "http://127.0.0.1:1/hook"\nsecret_env = "MISSING_WEBHOOK_SECRET"\n', encoding="utf-8")
    monkeypatch.delenv("MISSING_WEBHOOK_SECRET", raising=False)

    async def scenario() -> Any:
        rt = Runtime(RuntimeConfig(config_path=str(cfg), default_webhook_port=0))
        with rt.activate():
            # Without a timeout, a failing channel must return False and settle to default rather than hang forever.
            answer = await approvals.ask("n1", "Approve", "go?", channels=["webhook"], default="safe-default")
        await rt.webhooks.stop()
        rt.close()
        return answer

    assert asyncio.run(scenario()) == "safe-default"

    async def unservable() -> bool:
        rt = Runtime(RuntimeConfig(environ={"MBSE_APPROVAL_WEBHOOK_URL": "http://127.0.0.1:1/hook"}))

        async def fail_serve() -> bool:
            return False

        monkeypatch.setattr(rt.webhooks, "ensure_serving", fail_serve)
        channel = WebhookChannel(rt)
        req = approvals.ApprovalRequest(
            id="r1",
            key=("Main#1", "n1", 1),
            node="n1",
            name="N",
            question="q?",
            options=(),
            strict=False,
            default=None,
            expires_at=None,
            channels=("webhook",),
            token="tok",
        )
        ok = await channel.send(req)
        rt.close()
        return ok

    assert asyncio.run(unservable()) is False


def test_llm_schema_guards_cyclic_refs() -> None:
    cyclic: dict[str, Any] = {"$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}, "$ref": "#/$defs/A"}
    with pytest.raises(ValueError, match="cyclic"):
        llm_schema.default_of(cyclic, cyclic)

    recursive_obj: dict[str, Any] = {
        "$defs": {"Node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}},
        "type": "object",
        "properties": {"root": {"$ref": "#/$defs/Node"}},
    }
    with pytest.raises(ValueError, match="cyclic"):
        llm_schema.fields(recursive_obj)


def test_mcp_rpc_timeout_and_argument_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        rt = Runtime(RuntimeConfig(environ={"MBSE_LLM": "live", "MBSE_MCP": "live", "MBSE_MCP_TIMEOUT": "0.05"}))
        tool = SimpleNamespace(
            name="add",
            description="adds",
            inputSchema={"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
            annotations=None,
        )

        class FakeSession:
            async def list_tools(self, *, params: Any = None) -> Any:
                return SimpleNamespace(tools=[tool], nextCursor=None)

            async def call_tool(self, _name: str, _args: dict[str, Any]) -> Any:
                await asyncio.sleep(5)

        class FakeServer(mcp.ServerConnection):
            async def ensure(self) -> Any:
                return self.session

        class FakeUse:
            def __init__(self) -> None:
                self.srv = FakeServer("srv", {}, 5.0, call_timeout=0.05)
                self.srv.session = FakeSession()

            async def __aenter__(self) -> Any:
                return self.srv

            async def __aexit__(self, *_exc: object) -> None:
                pass

        monkeypatch.setattr(rt.mcp, "use", lambda _name: FakeUse())
        with rt.activate():
            specs = await mcp.load_mcp_tools(["srv"])
            assert len(specs) == 1
            with pytest.raises(jsonschema.ValidationError):
                await specs[0].ainvoke({"a": "not-an-int"})
            with pytest.raises(mcp.McpTimeoutError, match="timed out"):
                await specs[0].ainvoke({"a": 1})
        rt.close()

    asyncio.run(scenario())


def test_compose_map_items_deep_copies_state_per_worker() -> None:
    async def worker(state: dict[str, Any]) -> dict[str, Any]:
        state["bag"].append(state["item"])
        await asyncio.sleep(0.01)
        return {"seen": list(state["bag"])}

    async def scenario() -> list[dict[str, Any]]:
        rt = Runtime()
        with rt.activate():
            results = await compose.map_items(rt, {"bag": ["base"]}, [1, 2, 3], [Node("w", worker)], item_key="item", team="t")
        rt.close()
        return results

    results = asyncio.run(scenario())
    assert results == [{"seen": ["base", 1]}, {"seen": ["base", 2]}, {"seen": ["base", 3]}]


def test_line_writer_cross_thread_flush_and_hooks_sys_modules_cleanup(tmp_path: pathlib.Path) -> None:
    async def scenario() -> bytes:
        written: list[bytes] = []

        async def write(data: bytes) -> None:
            written.append(data)

        writer = ide.LineWriter(write)
        done = threading.Event()

        def from_thread() -> None:
            writer.put("from-thread")
            done.set()

        t = threading.Thread(target=from_thread)
        t.start()
        done.wait(5)
        assert await writer.flush(2.0) is True
        await writer.close()
        t.join(5)
        return b"".join(written)

    assert asyncio.run(scenario()) == b"from-thread\n"

    hook_file = tmp_path / "hooks.py"
    hook_file.write_text("VALUE = 1\n", encoding="utf-8")
    rt = Runtime()
    rt.hooks.load_file(str(hook_file))
    assert rt.hooks.module is not None
    mod_name = rt.hooks.module.__name__
    assert mod_name in sys.modules
    rt.close()
    assert mod_name not in sys.modules


def test_ide_disconnects_on_newline_free_oversized_input(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ide, "MAX_MESSAGE", 128)

    async def scenario() -> None:
        disconnected = asyncio.Event()

        async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            hello = json.loads(await reader.readline())
            reply = json.dumps({"jsonrpc": "2.0", "id": hello["id"], "result": {"protocol": ide.PROTOCOL}}) + "\n"
            writer.write(reply.encode())
            await writer.drain()
            writer.write(b"x" * 1024)  # newline-free input exceeding MAX_MESSAGE
            await writer.drain()
            await asyncio.sleep(0.3)
            writer.close()

        server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        conn = await ide.IdeConnection.open(None, f"127.0.0.1:{port}", "tok")
        conn.lost = disconnected.set
        await asyncio.wait_for(disconnected.wait(), 2.0)
        await conn.close(0.5)
        server.close()
        await server.wait_closed()

    asyncio.run(scenario())
