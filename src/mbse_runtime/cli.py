# SPDX-License-Identifier: Apache-2.0
"""`python -m <package> [activity]`: the command line of every exported package.

    from mbse_runtime.cli import main

    main("<package>")

`main` loads the package's model.json (`ir.load`; `--code scripted` loads it with its user code scripted: nothing of the
package's `steps` or `capabilities` is imported), parses the command line into a `RuntimeConfig` (nothing goes through
`os.environ`), builds one `Runtime`, runs the program and prints the final state(s) as JSON on stdout. Only here, before
the event loop starts, is LiteLLM imported and the heap frozen (`gc.freeze`): a runtime built in code (tests, embedding)
never does either.

Stopping: SIGINT (Ctrl+C), SIGTERM and, on Windows, SIGBREAK (Ctrl+Break) stop the runtime cleanly, as the IDE's
`stop` command and a lost IDE connection do (`Runtime.stop`): every `finally` runs, MCP servers are closed, the
`stopped` event goes out, "Stopped." goes to stderr. A second signal is not caught: it interrupts a shutdown that
hangs (a sync step still running in its thread).

Exit codes: 0 normally and after a stop ("Stopped."); 3 when the program's model-call budget stopped it ("Stopped:
..."), or a per-run budget cut some run short (the results are still printed); 1 for a provider key that is not set
and for an IDE that cannot be reached (one line, no traceback) and any other uncaught failure (traceback); 2 for an
unknown activity or a bad flag on the command line.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sys
from collections.abc import Callable
from typing import Any

from mbse_runtime import logs
from mbse_runtime.config import CLI_WEBHOOK_PORT, RuntimeConfig
from mbse_runtime.errors import BudgetExceeded, Stopped
from mbse_runtime.ide import IdeError
from mbse_runtime.program import Manifest
from mbse_runtime.runtime import Runtime

ManifestSource = str | Manifest | Callable[[], Manifest]


def missing_key_line(error: BaseException | None) -> str | None:
    """The line the live client left on an authentication failure for a key that is not set (anywhere in the chain)."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        line = getattr(error, "mbse_missing_key", None)
        if line:
            return line
        error = error.__cause__ or error.__context__
    return None


def parse(manifest: Manifest, argv: list[str] | None = None, environ: Any = None) -> RuntimeConfig:
    """The command line as a `RuntimeConfig` (exits 2 on an unknown activity or a bad flag)."""
    modules = manifest.modules()
    parser = argparse.ArgumentParser(prog="python -m " + (manifest.name or "workflow"), epilog="activities: " + ", ".join(modules))
    parser.add_argument("activity", nargs="?", help="the activity to run: its module or its name (default: all)")
    parser.add_argument("--model", metavar="PROVIDER/MODEL", help="the default model (MBSE_DEFAULT_MODEL)")
    parser.add_argument("--max-llm-calls", type=int, metavar="N", help="cost guard of the process, 0 = none (MBSE_MAX_LLM_CALLS)")
    parser.add_argument("--config", metavar="PATH", help="another mbse.toml (MBSE_CONFIG)")
    parser.add_argument("--events", metavar="PATH", help="write every event as one JSON line to this file (MBSE_EVENTS_FILE)")
    parser.add_argument("--ide", metavar="HOST:PORT", help="connect to the IDE channel (MBSE_IDE; token: MBSE_IDE_TOKEN)")
    parser.add_argument(
        "--code",
        choices=("run", "scripted"),
        help="scripted: user code answers from the dry-run answers, none of it runs or is imported (MBSE_CODE)",
    )
    parser.add_argument("--breakpoints", metavar="ID,ID", help="node ids (or step names) to pause before (the IDE's live run)")
    args = parser.parse_args(argv)
    activity = None
    if args.activity:
        activity = modules.get(args.activity) or next((name for name in modules.values() if name == args.activity), None)
        if activity is None:
            print(f"unknown activity '{args.activity}'; choose one of: {', '.join(modules)}", file=sys.stderr)
            raise SystemExit(2)
    if args.config and not os.path.isfile(args.config):
        parser.error(f"--config: there is no file {args.config}")
    if args.max_llm_calls is not None and args.max_llm_calls < 0:
        parser.error("--max-llm-calls: 0 (no limit) or more")
    if args.ide is not None and args.ide.rpartition(":")[2].isdigit() is False:
        parser.error("--ide: HOST:PORT")
    return RuntimeConfig(
        environ=dict(os.environ if environ is None else environ),
        config_path=args.config,
        package_root=manifest.root,
        activity=activity,
        default_model=args.model,
        max_llm_calls=args.max_llm_calls,
        default_webhook_port=CLI_WEBHOOK_PORT,
        ide=args.ide,
        events_file=args.events,
        code=args.code,
        breakpoints=tuple(n.strip() for n in (args.breakpoints or "").split(",") if n.strip()),
    )


def code_mode(argv: list[str], environ: Any) -> str:
    """Whether a command line runs the user's code ("run") or scripts it ("scripted"): --code, else MBSE_CODE. Read
    before the package is loaded, because scripted code is never imported."""
    for index, arg in enumerate(argv):
        if arg == "--code" and index + 1 < len(argv):
            return "scripted" if argv[index + 1] == "scripted" else "run"
        if arg.startswith("--code="):
            return "scripted" if arg.split("=", 1)[1] == "scripted" else "run"
    return RuntimeConfig(environ=dict(environ)).code_mode


_STOP_SIGNALS = tuple(getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGBREAK") if hasattr(signal, name))


def _catch_stop_signals(rt: Runtime, loop: asyncio.AbstractEventLoop) -> Callable[[], None]:
    """Makes SIGINT, SIGTERM and SIGBREAK stop `rt` cleanly, once; returns the function that puts the old handlers back.
    The first signal also puts them back, so a second one interrupts a shutdown that hangs."""
    previous: dict[int, Any] = {}

    def restore() -> None:
        for number, handler in previous.items():
            with contextlib.suppress(ValueError, OSError):
                signal.signal(number, handler)
        previous.clear()

    def caught(number: int, _frame: Any) -> None:
        restore()
        loop.call_soon_threadsafe(rt.stop, "signal")

    for number in _STOP_SIGNALS:
        with contextlib.suppress(ValueError, OSError):  # not the main thread, or a signal this platform cannot catch
            previous[number] = signal.signal(number, caught)
    return restore


async def _run_program(rt: Runtime, manifest: Manifest) -> dict[str, dict[str, Any]]:
    restore = _catch_stop_signals(rt, asyncio.get_running_loop())
    try:
        return await rt.run_program(manifest)
    finally:
        restore()


def run(rt: Runtime, manifest: Manifest) -> None:
    """Runs the program on `rt` in a fresh event loop, prints the results and exits with the program's code."""
    logs.setup(rt.settings)
    try:
        if rt.config.llm_mode == "live" and manifest.llm is not None:
            # LiteLLM before the event loop: imported on the loop it stalls everything for seconds, and its large,
            # permanent heap is frozen out of later collections (each would pause the loop for over 100 ms).
            from mbse_runtime.llm import litellm_client

            litellm_client.preload()
        results = asyncio.run(_run_program(rt, manifest))
    except (Stopped, KeyboardInterrupt):
        print("Stopped.", file=sys.stderr)
        raise SystemExit(0) from None
    except IdeError as error:
        print(f"IDE channel: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    except BudgetExceeded as error:
        print(f"Stopped: {error}", file=sys.stderr)
        raise SystemExit(3) from None
    except Exception as error:
        line = missing_key_line(error)
        if line is None:
            raise
        print(line, file=sys.stderr)  # a provider key that is not set: one line, no traceback (exit 1, as an uncaught error)
        raise SystemExit(1) from None
    single = manifest.single if manifest.single is not None else len(results) == 1
    print(json.dumps(next(iter(results.values())) if single else results, indent=2, default=str))
    requirement_line = manifest.requirement_line if manifest.requirement_line is not None else bool(rt.requirements.results)
    if requirement_line:
        print(rt.requirements.results_line(), file=sys.stderr)
    if rt.stopped_runs:  # a stop is never silent: the results are printed, the exit code says a run was cut short
        raise SystemExit(3)


def main(source: ManifestSource, argv: list[str] | None = None) -> None:
    """The program of a package: `python -m <package> [activity] [--model M] [--max-llm-calls N] [--config PATH]
    [--events PATH] [--ide HOST:PORT] [--code scripted] [--breakpoints ID,ID]`. `source` is the package's name (its
    model.json is loaded), or a `Manifest` (or a function returning one): tests and embeddings."""
    if isinstance(source, str):
        from mbse_runtime.ir.load import IrError, PackageNotFound, load

        scripted = code_mode(list(sys.argv[1:] if argv is None else argv), os.environ) == "scripted"
        try:
            built = load(source, scripted=scripted)
        except PackageNotFound:
            print(f"no package {source!r} on the path", file=sys.stderr)
            raise SystemExit(2) from None
        except IrError as error:
            print(error, file=sys.stderr)
            raise SystemExit(1) from None
    else:
        built = source() if callable(source) else source
    run(Runtime(parse(built, argv)), built)
