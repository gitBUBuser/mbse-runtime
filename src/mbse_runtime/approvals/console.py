# SPDX-License-Identifier: Apache-2.0
"""The console channel: a prompt on stdin, one at a time; piped input works; withdrawn on EOF. Never used when an IDE
is attached: the IDE asks."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
import weakref
from typing import TYPE_CHECKING, Any

from mbse_runtime.approvals.request import ApprovalRequest, parse_answer

if TYPE_CHECKING:
    from mbse_runtime.approvals.broker import ApprovalBroker


async def read_line(prompt: str) -> str:
    """input() on a daemon thread: a prompt nobody answers must not keep the process alive at exit."""
    loop = asyncio.get_running_loop()
    done: asyncio.Future[str] = loop.create_future()

    def deliver(result: Any) -> None:
        if done.done():
            return
        if isinstance(result, BaseException):
            done.set_exception(result)
        else:
            done.set_result(result)

    def read() -> None:
        try:
            result: Any = input(prompt)
        except (EOFError, KeyboardInterrupt, OSError) as error:  # EOFError, KeyboardInterrupt, ...
            result = error
        with contextlib.suppress(RuntimeError):  # the loop is gone
            loop.call_soon_threadsafe(deliver, result)

    threading.Thread(target=read, name="mbse-approval-console", daemon=True).start()
    return await done


class ConsoleChannel:
    name = "console"

    def __init__(self, broker: ApprovalBroker) -> None:
        self._broker = broker
        self._locks: weakref.WeakKeyDictionary[Any, asyncio.Lock] = weakref.WeakKeyDictionary()  # an asyncio.Lock is per loop

    def _lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        lock = self._locks.get(loop)
        if lock is None:
            lock = self._locks[loop] = asyncio.Lock()
        return lock

    async def send(self, request: ApprovalRequest) -> bool:
        if self._broker.live:  # an IDE run has no console: the IDE asks
            return False
        if not self._broker.is_pending(request.id):
            return False
        self._broker.attach_task(request.id, asyncio.get_running_loop().create_task(self._prompt(request)))
        return True

    async def _prompt(self, request: ApprovalRequest) -> None:
        async with self._lock():  # one prompt at a time
            while self._broker.is_pending(request.id):
                hint = f" [{' / '.join(request.options)}]" if request.options else ""
                try:
                    line = await read_line(f"{request.question}{hint} > ")
                except (EOFError, OSError):  # no stdin to read
                    self._broker.withdraw(request.id, self.name)
                    return
                result = self._broker.answer(request.id, parse_answer(line), channel=self.name, by="console")
                if result == "not-an-option":
                    sys.stderr.write(f"[approval] not one of the options: {', '.join(request.options)}\n")
                    continue
                return

    async def settled(self, request: ApprovalRequest, outcome: dict[str, Any]) -> None:
        return None
