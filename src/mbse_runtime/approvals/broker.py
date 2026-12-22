# SPDX-License-Identifier: Apache-2.0
"""The approval broker of one runtime: a question to a person, awaited by the step that asks (never replayed).

How it works
- `ask` creates an `ApprovalRequest` (random `id`, deterministic `key`, a signed single-use `token`), registers it in
  a table keyed by request id (never by node: parallel sub-agents at one node never collide), sends it to its
  channels and awaits the first valid answer, the expiry, or - when no channel can answer and nothing expires - the
  default at once.
- Channels: "console", "ide", "webhook" (see `console` and `channels`) and custom ones from `hooks.APPROVAL_CHANNELS`
  (objects with `name`, `async send(request)` and `async settled(request, outcome)`; `send` may return False to say
  it cannot reach anyone).
- Settings read here: approvals.channels, approvals.timeout, approvals.on_timeout, approvals.audit_file,
  approvals.webhook.url / .secret_env / .answer_base.
- Audit events (`approval_requested`, `approval_answered`, `approval_expired`, `approval_rejected`): see `audit`.

`answer`, `answer_node` and the settlement run on the event loop thread (the runner's stdin reader and the webhook
handler both hand over to it), so the tables below need no lock.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import secrets
import sys
import time
from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from mbse_runtime import context, errors
from mbse_runtime.approvals.audit import Audit
from mbse_runtime.approvals.channels import IdeChannel, WebhookChannel, channel_names
from mbse_runtime.approvals.console import ConsoleChannel
from mbse_runtime.approvals.request import ApprovalRequest, iso, match_option, parse_answer, parse_duration
from mbse_runtime.approvals.tokens import Tokens

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.approvals")

_HISTORY_LIMIT = 2000  # settled requests kept, so a late answer gets "settled" / "expired" instead of "unknown"


class _Pending:
    def __init__(self, request: ApprovalRequest, channels: list[tuple[str, Any]], fail: bool) -> None:
        self.request = request
        self.channels = channels
        self.fail = fail
        self.loop = asyncio.get_running_loop()
        self.future: asyncio.Future[dict[str, Any]] = self.loop.create_future()
        self.active: set[str] = set()  # channels that can still answer
        self.sent: set[str] = set()  # channels that were told
        self.tasks: list[asyncio.Task[Any]] = []  # background prompts (console)
        self.notifiers: list[asyncio.Task[Any]] = []
        self.started = time.monotonic()
        self.settled = False
        self.defaulted = False  # nobody could answer: the default did


class ApprovalBroker:
    """The questions of one runtime: pending ones, settled ones, and the channels they go to."""

    def __init__(self, rt: Runtime) -> None:
        self._rt = rt
        self._tokens = Tokens()
        self._audit = Audit(rt)
        self._pending: dict[str, _Pending] = {}
        self._by_key: dict[tuple[str, str, int], str] = {}
        self._history: OrderedDict[str, tuple[str, ApprovalRequest]] = OrderedDict()  # id -> ("settled" | "expired", request)
        self._counts: dict[tuple[str, str], int] = {}  # (run path, node id) -> questions asked: the key's call number
        self._builtin: dict[str, Any] = {"console": ConsoleChannel(self), "ide": IdeChannel(rt), "webhook": WebhookChannel(rt)}

    @property
    def live(self) -> bool:
        return self._rt.events.live

    # --- for the channels ----------------------------------------------------------------------------------------

    def is_pending(self, request_id: str) -> bool:
        return request_id in self._pending

    def attach_task(self, request_id: str, task: asyncio.Task[Any]) -> None:
        """A channel's background task (a console prompt), cancelled when the request settles."""
        item = self._pending.get(request_id)
        if item is not None:
            item.tasks.append(task)
        else:
            task.cancel()

    def withdraw(self, request_id: str, channel: str) -> None:
        """A channel can no longer answer; when it was the last one and nothing expires, the default answers at once."""
        item = self._pending.get(request_id)
        if item is None or item.settled:
            return
        item.active.discard(channel)
        self._answer_by_default_if_unreachable(item)

    def waiting(self) -> bool:
        """Whether a person is asked right now (a question waits for its answer)."""
        return any(not item.settled for item in self._pending.values())

    # --- asking --------------------------------------------------------------------------------------------------

    async def ask(
        self,
        node: str,
        name: str,
        question: str,
        *,
        options: Sequence[str] = (),
        strict: bool = True,
        default: Any = None,
        timeout: float | None = None,
        channels: Sequence[str] | None = None,
        fail_on_timeout: bool = False,
        echo_answer: bool = False,
        detail: dict[str, Any] | None = None,
    ) -> Any:
        """Asks a person and waits for the answer; returns it (JSON values stay typed, console text is parsed as JSON
        when it parses).

        node / name: the asking step's model id and name. The run path comes from the current run.
        timeout: model seconds (scaled by the time scale); None or 0 = setting approvals.timeout, else wait forever.
        fail_on_timeout: the step is set to fail on a timeout, so expiry raises ApprovalTimeout instead of answering
            `default` (setting approvals.on_timeout = "default" | "fail" overrides).
        echo_answer: the tool gate's form of the MBSE_APPROVAL line (`[approval] <question> -> <answer>`).
        detail: filled with how it was settled, also when the ask raises: `effective_timeout` (model seconds, or null),
            `timed_out`, unless it timed out `answered_by`, `channel` and `waited` (seconds), and `defaulted`: whether the
            answer is the default because nobody gave one (a timeout, no channel, an MBSE_APPROVAL that is no option).
        MBSE_APPROVAL answers at once. With no channel able to answer and no timeout, `default` answers at once.
        Raises ApprovalTimeout (see above); cancelling the ask withdraws the request.
        """
        rt = self._rt
        seconds, expires_at = self._resolve_timeout(timeout)
        fail = self._resolve_fail_on_timeout(name, fail_on_timeout)
        names = channel_names(rt, channels)
        request = self._build_request(
            node,
            name,
            question,
            tuple(str(option) for option in options),
            strict=strict,
            default=default,
            expires_at=expires_at,
            names=names,
        )

        if detail is not None:
            detail.update(effective_timeout=seconds, timed_out=False, defaulted=False)
        preset = rt.config.approval_preset
        if preset is not None:
            answer, is_option = self._answer_from_environment(request, parse_answer(preset), echo_answer)
            if detail is not None:
                detail.update(answered_by="MBSE_APPROVAL", channel="env", waited=0.0, defaulted=not is_option)
            return answer

        sys.stderr.write(f"[approval] {name}: {question}\n")
        item = self._register_pending(request, names, fail)
        try:
            outcome = await self._await_outcome(item, seconds)
        except BaseException:
            self._withdraw_pending(item)
            raise
        if detail is not None:
            detail["timed_out"] = outcome["state"] == "expired"
            detail["defaulted"] = item.defaulted or outcome["state"] == "expired"
            if outcome["state"] != "expired":
                detail.update(
                    answered_by=outcome.get("by", ""), channel=outcome.get("channel", ""), waited=round(time.monotonic() - item.started, 3)
                )
        if outcome["state"] == "expired":
            if fail:
                timeout_label = f"{seconds:g} s" if seconds is not None else "timeout"
                raise errors.ApprovalTimeout(f"{name}: no answer within {timeout_label}")
            return default
        return outcome["answer"]

    def _resolve_timeout(self, timeout: float | None) -> tuple[float | None, float | None]:
        rt = self._rt
        seconds = timeout if timeout and timeout > 0 else None
        if seconds is None:
            try:
                seconds = parse_duration(rt.settings.setting("approvals.timeout", env="MBSE_APPROVAL_TIMEOUT"))
            except ValueError as error:
                log.warning("approvals.timeout ignored: %s", error)
            if seconds is not None and seconds <= 0:
                seconds = None
        # on the virtual clock (the dry run) the timeout is model time only: nothing expires by the wall clock
        expires_at = time.time() + rt.clock.scaled(seconds) if seconds is not None and not rt.clock.virtual else None
        return seconds, expires_at

    def _resolve_fail_on_timeout(self, name: str, fail_on_timeout: bool) -> bool:
        mode = self._rt.settings.setting("approvals.on_timeout", env="MBSE_APPROVAL_ON_TIMEOUT")
        if mode in ("default", "fail") and (mode == "fail") != fail_on_timeout:
            log.info("approvals.on_timeout = %s overrides the step's own rule for %s", mode, name)
            return mode == "fail"
        return fail_on_timeout

    def _build_request(
        self,
        node: str,
        name: str,
        question: str,
        option_list: tuple[str, ...],
        *,
        strict: bool,
        default: Any,
        expires_at: float | None,
        names: list[str],
    ) -> ApprovalRequest:
        path = context.run_path()
        number = self._next_number(path, node)
        request_id = secrets.token_urlsafe(16)
        run = context.current_run()
        # inside a frame (an activity that acts as one step) the question is the acting step's: its run path (above),
        # its place (`placed`) and the call chain of its run
        acting = run.frame.acting if run is not None and run.frame is not None else None
        return ApprovalRequest(
            id=request_id,
            key=(path, node, number),
            node=node,
            name=name,
            question=question,
            options=option_list,
            strict=strict,
            default=default,
            expires_at=expires_at,
            channels=tuple(names),
            token=self._tokens.sign(request_id, expires_at),
            created_at=time.time(),
            calls=acting.calls if acting is not None else (run.calls if run is not None else ()),
            path=context.placed().get("path", ""),
        )

    def _register_pending(self, request: ApprovalRequest, names: list[str], fail: bool) -> _Pending:
        item = _Pending(request, self._resolve(names), fail)
        self._pending[request.id] = item
        self._by_key[request.key] = request.id
        self._rt.store.put_request(request.id, _record(request))
        self._audit.record(
            "approval_requested",
            request,
            question=request.question,
            options=list(request.options),
            channels=list(names),
            expires=iso(request.expires_at),
            default=request.default,
        )
        return item

    async def _await_outcome(self, item: _Pending, seconds: float | None) -> dict[str, Any]:
        rt = self._rt
        expires_at = item.request.expires_at
        await self._send_all(item)
        self._answer_by_default_if_unreachable(item)
        if not item.future.done():
            with rt.debug.waiting():
                if seconds is not None and rt.clock.virtual:
                    if not await rt.clock.wait(item.future, seconds):
                        self._expire(item)
                elif expires_at is None:
                    await item.future
                else:
                    await asyncio.wait({item.future}, timeout=max(0.0, expires_at - time.time()))
                    if not item.future.done():
                        self._expire(item)
        outcome = item.future.result()
        if item.notifiers:
            await asyncio.gather(*item.notifiers, return_exceptions=True)
        await self._audit.flush()
        return outcome

    def _withdraw_pending(self, item: _Pending) -> None:
        if item.settled:
            return
        # cancelled while waiting: the request is withdrawn
        item.settled = True
        self._pending.pop(item.request.id, None)
        self._by_key.pop(item.request.key, None)
        self._rt.store.remove_request(item.request.id)
        self._remember(item.request, "settled")
        for task in item.tasks:
            task.cancel()

    def _answer_from_environment(self, request: ApprovalRequest, value: Any, echo_answer: bool) -> tuple[Any, bool]:
        """MBSE_APPROVAL answers every request at once, printing the same line the console prompt would. Returns the answer
        and whether it is MBSE_APPROVAL's (False: that is not one of the options, so the default answered)."""
        self._audit.record(
            "approval_requested",
            request,
            question=request.question,
            options=list(request.options),
            channels=["env"],
            expires=None,
            default=request.default,
        )
        ok, value = match_option(request, value)
        if not ok:
            self._audit.record("approval_rejected", request, reason="not-an-option", channel="env", by="MBSE_APPROVAL")
            value = request.default
            sys.stderr.write(f"[approval] {request.name}: {request.question}\n")
            options = ", ".join(request.options)
            sys.stderr.write(f"[approval] MBSE_APPROVAL is not one of the options ({options}) - answered the default\n")
        elif echo_answer:
            sys.stderr.write(f"[approval] {request.question} -> {value}\n")
        else:
            sys.stderr.write(f"[approval] {request.name}: {request.question}\n")
        self._audit.record("approval_answered", request, answer=value, by="MBSE_APPROVAL", channel="env", waited=0.0)
        return value, ok

    # --- answering -----------------------------------------------------------------------------------------------

    def answer(self, request_id: str, value: Any, *, channel: str, by: str = "", token: str | None = None) -> str:
        """Answers a pending request. Returns "answered", "not-an-option", "bad-token", "unknown", "settled" or
        "expired". In-process callers (console, IDE, hooks) pass no token; the webhook route must."""
        by = str(by)[:200]
        item = self._pending.get(request_id)
        if item is None:
            remembered = self._history.get(request_id)
            if remembered is None:
                return "unknown"
            state, request = remembered
            if token is not None and not self._tokens.matches(request.token, token):
                self._audit.record("approval_rejected", request, reason="bad-token", channel=channel, by=by)
                return "bad-token"
            self._audit.record("approval_rejected", request, reason=state, channel=channel, by=by)
            return state  # "settled" or "expired"
        request = item.request
        if token is not None and not self._tokens.matches(request.token, token):
            self._audit.record("approval_rejected", request, reason="bad-token", channel=channel, by=by)
            return "bad-token"
        if request.expires_at is not None and time.time() >= request.expires_at:
            self._expire(item)
            self._audit.record("approval_rejected", request, reason="expired", channel=channel, by=by)
            return "expired"
        ok, value = match_option(request, value)
        if not ok:
            self._audit.record("approval_rejected", request, reason="not-an-option", channel=channel, by=by)
            return "not-an-option"
        self._settle(item, {"state": "answered", "answer": value, "by": by, "channel": channel})
        return "answered"

    def answer_node(self, node: str, value: Any, *, channel: str = "ide", by: str = "") -> bool:
        """The live runner's `fire` on an approval node: answers the oldest pending request of that node."""
        for item in list(self._pending.values()):
            if item.request.node == node:
                return self.answer(item.request.id, value, channel=channel, by=by) == "answered"
        return False

    def pending(self) -> list[ApprovalRequest]:
        """The requests still waiting, oldest first."""
        return [item.request for item in self._pending.values()]

    def find(self, key: tuple[str, str, int]) -> ApprovalRequest | None:
        """The pending request with this key (run path, node id, call number), None when there is none."""
        request_id = self._by_key.get(key)
        item = self._pending.get(request_id) if request_id else None
        return item.request if item else None

    def close(self) -> None:
        """Cancels the background prompts of every request still pending (the runtime is done)."""
        for item in list(self._pending.values()):
            for task in item.tasks:
                task.cancel()

    async def flush_audit(self) -> None:
        """Waits for queued off-loop audit file writes to finish."""
        await self._audit.flush()

    def read_settings(self) -> None:
        """The approval settings, read when a run starts so that their overrides are listed then."""
        settings = self._rt.settings
        settings.setting("approvals.channels", env="MBSE_APPROVAL_CHANNELS")
        settings.setting("approvals.timeout", env="MBSE_APPROVAL_TIMEOUT")
        settings.setting("approvals.on_timeout", env="MBSE_APPROVAL_ON_TIMEOUT")
        settings.setting("approvals.audit_file", env="MBSE_APPROVAL_AUDIT_FILE")
        settings.setting("approvals.webhook.url", env="MBSE_APPROVAL_WEBHOOK_URL")

    # --- inside --------------------------------------------------------------------------------------------------

    def _next_number(self, path: str, node: str) -> int:
        number = self._counts.get((path, node), 0) + 1
        self._counts[(path, node)] = number
        return number

    def _remember(self, request: ApprovalRequest, state: str) -> None:
        self._history[request.id] = (state, request)
        while len(self._history) > _HISTORY_LIMIT:
            self._history.popitem(last=False)

    def _resolve(self, names: Sequence[str]) -> list[tuple[str, Any]]:
        custom = self._rt.hooks.get("APPROVAL_CHANNELS", {}) or {}
        channels: list[tuple[str, Any]] = []
        for name in names:
            channel = self._builtin.get(name) or custom.get(name)
            if channel is None:
                log.warning("approval channel %r is neither built in nor in hooks.APPROVAL_CHANNELS", name)
                continue
            channels.append((name, channel))
        return channels

    def _answer_by_default_if_unreachable(self, item: _Pending) -> None:
        request = item.request
        if item.active or request.expires_at is not None or item.settled:
            return
        if request.default is None:
            sys.stderr.write("[approval] no console to ask on - answered None (set MBSE_APPROVAL)\n")
        else:
            sys.stderr.write(f"[approval] no console to ask on - answered {request.default!r}, the default (set MBSE_APPROVAL)\n")
        item.defaulted = True
        self._settle(item, {"state": "answered", "answer": request.default, "by": "", "channel": "default"})

    def _expire(self, item: _Pending) -> None:
        """No answer in time. The outcome says what follows: `then` = "default" (the step answers `default`) or "fail" (it
        fails with ApprovalTimeout, which a retry or a handler may take)."""
        if item.fail:
            self._settle(item, {"state": "expired", "then": "fail"})
        else:
            self._settle(item, {"state": "expired", "then": "default", "default": item.request.default})

    def _settle(self, item: _Pending, outcome: dict[str, Any]) -> None:
        if item.settled:
            return
        item.settled = True
        request = item.request
        self._pending.pop(request.id, None)
        self._by_key.pop(request.key, None)
        self._rt.store.remove_request(request.id)
        state = outcome["state"]
        self._remember(request, "expired" if state == "expired" else "settled")
        waited = round(time.monotonic() - item.started, 3)
        if state == "expired":
            self._audit.record("approval_expired", request, waited=waited, default=request.default, fail=item.fail)
        else:
            self._audit.record(
                "approval_answered",
                request,
                answer=outcome.get("answer"),
                by=outcome.get("by", ""),
                channel=outcome.get("channel", ""),
                waited=waited,
            )
        for task in item.tasks:
            task.cancel()
        # Tell every channel that was sent the request, except the console (its prompt is cancelled above) and the channel
        # that answered. The ide and webhook channels hear it even then: the IDE closes its question on approval_settled,
        # and the webhook receiver gets its "settled" POST.
        answered_by = outcome.get("channel") if state != "expired" else None
        for name, channel in item.channels:
            if name not in item.sent or name == "console":
                continue
            if name == answered_by and name not in ("ide", "webhook"):
                continue
            item.notifiers.append(item.loop.create_task(_notify(channel, request, outcome)))
        item.future.set_result(outcome)

    async def _send_all(self, item: _Pending) -> None:
        request = item.request
        for name, channel in item.channels:
            item.active.add(name)  # before send: a prompt may withdraw while send still awaits
            item.sent.add(name)
            try:
                result = await channel.send(request)
            except Exception:
                log.exception("approval channel %s failed in send()", name)
                result = False
            if result is False:
                item.active.discard(name)
                item.sent.discard(name)


def _record(request: ApprovalRequest) -> dict[str, Any]:
    """What the store keeps of a pending request: its data, without the token (a secret that is signed again from the
    id and the expiry)."""
    data = dataclasses.asdict(request)
    data.pop("token", None)
    data["key"] = list(request.key)
    return data


async def _notify(channel: Any, request: ApprovalRequest, outcome: dict[str, Any]) -> None:
    try:
        await channel.settled(request, dict(outcome))
    except Exception:
        log.exception("approval channel %s failed in settled()", getattr(channel, "name", channel))
