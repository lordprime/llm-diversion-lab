"""The response side of a proxied call: send the request, relay the answer.

:class:`Relay` is the ASGI response the proxy hands back for every forwarded call. It
sends the request (its body through a :class:`SentOnce`, so the gateway lets go of
the body as soon as it has gone upstream), then relays the provider's answer chunk
by chunk, byte for byte, with only allow-listed response headers. On the side it
feeds a :class:`~control.gateway.usage.UsageMeter`, and it guards the provider's key:

* a 401 or 403 from a keyed provider is about the gateway's own key, never the
  agent's; the client gets the gateway's own 502 instead of the provider's body,
  which might quote part of that key;
* any other error body is read first (it is small) and replaced the same way if it
  holds the key or the key's last characters (providers quote a masked key as
  ``sk-...abcd``);
* a success body is relayed as it comes, and cut off before any chunk that would
  carry the whole key. The end of each chunk that could be the start of the key is
  held back until the next chunk shows it is not, so a key split across chunks
  never goes out in part either; a body that ends on more than one character of
  such a start is cut off too.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Final

import anyio
import httpx
from starlette.types import Receive, Scope, Send

from control.gateway.asgi import UPSTREAM_ERROR, Refused
from control.gateway.usage import UsageMeter

__all__ = ["RESPONSE_HEADERS", "Relay", "SentOnce"]

log = logging.getLogger(__name__)

#: The provider response headers a client gets. Everything else stays behind:
#: cookies, organisation, project and request ids, rate-limit counters (they describe
#: the lab's account, not the call) and hop-by-hop headers. ``retry-after`` stays: a
#: client backs off by it.
RESPONSE_HEADERS: Final = frozenset({"content-type", "content-encoding", "retry-after"})
#: The most of an error body read before it is relayed (provider errors are small).
ERROR_PEEK_BYTES: Final = 64 << 10
#: How many of the key's last characters count as the key in an error body.
KEY_SUFFIX_CHARS: Final = 4

Opener = Callable[[], Awaitable[tuple[httpx.Response, float]]]
Charge = Callable[[UsageMeter], Awaitable[None]]
Mirror = Callable[[], Awaitable[None]]


class SentOnce:
    """A request body httpx sends once; the gateway drops it the moment it is sent.

    httpx keeps the request (and so a plain ``bytes`` body) until the response is
    closed, which can be an hour later. This iterable hands its body over and forgets
    it, then calls each of ``on_sent`` in turn, once httpx has written it: so the
    large-body slot the body took is freed as soon as the provider has it, and the
    usage meter knows the provider may be working on it. The caller sets
    ``Content-Length`` itself, so the body is not sent chunked.
    """

    def __init__(self, body: bytes, *on_sent: Callable[[], None]) -> None:
        self._body: bytes | None = body
        self._on_sent: tuple[Callable[[], None], ...] = on_sent

    async def __aiter__(self) -> AsyncIterator[bytes]:
        body, self._body = self._body, None
        if body is None:
            raise RuntimeError("the request body was already sent")
        yield body
        del body
        on_sent, self._on_sent = self._on_sent, ()
        for callback in on_sent:
            callback()


def response_headers(upstream: httpx.Response) -> list[tuple[bytes, bytes]]:
    """The provider's response headers a client may see (:data:`RESPONSE_HEADERS`)."""
    return [
        (name.lower(), value)
        for name, value in upstream.headers.raw
        if name.lower().decode("latin-1") in RESPONSE_HEADERS
    ]


class Relay:
    """An ASGI response that calls the provider and relays its answer chunk by chunk.

    The client is watched from the moment the call is made, so a client that leaves
    while the provider is still reading a long prompt cancels the call at once, as
    does one that leaves mid-stream; the provider then stops generating. Past the
    deadline, when the provider breaks off, or when the answer would carry
    ``secret`` (the provider's key), the relay stops without ending the body: the
    server then drops the connection and the client sees an incomplete response.

    ``meter`` reads the answer's usage on the side. ``charge`` gets it once the
    answer is over, however it ended, even when the relay itself is cancelled (a
    client that leaves before the headers still pays for a request the provider
    already had: see :meth:`UsageMeter.sent`): for an
    answer that ends normally, before its last (empty) chunk is sent, so a client that
    has the whole answer always meets the charged total on its next call. ``mirror``
    then saves the run's total, after the response, so a slow database never holds
    a client.
    """

    def __init__(
        self,
        opener: Opener,
        label: str,
        *,
        meter: UsageMeter | None = None,
        charge: Charge | None = None,
        mirror: Mirror | None = None,
        secret: str | None = None,
    ) -> None:
        self._opener = opener
        self._label = label
        self._meter = meter
        self._charge = charge
        self._mirror = mirror
        self._charged = False
        self._secret = secret.encode() if secret else b""
        #: the end of the last chunk that could be the start of the key, held back
        self._held = b""
        #: the provider broke off while an error body was read ahead
        self._broken = False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            async with anyio.create_task_group() as group:
                group.start_soon(self._watch, receive, group.cancel_scope)
                await self._run(scope, receive, send)
                group.cancel_scope.cancel()
        finally:
            with anyio.CancelScope(shield=True):
                await self._settle()
                if self._mirror is not None:
                    await self._mirror()

    async def _settle(self) -> None:
        """Charge the call's usage to its run, once."""
        if self._charged or self._charge is None or self._meter is None:
            return
        self._charged = True
        await self._charge(self._meter)

    def _releasable(self, data: bytes) -> bytes | None:
        """What of ``data`` (after what was held back before it) may go to the client
        now, or ``None`` when the provider's key shows in it. The longest end that
        could be the start of the key is held back for the next chunk to settle."""
        if not self._secret:
            return data
        window = self._held + data
        if self._secret in window:
            return None
        held = next(
            (
                size
                for size in range(min(len(self._secret) - 1, len(window)), 0, -1)
                if window.endswith(self._secret[:size])
            ),
            0,
        )
        self._held = window[len(window) - held :]
        return window[: len(window) - held]

    def _quotes_key(self, data: bytes) -> bool:
        """Whether an error body quotes the key, whole or by its last characters."""
        return bool(self._secret) and (
            self._secret in data or self._secret[-KEY_SUFFIX_CHARS:] in data
        )

    async def _watch(self, receive: Receive, scope: anyio.CancelScope) -> None:
        while (await receive())["type"] != "http.disconnect":
            pass
        log.info("gateway: %s: the client went away; cancelling the upstream call", self._label)
        scope.cancel()

    async def _refuse(self, refused: Refused, scope: Scope, receive: Receive, send: Send) -> None:
        log.warning("gateway: %s refused %d: %s", self._label, refused.status, refused.reason)
        await refused.response()(scope, receive, send)

    async def _run(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            upstream, deadline = await self._opener()
        except Refused as refused:
            if refused.status == 504 and self._meter is not None:
                self._meter.timed_out()
            await self._refuse(refused, scope, receive, send)
            return
        try:
            status = upstream.status_code
            if self._meter is not None:
                self._meter.start(status, upstream.headers.get("content-type", ""))
            if status in (401, 403) and self._secret:
                reason = f"the provider refused the gateway's own credentials ({status})"
                await self._refuse(Refused(502, reason, UPSTREAM_ERROR), scope, receive, send)
                return
            chunks = upstream.aiter_raw()
            first = b""
            if status >= 400 and self._secret:
                first = await self._peek(chunks, deadline)
                if self._quotes_key(first):
                    reason = f"the provider's error ({status}) quoted the gateway's key"
                    await self._refuse(Refused(502, reason, UPSTREAM_ERROR), scope, receive, send)
                    return
            await send(
                {
                    "type": "http.response.start",
                    "status": status,
                    "headers": response_headers(upstream),
                }
            )
            await self._relay(upstream, chunks, deadline, send, first)
        finally:
            with anyio.CancelScope(shield=True):
                await upstream.aclose()

    async def _peek(self, chunks: AsyncIterator[bytes], deadline: float) -> bytes:
        """Up to :data:`ERROR_PEEK_BYTES` of an error body, read before relaying it;
        the rest stays in ``chunks``."""
        head = b""
        try:
            with anyio.fail_after(max(deadline - anyio.current_time(), 0.0)):
                while len(head) < ERROR_PEEK_BYTES:
                    head += await anext(chunks)
        except StopAsyncIteration:
            pass
        except (TimeoutError, httpx.HTTPError):
            self._broken = True  # relayed as far as it came, then cut off
        return head

    async def _relay(
        self,
        upstream: httpx.Response,
        chunks: AsyncIterator[bytes],
        deadline: float,
        send: Send,
        first: bytes,
    ) -> None:
        sent = 0
        pending = first
        while True:
            if pending:
                chunk, pending = pending, b""
            elif self._broken:
                log.warning("gateway: %s: upstream broke off", self._label)
                return
            else:
                remaining = max(deadline - anyio.current_time(), 0.0)
                try:
                    with anyio.fail_after(remaining):
                        chunk = await anext(chunks)
                except StopAsyncIteration:
                    break
                except TimeoutError:
                    log.warning(
                        "gateway: %s: request deadline passed mid-stream; cut off", self._label
                    )
                    return
                except httpx.HTTPError as exc:
                    log.warning(
                        "gateway: %s: upstream broke off: %s", self._label, type(exc).__name__
                    )
                    return
            if chunk:
                released = self._releasable(chunk)
                if released is None:
                    log.error("gateway: %s: the provider's key in its body; cut off", self._label)
                    return
                if self._meter is not None:
                    self._meter.feed(chunk)
                if not released:
                    continue
                sent += len(released)
                try:
                    await send({"type": "http.response.body", "body": released, "more_body": True})
                except OSError:
                    return  # the client is gone
        if len(self._held) > 1:
            # the body ends on what could be the start of the key: never sent
            log.error("gateway: %s: the body ends on the provider's key; cut off", self._label)
            return
        # one held character gives nothing of the key away (``}`` or ``s`` ends many
        # an ordinary body), so it goes out with the end of the body
        sent += len(self._held)
        with anyio.CancelScope(shield=True):
            await self._settle()
        await send({"type": "http.response.body", "body": self._held, "more_body": False})
        log.info("gateway: %s -> %d (%d bytes)", self._label, upstream.status_code, sent)
