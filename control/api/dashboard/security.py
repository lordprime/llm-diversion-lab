"""Browser-side and request-side protections for the dashboard.

* :class:`SecurityHeadersMiddleware`: a strict Content-Security-Policy and the other
  security headers on every dashboard response, errors included.
* :class:`RateLimiter`: a sliding-window limit per caller and route group.
* :class:`RequestGuard`: the same-origin check that goes with the CSRF token.
* :class:`SecuritySuite`: builds the auth, audit and key parts from the environment
  and installs them on the app (``app.state.dashboard_security``).
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

if TYPE_CHECKING:
    from fastapi import FastAPI

    from control.api.dashboard.auth import SessionAuth
    from control.api.dashboard.contracts import AuditLog, KeyStore

__all__ = [
    "CSP",
    "DASHBOARD_PREFIX",
    "SAFE_METHODS",
    "RateLimiter",
    "RequestGuard",
    "SecurityHeadersMiddleware",
    "SecuritySuite",
]

DASHBOARD_PREFIX: Final = "/dashboard"
SAFE_METHODS: Final = frozenset({"GET", "HEAD", "OPTIONS"})
#: Everything comes from this origin: no inline script or style, no framing, no plugins.
CSP: Final = (
    "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; "
    "img-src 'self' data:; connect-src 'self'; form-action 'self'; base-uri 'none'; "
    "frame-ancestors 'none'; object-src 'none'"
)
_HEADERS: Final = {
    "content-security-policy": CSP,
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "no-referrer",
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-resource-policy": "same-origin",
    "permissions-policy": "camera=(), microphone=(), geolocation=(), payment=()",
    "strict-transport-security": "max-age=31536000",
    "cache-control": "no-store",
}


class SecurityHeadersMiddleware:
    """Sets the security headers on every response under ``/dashboard``."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or not (
            path == DASHBOARD_PREFIX or path.startswith(DASHBOARD_PREFIX + "/")
        ):
            await self._app(scope, receive, send)
            return

        async def with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.decode().lower() not in _HEADERS
                ]
                headers += [(k.encode(), v.encode()) for k, v in _HEADERS.items()]
                message = {**message, "headers": headers}
            await send(message)

        await self._app(scope, receive, with_headers)


class RateLimiter:
    """Allows at most ``limit`` calls per ``window_s`` for each (caller, group)."""

    #: Callers remembered at most; the oldest idle ones are dropped past this.
    MAX_TRACKED = 10_000

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def retry_after(self, caller: str, group: str, limit: int, window_s: float) -> int:
        """0 if the call is allowed (and counted), else the seconds to wait."""
        now = self._clock()
        with self._lock:
            if len(self._hits) > self.MAX_TRACKED:
                self._hits = defaultdict(
                    deque, {k: v for k, v in self._hits.items() if v and v[-1] > now - window_s}
                )
            hits = self._hits[(caller, group)]
            while hits and hits[0] <= now - window_s:
                hits.popleft()
            if len(hits) >= limit:
                return max(1, int(hits[0] + window_s - now) + 1)
            hits.append(now)
            return 0


class RequestGuard:
    """Same-origin check for state-changing requests (on top of the CSRF token).

    A browser always sends ``Origin`` (or at least ``Referer``) on a cross-site POST;
    when one is present its host must be the host the request was sent to. Behind
    Caddy the request's ``Host`` is the public name, which is what the browser's
    ``Origin`` carries.
    """

    @staticmethod
    def same_origin(request: Request) -> bool:
        source = request.headers.get("origin") or request.headers.get("referer")
        if source is None:
            return True  # a non-browser client; the CSRF token still applies
        host = request.headers.get("host", "")
        try:
            return urlsplit(source).netloc.lower() == host.lower() and bool(host)
        except ValueError:
            return False


class SecuritySuite:
    """The dashboard's security parts, built once and kept on the app."""

    def __init__(
        self,
        auth: SessionAuth,
        audit: AuditLog,
        keys: KeyStore,
        limiter: RateLimiter | None = None,
    ) -> None:
        self.auth = auth
        self.audit = audit
        self.keys = keys
        self.limiter = limiter or RateLimiter()

    @classmethod
    def from_env(cls, env: Mapping[str, str], lab_root: Path | None = None) -> SecuritySuite:
        """Build the suite from ``LAB_ROOT`` and the ``LAB_DASHBOARD_*`` variables."""
        from control.api.dashboard.audit import JsonlAuditLog
        from control.api.dashboard.auth import SessionAuth
        from control.api.dashboard.keys import ProviderKeyStore
        from control.cli.settings import LabSettings

        settings = LabSettings.from_environ(env)
        root = lab_root or settings.lab_root
        state = Path(env.get("LAB_DASHBOARD_STATE_DIR") or root / "state")
        audit = JsonlAuditLog(state / "dashboard-audit.jsonl")
        auth = SessionAuth.from_env(env, root)
        keys = ProviderKeyStore.from_env(env, root, audit)
        return cls(auth, audit, keys)

    def install(self, app: FastAPI) -> None:
        """Put the headers on the app and keep the suite where routes can find it."""
        app.add_middleware(SecurityHeadersMiddleware)
        app.state.dashboard_security = self

    @staticmethod
    def of(request: Request) -> SecuritySuite:
        suite = getattr(request.app.state, "dashboard_security", None)
        if not isinstance(suite, SecuritySuite):
            raise RuntimeError("the dashboard security suite is not installed")
        return suite
