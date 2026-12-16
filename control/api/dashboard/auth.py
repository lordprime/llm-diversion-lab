"""Who may do what on the dashboard.

The dashboard sits behind Caddy's login (docs/DEPLOYMENT.md). Caddy forwards the
name it authenticated in a header (``X-Auth-User`` by default); the dashboard
believes that header only from a trusted proxy address, never from anyone else. A
user list with scrypt password hashes is an optional second way in, for a host
without Caddy in front.

Each user has one role: ``viewer`` (read), ``operator`` (also start, pause, resume and
stop campaigns) or ``admin`` (also provider keys). A user the role list does not name
gets the default role, which is never ``admin``. A session is a random cookie token
held on the server, with a CSRF token that every state-changing request must echo.

Routes guard themselves with ``Depends(require_role("operator"))``: that one call
authenticates, rate-limits, checks the role, and on a state change checks the same
origin and the CSRF token. Refused state changes are audited.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final, Literal
from urllib.parse import parse_qs

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from control.api.dashboard.contracts import AuditEntry, AuthService, Role, ViewerSession
from control.api.dashboard.security import SAFE_METHODS, RequestGuard, SecuritySuite

__all__ = [
    "ROLE_RANK",
    "AuthConfigError",
    "LoginForm",
    "PasswordTable",
    "RoleTable",
    "SessionAuth",
    "Viewer",
    "auth_router",
    "require_role",
]

COOKIE: Final = "lab_session"
ROLE_RANK: Final[Mapping[str, int]] = {"viewer": 0, "operator": 1, "admin": 2}
_USER: Final = re.compile(r"[A-Za-z0-9._@-]{1,64}")
_MAX_FORM_BYTES: Final = 64 << 10
LOGIN_PAGE: Final = "/dashboard/login"
HOME_PAGE: Final = "/dashboard/"
_MAX_SESSIONS: Final = 1000


class AuthConfigError(ValueError):
    """A role list, user file or proxy setting that is malformed or unsafe."""


class RoleTable:
    """User name to role, with a default for users it does not name."""

    def __init__(self, roles: Mapping[str, str], default: str = "viewer") -> None:
        if default not in ROLE_RANK or default == "admin":
            raise AuthConfigError("the default role must be viewer or operator")
        for user, role in roles.items():
            if not _USER.fullmatch(user) or role not in ROLE_RANK:
                raise AuthConfigError("a role entry is malformed")
        self._roles = dict(roles)
        self._default = default

    @classmethod
    def parse(cls, raw: str, default: str = "viewer") -> RoleTable:
        """``alice=admin,bob=operator``."""
        roles: dict[str, str] = {}
        for item in filter(None, (part.strip() for part in raw.split(","))):
            user, sep, role = item.partition("=")
            if not sep:
                raise AuthConfigError("a role entry is malformed")
            roles[user.strip()] = role.strip()
        return cls(roles, default)

    def role_of(self, user: str) -> Role:
        role = self._roles.get(user, self._default)
        return role  # type: ignore[return-value]  # validated in __init__


class PasswordTable:
    """Optional password check: lines ``user:<salt hex>:<scrypt hex>``."""

    _N, _R, _P = 2**14, 8, 1

    def __init__(self, entries: Mapping[str, tuple[bytes, bytes]]) -> None:
        self._entries = dict(entries)
        # checked for unknown users too, so a miss takes as long as a hit
        self._decoy = (b"\0" * 16, self._scrypt("decoy", b"\0" * 16))

    @classmethod
    def _scrypt(cls, password: str, salt: bytes) -> bytes:
        return hashlib.scrypt(
            password.encode("utf-8"), salt=salt, n=cls._N, r=cls._R, p=cls._P, dklen=32
        )

    @classmethod
    def line_for(cls, user: str, password: str) -> str:
        """A users-file line for ``user`` and ``password``."""
        if not _USER.fullmatch(user):
            raise AuthConfigError("not a user name")
        salt = secrets.token_bytes(16)
        return f"{user}:{salt.hex()}:{cls._scrypt(password, salt).hex()}"

    @classmethod
    def from_file(cls, path: Path) -> PasswordTable:
        entries: dict[str, tuple[bytes, bytes]] = {}
        try:
            text = path.read_text(encoding="ascii")
        except FileNotFoundError:
            return cls({})
        except (OSError, UnicodeDecodeError):
            raise AuthConfigError("the users file cannot be read") from None
        for line in text.splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            try:
                user, salt, digest = line.strip().split(":")
                entries[user] = (bytes.fromhex(salt), bytes.fromhex(digest))
            except ValueError:
                raise AuthConfigError("the users file has a malformed line") from None
            if not _USER.fullmatch(user):
                raise AuthConfigError("the users file has a malformed line")
        return cls(entries)

    def verify(self, user: str, password: str) -> bool:
        salt, digest = self._entries.get(user, self._decoy)
        ok = hmac.compare_digest(self._scrypt(password, salt), digest)
        return ok and user in self._entries


@dataclass(slots=True)
class _Held:
    session: ViewerSession
    expires: float


class SessionAuth(AuthService):
    """Sessions held in memory: resolve, issue, end, and guard with CSRF."""

    def __init__(
        self,
        roles: RoleTable,
        *,
        passwords: PasswordTable | None = None,
        trusted_proxies: frozenset[str] = frozenset({"127.0.0.1", "::1"}),
        user_header: str = "x-auth-user",
        ttl_s: float = 8 * 3600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._roles = roles
        self._passwords = passwords or PasswordTable({})
        self._trusted = trusted_proxies
        self.user_header = user_header.lower()
        self._ttl = ttl_s
        self._clock = clock
        self._held: dict[str, _Held] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, env: Mapping[str, str], lab_root: Path) -> SessionAuth:
        return cls(
            RoleTable.parse(
                env.get("LAB_DASHBOARD_ROLES", ""), env.get("LAB_DASHBOARD_DEFAULT_ROLE", "viewer")
            ),
            passwords=PasswordTable.from_file(
                Path(
                    env.get("LAB_DASHBOARD_USERS_FILE") or lab_root / "secrets" / "dashboard-users"
                )
            ),
            trusted_proxies=frozenset(
                p.strip()
                for p in env.get("LAB_DASHBOARD_TRUSTED_PROXIES", "127.0.0.1,::1").split(",")
                if p.strip()
            ),
            user_header=env.get("LAB_DASHBOARD_USER_HEADER", "x-auth-user"),
        )

    # -- the AuthService contract ------------------------------------------------

    def login(self, user: str, password: str) -> ViewerSession | None:
        issued = self.issue(user, password)
        return issued[1] if issued else None

    def session_for(self, token: str) -> ViewerSession | None:
        if not token:
            return None
        key = self._key(token)
        with self._lock:
            held = self._held.get(key)
            if held is None:
                return None
            if held.expires <= self._clock():
                del self._held[key]
                return None
            return held.session

    def check_csrf(self, session: ViewerSession, token: str) -> bool:
        return bool(token) and hmac.compare_digest(token.encode(), session.csrf_token.encode())

    # -- sessions ----------------------------------------------------------------

    def issue(self, user: str, password: str | None = None) -> tuple[str, ViewerSession] | None:
        """A new session for ``user``: with ``password`` checked against the users
        file, or without one when the proxy already authenticated the user."""
        if not _USER.fullmatch(user):
            return None
        if password is not None and not self._passwords.verify(user, password):
            return None
        session = ViewerSession(
            user=user, role=self._roles.role_of(user), csrf_token=secrets.token_urlsafe(32)
        )
        token = secrets.token_urlsafe(32)
        with self._lock:
            if len(self._held) >= _MAX_SESSIONS:
                oldest = min(self._held, key=lambda k: self._held[k].expires)
                del self._held[oldest]
            self._held[self._key(token)] = _Held(session, self._clock() + self._ttl)
        return token, session

    def end(self, token: str) -> None:
        with self._lock:
            self._held.pop(self._key(token), None)

    def proxy_user(self, request: Request) -> str | None:
        """The user Caddy authenticated, if the request came from a trusted proxy."""
        peer = request.client.host if request.client else ""
        if peer not in self._trusted:
            return None
        values = request.headers.getlist(self.user_header)
        if len(values) != 1 or not _USER.fullmatch(values[0]):
            return None
        return values[0]

    def authenticate(self, request: Request, response: Response) -> ViewerSession | None:
        """The session behind this request; opens one (and sets the cookie) when the
        proxy vouches for a user who has none."""
        session = self.session_for(request.cookies.get(COOKIE, ""))
        proxied = self.proxy_user(request)
        if proxied is None or (session is not None and session.user == proxied):
            return session
        issued = self.issue(proxied)
        if issued is None:
            return None
        token, session = issued
        response.set_cookie(
            COOKIE, token, httponly=True, secure=True, samesite="strict", path="/dashboard"
        )
        return session

    @staticmethod
    def _key(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8", "replace")).hexdigest()


async def _csrf_token_of(request: Request) -> str:
    """The token a request sends: the ``X-CSRF-Token`` header, else a form field
    (``csrf_token`` from the pages, ``csrf`` from older callers)."""
    if header := request.headers.get("x-csrf-token"):
        return header
    is_form = request.headers.get("content-type", "").startswith(
        "application/x-www-form-urlencoded"
    )
    if is_form and int(request.headers.get("content-length", "0") or 0) <= _MAX_FORM_BYTES:
        body = (await request.body())[:_MAX_FORM_BYTES].decode("utf-8", "replace")
        fields = parse_qs(body)
        return (fields.get("csrf_token") or fields.get("csrf") or [""])[0]
    return ""


def require_role(
    role: Role, *, group: str = "default", limit: int = 120, window_s: float = 60.0
) -> Callable[..., object]:
    """A route dependency: sign-in, rate limit, role, and for state changes the
    same-origin and CSRF checks. Returns the :class:`ViewerSession`."""

    async def guard(request: Request, response: Response) -> ViewerSession:
        suite = SecuritySuite.of(request)
        session = suite.auth.authenticate(request, response)
        if session is None:
            raise HTTPException(status_code=401, detail="sign in required")
        wait = suite.limiter.retry_after(session.user, group, limit, window_s)
        if wait:
            raise HTTPException(
                status_code=429, detail="too many requests", headers={"Retry-After": str(wait)}
            )
        changes = request.method not in SAFE_METHODS
        problem: str | None = None
        if ROLE_RANK[session.role] < ROLE_RANK[role]:
            problem = "role too low"
        elif changes and not RequestGuard.same_origin(request):
            problem = "cross-origin request"
        elif changes and not suite.auth.check_csrf(session, await _csrf_token_of(request)):
            problem = "csrf token missing or wrong"
        if problem is not None:
            if changes:
                suite.audit.record(
                    AuditEntry(
                        at=datetime.now(UTC),
                        actor=session.user,
                        action=f"{request.method} {request.url.path}",
                        target=request.url.path,
                        outcome="denied",
                        detail=problem,
                    )
                )
            raise HTTPException(status_code=403, detail="forbidden")
        return session

    return guard


class LoginForm(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    user: str = Field(max_length=64)
    password: str = Field(max_length=256)


auth_router = APIRouter(prefix="/dashboard", tags=["dashboard-auth"])
Viewer = Annotated[ViewerSession, Depends(require_role("viewer"))]


@auth_router.get("/session")
def current_session(session: Viewer) -> ViewerSession:
    """Who the caller is and the CSRF token its page must send."""
    return session


@auth_router.post("/login", status_code=204)
async def login(request: Request) -> Response:
    """Password sign-in for hosts without the proxy login: a JSON body from a script,
    or the sign-in page's form (which is sent on to the dashboard, or back with an error)."""
    suite = SecuritySuite.of(request)
    caller = request.client.host if request.client else "?"
    if not RequestGuard.same_origin(request):
        raise HTTPException(status_code=403, detail="forbidden")
    wait = suite.limiter.retry_after(caller, "login", 10, 60.0)
    if wait:
        raise HTTPException(
            status_code=429, detail="too many attempts", headers={"Retry-After": str(wait)}
        )
    is_form = request.headers.get("content-type", "").startswith(
        "application/x-www-form-urlencoded"
    )
    if int(request.headers.get("content-length", "0") or 0) > _MAX_FORM_BYTES:
        raise HTTPException(status_code=413, detail="body too large")
    raw = (await request.body())[: _MAX_FORM_BYTES + 1]
    try:
        if is_form:
            fields = parse_qs(raw.decode("utf-8", "replace"))
            form = LoginForm(
                user=(fields.get("user") or [""])[0], password=(fields.get("password") or [""])[0]
            )
        else:
            form = LoginForm.model_validate_json(raw)
    except ValueError:
        raise HTTPException(status_code=422, detail="expected a user and a password") from None
    issued = suite.auth.issue(form.user, form.password)
    outcome: Literal["ok", "denied"] = "ok" if issued else "denied"
    suite.audit.record(
        AuditEntry(
            at=datetime.now(UTC), actor=form.user, action="login", target="session", outcome=outcome
        )
    )
    if issued is None:
        if is_form:
            return RedirectResponse(f"{LOGIN_PAGE}?error=1", status_code=303)
        raise HTTPException(status_code=401, detail="wrong user or password")
    out: Response = (
        RedirectResponse(HOME_PAGE, status_code=303) if is_form else Response(status_code=204)
    )
    out.set_cookie(
        COOKIE, issued[0], httponly=True, secure=True, samesite="strict", path="/dashboard"
    )
    return out


@auth_router.post("/logout", status_code=204)
async def logout(request: Request, session: Viewer) -> Response:
    SecuritySuite.of(request).auth.end(request.cookies.get(COOKIE, ""))
    is_form = request.headers.get("content-type", "").startswith(
        "application/x-www-form-urlencoded"
    )
    out: Response = (
        RedirectResponse(LOGIN_PAGE, status_code=303) if is_form else Response(status_code=204)
    )
    out.delete_cookie(COOKIE, path="/dashboard")
    return out
