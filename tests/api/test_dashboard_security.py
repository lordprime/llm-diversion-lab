"""Dashboard security: roles, CSRF, headers, rate limits, provider keys and the audit log.

Fake keys are built at run time so a secret scanner finds nothing in the file.
"""

from __future__ import annotations

import json
import logging
import os
import stat
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from control.api.app import create_app
from control.api.dashboard.audit import MAX_FIELD_CHARS, AuditLogBroken, JsonlAuditLog, scrub
from control.api.dashboard.auth import (
    AuthConfigError,
    PasswordTable,
    RoleTable,
    SessionAuth,
    auth_router,
    require_role,
)
from control.api.dashboard.contracts import AuditEntry, ViewerSession
from control.api.dashboard.keys import (
    CommandReloader,
    KeyRejected,
    ProviderKeyStore,
    SpooledKeyStore,
    keys_router,
)
from control.api.dashboard.security import CSP, RateLimiter, SecuritySuite


def fake_key(tag: str = "a") -> str:
    """A key-shaped string built at run time."""
    return "sk-" + "test" + tag * 30


class Harness:
    """An app with the security suite on temp paths and a few guarded test routes."""

    def __init__(self, root: Path, *, reload_cmd: list[str] | None = None) -> None:
        self.root = root
        self.audit = JsonlAuditLog(root / "state" / "audit.jsonl")
        roles = RoleTable({"vera": "viewer", "olga": "operator", "adam": "admin"})
        self.auth = SessionAuth(
            roles,
            passwords=PasswordTable.from_file(self._users_file()),
            trusted_proxies=frozenset({"testclient"}),
        )
        reloader = CommandReloader(reload_cmd) if reload_cmd else None
        self.keys = ProviderKeyStore(
            root / "secrets" / "providers", root / "state" / "keys.json", self.audit, reloader
        )
        self.limiter = RateLimiter()
        self.suite = SecuritySuite(self.auth, self.audit, self.keys, self.limiter)
        self.app = FastAPI()
        self.suite.install(self.app)
        self.app.include_router(auth_router)
        self.app.include_router(keys_router)

        @self.app.post("/dashboard/act")
        def act(session: ViewerSession = Depends(require_role("operator"))) -> dict[str, str]:  # noqa: B008
            return {"by": session.user}

        @self.app.get("/dashboard/page")
        def page(session: ViewerSession = Depends(require_role("viewer"))) -> dict[str, str]:  # noqa: B008
            return {"role": session.role}

        @self.app.get("/elsewhere")
        def elsewhere() -> dict[str, str]:
            return {"ok": "yes"}

    def _users_file(self) -> Path:
        path = self.root / "secrets" / "dashboard-users"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(PasswordTable.line_for("vera", "correct horse") + "\n", encoding="ascii")
        return path

    def client(self) -> TestClient:
        return TestClient(self.app, base_url="https://lab.test", raise_server_exceptions=False)

    def as_user(self, user: str) -> tuple[TestClient, str]:
        """A client signed in through the proxy header, and its CSRF token."""
        client = self.client()
        client.headers["x-auth-user"] = user
        body = client.get("/dashboard/session").json()
        return client, body["csrf_token"]


@pytest.fixture
def lab(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


def all_text(lab: Harness) -> str:
    """Every file the dashboard wrote, as text."""
    out = []
    for path in lab.root.rglob("*"):
        if path.is_file():
            out.append(path.read_text(errors="replace"))
    return "\n".join(out)


# ---------------------------------------------------------------- headers


def test_headers_on_dashboard_responses_including_errors(lab: Harness) -> None:
    for response in (
        lab.client().get("/dashboard/page"),  # 401
        lab.as_user("vera")[0].get("/dashboard/page"),
        lab.client().get("/dashboard/nothing-here"),  # 404
    ):
        assert response.headers["content-security-policy"] == CSP
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["referrer-policy"] == "no-referrer"


def test_csp_is_strict() -> None:
    assert "default-src 'none'" in CSP
    assert "frame-ancestors 'none'" in CSP
    assert "unsafe-inline" not in CSP
    assert "unsafe-eval" not in CSP
    assert "script-src 'self'" in CSP


def test_other_paths_are_left_alone(lab: Harness) -> None:
    assert "content-security-policy" not in lab.client().get("/elsewhere").headers
    # a path that merely starts with the word is not the dashboard
    assert "content-security-policy" not in lab.client().get("/dashboardx").headers


# ---------------------------------------------------------------- sign-in and roles


def test_no_identity_is_401(lab: Harness) -> None:
    assert lab.client().get("/dashboard/page").status_code == 401


def test_header_from_an_untrusted_peer_is_ignored(lab: Harness) -> None:
    lab.auth._trusted = frozenset({"10.9.9.9"})
    client = lab.client()
    assert client.get("/dashboard/page", headers={"x-auth-user": "adam"}).status_code == 401


@pytest.mark.parametrize("name", ["", "a b", "a;b", "x" * 65, "../etc", "ad\x00am", "ädam", "a\nb"])
def test_hostile_user_names_are_refused(lab: Harness, name: str) -> None:
    try:
        response = lab.client().get("/dashboard/page", headers={"x-auth-user": name})
    except Exception:  # an illegal header value never reaches the server
        return
    assert response.status_code == 401


def test_two_user_headers_are_refused(lab: Harness) -> None:
    client = lab.client()
    response = client.get(
        "/dashboard/page", headers=[("x-auth-user", "adam"), ("x-auth-user", "vera")]
    )
    assert response.status_code == 401


def test_default_role_is_viewer_and_never_admin(lab: Harness) -> None:
    client, _ = lab.as_user("someone-new")
    assert client.get("/dashboard/page").json() == {"role": "viewer"}
    with pytest.raises(AuthConfigError):
        RoleTable({}, default="admin")
    with pytest.raises(AuthConfigError):
        RoleTable({}, default="root")


@pytest.mark.parametrize("raw", ["alice", "alice=boss", "a b=viewer", "=admin"])
def test_malformed_role_lists_are_refused(raw: str) -> None:
    with pytest.raises(AuthConfigError):
        RoleTable.parse(raw)


def test_role_list_parses() -> None:
    table = RoleTable.parse("alice=admin, bob=operator,", "viewer")
    assert (table.role_of("alice"), table.role_of("bob"), table.role_of("eve")) == (
        "admin",
        "operator",
        "viewer",
    )


def test_viewer_cannot_act_but_operator_can(lab: Harness) -> None:
    viewer, vtoken = lab.as_user("vera")
    assert viewer.post("/dashboard/act", headers={"x-csrf-token": vtoken}).status_code == 403
    operator, otoken = lab.as_user("olga")
    response = operator.post("/dashboard/act", headers={"x-csrf-token": otoken})
    assert response.status_code == 200 and response.json() == {"by": "olga"}


def test_session_cookie_is_locked_down(lab: Harness) -> None:
    response = lab.client().get("/dashboard/session", headers={"x-auth-user": "olga"})
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "secure" in cookie and "samesite=strict" in cookie


def test_cookie_alone_keeps_a_session_and_logout_ends_it(lab: Harness) -> None:
    client, token = lab.as_user("olga")
    del client.headers["x-auth-user"]  # only the cookie is left
    assert client.get("/dashboard/page").status_code == 200
    assert client.post("/dashboard/logout", headers={"x-csrf-token": token}).status_code == 204
    assert client.get("/dashboard/page").status_code == 401


def test_a_forged_or_expired_cookie_is_nothing(lab: Harness) -> None:
    client = lab.client()
    client.cookies.set("lab_session", "forged", domain="lab.test", path="/dashboard")
    assert client.get("/dashboard/page").status_code == 401
    clock = [0.0]
    auth = SessionAuth(RoleTable({}), ttl_s=10, clock=lambda: clock[0])
    token, session = auth.issue("olga") or ("", None)
    assert auth.session_for(token) == session
    clock[0] = 11
    assert auth.session_for(token) is None
    assert auth.session_for("") is None


def test_a_proxy_user_switch_replaces_the_session(lab: Harness) -> None:
    client, _ = lab.as_user("vera")
    assert client.get("/dashboard/page", headers={"x-auth-user": "adam"}).json() == {
        "role": "admin"
    }


def test_session_table_is_bounded() -> None:
    auth = SessionAuth(RoleTable({}))
    for _ in range(1005):
        auth.issue("olga")
    assert len(auth._held) <= 1000


# ---------------------------------------------------------------- passwords


def test_password_login(lab: Harness) -> None:
    client = lab.client()
    ok = client.post("/dashboard/login", json={"user": "vera", "password": "correct horse"})
    assert ok.status_code == 204 and "lab_session" in ok.headers["set-cookie"]
    assert client.get("/dashboard/page").status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        {"user": "vera", "password": "wrong"},
        {"user": "nobody", "password": "correct horse"},
        {"user": "vera", "password": ""},
        {"user": "vera", "password": "\x00" * 10},
        {"user": "../vera", "password": "correct horse"},
    ],
)
def test_password_login_refusals(lab: Harness, body: dict[str, str]) -> None:
    response = lab.client().post("/dashboard/login", json=body)
    assert response.status_code == 401
    assert response.cookies.get("lab_session") is None


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"user": "vera"},
        {"user": "v", "password": "p", "role": "admin"},
        {"user": "x" * 65, "password": "p"},
    ],
)
def test_login_rejects_malformed_bodies(lab: Harness, body: dict[str, str]) -> None:
    assert lab.client().post("/dashboard/login", json=body).status_code == 422


def test_login_is_rate_limited_and_audited(lab: Harness) -> None:
    client = lab.client()
    codes = [
        client.post("/dashboard/login", json={"user": "vera", "password": "no"}).status_code
        for _ in range(12)
    ]
    assert codes[:10] == [401] * 10 and codes[10:] == [429, 429]
    assert any(e.action == "login" and e.outcome == "denied" for e in lab.audit.recent())


def test_login_from_another_origin_is_refused(lab: Harness) -> None:
    response = lab.client().post(
        "/dashboard/login",
        json={"user": "vera", "password": "correct horse"},
        headers={"origin": "https://evil.test"},
    )
    assert response.status_code == 403


def test_users_file_problems(tmp_path: Path) -> None:
    path = tmp_path / "users"
    for text in ("vera:zz:zz\n", "vera:abcd\n", "ve ra:00:00\n"):
        path.write_text(text)
        with pytest.raises(AuthConfigError):
            PasswordTable.from_file(path)
    assert PasswordTable.from_file(tmp_path / "missing").verify("vera", "x") is False
    with pytest.raises(AuthConfigError):
        PasswordTable.line_for("bad name", "x")


# ---------------------------------------------------------------- CSRF


def test_state_change_needs_a_csrf_token(lab: Harness) -> None:
    client, token = lab.as_user("olga")
    assert client.post("/dashboard/act").status_code == 403
    assert client.post("/dashboard/act", headers={"x-csrf-token": "wrong"}).status_code == 403
    assert client.post("/dashboard/act", headers={"x-csrf-token": ""}).status_code == 403
    assert client.post("/dashboard/act", headers={"x-csrf-token": token + "x"}).status_code == 403
    assert client.post("/dashboard/act", headers={"x-csrf-token": token}).status_code == 200


def test_every_unsafe_method_is_guarded(lab: Harness) -> None:
    client, _ = lab.as_user("adam")
    for method in ("PUT", "DELETE"):
        assert client.request(method, "/dashboard/keys/openai").status_code == 403


def test_csrf_token_in_a_form_field(lab: Harness) -> None:
    client, token = lab.as_user("olga")
    ok = client.post(
        "/dashboard/act",
        content=f"csrf={token}",
        headers={"content-type": "application/x-www-form-urlencoded"},
    )
    assert ok.status_code == 200
    bad = client.post(
        "/dashboard/act",
        content="csrf=nope",
        headers={"content-type": "application/x-www-form-urlencoded"},
    )
    assert bad.status_code == 403
    # a token in the query string is not accepted
    assert client.post(f"/dashboard/act?csrf={token}").status_code == 403


def test_csrf_token_of_another_session_is_refused(lab: Harness) -> None:
    _, other = lab.as_user("adam")
    client, _ = lab.as_user("olga")
    assert client.post("/dashboard/act", headers={"x-csrf-token": other}).status_code == 403


def test_cross_origin_state_change_is_refused_even_with_the_token(lab: Harness) -> None:
    client, token = lab.as_user("olga")
    for hostile in (
        {"origin": "https://evil.test"},
        {"referer": "https://evil.test/x"},
        {"origin": "null"},
    ):
        response = client.post("/dashboard/act", headers={"x-csrf-token": token, **hostile})
        assert response.status_code == 403
    same = client.post(
        "/dashboard/act", headers={"x-csrf-token": token, "origin": "https://lab.test"}
    )
    assert same.status_code == 200


def test_denied_state_changes_are_audited(lab: Harness) -> None:
    client, token = lab.as_user("vera")
    client.post("/dashboard/act", headers={"x-csrf-token": token})
    client.post("/dashboard/act")
    denied = [e for e in lab.audit.recent() if e.outcome == "denied"]
    assert len(denied) == 2 and {e.actor for e in denied} == {"vera"}
    assert lab.audit.verify()


def test_reads_do_not_need_csrf_or_audit(lab: Harness) -> None:
    client, _ = lab.as_user("vera")
    assert client.get("/dashboard/page").status_code == 200
    assert lab.audit.recent() == []


# ---------------------------------------------------------------- rate limits


def test_rate_limiter_windows_and_isolation() -> None:
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0])
    assert [limiter.retry_after("a", "g", 2, 10) for _ in range(2)] == [0, 0]
    assert limiter.retry_after("a", "g", 2, 10) > 0
    assert limiter.retry_after("b", "g", 2, 10) == 0  # another caller
    assert limiter.retry_after("a", "h", 2, 10) == 0  # another group
    now[0] = 11
    assert limiter.retry_after("a", "g", 2, 10) == 0


def test_rate_limiter_is_bounded() -> None:
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0])
    for i in range(RateLimiter.MAX_TRACKED + 50):
        now[0] += 0.001
        limiter.retry_after(f"c{i}", "g", 1, 0.01)
    assert len(limiter._hits) <= RateLimiter.MAX_TRACKED + 1


def test_key_routes_are_rate_limited(lab: Harness) -> None:
    client, token = lab.as_user("adam")
    codes = [
        client.put(
            "/dashboard/keys/openai", json={"key": "short"}, headers={"x-csrf-token": token}
        ).status_code
        for _ in range(12)
    ]
    assert codes[:10] == [422] * 10 and codes[10:] == [429, 429]


# ---------------------------------------------------------------- provider keys


def put(client: TestClient, token: str, provider: str, **body: object) -> object:
    return client.put(f"/dashboard/keys/{provider}", json=body, headers={"x-csrf-token": token})


def test_only_admin_may_change_keys(lab: Harness) -> None:
    for user in ("vera", "olga"):
        client, token = lab.as_user(user)
        assert put(client, token, "openai", key=fake_key()).status_code == 403  # type: ignore[attr-defined]
        assert (
            client.delete("/dashboard/keys/openai", headers={"x-csrf-token": token}).status_code
            == 403
        )
    assert not (lab.root / "secrets" / "providers" / "openai.key").exists()


def test_status_needs_operator_and_shows_no_key(lab: Harness) -> None:
    assert lab.as_user("vera")[0].get("/dashboard/keys").status_code == 403
    admin, token = lab.as_user("adam")
    key = fake_key()
    assert put(admin, token, "anthropic", key=key).status_code == 200  # type: ignore[attr-defined]
    listing = lab.as_user("olga")[0].get("/dashboard/keys")
    rows = {row["provider"]: row for row in listing.json()}
    assert set(rows) == {"anthropic", "openai", "gemini"}
    assert rows["anthropic"]["is_set"] and rows["anthropic"]["changed_by"] == "adam"
    assert rows["anthropic"]["masked_tail"] is None
    assert len(rows["anthropic"]["fingerprint"]) == 64
    assert not rows["openai"]["is_set"] and rows["openai"]["fingerprint"] is None
    assert key not in listing.text and key[-6:] not in listing.text


def test_set_key_writes_the_gateway_file_privately(lab: Harness) -> None:
    admin, token = lab.as_user("adam")
    key = fake_key("b")
    response = put(admin, token, "gemini", key=key)
    assert response.status_code == 200  # type: ignore[attr-defined]
    path = lab.root / "secrets" / "providers" / "gemini.key"
    assert path.read_text() == key + "\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert not [p for p in path.parent.iterdir() if p.name.startswith(".key-")]  # no temp left
    import hashlib

    assert response.json()["fingerprint"] == hashlib.sha256(key.encode()).hexdigest()  # type: ignore[attr-defined]
    # the gateway can read what the dashboard wrote
    from control.gateway.config import Upstream
    from control.gateway.policy import Provider

    assert Upstream.from_key_file(Provider.GEMINI, "https://example.test", str(path)).key == key


@pytest.mark.parametrize(
    "secret",
    [
        "",
        "short",
        "has space in it 1234567890",
        "new\nline1234567890123",
        "tab\t1234567890123456",
        "x" * 513,
        "ключ" * 10,
        "ok" * 20 + "\x00",
        12345,
        None,
        ["k"],
        {"a": 1},
    ],
)
def test_bad_keys_are_refused_without_echo(lab: Harness, secret: object) -> None:
    admin, token = lab.as_user("adam")
    response = put(admin, token, "openai", key=secret)  # type: ignore[arg-type]
    assert response.status_code == 422  # type: ignore[attr-defined]
    if isinstance(secret, str) and len(secret) > 4:
        assert secret not in response.text  # type: ignore[attr-defined]
    assert not (lab.root / "secrets" / "providers" / "openai.key").exists()


@pytest.mark.parametrize(
    "raw", [b"", b"not json", b"[]", b'"x"', b'{"key": "a", "extra": 1}', b"{}", b"\xff\xfe"]
)
def test_malformed_bodies_do_not_echo(lab: Harness, raw: bytes) -> None:
    admin, token = lab.as_user("adam")
    response = admin.put(
        "/dashboard/keys/openai",
        content=raw,
        headers={"x-csrf-token": token, "content-type": "application/json"},
    )
    assert response.status_code == 422


def test_oversized_body_is_413(lab: Harness) -> None:
    admin, token = lab.as_user("adam")
    response = admin.put(
        "/dashboard/keys/openai",
        content=b'{"key": "' + b"a" * 9000 + b'"}',
        headers={"x-csrf-token": token},
    )
    assert response.status_code == 413


@pytest.mark.parametrize(
    "provider", ["ollama", "OPENAI", "../openai", "openai.key", "%2e%2e", "x" * 300, "anthropic%00"]
)
def test_unknown_providers_and_traversal(lab: Harness, provider: str) -> None:
    admin, token = lab.as_user("adam")
    response = put(admin, token, provider, key=fake_key())
    assert response.status_code in (404, 422)  # type: ignore[attr-defined]
    assert not list(lab.root.rglob("*.key"))


def test_clear_key_and_idempotence(lab: Harness) -> None:
    admin, token = lab.as_user("adam")
    put(admin, token, "openai", key=fake_key())
    first = admin.delete("/dashboard/keys/openai", headers={"x-csrf-token": token})
    again = admin.delete("/dashboard/keys/openai", headers={"x-csrf-token": token})
    assert first.status_code == again.status_code == 200
    assert first.json()["is_set"] is False
    assert not (lab.root / "secrets" / "providers" / "openai.key").exists()


def test_replacing_a_key_changes_the_fingerprint_and_who(lab: Harness) -> None:
    admin, token = lab.as_user("adam")
    one = put(admin, token, "openai", key=fake_key("c")).json()  # type: ignore[attr-defined]
    two = put(admin, token, "openai", key=fake_key("d")).json()  # type: ignore[attr-defined]
    assert one["fingerprint"] != two["fingerprint"]


def test_reload_outcomes(tmp_path: Path) -> None:
    ok = Harness(tmp_path / "a", reload_cmd=[sys.executable, "-c", "pass"])
    bad = Harness(tmp_path / "b", reload_cmd=[sys.executable, "-c", "raise SystemExit(3)"])
    missing = Harness(tmp_path / "c", reload_cmd=["/nonexistent/reload-tool"])
    none = Harness(tmp_path / "d")
    seen = []
    for harness in (ok, bad, missing, none):
        admin, token = harness.as_user("adam")
        seen.append(put(admin, token, "openai", key=fake_key()).json()["reload"])  # type: ignore[attr-defined]
    assert seen == ["done", "failed", "failed", "pending"]
    assert any(e.action == "gateway.reload" and e.outcome == "error" for e in bad.audit.recent())


def test_reloader_rejects_an_empty_command_and_times_out() -> None:
    with pytest.raises(ValueError):
        CommandReloader([])
    with pytest.raises(ValueError):
        CommandReloader(["ok", ""])
    assert (
        CommandReloader([sys.executable, "-c", "import time; time.sleep(5)"], 0.2).reload()
        == "failed"
    )


def test_reload_env_must_be_a_json_list(tmp_path: Path) -> None:
    audit = JsonlAuditLog(tmp_path / "a.jsonl")
    with pytest.raises(ValueError):
        ProviderKeyStore.from_env({"LAB_DASHBOARD_GATEWAY_RELOAD_CMD": "not json"}, tmp_path, audit)
    with pytest.raises(ValueError):
        ProviderKeyStore.from_env(
            {"LAB_DASHBOARD_GATEWAY_RELOAD_CMD": '"a string"'}, tmp_path, audit
        )
    store = ProviderKeyStore.from_env(
        {"LAB_DASHBOARD_GATEWAY_RELOAD_CMD": '["true"]'}, tmp_path, audit
    )
    assert len(store.status()) == 3


def test_store_refuses_unknown_provider_directly(tmp_path: Path) -> None:
    store = ProviderKeyStore(tmp_path / "p", tmp_path / "m.json", JsonlAuditLog(tmp_path / "a"))
    with pytest.raises(KeyRejected):
        store.set_key("ollama", fake_key(), "adam")
    with pytest.raises(KeyRejected):
        store.clear_key("nope", "adam")


def test_a_broken_audit_log_stops_the_change(lab: Harness) -> None:
    (lab.root / "state").mkdir(parents=True, exist_ok=True)
    blocker = lab.root / "state" / "audit.jsonl"
    blocker.mkdir()  # the audit path is a directory: nothing can be appended
    admin, token = lab.as_user("adam")
    response = put(admin, token, "openai", key=fake_key())
    assert response.status_code == 500  # type: ignore[attr-defined]
    assert not (lab.root / "secrets" / "providers" / "openai.key").exists()


def test_write_failure_is_audited_and_reported(
    lab: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(src: object, dst: object) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "replace", boom)
    admin, token = lab.as_user("adam")
    response = put(admin, token, "openai", key=fake_key())
    assert response.status_code == 422  # type: ignore[attr-defined]
    assert any(e.outcome == "error" for e in lab.audit.recent())
    assert not [
        p for p in (lab.root / "secrets" / "providers").iterdir() if p.name.startswith(".key-")
    ]


# ---------------------------------------------------------------- no key anywhere


def test_no_key_in_files_logs_responses_or_audit(
    lab: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    key = fake_key("z")
    admin, token = lab.as_user("adam")
    texts = [
        put(admin, token, "openai", key=key).text,  # type: ignore[attr-defined]
        put(admin, token, "openai", key=key + " bad").text,  # type: ignore[attr-defined]
        admin.get("/dashboard/keys").text,
        admin.get("/dashboard/session").text,
        admin.delete("/dashboard/keys/openai", headers={"x-csrf-token": token}).text,
        put(admin, "wrong-token", "openai", key=key).text,  # type: ignore[attr-defined]
    ]
    audit_text = (lab.root / "state" / "audit.jsonl").read_text()
    meta_text = (lab.root / "state" / "keys.json").read_text()
    for text in [*texts, audit_text, meta_text, caplog.text]:
        assert key not in text
    key_dir = lab.root / "secrets" / "providers"
    assert [e for e in lab.audit.recent() if e.action == "key.set"]
    assert not any(
        key in p.read_text(errors="replace")
        for p in lab.root.rglob("*")
        if p.is_file() and p.parent != key_dir
    )


def test_repr_and_errors_of_the_models_hold_no_key(tmp_path: Path) -> None:
    store = ProviderKeyStore(tmp_path / "p", tmp_path / "m.json", JsonlAuditLog(tmp_path / "a"))
    key = fake_key("q")
    status = store.set_key("openai", key, "adam")
    assert key not in repr(status) and key not in status.model_dump_json()
    with pytest.raises(KeyRejected) as info:
        store.set_key("openai", key + " ", "adam")
    assert key not in str(info.value)


# ---------------------------------------------------------------- audit log


def entry(**over: object) -> AuditEntry:
    base = {
        "at": datetime(2026, 12, 16, tzinfo=UTC),
        "actor": "adam",
        "action": "x",
        "target": "t",
        "outcome": "ok",
    }
    return AuditEntry.model_validate({**base, **over})


def test_audit_appends_in_order_and_chains(tmp_path: Path) -> None:
    log = JsonlAuditLog(tmp_path / "state" / "a.jsonl")
    assert log.recent() == [] and log.verify()
    for i in range(5):
        log.record(entry(action=f"a{i}"))
    assert [e.action for e in log.recent(3)] == ["a4", "a3", "a2"]
    assert len(log.recent(100)) == 5 and log.recent(0) == []
    assert log.verify()
    assert stat.S_IMODE((tmp_path / "state" / "a.jsonl").stat().st_mode) == 0o600


def test_audit_detects_edits_and_removals(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    log = JsonlAuditLog(path)
    for i in range(4):
        log.record(entry(action=f"a{i}"))
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], lines[2], lines[3]]) + "\n")  # one line removed
    assert not log.verify()
    path.write_text("\n".join([lines[0].replace("a0", "zz"), *lines[1:]]) + "\n")  # one edited
    assert not log.verify()
    path.write_text("garbage\n")
    assert not log.verify() and log.recent() == []


def test_audit_never_truncates_what_is_there(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    JsonlAuditLog(path).record(entry(action="first"))
    JsonlAuditLog(path).record(entry(action="second"))  # a second instance appends
    assert [e.action for e in JsonlAuditLog(path).recent()] == ["second", "first"]
    assert JsonlAuditLog(path).verify()


def test_audit_scrubs_keys_and_control_characters(tmp_path: Path) -> None:
    log = JsonlAuditLog(tmp_path / "a.jsonl")
    key = fake_key("k")
    log.record(
        entry(
            actor=key,
            action="set\nFAKE LINE",
            target="Bearer abc.def",
            detail=key + "\r\n" + "A" * 400,
        )
    )
    text = (tmp_path / "a.jsonl").read_text()
    assert key not in text and len(text.splitlines()) == 1
    got = log.recent()[0]
    assert "\n" not in got.action and len(got.detail) <= MAX_FIELD_CHARS
    assert "[redacted]" in got.actor and "Bearer abc" not in got.target
    assert scrub("AIza" + "x" * 30) == "[redacted]"
    assert scrub("sk-ant-" + "x" * 30) == "[redacted]"
    assert scrub("plain text with ünïcode") == "plain text with ünïcode"
    assert scrub("a" + chr(0x2028) + "b") == "a b"
    log.verify()


def test_audit_skips_damaged_lines_and_reports_unwritable(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    log = JsonlAuditLog(path)
    log.record(entry(action="good"))
    with path.open("a") as handle:
        handle.write('{"not": "an entry"}\n')
    assert [e.action for e in log.recent()] == ["good"]
    directory = tmp_path / "dir"
    directory.mkdir()
    with pytest.raises(AuditLogBroken):
        JsonlAuditLog(directory).record(entry())
    path.write_bytes(b"\xff\xfe\n")
    with pytest.raises(AuditLogBroken):
        log.recent()


def test_audit_is_thread_safe(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    log = JsonlAuditLog(tmp_path / "a.jsonl")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: log.record(entry(action=f"n{i}")), range(40)))
    assert len(log.recent(100)) == 40 and log.verify()


def test_config_hash_follows_the_keys(lab: Harness) -> None:
    before = lab.keys.config_hash()
    lab.keys.set_key("openai", fake_key("e"), "adam")
    middle = lab.keys.config_hash()
    lab.keys.clear_key("openai", "adam")
    assert before != middle and lab.keys.config_hash() == before
    hashes = [e.config_hash for e in lab.audit.recent() if e.action == "key.set"]
    assert hashes == [middle]  # the audit holds the hash of the state the change leads to


# ---------------------------------------------------------------- the real app


@pytest.fixture
def real_app_client() -> Iterator[TestClient]:
    yield TestClient(create_app(), base_url="https://lab.test", raise_server_exceptions=False)


def test_real_app_mounts_the_security_parts(real_app_client: TestClient) -> None:
    response = real_app_client.get("/dashboard/session")
    assert response.status_code == 401
    assert response.headers["content-security-policy"] == CSP
    assert real_app_client.get("/dashboard/keys").status_code == 401
    assert (
        real_app_client.put("/dashboard/keys/openai", json={"key": fake_key()}).status_code == 401
    )
    assert "content-security-policy" not in real_app_client.get("/healthz").headers


def test_suite_of_refuses_an_app_without_it() -> None:
    bare = FastAPI()

    @bare.get("/dashboard/x")
    def x(_: ViewerSession = Depends(require_role("viewer"))) -> None:  # noqa: B008
        return None

    assert TestClient(bare, raise_server_exceptions=False).get("/dashboard/x").status_code == 500


def test_json_dump_of_session_is_plain(lab: Harness) -> None:
    client, _ = lab.as_user("olga")
    assert set(json.loads(client.get("/dashboard/session").text)) == {"user", "role", "csrf_token"}


# --- the dashboard inside the collector: read-only state, no key directory ----------


class Container:
    """What the collector container sees: state is read-only except state/dashboard, the
    key directory does not exist, and the host helper (root) is played by the test."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.state = root / "state"
        self.writable = self.state / "dashboard"
        self.writable.mkdir(parents=True)
        (root / "secrets" / "dashboard").mkdir(parents=True)
        self.env = {
            "LAB_ROOT": str(root),
            "LAB_DASHBOARD_STATE_DIR": str(self.writable),
            "LAB_DASHBOARD_KEY_SPOOL": str(self.writable / "keys"),
            "LAB_DASHBOARD_USERS_FILE": str(root / "secrets" / "dashboard" / "users"),
            "LAB_DASHBOARD_ROLES": "adam=admin",
        }
        (root / "secrets" / "dashboard" / "users").write_text(
            PasswordTable.line_for("adam", "correct horse") + "\n", encoding="ascii"
        )
        self.state.chmod(0o555)  # the read-only mount
        self.suite = SecuritySuite.from_env(self.env)
        self.app = FastAPI()
        self.suite.install(self.app)
        self.app.include_router(auth_router)
        self.app.include_router(keys_router)

    def close(self) -> None:
        self.state.chmod(0o755)

    def host_applies(self, provider: str, fingerprint: str, by: str = "adam") -> None:
        """What secrets.sh apply-spool leaves behind: the request gone, the status written."""
        (self.writable / "keys" / f"{provider}.req").unlink()
        status = self.writable / "keys-status.json"
        held = json.loads(status.read_text()) if status.exists() else {}
        held[provider] = {"fingerprint": fingerprint, "by": by, "at": "2026-12-16T10:00:00+00:00"}
        status.write_text(json.dumps(held))


@pytest.fixture
def box(tmp_path: Path) -> Iterator[Container]:
    container = Container(tmp_path)
    yield container
    container.close()


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores a read-only mode")
def test_sign_in_and_audit_work_with_read_only_state(box: Container) -> None:
    client = TestClient(box.app, base_url="https://lab.test")
    ok = client.post("/dashboard/login", json={"user": "adam", "password": "correct horse"})
    assert ok.status_code == 204, ok.text
    bad = client.post("/dashboard/login", json={"user": "adam", "password": "wrong"})
    assert bad.status_code in (401, 403)
    assert (box.writable / "dashboard-audit.jsonl").exists()
    assert box.suite.audit.verify()
    assert not (box.state / "dashboard-audit.jsonl").exists()


def test_the_container_suite_uses_the_spool_not_the_key_directory(box: Container) -> None:
    assert isinstance(box.suite.keys, SpooledKeyStore)
    assert not (box.root / "secrets" / "providers").exists()


def test_a_key_change_is_a_private_request_the_host_applies(box: Container) -> None:
    import hashlib

    key = fake_key("q")
    status = box.suite.keys.set_key("openai", key, "adam")
    assert status.reload == "pending" and not status.is_set
    request = box.writable / "keys" / "openai.req"
    assert stat.S_IMODE(request.stat().st_mode) == 0o600
    assert json.loads(request.read_text()) == {
        "action": "set",
        "key": key,
        "by": "adam",
        "at": json.loads(request.read_text())["at"],
    }
    assert not [p for p in (box.writable / "keys").iterdir() if p.name.startswith(".req-")]
    assert not (box.root / "secrets" / "providers").exists()
    # the key never reaches the audit log or the status
    assert key not in (box.writable / "dashboard-audit.jsonl").read_text()
    assert key not in repr(box.suite.keys.status())
    # once the host has applied it, the status shows the fingerprint and who did it
    box.host_applies("openai", hashlib.sha256(key.encode()).hexdigest())
    shown = {s.provider: s for s in box.suite.keys.status()}
    assert shown["openai"].is_set and shown["openai"].changed_by == "adam"
    assert shown["openai"].fingerprint == hashlib.sha256(key.encode()).hexdigest()
    assert shown["openai"].reload is None and shown["anthropic"].is_set is False


def test_a_clear_is_queued_and_refused_when_there_is_nothing_to_clear(box: Container) -> None:
    keys = box.suite.keys
    with pytest.raises(KeyRejected):
        keys.clear_key("gemini", "adam")
    keys.set_key("gemini", fake_key("g"), "adam")
    status = keys.clear_key("gemini", "adam")  # a queued set can still be taken back
    assert status.reload == "pending"
    assert json.loads((box.writable / "keys" / "gemini.req").read_text())["action"] == "clear"
    assert "key" not in json.loads((box.writable / "keys" / "gemini.req").read_text())


@pytest.mark.parametrize("bad", ["", "short", "has space in it 1234567890", "k\n" * 20, "é" * 30])
def test_the_spool_takes_only_keys_the_gateway_would_take(box: Container, bad: str) -> None:
    with pytest.raises(KeyRejected):
        box.suite.keys.set_key("anthropic", bad, "adam")
    assert not (box.writable / "keys").exists() or not list((box.writable / "keys").iterdir())


def test_a_damaged_status_file_shows_every_key_as_not_set(box: Container) -> None:
    (box.writable / "keys-status.json").write_text("{not json")
    assert [s.is_set for s in box.suite.keys.status()] == [False, False, False]
    (box.writable / "keys-status.json").write_text(
        json.dumps({"openai": {"fingerprint": "../../etc/passwd", "by": "x", "at": "?"}})
    )
    assert [s.is_set for s in box.suite.keys.status()] == [False, False, False]


def test_a_broken_spool_stops_the_change_and_audits_it(box: Container) -> None:
    (box.writable / "keys").write_text("a file where the spool directory should be")
    with pytest.raises((KeyRejected, OSError)):
        box.suite.keys.set_key("openai", fake_key("z"), "adam")
    assert not (box.root / "secrets" / "providers").exists()
