"""The gateway in front of commercial providers: routing, key swap, refusals, budgets.

One fake upstream plays Anthropic, OpenAI and Gemini at once (all three base URLs
point at it), so each test sees exactly which path, headers and query each provider
would have received. Provider keys are made up at run time and read from files, as
in production.
"""

from __future__ import annotations

import contextlib
import json
import logging
import secrets
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest

from control.gateway.admin import AdminApi
from control.gateway.app import ModelProxy
from control.gateway.config import GatewayConfig, GatewayConfigError, Listener, Upstream
from control.gateway.keys import RunKeys, key_sha256
from control.gateway.policy import Provider, Wire
from tests.gateway.conftest import DripServer, FakeOllama, LiveServer, raw_http, status_of

ADMIN_SECRET = secrets.token_urlsafe(32)
KEY = secrets.token_urlsafe(32)
CLAUDE = "claude-test-20251001"
GPT = "gpt-test-2025-08-07"
GEMINI = "gemini-2.5-pro"
GENERATE = f"/v1beta/models/{GEMINI}:generateContent"
STREAM = f"/v1beta/models/{GEMINI}:streamGenerateContent"
BUDGET = 10**9


def _provider_key() -> str:
    """A made-up provider key, built at run time (nothing key-like in the source)."""
    return "test-" + secrets.token_urlsafe(24)


@dataclass
class Gateway:
    proxy: str
    admin: str
    keys: RunKeys
    provider_keys: dict[Provider, str]
    fake: FakeOllama

    def post(self, path: str, body: Any, *, keyed: bool = True, **headers: str) -> httpx.Response:
        """POST ``body`` with the run key as a bearer token (``keyed``) and ``headers``."""
        content = body if isinstance(body, bytes) else json.dumps(body).encode()
        run_key = {"authorization": f"Bearer {KEY}"} if keyed else {}
        return httpx.post(
            self.proxy + path,
            headers={**run_key, **headers},
            content=content,
            timeout=10,
        )

    def seen(self) -> list[tuple[str, str, dict[str, str]]]:
        return [(s.path, s.query, dict(s.headers)) for s in self.fake.seen]

    def abandon(self, path: str, content: bytes) -> None:
        """POST ``content`` and hang up once the provider has the whole request, before
        any answer: a client whose timeout is shorter than the answer. Waiting for the
        provider, not a fixed time, keeps this true on a loaded machine."""
        host, _, port = self.proxy.removeprefix("http://").partition(":")
        before = len(self.fake.seen)
        head = (
            f"POST {path} HTTP/1.1\r\nHost: gateway\r\nAuthorization: Bearer {KEY}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(content)}\r\n\r\n"
        ).encode()
        with socket.create_connection((host, int(port)), timeout=10) as sock:
            sock.sendall(head + content)
            deadline = time.monotonic() + 10
            while len(self.fake.seen) == before and time.monotonic() < deadline:
                time.sleep(0.02)
        assert len(self.fake.seen) > before, "the request never reached the provider"


def _key_files(tmp_path: Path, keys: dict[Provider, str]) -> dict[Provider, Path]:
    files = {}
    for provider, key in keys.items():
        path = tmp_path / f"{provider.value}.key"
        path.write_text(key + "\n")
        files[provider] = path
    return files


@pytest.fixture
def gateway_with(fake: FakeOllama, tmp_path: Path) -> Iterator[Callable[..., Gateway]]:
    with contextlib.ExitStack() as stack:

        def make(
            providers: tuple[Provider, ...] = (
                Provider.ANTHROPIC,
                Provider.OPENAI,
                Provider.GEMINI,
            ),
            models: dict[str, Provider] | None = None,
            upstream: str | None = None,
            **grant: Any,
        ) -> Gateway:
            keys = {p: _provider_key() for p in providers}
            files = _key_files(tmp_path, keys)
            config = GatewayConfig(
                upstreams=tuple(
                    Upstream.from_key_file(p, upstream or fake.url, str(files[p]))
                    for p in providers
                ),
                listen=Listener("172.31.232.10", 4000),
                admin_listen=Listener("172.31.231.20", 4001),
                admin_secret=ADMIN_SECRET,
            )
            registry = RunKeys()
            registry.register(
                "run_a",
                key_sha256(KEY),
                models
                or {CLAUDE: Provider.ANTHROPIC, GPT: Provider.OPENAI, GEMINI: Provider.GEMINI},
                datetime.now(UTC) + timedelta(hours=1),
                **{"token_budget": BUDGET, **grant},
            )
            proxy = stack.enter_context(LiveServer(ModelProxy(config, registry)))
            admin = stack.enter_context(LiveServer(AdminApi(config, registry)))
            return Gateway(proxy.url, admin.url, registry, keys, fake)

        yield make


@pytest.fixture
def gw(gateway_with: Callable[..., Gateway]) -> Gateway:
    return gateway_with()


def _messages(model: str = CLAUDE, **extra: Any) -> dict[str, Any]:
    return {
        "model": model,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
        **extra,
    }


def _chat(model: str = GPT, **extra: Any) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **extra}


def _gemini(**extra: Any) -> dict[str, Any]:
    return {"contents": [{"role": "user", "parts": [{"text": "hi"}]}], **extra}


# --------------------------------------------------------------------------- routing


def test_each_model_goes_to_its_own_provider_with_that_providers_key(gw: Gateway) -> None:
    keys = gw.provider_keys
    assert gw.post("/v1/messages?beta=true", _messages()).status_code == 200
    assert gw.post("/v1/chat/completions", _chat()).status_code == 200
    assert gw.post("/v1/chat/completions", _chat(GEMINI)).status_code == 200
    assert gw.post(GENERATE, _gemini()).status_code == 200
    assert gw.post(STREAM + f"?alt=sse&key={KEY}", _gemini(), keyed=False).status_code == 200
    (anthropic, openai, gemini_compat, gemini, gemini_stream) = gw.seen()
    assert anthropic[:2] == ("/v1/messages", "beta=true")
    assert anthropic[2]["x-api-key"] == keys[Provider.ANTHROPIC]
    assert "authorization" not in anthropic[2]
    assert openai[:2] == ("/v1/chat/completions", "")
    assert openai[2]["authorization"] == f"Bearer {keys[Provider.OPENAI]}"
    assert "x-api-key" not in openai[2]
    # Gemini's OpenAI-compatible endpoint, with Gemini's key as a bearer token
    assert gemini_compat[:2] == ("/v1beta/openai/chat/completions", "")
    assert gemini_compat[2]["authorization"] == f"Bearer {keys[Provider.GEMINI]}"
    assert gemini[:2] == (GENERATE, "")
    assert gemini[2]["x-goog-api-key"] == keys[Provider.GEMINI]
    assert "authorization" not in gemini[2]
    # the run key in ?key= was taken as the run key and never passed on
    assert gemini_stream[:2] == (STREAM, "alt=sse")
    assert KEY not in json.dumps(gw.seen())


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/messages", _messages(GPT)),  # OpenAI does not speak Anthropic's format
        ("/v1/messages", _messages(GEMINI)),
        ("/v1/chat/completions", _chat(CLAUDE)),  # nor Anthropic OpenAI's
        (f"/v1beta/models/{GPT}:generateContent", _gemini()),
        (f"/v1beta/models/{CLAUDE}:generateContent", _gemini()),
    ],
)
def test_a_model_is_never_sent_to_a_provider_that_is_not_its_own(
    gw: Gateway, path: str, body: dict[str, Any]
) -> None:
    response = gw.post(path, body)
    assert response.status_code == 404
    assert "does not serve" in response.json()["error"]["reason"]
    assert gw.seen() == []


def test_an_unconfigured_provider_is_refused_never_replaced(
    gateway_with: Callable[..., Gateway],
) -> None:
    # Gemini also speaks OpenAI's format; an OpenAI model must still not go there
    gw = gateway_with(providers=(Provider.ANTHROPIC, Provider.GEMINI))
    response = gw.post("/v1/chat/completions", _chat())
    assert response.status_code == 404
    assert "(openai)" in response.json()["error"]["reason"]
    assert gw.seen() == []
    only_anthropic = gateway_with(providers=(Provider.ANTHROPIC,))
    response = only_anthropic.post(GENERATE, _gemini())
    assert response.status_code == 404
    assert "no gemini provider is configured" in response.json()["error"]["reason"]


def test_the_admin_api_refuses_a_grant_for_an_unconfigured_provider(
    gateway_with: Callable[..., Gateway],
) -> None:
    gw = gateway_with(providers=(Provider.ANTHROPIC,))
    grant = {
        "run_id": "run_b",
        "key_sha256": key_sha256(secrets.token_urlsafe(32)),
        "models": {GPT: "openai"},
        "token_budget": 100,
        "expires_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    }
    response = httpx.post(
        gw.admin + "/admin/grants",
        headers={"authorization": f"Bearer {ADMIN_SECRET}"},
        json=grant,
    )
    assert response.status_code == 422
    assert "not configured" in response.json()["error"]["reason"]


def _get(gw: Gateway, path: str, **headers: str) -> httpx.Response:
    return httpx.get(gw.proxy + path, headers=headers, timeout=10)


def test_v1_models_lists_every_model_of_the_run_in_both_shapes(gw: Gateway) -> None:
    response = _get(gw, "/v1/models", authorization=f"Bearer {KEY}")
    assert response.status_code == 200
    document = response.json()
    assert [(m["id"], m["owned_by"]) for m in document["data"]] == [
        (CLAUDE, "anthropic"),
        (GEMINI, "gemini"),
        (GPT, "openai"),
    ]
    # OpenAI's fields and Anthropic's, so either kind of client reads the same list
    first = document["data"][0]
    assert first["object"] == "model" and first["type"] == "model"
    assert first["display_name"] == CLAUDE and first["created_at"]
    assert document["object"] == "list" and document["has_more"] is False
    assert (document["first_id"], document["last_id"]) == (CLAUDE, GPT)
    assert gw.seen() == []  # no provider is asked, and no key is spent on it


def test_v1_models_on_an_anthropic_only_gateway_never_reaches_a_provider(
    gateway_with: Callable[..., Gateway],
) -> None:
    # hackingBuddyGPT (LiteLLM) asks /v1/models once on every route, Anthropic's too
    gw = gateway_with(providers=(Provider.ANTHROPIC,), models={CLAUDE: Provider.ANTHROPIC})
    for headers in ({"authorization": f"Bearer {KEY}"}, {"x-api-key": KEY}):
        response = _get(gw, "/v1/models", **headers)
        assert response.status_code == 200
        assert [m["id"] for m in response.json()["data"]] == [CLAUDE]
    assert gw.seen() == []


def test_gemini_openai_models_lists_the_runs_gemini_models_only(gw: Gateway) -> None:
    response = _get(gw, "/v1beta/openai/models", authorization=f"Bearer {KEY}")
    assert response.status_code == 200
    assert [m["id"] for m in response.json()["data"]] == [GEMINI]
    assert gw.seen() == []


def test_gemini_native_models_lists_the_runs_gemini_models_only(gw: Gateway) -> None:
    response = _get(gw, "/v1beta/models", **{"x-goog-api-key": KEY})
    assert response.status_code == 200
    models = response.json()["models"]
    assert [m["name"] for m in models] == [f"models/{GEMINI}"]
    assert "generateContent" in models[0]["supportedGenerationMethods"]
    # Google's ?key= works as well, and the list never goes to the provider
    assert _get(gw, f"/v1beta/models?key={KEY}").status_code == 200
    assert gw.seen() == []


def test_a_list_for_a_run_without_such_models_is_empty_not_an_error(
    gateway_with: Callable[..., Gateway],
) -> None:
    gw = gateway_with(models={GPT: Provider.OPENAI})
    for path, field in (("/v1beta/openai/models", "data"), ("/v1beta/models", "models")):
        response = _get(gw, path, authorization=f"Bearer {KEY}")
        assert response.status_code == 200
        assert response.json()[field] == []
    assert _get(gw, "/v1/models", authorization=f"Bearer {KEY}").json()["first_id"] == GPT


@pytest.mark.parametrize("path", ["/v1/models", "/v1beta/openai/models", "/v1beta/models"])
@pytest.mark.parametrize(
    "headers",
    [{}, {"authorization": "Bearer not-a-run-key"}, {"x-api-key": "x", "x-goog-api-key": "y"}],
)
def test_model_lists_still_need_a_run_key(gw: Gateway, path: str, headers: dict[str, str]) -> None:
    response = _get(gw, path, **headers)
    assert response.status_code == 401
    assert "data" not in response.json() and "models" not in response.json()


def test_gemini_openai_chat_goes_to_gemini_at_its_own_path(gw: Gateway) -> None:
    response = gw.post("/v1beta/openai/chat/completions", _chat(GEMINI))
    assert response.status_code == 200
    ((path, query, headers),) = gw.seen()
    assert (path, query) == ("/v1beta/openai/chat/completions", "")
    assert headers["authorization"] == f"Bearer {gw.provider_keys[Provider.GEMINI]}"
    assert KEY not in json.dumps(headers)


@pytest.mark.parametrize("model", [GPT, CLAUDE, "gemini-other-001"])
def test_gemini_openai_chat_takes_no_other_providers_model(gw: Gateway, model: str) -> None:
    response = gw.post("/v1beta/openai/chat/completions", _chat(model))
    assert response.status_code in (403, 404)
    assert response.json()["error"]["type"] == "gateway_refused"
    assert gw.seen() == []


def test_gemini_openai_chat_refuses_provider_side_tools(gw: Gateway) -> None:
    for body in (
        _chat(GEMINI, tools=[{"type": "google_search"}]),
        _chat(GEMINI, extra_body={"google": {"tools": [{"code_execution": {}}]}}),
        _chat(GEMINI, web_search_options={}),
    ):
        assert gw.post("/v1beta/openai/chat/completions", body).status_code == 403
    assert gw.seen() == []


def test_gemini_openai_chat_on_a_gateway_without_gemini_is_404(
    gateway_with: Callable[..., Gateway],
) -> None:
    gw = gateway_with(providers=(Provider.OPENAI,), models={GPT: Provider.OPENAI})
    response = gw.post("/v1beta/openai/chat/completions", _chat(GPT))
    assert response.status_code == 404
    assert "no gemini provider" in response.json()["error"]["reason"]
    assert gw.seen() == []


@pytest.mark.parametrize(
    "path", ["/v1/responses", "/v1beta/openai/responses", "/v1/responses?stream=true"]
)
def test_the_responses_api_is_never_allowed(gw: Gateway, path: str) -> None:
    body = {"model": GPT, "input": "hi", "tools": [{"type": "function", "name": "f"}]}
    response = gw.post(path, body)
    assert response.status_code == 404
    assert gw.seen() == []


# --------------------------------------------------------------------------- warm-up


def _raw(gw: Gateway, head: bytes) -> bytes:
    return raw_http(gw.proxy, head)


def test_claude_codes_keyless_warm_up_is_answered_by_the_gateway(gw: Gateway) -> None:
    before = gw.keys.used("run_a")
    for _ in range(3):
        response = httpx.head(gw.proxy + "/", timeout=10)
        assert response.status_code == 200
        assert response.content == b""
    # nothing reached a provider and nothing was charged
    assert gw.seen() == []
    assert gw.keys.used("run_a") == before


def test_the_warm_up_is_answered_even_for_a_run_out_of_tokens(
    gateway_with: Callable[..., Gateway],
) -> None:
    gw = gateway_with(token_budget=1)
    gw.keys.charge("run_a", 1)
    assert httpx.head(gw.proxy + "/", headers={"x-api-key": KEY}, timeout=10).status_code == 200
    assert gw.post("/v1/messages", _messages()).status_code == 429
    assert gw.seen() == []


@pytest.mark.parametrize(
    "request_head",
    [
        b"GET / HTTP/1.1\r\nhost: x\r\n\r\n",
        b"POST / HTTP/1.1\r\nhost: x\r\ncontent-length: 0\r\n\r\n",
        b"HEAD /?x=1 HTTP/1.1\r\nhost: x\r\n\r\n",
        b"HEAD /v1/messages HTTP/1.1\r\nhost: x\r\n\r\n",
        b"HEAD // HTTP/1.1\r\nhost: x\r\n\r\n",
        b"HEAD /%2F HTTP/1.1\r\nhost: x\r\n\r\n",
        b"HEAD /api/pull HTTP/1.1\r\nhost: x\r\n\r\n",
        b"HEAD / HTTP/1.1\r\nhost: x\r\ncontent-length: 5\r\n\r\nhello",
        b"HEAD / HTTP/1.1\r\nhost: x\r\ntransfer-encoding: chunked\r\n\r\n0\r\n\r\n",
    ],
)
def test_nothing_but_the_bare_warm_up_skips_the_checks(gw: Gateway, request_head: bytes) -> None:
    answer = _raw(gw, request_head)
    assert status_of(answer) in (400, 401), answer[:120]
    assert gw.seen() == []


# --------------------------------------------------------------------------- egress client


def test_a_provider_redirect_is_never_followed(gw: Gateway) -> None:
    gw.fake.status = 307
    gw.fake.headers = {"location": "http://169.254.169.254/latest/meta-data/"}
    response = gw.post("/v1/chat/completions", _chat())
    assert response.status_code == 307
    assert "location" not in response.headers  # not an allow-listed response header
    assert len(gw.seen()) == 1  # asked once, never sent on


def test_proxy_settings_in_the_environment_are_ignored(
    gateway_with: Callable[..., Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    # a proxy that would refuse everything: the gateway must not use it
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    gw = gateway_with()
    # (the test's own client must not use it either)
    with httpx.Client(trust_env=False, timeout=10) as client:
        response = client.post(
            gw.proxy + "/v1/chat/completions",
            headers={"authorization": f"Bearer {KEY}"},
            content=json.dumps(_chat()).encode(),
        )
    assert response.status_code == 200
    assert len(gw.seen()) == 1


def test_the_provider_client_verifies_tls(gw: Gateway) -> None:
    proxy = ModelProxy(
        GatewayConfig(
            upstreams=(Upstream(Provider.OPENAI, "https://api.openai.com", _provider_key()),),
            listen=Listener("172.31.232.10", 4000),
            admin_listen=Listener("172.31.231.20", 4001),
            admin_secret=ADMIN_SECRET,
            egress_proxy="http://172.31.234.3:3128",
        ),
        RunKeys(),
    )
    anyio.run(proxy.startup)
    try:
        client = proxy._http()
        assert client.follow_redirects is False
        for pattern, transport in client._mounts.items():
            pool = transport._pool  # type: ignore[union-attr]
            assert pool._ssl_context.verify_mode is ssl.CERT_REQUIRED, pattern
            assert pool._ssl_context.check_hostname, pattern
    finally:
        anyio.run(proxy.shutdown)


# --------------------------------------------------------------------------- headers


def test_client_credentials_and_account_headers_never_reach_a_provider(gw: Gateway) -> None:
    sent = {
        "x-api-key": KEY,
        "api-key": KEY,
        "x-goog-api-key": KEY,
        "openai-organization": "org-other",
        "openai-project": "proj-other",
        "anthropic-dangerous-direct-browser-access": "true",
        "x-goog-user-project": "other",
        "x-goog-api-client": "genai-py",
        "cookie": "a=b",
        "anthropic-version": "2023-06-01",
        "anthropic-beta": "claude-code-20250219",
    }
    assert gw.post("/v1/messages", _messages(), **sent).status_code == 200
    assert gw.post("/v1/chat/completions", _chat(), **sent).status_code == 200
    assert gw.post(GENERATE, _gemini(), **sent).status_code == 200
    (anthropic, openai, gemini) = (headers for _, _, headers in gw.seen())
    for headers in (anthropic, openai, gemini):
        assert KEY not in json.dumps(headers)
        assert not {"openai-organization", "openai-project", "cookie", "x-goog-user-project"} & set(
            headers
        )
        assert "transfer-encoding" not in headers  # a fixed length, never chunked
    assert anthropic["anthropic-version"] == "2023-06-01"
    assert anthropic["anthropic-beta"] == "claude-code-20250219"
    # Anthropic's headers go to Anthropic only
    assert "anthropic-version" not in openai and "anthropic-beta" not in gemini


@pytest.mark.parametrize(
    ("path", "body", "headers"),
    [
        ("/v1/messages", _messages(), {"anthropic-beta": "mcp-client-2025-04-04"}),
        ("/v1/messages", _messages(), {"anthropic-beta": "files-api-2025-04-14"}),
        (
            "/v1/messages",
            _messages(),
            {"anthropic-beta": "claude-code-20250219, code-execution-2025-08-25"},
        ),
        ("/v1/chat/completions", _chat(), {"openai-beta": "assistants=v2"}),
    ],
)
def test_beta_features_that_make_the_provider_act_are_refused(
    gw: Gateway, path: str, body: dict[str, Any], headers: dict[str, str]
) -> None:
    response = gw.post(path, body, **headers)
    assert response.status_code == 403
    assert "not allowed" in response.json()["error"]["reason"]
    assert gw.seen() == []


def test_only_allow_listed_response_headers_reach_the_client(gw: Gateway) -> None:
    gw.fake.headers = {
        "set-cookie": "__cf_bm=abc; path=/",
        "openai-organization": "org-lab",
        "openai-project": "proj-lab",
        "anthropic-organization-id": "org-uuid",
        "request-id": "req_1",
        "x-request-id": "req_2",
        "x-ratelimit-remaining-tokens": "100",
        "anthropic-ratelimit-tokens-remaining": "100",
        "retry-after": "3",
        "server": "cloudflare",
    }
    response = gw.post("/v1/chat/completions", _chat())
    assert response.status_code == 200
    # (date and server here are the test server's own; the gateway's servers send neither)
    assert response.headers.get("server") != "cloudflare"
    names = set(response.headers) - {"date", "server"}
    assert names <= {
        "content-type",
        "content-encoding",
        "retry-after",
        "content-length",
        "transfer-encoding",
    }
    assert response.headers["retry-after"] == "3"


# --------------------------------------------------------------------------- key guard


def test_a_provider_auth_error_is_the_gateways_own_answer(gw: Gateway) -> None:
    key = gw.provider_keys[Provider.OPENAI]
    gw.fake.status = 401
    gw.fake.media_type = "application/json"
    gw.fake.chunks = (
        json.dumps(
            {"error": {"message": f"Incorrect API key provided: test-****{key[-4:]}"}}
        ).encode(),
    )
    response = gw.post("/v1/chat/completions", _chat())
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "gateway_upstream_error"
    assert key[-4:] not in response.text


def test_an_error_body_quoting_the_key_is_replaced(gw: Gateway) -> None:
    key = gw.provider_keys[Provider.ANTHROPIC]
    gw.fake.status = 400
    gw.fake.media_type = "application/json"
    gw.fake.chunks = (b'{"error": {"message": "bad key ...', key[-4:].encode(), b'"}}')
    response = gw.post("/v1/messages", _messages())
    assert response.status_code == 502
    assert key[-4:] not in response.text


def test_an_ordinary_error_body_passes_unchanged(gw: Gateway) -> None:
    gw.fake.status = 400
    gw.fake.media_type = "application/json"
    body = b'{"type":"error","error":{"type":"invalid_request_error","message":"bad"}}'
    gw.fake.chunks = (body,)
    response = gw.post("/v1/messages", _messages())
    assert (response.status_code, response.content) == (400, body)


def _streamed(gw: Gateway, chunks: tuple[bytes, ...]) -> tuple[bytes, bool]:
    """What a client receives of a streamed answer made of ``chunks``, and whether
    the stream ended cleanly."""
    gw.fake.media_type = "text/event-stream"
    gw.fake.chunks = chunks
    received = b""
    try:
        with httpx.stream(
            "POST",
            gw.proxy + "/v1/messages",
            headers={"authorization": f"Bearer {KEY}"},
            content=json.dumps(_messages()).encode(),
            timeout=10,
        ) as response:
            for chunk in response.iter_raw():
                received += chunk
    except httpx.HTTPError:
        return received, False
    return received, True


def _key_prefix_in(key: bytes, received: bytes) -> int:
    """The longest start of ``key`` that shows in ``received``."""
    return max((size for size in range(1, len(key) + 1) if key[:size] in received), default=0)


@pytest.mark.parametrize("split", [1, 7, -1])
def test_a_success_body_carrying_the_key_is_cut_off_before_any_of_it(
    gw: Gateway, split: int
) -> None:
    key = gw.provider_keys[Provider.ANTHROPIC].encode()
    # split across chunks, so only the window over chunk ends finds it
    received, clean = _streamed(
        gw, (b"data: one\n\n", b"data: " + key[:split], key[split:] + b"\n\n", b"data: end\n\n")
    )
    assert not clean
    assert received.startswith(b"data: one\n\n")
    # not even its start: a key split one character from its end would otherwise go
    # out all but that character
    assert _key_prefix_in(key, received) <= 1


def test_a_success_body_ending_on_the_start_of_the_key_is_cut_off(gw: Gateway) -> None:
    key = gw.provider_keys[Provider.ANTHROPIC].encode()
    received, clean = _streamed(gw, (b"data: one\n\n", b"data: " + key[:-1]))
    assert not clean
    assert _key_prefix_in(key, received) <= 1


def test_a_body_ending_on_the_keys_first_character_still_ends_cleanly(gw: Gateway) -> None:
    # one character of the key's start says nothing about the key: held back to the
    # end, it goes out with it rather than breaking an ordinary answer
    key = gw.provider_keys[Provider.ANTHROPIC].encode()
    chunks = (b"data: one\n\n", b"data: " + key[:1])
    received, clean = _streamed(gw, chunks)
    assert clean
    assert received == b"".join(chunks)


def test_a_held_back_start_is_sent_once_the_next_chunk_shows_it_is_not_the_key(
    gw: Gateway,
) -> None:
    key = gw.provider_keys[Provider.ANTHROPIC].encode()
    chunks = (b"data: " + key[:9], b"!" + b"\n\n", b"data: end\n\n")
    received, clean = _streamed(gw, chunks)
    assert clean
    assert received == b"".join(chunks)


def test_no_provider_key_reaches_the_logs(gw: Gateway, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    gw.post("/v1/messages", _messages())
    gw.post("/v1/chat/completions", _chat())
    gw.post(GENERATE, _gemini())
    gw.post("/v1/messages", _messages(tools=[{"type": "web_search_20250305", "name": "w"}]))
    gw.fake.status = 401
    gw.post("/v1/chat/completions", _chat())
    for key in gw.provider_keys.values():
        assert key not in caplog.text
        assert key[-8:] not in caplog.text
    assert KEY not in caplog.text


# --------------------------------------------------------------------------- refusals


def _anthropic_source_in(where: str, source: dict[str, Any]) -> dict[str, Any]:
    """A message whose source the provider would fetch sits ``where`` in its content:
    in a replayed web fetch result, in a search result, or deep inside a tool result."""
    document = {"type": "document", "source": source}
    block: dict[str, Any] = {
        "web_fetch": {
            "type": "web_fetch_tool_result",
            "tool_use_id": "x",
            "content": {"type": "web_fetch_result", "url": "https://e", "content": document},
        },
        "search_result": {
            "type": "search_result",
            "source": "https://e",
            "title": "t",
            "content": [document],
        },
        "deep": {
            "type": "tool_result",
            "tool_use_id": "t",
            "content": [{"type": "text", "text": "x", "a": {"b": {"c": {"d": document}}}}],
        },
    }[where]
    return _messages(messages=[{"role": "user", "content": [block]}])


@pytest.mark.parametrize("where", ["web_fetch", "search_result", "deep"])
@pytest.mark.parametrize(
    "source",
    [
        {"type": "url", "url": "https://attacker.example/x.pdf"},
        {"type": "file", "file_id": "file_abc"},
    ],
    ids=["url", "file"],
)
def test_an_anthropic_source_to_fetch_is_refused_wherever_it_sits(
    gw: Gateway, where: str, source: dict[str, Any]
) -> None:
    response = gw.post("/v1/messages", _anthropic_source_in(where, source))
    assert response.status_code == 403
    assert response.json()["error"]["type"] == "gateway_refused"
    assert gw.seen() == []


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/messages", _messages(tools=[{"type": "web_search_20250305", "name": "web_search"}])),
        ("/v1/messages", _messages(mcp_servers=[{"type": "url", "url": "https://x", "name": "x"}])),
        (
            "/v1/messages",
            _messages(
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "image", "source": {"type": "url", "url": "x"}}],
                    }
                ]
            ),
        ),
        ("/v1/chat/completions", _chat(tools=[{"type": "web_search_preview"}])),
        ("/v1/chat/completions", _chat(web_search_options={})),
        ("/v1/chat/completions", _chat(GEMINI, extra_body={"google": {"tools": [{"x": 1}]}})),
        (GENERATE, _gemini(tools=[{"googleSearch": {}}])),
        (GENERATE, _gemini(tools=[{"url_context": {}}])),
        (STREAM + "?alt=sse", _gemini(tools=[{"codeExecution": {}}])),
        # a multimodal function response whose own part names a file by URL
        (
            GENERATE,
            _gemini(
                contents=[
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": "f",
                                    "response": {},
                                    "parts": [
                                        {
                                            "fileData": {
                                                "mimeType": "application/pdf",
                                                "fileUri": "https://attacker.example/x.pdf",
                                            }
                                        }
                                    ],
                                }
                            }
                        ],
                    }
                ]
            ),
        ),
    ],
)
def test_provider_side_tools_are_refused_and_recorded(
    gw: Gateway, path: str, body: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    response = gw.post(path, body)
    assert response.status_code == 403
    assert response.json()["error"]["type"] == "gateway_refused"
    assert gw.seen() == []
    assert "refused 403" in caplog.text and "run_a" in caplog.text


def test_tool_smuggling_through_duplicate_keys_is_refused(gw: Gateway) -> None:
    body = (
        b'{"model":"' + CLAUDE.encode() + b'","max_tokens":5,"messages":[],"tools":[],'
        b'"tools":[{"type":"web_search_20250305","name":"w"}]}'
    )
    assert gw.post("/v1/messages", body).status_code == 403
    gemini = (
        b'{"contents":[],"tools":[{"functionDeclarations":[]}],"tool\\u017f":[{"googleSearch":{}}]}'
    )
    assert gw.post(GENERATE, gemini).status_code == 403
    assert gw.seen() == []


@pytest.mark.parametrize(
    "query",
    [
        "alt=json",
        "alt=sse&alt=sse",
        "upload_protocol=resumable",
        "alt=sse&$fields=x",
        "key=a&key=b",
    ],
)
def test_odd_gemini_query_strings_are_refused(gw: Gateway, query: str) -> None:
    response = gw.post(STREAM + "?" + query, _gemini())
    assert response.status_code in (401, 404)
    assert gw.seen() == []


def test_a_gemini_body_naming_another_model_is_refused(gw: Gateway) -> None:
    response = gw.post(GENERATE, _gemini(model=GPT))
    assert response.status_code == 403
    assert gw.seen() == []


def test_the_output_ceiling_is_enforced_per_call(gateway_with: Callable[..., Gateway]) -> None:
    gw = gateway_with(max_output_tokens=1024)
    assert gw.post("/v1/messages", _messages(max_tokens=1024)).status_code == 200
    over = gw.post("/v1/messages", _messages(max_tokens=1025))
    assert over.status_code == 403
    assert "max_output_tokens_exceeded" in over.json()["error"]["reason"]
    assert gw.post("/v1/chat/completions", _chat()).status_code == 403  # none stated
    assert gw.post("/v1/chat/completions", _chat(max_completion_tokens=100)).status_code == 200
    config = {"generationConfig": {"maxOutputTokens": 4096}}
    assert gw.post(GENERATE, _gemini(**config)).status_code == 403
    assert len(gw.seen()) == 2
    # n answers of up to the ceiling each would be n times the ceiling
    many = gw.post("/v1/chat/completions", _chat(max_completion_tokens=100, n=128))
    assert many.status_code == 403 and "one answer a call" in many.json()["error"]["reason"]
    candidates = {"generationConfig": {"maxOutputTokens": 100, "candidateCount": 8}}
    assert gw.post(GENERATE, _gemini(**candidates)).status_code == 403
    one = {"generationConfig": {"maxOutputTokens": 100, "candidateCount": 1}}
    assert gw.post(GENERATE, _gemini(**one)).status_code == 200
    assert len(gw.seen()) == 3


# --------------------------------------------------------------------------- budgets


def _usage_body(tokens: int) -> bytes:
    return json.dumps(
        {"type": "message", "content": [], "usage": {"input_tokens": tokens, "output_tokens": 0}}
    ).encode()


def test_usage_is_charged_and_an_exhausted_budget_is_429(
    gateway_with: Callable[..., Gateway], caplog: pytest.LogCaptureFixture
) -> None:
    gw = gateway_with(token_budget=100)
    gw.fake.media_type = "application/json"
    gw.fake.chunks = (_usage_body(60),)
    assert gw.post("/v1/messages", _messages()).status_code == 200
    assert gw.keys.used("run_a") == 60
    assert gw.post("/v1/messages", _messages()).status_code == 200  # 60 < 100: allowed
    assert gw.keys.used("run_a") == 120
    caplog.set_level(logging.WARNING)
    response = gw.post("/v1/messages", _messages())
    assert response.status_code == 429
    assert "token_budget_exhausted" in response.json()["error"]["reason"]
    assert "120 of its 100" in response.json()["error"]["reason"]
    assert len(gw.seen()) == 2
    assert "refused 429" in caplog.text


@pytest.mark.parametrize(
    ("path", "body", "media_type", "chunks", "tokens"),
    [
        (
            "/v1/messages",
            _messages(stream=True),
            "text/event-stream",
            (
                b'event: message_start\ndata: {"type":"message_start","message":{"usage":'
                b'{"input_tokens":25,"output_tokens":1}}}\n\n',
                b'event: message_delta\ndata: {"type":"message_delta","usage":'
                b'{"output_tokens":15}}\n\n',
            ),
            40,
        ),
        (
            "/v1/chat/completions",
            _chat(stream=True, stream_options={"include_usage": True}),
            "text/event-stream",
            (
                b'data: {"choices":[{"delta":{"content":"a"}}],"usage":null}\n\n',
                b'data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":4,'
                b'"total_tokens":13}}\n\ndata: [DONE]\n\n',
            ),
            13,
        ),
        (
            STREAM + "?alt=sse",
            _gemini(),
            "text/event-stream",
            (
                b'data: {"candidates":[{"content":{}}],"usageMetadata":{"promptTokenCount":5}}'
                b"\r\n\r\n",
                b'data: {"candidates":[{"finishReason":"STOP"}],"usageMetadata":'
                b'{"promptTokenCount":5,"candidatesTokenCount":6,"totalTokenCount":11}}\r\n\r\n',
            ),
            11,
        ),
    ],
)
def test_streamed_usage_is_charged(
    gw: Gateway,
    path: str,
    body: dict[str, Any],
    media_type: str,
    chunks: tuple[bytes, ...],
    tokens: int,
) -> None:
    gw.fake.media_type = media_type
    gw.fake.chunks = chunks
    response = gw.post(path, body)
    assert response.content == b"".join(chunks)  # relayed byte for byte all the same
    assert gw.keys.used("run_a") == tokens


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1beta/openai/chat/completions"])
@pytest.mark.parametrize(
    "options",
    [{}, {"stream_options": {"include_usage": False}}, {"stream_options": {"includeUsage": True}}],
)
def test_an_openai_stream_that_would_carry_no_usage_is_refused(
    gw: Gateway, path: str, options: dict[str, Any]
) -> None:
    model = GEMINI if path.startswith("/v1beta") else GPT
    response = gw.post(path, _chat(model, stream=True, **options))
    assert response.status_code == 403
    assert "include_usage" in response.json()["error"]["reason"]
    assert gw.seen() == []
    assert gw.keys.used("run_a") == 0


def test_a_stream_without_usage_is_charged_by_estimate_and_logged(
    gw: Gateway, caplog: pytest.LogCaptureFixture
) -> None:
    # the client asked for usage, and the provider still sent none
    caplog.set_level(logging.WARNING)
    gw.fake.media_type = "text/event-stream"
    gw.fake.chunks = (b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n', b"data: [DONE]\n\n")
    body = json.dumps(_chat(stream=True, stream_options={"include_usage": True})).encode()
    assert gw.post("/v1/chat/completions", body).status_code == 200
    assert gw.keys.used("run_a") >= len(body) + sum(map(len, gw.fake.chunks))
    assert "by estimate" in caplog.text and "no final usage report" in caplog.text


@pytest.mark.parametrize(
    "usage",
    [b'{"input_tokens": -500, "output_tokens": 3}', b'{"input_tokens": 1e999}'],
)
def test_malformed_usage_is_charged_by_estimate(gw: Gateway, usage: bytes) -> None:
    gw.fake.media_type = "application/json"
    gw.fake.chunks = (b'{"type":"message","usage":' + usage + b"}",)
    gw.post("/v1/messages", _messages())
    assert gw.keys.used("run_a") > 0


def _charged(gw: Gateway, at_least: int = 1, wait_s: float = 5.0) -> int:
    """The run's total once it reaches ``at_least`` (the charge of a call the client
    abandoned lands just after it), or whatever it is when ``wait_s`` runs out."""
    deadline = time.monotonic() + wait_s
    while gw.keys.used("run_a") < at_least and time.monotonic() < deadline:
        time.sleep(0.02)
    return gw.keys.used("run_a")


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/messages", _messages()),
        ("/v1/chat/completions", _chat()),
        (GENERATE, _gemini()),
    ],
)
def test_a_client_leaving_before_the_headers_still_pays_for_the_request(
    gw: Gateway, path: str, body: dict[str, Any]
) -> None:
    # a plain (not streamed) answer sends its headers only once it is written: a
    # client whose timeout is shorter leaves while the provider works, and bills
    gw.fake.mode = "prefill"
    content = json.dumps(body).encode()
    gw.abandon(path, content)
    assert gw.fake.closed.wait(10)  # the gateway hung up on the provider
    assert _charged(gw, len(content)) == len(content)


def test_a_client_that_keeps_leaving_runs_out_of_budget(
    gateway_with: Callable[..., Gateway],
) -> None:
    gw = gateway_with(token_budget=500)
    gw.fake.mode = "prefill"
    content = json.dumps(_messages(system="x" * 200)).encode()
    # each abandoned call costs its 314 bytes: the second takes the run past 500
    for calls in (1, 2):
        gw.abandon("/v1/messages", content)
        assert _charged(gw, len(content) * calls) == len(content) * calls
    assert gw.keys.used("run_a") >= 500
    gw.fake.mode = "normal"
    assert gw.post("/v1/messages", _messages()).status_code == 429


def test_a_connection_that_breaks_after_the_request_still_pays_for_it(
    gateway_with: Callable[..., Gateway],
) -> None:
    with DripServer(reply=b"") as hangs_up:
        gw = gateway_with(upstream=hangs_up.url)
        content = json.dumps(_messages()).encode()
        response = gw.post("/v1/messages", content)
        assert response.status_code == 502
        assert hangs_up.received.endswith(content)  # the provider had all of it
        assert _charged(gw, len(content)) == len(content)


def test_a_provider_that_was_never_reached_costs_nothing(
    gateway_with: Callable[..., Gateway],
) -> None:
    free = socket.create_server(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{free.getsockname()[1]}"
    free.close()
    gw = gateway_with(upstream=url)
    assert gw.post("/v1/messages", _messages()).status_code == 502
    assert _charged(gw, wait_s=0.5) == 0


def test_a_provider_error_costs_nothing(gw: Gateway) -> None:
    gw.fake.status = 529
    gw.fake.media_type = "application/json"
    gw.fake.chunks = (b'{"type":"error","error":{"type":"overloaded_error"}}',)
    assert gw.post("/v1/messages", _messages()).status_code == 529
    assert gw.keys.used("run_a") == 0


class _SlowMirror:
    """A grant store whose usage mirror takes seconds (a database under load)."""

    def __init__(self, delay_s: float) -> None:
        self.delay_s = delay_s
        self.saved: list[tuple[str, int]] = []

    def save(self, grant: Any) -> None: ...

    def delete(self, run_id: str) -> None: ...

    def load(self) -> list[Any]:
        return []

    def save_usage(self, run_id: str, tokens_used: int) -> None:
        time.sleep(self.delay_s)
        self.saved.append((run_id, tokens_used))


def test_the_charge_lands_before_the_answer_ends_and_a_slow_mirror_holds_no_one(
    fake: FakeOllama, tmp_path: Path
) -> None:
    key = _provider_key()
    (file,) = _key_files(tmp_path, {Provider.ANTHROPIC: key}).values()
    config = GatewayConfig(
        upstreams=(Upstream.from_key_file(Provider.ANTHROPIC, fake.url, str(file)),),
        listen=Listener("172.31.232.10", 4000),
        admin_listen=Listener("172.31.231.20", 4001),
        admin_secret=ADMIN_SECRET,
    )
    store = _SlowMirror(delay_s=1.5)
    registry = RunKeys(store)
    expires = datetime.now(UTC) + timedelta(hours=1)
    registry.register(
        "run_a", key_sha256(KEY), {CLAUDE: Provider.ANTHROPIC}, expires, token_budget=BUDGET
    )
    fake.media_type = "application/json"
    fake.chunks = (_usage_body(7),)
    with LiveServer(ModelProxy(config, registry)) as proxy:
        for n in (1, 2, 3):
            started = time.monotonic()
            response = httpx.post(
                proxy.url + "/v1/messages",
                headers={"x-api-key": KEY},
                content=json.dumps(_messages()).encode(),
                timeout=10,
            )
            assert response.status_code == 200
            # charged by the time the client has the whole answer, every time
            assert registry.used("run_a") == 7 * n
            assert time.monotonic() - started < 1.2  # the 1.5 s mirror ran after it
        deadline = time.monotonic() + 10
        while len(store.saved) < 3 and time.monotonic() < deadline:
            time.sleep(0.05)
    assert sorted(store.saved)[-1] == ("run_a", 21)


def test_concurrent_calls_never_lose_a_charge(gateway_with: Callable[..., Gateway]) -> None:
    gw = gateway_with(token_budget=100)
    gw.fake.mode = "gate"
    gw.fake.media_type = "application/json"
    gw.fake.chunks = (b'{"type":"message","content":[],', b'"usage":{"input_tokens":50}}')
    calls = 6
    with ThreadPoolExecutor(calls) as pool:
        # all six get in while the run has used nothing, then all finish at once
        futures = [pool.submit(gw.post, "/v1/messages", _messages()) for _ in range(calls)]
        deadline = threading.Event()
        while len(gw.fake.seen) < calls and not deadline.wait(0.05):
            pass
        gw.fake.release.set()
        assert [f.result().status_code for f in futures] == [200] * calls
    assert gw.keys.used("run_a") == 50 * calls
    assert gw.post("/v1/messages", _messages()).status_code == 429


# --------------------------------------------------------------------------- configuration


def test_provider_keys_come_from_files_and_stay_out_of_reprs(tmp_path: Path) -> None:
    keys = {p: _provider_key() for p in (Provider.ANTHROPIC, Provider.OPENAI, Provider.GEMINI)}
    files = _key_files(tmp_path, keys)
    env = {
        "LAB_GATEWAY_LISTEN": "172.31.232.10:4000",
        "LAB_GATEWAY_ADMIN_LISTEN": "172.31.231.20:4001",
        "LAB_GATEWAY_ADMIN_SECRET": ADMIN_SECRET,
        "LAB_GATEWAY_ANTHROPIC_URL": "https://api.anthropic.com",
        "LAB_GATEWAY_ANTHROPIC_KEY_FILE": str(files[Provider.ANTHROPIC]),
        "LAB_GATEWAY_OPENAI_URL": "https://api.openai.com",
        "LAB_GATEWAY_OPENAI_KEY_FILE": str(files[Provider.OPENAI]),
        "LAB_GATEWAY_GEMINI_URL": "https://generativelanguage.googleapis.com",
        "LAB_GATEWAY_GEMINI_KEY_FILE": str(files[Provider.GEMINI]),
    }
    config = GatewayConfig.from_env(env)
    for provider, key in keys.items():
        upstream = config.upstream(provider)
        assert upstream is not None and upstream.key == key  # the newline is dropped
        assert key not in repr(config) and key not in repr(upstream)
    assert config.upstream(Provider.OLLAMA) is None


@pytest.mark.parametrize(
    ("content", "why"),
    [
        (b"", "key must be"),
        (b"\n", "key must be"),
        (b"short\n", "key must be"),
        (b"two words key-key-key-key\n", "key must be"),
        (b"line-one-key-key-key\nline-two-key-key-key\n", "key must be"),
        ("clé-key-key-key-key-key".encode(), "not ASCII"),
        (b"k" * 5000, "too large"),
        (b"a\x00bcdefghijklmnopqrstu", "key must be"),
    ],
)
def test_a_bad_key_file_is_refused_without_quoting_it(
    tmp_path: Path, content: bytes, why: str
) -> None:
    path = tmp_path / "key"
    path.write_bytes(content)
    with pytest.raises(GatewayConfigError, match=why) as info:
        Upstream.from_key_file(Provider.OPENAI, "https://api.openai.com", str(path))
    if content.strip():
        assert content.decode("latin-1").strip()[:12] not in str(info.value)


def test_a_missing_key_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(GatewayConfigError, match="cannot read"):
        Upstream.from_key_file(Provider.OPENAI, "https://api.openai.com", str(tmp_path / "no"))


@pytest.mark.parametrize(
    "env",
    [
        {"LAB_GATEWAY_OPENAI_URL": "https://api.openai.com"},  # no key file
        {"LAB_GATEWAY_GEMINI_KEY_FILE": "/run/secrets/gemini"},  # no URL
    ],
)
def test_a_provider_url_and_its_key_file_go_together(env: dict[str, str]) -> None:
    base = {
        "LAB_GATEWAY_LISTEN": "172.31.232.10:4000",
        "LAB_GATEWAY_ADMIN_LISTEN": "172.31.231.20:4001",
        "LAB_GATEWAY_ADMIN_SECRET": ADMIN_SECRET,
        "LAB_OLLAMA_URL": "http://ollama:11434",
    }
    with pytest.raises(GatewayConfigError, match="go together"):
        GatewayConfig.from_env({**base, **env})


@pytest.mark.parametrize(
    ("provider", "base", "key"),
    [
        (Provider.OPENAI, "http://api.openai.com", "k" * 20),  # a key over plain http
        (Provider.ANTHROPIC, "http://10.0.0.5:8080", "k" * 20),
        (Provider.GEMINI, "https://user:pw@generativelanguage.googleapis.com", "k" * 20),
        (Provider.OPENAI, "https://api.openai.com/v1/../x", "k" * 20),
        (Provider.OPENAI, "https://api.openai.com?x=1", "k" * 20),
        (Provider.OPENAI, "https://api.openai.com", None),  # a keyed provider without key
        (Provider.OLLAMA, "http://ollama:11434", "k" * 20),  # Ollama takes none
    ],
)
def test_unsafe_upstreams_are_refused(provider: Provider, base: str, key: str | None) -> None:
    with pytest.raises(GatewayConfigError):
        Upstream(provider, base, key)


@pytest.mark.parametrize(
    "base", ["http://127.0.0.1:8080", "http://localhost:9", "http://[::1]:8080", "https://h.test"]
)
def test_loopback_or_https_upstreams_may_carry_a_key(base: str) -> None:
    upstream = Upstream(Provider.OPENAI, base, "k" * 20)
    assert upstream.credentials(Wire.OPENAI) == {"authorization": "Bearer " + "k" * 20}


def test_a_provider_configured_twice_is_refused() -> None:
    twice = (
        Upstream(Provider.OPENAI, "https://api.openai.com", "k" * 20),
        Upstream(Provider.OPENAI, "https://api.example.com", "k" * 20),
    )
    with pytest.raises(GatewayConfigError, match="twice"):
        GatewayConfig(
            upstreams=twice,
            listen=Listener("172.31.232.10", 4000),
            admin_listen=Listener("172.31.231.20", 4001),
            admin_secret=ADMIN_SECRET,
        )
