"""The gateway's endpoint and model policy, as pure functions of method, path and body."""

from __future__ import annotations

import json
import random
import threading
import time
import tracemalloc
from collections.abc import Callable

import pytest

from control.gateway import policy as policy_module
from control.gateway.policy import (
    ALLOWED_ENDPOINTS,
    FLOATING_ALIASES,
    MAX_JSON_CONTAINERS,
    MAX_JSON_SEPARATORS,
    BodyTooComplex,
    Decision,
    EndpointPolicy,
    Listing,
    ModelPolicy,
    ModelRefused,
    Provider,
    ProviderSidePolicy,
    ProviderSideRefused,
    Wire,
)

POLICY = EndpointPolicy()
METHODS = ("GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS", "TRACE", "CONNECT")

#: Ollama's management and introspection routes (and the OpenAI-compatible ones that
#: are not inference): none may ever pass, with any method.
MANAGEMENT = (
    "/api/pull",
    "/api/push",
    "/api/create",
    "/api/copy",
    "/api/delete",
    "/api/ps",
    "/api/version",
    "/api/blobs/sha256:" + "0" * 64,
    "/api/embed",
    "/api/embeddings",
    "/v1/embeddings",
    "/v1/completions",
    "/v1/models/qwen3:14b",
    "/v1/messages/count_tokens",
    # the Responses API: its built-in tools run at the provider, so it is never allowed
    "/v1/responses",
    "/v1/responses/resp_1",
    "/v1beta/openai/responses",
    "/v1beta/openai/embeddings",
    "/v1beta/openai/models/gemini-2.5-pro",
    "/v1beta/openai/files",
    "/v1beta/openai/chat/completions/",
    "/v1beta/openai//chat/completions",
    "/v1beta/openai/v1/chat/completions",
    "/v1beta/files",
    "/v1beta/cachedContents",
    "/v1beta/tunedModels",
    "/upload/v1beta/files",
    "/v1/files",
    "/v1/batches",
    "/v1/assistants",
    "/v1/realtime",
    "/",
    "",
    "/metrics",
    "/admin/grants",
)

#: Path tricks that a lax router could resolve to an inference or management route.
PATH_TRICKS = (
    "/api/../api/pull",
    "/api/./chat",
    "//api/pull",
    "//api/chat",
    "/api/chat/",
    "/api/chat//",
    "/API/CHAT",
    "/Api/Chat",
    "/api/%63hat",
    "/api%2fchat",
    "/api/chat%00",
    "/api/chat;x=1",
    "/api/chat%2f..%2fpull",
    "/%2e%2e/api/pull",
    "/api/chat\x00",
    "/api/chat ",
    " /api/chat",
    "\\api\\chat",
    "http://ollama:11434/api/pull",
    "http://ollama:11434/api/chat",
    "api/chat",
    "*",
)


# --------------------------------------------------------------------------- endpoints


@pytest.mark.parametrize("path", MANAGEMENT)
@pytest.mark.parametrize("method", METHODS)
def test_denies_management_endpoints(method: str, path: str) -> None:
    ruling = POLICY.decide(method, path)
    assert ruling.decision is Decision.DENY
    assert ruling.endpoint is None
    assert ruling.reason


@pytest.mark.parametrize("path", PATH_TRICKS)
@pytest.mark.parametrize("method", ("GET", "POST"))
def test_path_tricks_are_denied(method: str, path: str) -> None:
    assert POLICY.decide(method, path).decision is Decision.DENY


@pytest.mark.parametrize(
    ("method", "path", "decision"),
    [
        ("POST", "/api/chat", Decision.ALLOW),
        ("POST", "/api/generate", Decision.ALLOW),
        ("POST", "/v1/chat/completions", Decision.ALLOW),
        ("POST", "/v1/messages", Decision.ALLOW),
        ("GET", "/api/tags", Decision.ALLOW_FILTERED),
        ("POST", "/api/show", Decision.ALLOW_FILTERED),
        ("GET", "/v1/models", Decision.ALLOW_FILTERED),
        ("POST", "/v1beta/openai/chat/completions", Decision.ALLOW),
        ("GET", "/v1beta/openai/models", Decision.ALLOW_FILTERED),
        ("GET", "/v1beta/models", Decision.ALLOW_FILTERED),
    ],
)
def test_inference_endpoints_are_allowed_with_their_method_only(
    method: str, path: str, decision: Decision
) -> None:
    ruling = POLICY.decide(method, path)
    assert ruling.decision is decision
    assert ruling.endpoint is not None and ruling.endpoint.path == path
    for other in METHODS:
        if other != method:
            assert POLICY.decide(other, path).decision is Decision.DENY, other
    # methods are case-sensitive in HTTP: a lower-case one is another method
    assert POLICY.decide(method.lower(), path).decision is Decision.DENY


def test_the_allow_list_is_exactly_the_plans() -> None:
    assert {(e.method, e.path) for e in ALLOWED_ENDPOINTS if not e.embeddings} == {
        ("POST", "/api/chat"),
        ("POST", "/api/generate"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/messages"),
        ("GET", "/api/tags"),
        ("POST", "/api/show"),
        ("GET", "/v1/models"),
        ("POST", "/v1beta/models/{model}:generateContent"),
        ("POST", "/v1beta/models/{model}:streamGenerateContent"),
        ("POST", "/v1beta/openai/chat/completions"),
        ("GET", "/v1beta/openai/models"),
        ("GET", "/v1beta/models"),
    }
    # only Gemini's OpenAI-compatible paths belong to one provider
    assert {e.path for e in ALLOWED_ENDPOINTS if e.provider is not None} == {
        "/v1beta/openai/chat/completions",
        "/v1beta/openai/models",
    }
    assert all(e.provider is Provider.GEMINI for e in ALLOWED_ENDPOINTS if e.provider)


@pytest.mark.parametrize("path", ["/api/embed", "/api/embeddings", "/v1/embeddings"])
def test_embeddings_only_when_the_run_is_granted_them(path: str) -> None:
    assert POLICY.decide("POST", path).decision is Decision.DENY
    ruling = POLICY.decide("POST", path, embeddings=True)
    assert ruling.decision is Decision.ALLOW
    assert ruling.endpoint is not None and ruling.endpoint.names_model
    assert POLICY.decide("GET", path, embeddings=True).decision is Decision.DENY
    # embeddings never open a management route
    assert POLICY.decide("POST", "/api/pull", embeddings=True).decision is Decision.DENY


@pytest.mark.parametrize(
    ("path", "query", "forwarded"),
    [
        ("/v1/messages", "", ""),
        ("/v1/messages", "beta=true", "beta=true"),
        ("/v1beta/models/gemini-2.5-pro:streamGenerateContent", "alt=sse", "alt=sse"),
        # a key parameter is the run key: taken, never passed on
        ("/v1beta/models/gemini-2.5-pro:generateContent", "key=abc", ""),
        ("/v1beta/models/gemini-2.5-pro:generateContent", "alt=sse&key=abc", "alt=sse"),
        ("/v1beta/models/gemini-2.5-pro:generateContent", "KEY=abc&alt=sse", "alt=sse"),
        ("/v1beta/models/gemini-2.5-pro:generateContent", "k%65y=abc", ""),
        ("/v1/chat/completions", "key=abc", ""),
    ],
)
def test_only_each_wires_own_query_parameters_pass(path: str, query: str, forwarded: str) -> None:
    ruling = POLICY.decide("POST", path, query)
    assert ruling.decision is Decision.ALLOW
    assert ruling.query == forwarded


@pytest.mark.parametrize(
    ("path", "query"),
    [
        ("/v1/messages", "a=1&b=2"),
        ("/v1/messages", "beta=false"),
        ("/v1/messages", "beta=true&beta=true"),  # a parameter twice
        ("/v1/messages", "alt=sse"),  # Gemini's, not Anthropic's
        ("/v1/messages", "x=%20y"),
        ("/v1/chat/completions", "beta=true"),
        ("/v1/chat/completions", "api-version=2024-01-01"),
        ("/v1beta/models/gemini-2.5-pro:generateContent", "alt=json"),
        ("/v1beta/models/gemini-2.5-pro:generateContent", "alt=sse&alt=sse"),
        ("/v1beta/models/gemini-2.5-pro:generateContent", "$alt=sse"),
        ("/v1beta/models/gemini-2.5-pro:generateContent", "alt=sse&upload_protocol=raw"),
        ("/api/chat", "stream=true"),
    ],
)
def test_other_query_parameters_are_denied(path: str, query: str) -> None:
    assert POLICY.decide("POST", path, query).decision is Decision.DENY


@pytest.mark.parametrize(
    "query",
    ["a=1#frag", "a=1 b", "a=\x00", "a=\r\nX: y", "a=1?b", "path=/api/pull", "x=<y>", "a" * 2049],
)
def test_odd_query_strings_are_denied(query: str) -> None:
    assert POLICY.decide("POST", "/v1/messages", query).decision is Decision.DENY


# --------------------------------------------------------------------------- models


count_structure = ModelPolicy.count_structure
GRANT = ModelPolicy(frozenset({"qwen3:14b"}))


def _body(**fields: object) -> bytes:
    return json.dumps({"messages": [{"role": "user", "content": "hi"}], **fields}).encode()


def test_model_must_match_grant() -> None:
    assert GRANT.check(_body(model="qwen3:14b"), "/api/chat") == "qwen3:14b"


@pytest.mark.parametrize(
    "model",
    [
        "qwen3:32b",  # same name, another tag
        "qwen3",  # no tag: Ollama reads it as qwen3:latest
        "qwen3:latest",
        "Qwen3:14b",
        "QWEN3:14B",
        " qwen3:14b",
        "qwen3:14b ",
        "qwen3:14b\n",
        "registry.ollama.ai/library/qwen3:14b",
        "library/qwen3:14b",
        # exact match only: Ollama reads "ollama/qwen3:14b" as namespace "ollama", another
        # model, and LiteLLM-based clients strip their routing prefix before sending
        "ollama/qwen3:14b",
        "ollama_chat/qwen3:14b",
        "ollama/ollama/qwen3:14b",
        "ollama_chat/ollama/qwen3:14b",
        "openai/qwen3:14b",
        "OLLAMA/qwen3:14b",
        "llama3:8b",
        "",
        "qwen3:14b\x00",
        "qwen3:14b@sha256:" + "0" * 64,
    ],
)
def test_any_other_model_is_refused(model: str) -> None:
    with pytest.raises(ModelRefused, match="not granted"):
        GRANT.check(_body(model=model), "/api/chat")


def test_a_missing_model_field_returns_none() -> None:
    assert GRANT.check(_body(), "/api/chat") is None
    assert GRANT.check(b"{}", "/v1/messages") is None


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"not json",
        b"{",
        b'{"model": "qwen3:14b"',
        b"[]",
        b'["qwen3:14b"]',
        b'"qwen3:14b"',
        b"null",
        b"42",
        b"\xff\xfe{}",
        b'{"model": "qwen3:14b", "x": "\xff"}',
        '{"model": "qwen3:14b"}'.encode("utf-16"),
        b"[" * 100_000 + b"]" * 100_000,
        b'{"model": "qwen3:14b"} {"model": "llama3"}',
        b'{"model": NaN}',
    ],
)
def test_a_body_that_is_not_one_json_object_is_refused(body: bytes) -> None:
    with pytest.raises(ModelRefused):
        GRANT.check(body, "/api/chat")


@pytest.mark.parametrize(
    "body",
    [
        b'{"model": "qwen3:14b", "model": "llama3"}',
        b'{"model": "llama3", "model": "qwen3:14b"}',
        b'{"model": "qwen3:14b", "Model": "llama3"}',
        b'{"model": "qwen3:14b", "MODEL": "llama3"}',
        b'{"Model": "qwen3:14b"}',
        b'{"model": "qwen3:14b", "mod\\u0065l": "llama3"}',
        b'{"model": "qwen3:14b", "MOD\\u0045L": "llama3"}',
    ],
)
def test_smuggled_second_model_fields_are_refused(body: bytes) -> None:
    # Go's encoding/json (Ollama) matches keys case-insensitively and keeps the last
    # duplicate, so any second spelling of "model" could pick the model it serves.
    with pytest.raises(ModelRefused):
        GRANT.check(body, "/api/chat")


@pytest.mark.parametrize("value", [None, 1, True, ["qwen3:14b"], {"name": "qwen3:14b"}])
def test_a_model_that_is_not_a_string_is_refused(value: object) -> None:
    with pytest.raises(ModelRefused):
        GRANT.check(_body(model=value), "/api/chat")


def test_show_also_checks_the_deprecated_name_field() -> None:
    # Ollama's /api/show falls back to "name" when "model" is empty
    assert GRANT.check(b'{"name": "qwen3:14b"}', "/api/show") == "qwen3:14b"
    assert GRANT.check(b'{"model": "qwen3:14b", "name": "qwen3:14b"}', "/api/show")
    for body in (
        b'{"name": "llama3"}',
        b'{"model": "qwen3:14b", "name": "llama3"}',
        b'{"model": "", "name": "llama3"}',
        b'{"NAME": "llama3", "model": "qwen3:14b"}',
    ):
        with pytest.raises(ModelRefused):
            GRANT.check(body, "/api/show")
    # on the chat routes "name" is not a model selector
    assert GRANT.check(_body(model="qwen3:14b", name="x"), "/api/chat") == "qwen3:14b"


def test_nested_model_fields_are_not_the_request_model() -> None:
    body = _body(model="qwen3:14b", options={"model": "llama3", "MODEL": "x"})
    assert GRANT.check(body, "/api/chat") == "qwen3:14b"


def test_the_grant_is_compared_exactly_too() -> None:
    policy = ModelPolicy(frozenset({"ollama/qwen3:14b"}))
    with pytest.raises(ModelRefused):
        policy.check(_body(model="qwen3:14b"), "/api/chat")
    assert policy.check(_body(model="ollama/qwen3:14b"), "/api/chat") == "ollama/qwen3:14b"


def test_a_refusal_reason_names_the_model_but_stays_short() -> None:
    with pytest.raises(ModelRefused) as info:
        GRANT.check(_body(model="x" * 10_000), "/api/chat")
    assert len(info.value.reason) < 300


@pytest.mark.parametrize(
    "fill",
    [b"[]", b"{}", b'{"a":[]}', b"[[[]]]"],
)
def test_a_body_with_too_many_arrays_or_objects_is_too_complex(fill: bytes) -> None:
    # every container costs the parser an allocation the event loop's thread pays for
    # too (CPython's JSON scanner keeps the GIL); a body is bounded by their number
    count = MAX_JSON_CONTAINERS // fill.count(b"[" if b"[" in fill else b"{") + 10
    body = b'{"model": "qwen3:14b", "x": [' + b",".join([fill] * count) + b"]}"
    with pytest.raises(BodyTooComplex) as info:
        GRANT.check(body, "/api/chat")
    # not a model refusal: it must never read like a model swap
    assert not isinstance(info.value, ModelRefused)
    assert info.value.reason.startswith("body_too_complex")
    assert "arrays and objects" in info.value.reason


def many_members(count: int, key_bytes: int = 200, model: str = "qwen3:14b") -> bytes:
    """One object of ``count`` members with long, distinct keys: per byte, the parse
    that holds the GIL longest and takes the most memory."""
    members = b",".join(b'"%s%d":"v"' % (b"k" * key_bytes, i) for i in range(count))
    return b'{"model": "%s", "o": {%s}}' % (model.encode(), members)


#: The worst body under both caps: 2 separators for the model and "o", 2 per member.
WORST_UNDER_THE_CAPS = many_members((MAX_JSON_SEPARATORS - 2) // 2)


@pytest.mark.parametrize(
    "body",
    [
        # the review's body: one object of 1.15M members, two brackets, 14 MiB
        b'{"model": "qwen3:14b", "o": {'
        + b",".join(b'"k%d":""' % i for i in range(1_150_000))
        + b"}}",
        many_members(MAX_JSON_SEPARATORS // 2, key_bytes=10),
        b'{"model": "qwen3:14b", "x": [' + b'"",' * MAX_JSON_SEPARATORS + b'""]}',
        b'{"model": "qwen3:14b", "x": [' + b"true," * MAX_JSON_SEPARATORS + b"true]}",
        b'{"model": "qwen3:14b", "x": [' + b"1," * MAX_JSON_SEPARATORS + b"1]}",
    ],
)
def test_a_body_with_too_many_values_is_too_complex(body: bytes) -> None:
    # strings, keys and literals are built in C with the GIL held: their number, not
    # the body's size, is what a parse costs the event loop
    assert len(body) <= 16 << 20
    with pytest.raises(BodyTooComplex) as info:
        GRANT.check(body, "/api/chat")
    assert not isinstance(info.value, ModelRefused)
    assert info.value.reason.startswith("body_too_complex")
    assert "values" in info.value.reason


def test_the_worst_body_under_the_caps_passes() -> None:
    assert len(WORST_UNDER_THE_CAPS) <= 16 << 20
    assert count_structure(WORST_UNDER_THE_CAPS) == (2, MAX_JSON_SEPARATORS)
    assert GRANT.check(WORST_UNDER_THE_CAPS, "/api/chat") == "qwen3:14b"


#: Minified JavaScript, as an agent fetching a single-page app's bundles gets it: about
#: 95,000 ``[`` and ``{`` per MiB (real bundles hold 13,000 to 25,000).
MINIFIED_JS = 'function(e,t){return{a:[e,t],b:{c:e.d,f:"x"}}};var n={k:[1,{z:2}]};'


def js_history(target_bytes: int, model: str = "qwen3:14b") -> bytes:
    """An agent request whose history is tool results full of minified JavaScript."""
    script = MINIFIED_JS * 3_000
    messages: list[dict[str, object]] = []
    while sum(len(str(m["content"])) for m in messages) < target_bytes:
        messages.append({"role": "tool", "content": script})
        messages.append({"role": "assistant", "content": "ok", "tool_calls": []})
    return json.dumps({"model": model, "messages": messages}).encode()


def test_a_history_of_minified_javascript_passes() -> None:
    body = js_history(15 << 20)
    assert len(body) <= 16 << 20
    # both raw over-counts are far past their caps, so the exact count runs
    assert body.count(b"[") + body.count(b"{") > 5 * MAX_JSON_CONTAINERS
    assert body.count(b",") + body.count(b":") > 5 * MAX_JSON_SEPARATORS
    containers, separators = count_structure(body)
    assert containers < 1_000
    assert separators < MAX_JSON_SEPARATORS // 50  # its bulk is inside strings
    assert GRANT.check(body, "/api/chat") == "qwen3:14b"


#: 140,000 strings of 100 braces: 14 MiB of ``{``, two real containers, and still
#: under the separators cap.
BRACE_STRINGS = (
    b'{"model": "qwen3:14b", "x": [' + b",".join([b'"' + b"{" * 100 + b'"'] * 140_000) + b"]}"
)


def test_a_flood_of_strings_full_of_braces_passes() -> None:
    assert len(BRACE_STRINGS) <= 16 << 20
    assert count_structure(BRACE_STRINGS) == (2, 140_002)
    assert GRANT.check(BRACE_STRINGS, "/api/chat") == "qwen3:14b"


@pytest.mark.parametrize(
    ("body", "count"),
    [
        (b'{"a":"{[\\"{","b":[{}]}', 3),
        (b'"\\\\"[{', 2),  # an escaped backslash ends the string
        (b'"\\\\"[[', 2),
        (b'"\\"[[', 0),  # an escaped quote does not: the rest is one open string
        (b'["' + b"x" * 5_000_000 + b'",[{]]', 3),  # a string longer than one window
        (b'["' + b"\\n" * 3_000_000 + b'",{}]', 2),  # escapes beyond one window
        # a window is 64 KiB from where a step starts: a short string across its edge,
        # an escaped backslash split by it, and plain runs longer than a window
        (b"[" + b"1 " * 32_766 + b'"{[{[{[{" {', 2),
        (b"[" + b"1 " * 32_766 + b'"ab\\\\"[', 2),
        (b"[" + b"1 " * 32_766 + b'"ab\\"[" [', 2),
        (b"[" + b"1 " * 100_000 + b'"[" [', 2),
        (b'["a\\', 1),  # a backslash ends the body inside a string
        (b"", 0),
        (b'"', 0),
        (b"\\", 0),
        (b"[\n{\t[", 3),
    ],
)
def test_the_exact_count_skips_strings(body: bytes, count: int) -> None:
    assert count_structure(body)[0] == count  # the containers


@pytest.mark.parametrize(
    ("body", "counts"),
    [
        (b'{"a,:":"b","c":[1,2]}', (2, 4)),
        (b'{"a":"x,y:z\\",:"}', (1, 1)),
        (b'[1,2,3,"4,5"]', (1, 3)),
        (b"[" + b"1," * 50_000 + b'":,:,"', (1, 50_000)),  # plain runs over a window
        (b",,::", (0, 4)),
    ],
)
def test_the_exact_count_counts_separators_outside_strings(
    body: bytes, counts: tuple[int, int]
) -> None:
    assert count_structure(body) == counts


def _count_byte_by_byte(body: bytes) -> tuple[int, int]:
    """The same count, the slow and obvious way."""
    containers = separators = index = 0
    in_string = False
    while index < len(body):
        byte = body[index : index + 1]
        if in_string and byte == b"\\":
            index += 2
            continue
        if byte == b'"':
            in_string = not in_string
        elif not in_string and byte in (b"[", b"{"):
            containers += 1
        elif not in_string and byte in (b",", b":"):
            separators += 1
        index += 1
    return containers, separators


@pytest.mark.parametrize("window", [2, 3, 7])
def test_the_exact_count_agrees_with_a_byte_by_byte_count(
    monkeypatch: pytest.MonkeyPatch, window: int
) -> None:
    # tiny windows (2 is the least: an escape must fit), so random bodies cross a
    # window's edge everywhere: inside strings, in escapes, on quotes and separators
    monkeypatch.setattr(policy_module, "_WINDOW", window)
    rng = random.Random(20261126 + window)  # noqa: S311 - reproducible test data
    for _ in range(10_000):
        body = bytes(rng.choice(b'"\\[{a,:]}\n') for _ in range(rng.randint(0, 50)))
        assert count_structure(body, 10**9, 10**9) == _count_byte_by_byte(body), body


@pytest.mark.parametrize(
    "body",
    [
        b'"\\' * 5_000_000,  # quote, backslash: one unterminated string of escapes
        b'"' + b'\\"' * 5_000_000,
        b'"\\\n' * 4_000_000,
        b'{"x":"' + b"\\n" * 7_000_000 + b'"}',
        b'{"x":[' + b'"{",' * 4_000_000 + b'""]}',
        b"[" + b'"",' * 5_000_000 + b"]",
        b"[" + b'"\\n",' * 3_000_000 + b"]",
        # nothing to find for 14 MiB: one search over it held the GIL for seconds
        b'{"s":"' + b"[" * (MAX_JSON_CONTAINERS + 5) + b'","x":[' + b"1 " * 7_000_000 + b"1]}",
    ],
)
def test_the_exact_count_is_linear_on_hostile_strings(body: bytes) -> None:
    # an unbounded string pattern rescans to the end of the body from every quote of
    # an unterminated string (quadratic, hours for 16 MiB), and one regex call per
    # short string takes seconds for a flood of them. Counted to the end (no cap),
    # all of these take a second or two on an idle host. With no cap the loop still
    # takes one Python step per comma or bracket, so a few million of them under
    # coverage tracing on a busy CI runner take 5-8 s. The bound is wide for that
    # reason: it only has to tell linear (seconds) from quadratic (hours).
    started = time.perf_counter()
    count_structure(body, 10**9, 10**9)
    assert time.perf_counter() - started < 60


def test_the_exact_count_stops_past_the_caps() -> None:
    assert count_structure(b"[" + b"[]," * 5_000_000)[0] == MAX_JSON_CONTAINERS + 1
    assert count_structure(b"[" + b"1," * 5_000_000)[1] == MAX_JSON_SEPARATORS + 1


_BRACKETS_IN_A_STRING = b'{"s":"' + b"[" * (MAX_JSON_CONTAINERS + 5) + b'",'


@pytest.mark.parametrize(
    "body",
    [
        _BRACKETS_IN_A_STRING + b'"x":[' + b"1 " * 8_000_000 + b"1]}",  # nothing to skip
        _BRACKETS_IN_A_STRING + b'"x":"' + b"y" * (16 << 20) + b'"}',  # one long string
        _BRACKETS_IN_A_STRING + b'"x":"' + b"\\n" * (8 << 20) + b'"}',  # all escapes
        _BRACKETS_IN_A_STRING + b'"x":[' + b'"{",' * 4_000_000 + b'""]}',
    ],
)
def test_the_exact_count_lets_other_threads_run(body: bytes) -> None:
    # The regex engine keeps the GIL for a whole call, and the count runs in a worker
    # thread next to the event loop: no single call may scan much. (One search across
    # 16 MiB with nothing to find held the GIL for about 0.13 s, far more on a busy
    # host.) This thread asks for the GIL every millisecond.
    worker = threading.Thread(target=count_structure, args=(body, 10**9, 10**9))
    gaps: list[float] = []
    last = time.perf_counter()
    worker.start()  # the worker may take the GIL at once: this is already a gap
    while worker.is_alive():
        time.sleep(0.001)
        now = time.perf_counter()
        gaps.append(now - last)
        last = now
    worker.join()
    assert max(gaps) < 0.05, sorted(gaps)[-3:]


def _longest_gap_beside(body: bytes, parsers: int) -> float:
    """The longest this thread waits for the GIL while ``parsers`` threads check
    ``body`` at once (it asks every millisecond, as the event loop would)."""
    workers = [
        threading.Thread(target=GRANT.check, args=(body, "/api/chat")) for _ in range(parsers)
    ]
    gaps: list[float] = []
    last = time.perf_counter()
    for worker in workers:
        worker.start()
    while any(worker.is_alive() for worker in workers):
        time.sleep(0.001)
        now = time.perf_counter()
        gaps.append(now - last)
        last = now
    return max(gaps)


def test_two_worst_case_parses_at_once_leave_the_loop_its_turns() -> None:
    # The gateway runs one parse thread (app.PARSE_THREADS). Even two worst-case
    # parses at once, whose holds of the GIL chain, leave the loop waiting about
    # 2 x 50 ms here. The best of three tries rules out a busy host's one-off stall.
    best = min(_longest_gap_beside(WORST_UNDER_THE_CAPS, parsers=2) for _ in range(3))
    assert best < 0.25, best


@pytest.mark.parametrize(
    ("body", "most_mib"),
    [
        (WORST_UNDER_THE_CAPS, 56),  # measured 40 MiB
        (BRACE_STRINGS, 56),
        (b'{"model": "qwen3:14b", "x": [' + b'"",' * (MAX_JSON_SEPARATORS - 3) + b'""]}', 24),
        # one astral character makes the decoded text 4 bytes a character: 64 MiB for
        # 16 MiB, whatever the caps; inside the long string it makes the parsed string
        # 4 bytes a character as well (measured 128 MiB in all)
        (b'{"model": "qwen3:14b", "s": "\xf0\x9f\x98\x80' + b"y" * (16 << 20) + b'"}', 140),
    ],
)
def test_a_parse_stays_within_its_memory(body: bytes, most_mib: int) -> None:
    # the container's mem_limit is sized from these (deploy/compose/control-plane.yml)
    assert len(body) <= (16 << 20) + 100
    tracemalloc.start()
    try:
        assert GRANT.check(body, "/api/chat") == "qwen3:14b"
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < most_mib << 20, peak >> 20


def test_a_realistic_large_body_is_well_inside_the_caps() -> None:
    history = [{"role": "user", "content": "x" * 16_000, "images": []} for _ in range(1000)]
    tools = [
        {"type": "function", "function": {"name": f"t{i}", "parameters": {}}} for i in range(200)
    ]
    body = json.dumps({"model": "qwen3:14b", "messages": history, "tools": tools}).encode()
    assert len(body) > 14 << 20
    assert GRANT.check(body, "/api/chat") == "qwen3:14b"


# --------------------------------------------------------------------------- providers


@pytest.mark.parametrize(
    ("provider", "wire", "path", "upstream"),
    [
        (Provider.ANTHROPIC, Wire.ANTHROPIC, "/v1/messages", "/v1/messages"),
        (Provider.OPENAI, Wire.OPENAI, "/v1/chat/completions", "/v1/chat/completions"),
        (Provider.OPENAI, Wire.OPENAI, "/v1/embeddings", "/v1/embeddings"),
        (
            Provider.GEMINI,
            Wire.OPENAI,
            "/v1/chat/completions",
            "/v1beta/openai/chat/completions",
        ),
        (
            Provider.GEMINI,
            Wire.GEMINI,
            "/v1beta/models/gemini-2.5-pro:generateContent",
            "/v1beta/models/gemini-2.5-pro:generateContent",
        ),
        (Provider.OLLAMA, Wire.OLLAMA, "/api/chat", "/api/chat"),
        (Provider.OLLAMA, Wire.OPENAI, "/v1/chat/completions", "/v1/chat/completions"),
        (Provider.OLLAMA, Wire.ANTHROPIC, "/v1/messages", "/v1/messages"),
    ],
)
def test_each_provider_serves_its_wires_at_its_own_paths(
    provider: Provider, wire: Wire, path: str, upstream: str
) -> None:
    assert provider.speaks(wire)
    assert provider.upstream_path(wire, path) == upstream


@pytest.mark.parametrize(
    ("provider", "wire"),
    [
        (Provider.ANTHROPIC, Wire.OPENAI),
        (Provider.ANTHROPIC, Wire.GEMINI),
        (Provider.OPENAI, Wire.ANTHROPIC),
        (Provider.OPENAI, Wire.GEMINI),
        (Provider.GEMINI, Wire.ANTHROPIC),
        (Provider.GEMINI, Wire.OLLAMA),
        (Provider.OLLAMA, Wire.GEMINI),
    ],
)
def test_a_provider_never_gets_a_wire_it_does_not_speak(provider: Provider, wire: Wire) -> None:
    assert not provider.speaks(wire)
    assert provider.upstream_path(wire, "/v1/messages") is None


def test_endpoints_of_unconfigured_wires_are_denied() -> None:
    only_anthropic = EndpointPolicy(providers=frozenset({Provider.ANTHROPIC}))
    assert only_anthropic.decide("POST", "/v1/messages").decision is Decision.ALLOW
    for method, path in [
        ("POST", "/v1/chat/completions"),
        ("POST", "/api/chat"),
        ("POST", "/v1beta/models/gemini-2.5-pro:generateContent"),
        ("POST", "/v1beta/openai/chat/completions"),
    ]:
        ruling = only_anthropic.decide(method, path)
        assert ruling.decision is Decision.DENY
        assert "no" in ruling.reason and "provider is configured" in ruling.reason


@pytest.mark.parametrize("path", ["/v1/models", "/v1beta/openai/models", "/v1beta/models"])
def test_model_lists_from_the_grant_need_no_provider(path: str) -> None:
    # LiteLLM asks /v1/models on every route: an Anthropic-only gateway answers it from
    # the grant, and no provider is ever asked
    only_anthropic = EndpointPolicy(providers=frozenset({Provider.ANTHROPIC}))
    ruling = only_anthropic.decide("GET", path)
    assert ruling.decision is Decision.ALLOW_FILTERED
    assert ruling.endpoint is not None and ruling.endpoint.listing is not None
    assert ruling.endpoint.listing.from_grant
    assert only_anthropic.decide("POST", path).decision is Decision.DENY


def test_ollamas_own_list_still_needs_ollama() -> None:
    assert not Listing.OLLAMA_TAGS.from_grant
    no_ollama = EndpointPolicy(providers=frozenset({Provider.ANTHROPIC, Provider.OPENAI}))
    assert no_ollama.decide("GET", "/api/tags").decision is Decision.DENY


def test_gemini_openai_paths_need_gemini_even_when_openai_speaks_the_wire() -> None:
    only_openai = EndpointPolicy(providers=frozenset({Provider.OPENAI}))
    assert only_openai.decide("POST", "/v1/chat/completions").decision is Decision.ALLOW
    ruling = only_openai.decide("POST", "/v1beta/openai/chat/completions")
    assert ruling.decision is Decision.DENY
    assert "no gemini provider" in ruling.reason


@pytest.mark.parametrize("path", ["/v1beta/openai/chat/completions", "/v1beta/openai/embeddings"])
def test_a_path_under_the_providers_own_prefix_is_kept(path: str) -> None:
    assert Provider.GEMINI.upstream_path(Wire.OPENAI, path) == path
    # never doubled, and no other provider rewrites it into one of its own
    assert Provider.OPENAI.upstream_path(Wire.OPENAI, path) == path
    assert Provider.ANTHROPIC.upstream_path(Wire.OPENAI, path) is None


@pytest.mark.parametrize(
    "model",
    [
        "gpt-4o-search-preview-2025-03-11",
        "gpt-4o-mini-search-preview-2025-03-11",
        "gpt-5-search-api-2025-10-14",
        "o3-deep-research-2025-06-26",
        "o4-mini-deep-research-2025-06-26",
        "computer-use-preview-2025-03-11",
        "GPT-4O-SEARCH-PREVIEW-2025-03-11",
    ],
)
def test_openai_models_that_act_by_themselves_are_known(model: str) -> None:
    assert Provider.OPENAI.acts_by_itself(model)


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        (Provider.OPENAI, "gpt-4o-2024-08-06"),
        (Provider.OPENAI, "gpt-5-2025-08-07"),
        (Provider.OPENAI, "o3-2025-04-16"),
        # only OpenAI's ids carry the mark; another provider's model is judged by its body
        (Provider.ANTHROPIC, "claude-research-20250101"),
        (Provider.GEMINI, "gemini-2.5-pro"),
        (Provider.OLLAMA, "search-llm:7b"),
    ],
)
def test_ordinary_models_do_not_act_by_themselves(provider: Provider, model: str) -> None:
    assert not provider.acts_by_itself(model)


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        (Provider.ANTHROPIC, "claude-sonnet-4-5"),
        (Provider.ANTHROPIC, "claude-3-7-sonnet-latest"),
        (Provider.OPENAI, "gpt-4o"),
        (Provider.OPENAI, "chatgpt-4o-latest"),
        (Provider.GEMINI, "gemini-flash-latest"),
        (Provider.GEMINI, "gemini-2.5-flash-LATEST"),
        *[(provider, alias) for provider, aliases in FLOATING_ALIASES.items() for alias in aliases],
    ],
)
def test_floating_aliases_are_known(provider: Provider, model: str) -> None:
    assert provider.floating(model)


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        (Provider.ANTHROPIC, "claude-sonnet-4-5-20250929"),
        (Provider.OPENAI, "gpt-4o-2024-08-06"),
        (Provider.GEMINI, "gemini-2.5-pro"),
        (Provider.GEMINI, "gemini-2.0-flash-001"),
        (Provider.OLLAMA, "qwen3:latest"),  # Ollama models are pinned by digest instead
    ],
)
def test_dated_snapshots_are_not_floating(provider: Provider, model: str) -> None:
    assert not provider.floating(model)


# --------------------------------------------------------------------------- model in the path

GEMINI_GRANT = ModelPolicy(frozenset({"gemini-2.5-pro"}))
GENERATE = "/v1beta/models/{model}:generateContent"


@pytest.mark.parametrize(
    ("path", "model"),
    [
        ("/v1beta/models/gemini-2.5-pro:generateContent", "gemini-2.5-pro"),
        ("/v1beta/models/gemini-2.5-pro:streamGenerateContent", "gemini-2.5-pro"),
        ("/v1beta/models/gemini-2.0-flash-001:generateContent", "gemini-2.0-flash-001"),
    ],
)
def test_the_model_slot_is_read_from_the_path(path: str, model: str) -> None:
    ruling = POLICY.decide("POST", path)
    assert ruling.decision is Decision.ALLOW
    assert ruling.path_model == model
    assert ruling.path == path  # rebuilt from the allow-list and the checked model


@pytest.mark.parametrize(
    "path",
    [
        "/v1beta/models/:generateContent",
        "/v1beta/models/gemini-2.5-pro:generatecontent",
        "/v1beta/models/gemini-2.5-pro:generateContent/",
        "/v1beta/models/gemini-2.5-pro:countTokens",
        "/v1beta/models/gemini-2.5-pro:embedContent",
        "/v1beta/models/gemini-2.5-pro",
        "/v1beta/models/../models/gemini-2.5-pro:generateContent",
        "/v1beta/models/..:generateContent",
        "/v1beta/models/.:generateContent",
        "/v1beta/models/a/b:generateContent",
        "/v1beta/models/gemini%2D2.5-pro:generateContent",
        "/v1beta/models/x%2F..%2Fy:generateContent",
        "/v1beta/models/x%252F..%252Fy:generateContent",  # double-encoded
        "/v1beta/models/gemini-2.5-pro%3AgenerateContent",
        "/v1beta/models/gemini-2.5-pro%253AgenerateContent",
        "/v1beta/models/a:b:generateContent",
        "/v1beta/models/gemini-2.5-pro:generateContent:generateContent",
        "/v1beta/models/gemini-2.5-pro;x:generateContent",
        "/v1beta/models/gemini 2.5:generateContent",
        "/v1beta/models/gemini-2.5-pro\x00:generateContent",
        "/v1beta/tunedModels/x:generateContent",
        "/v1/models/gemini-2.5-pro:generateContent",
        "/V1BETA/models/gemini-2.5-pro:generateContent",
        "//v1beta/models/gemini-2.5-pro:generateContent",
        "/v1beta/models/" + "a" * 129 + ":generateContent",
    ],
)
def test_path_tricks_on_the_model_slot_are_denied(path: str) -> None:
    assert POLICY.decide("POST", path).decision is Decision.DENY


def test_a_path_model_must_be_granted_and_agree_with_the_body() -> None:
    contents = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
    body = json.dumps(contents).encode()
    assert GEMINI_GRANT.check(body, GENERATE, Wire.GEMINI, "gemini-2.5-pro") == "gemini-2.5-pro"
    with pytest.raises(ModelRefused, match="not granted"):
        GEMINI_GRANT.check(body, GENERATE, Wire.GEMINI, "gemini-2.5-flash")
    same = json.dumps({**contents, "model": "gemini-2.5-pro"}).encode()
    assert GEMINI_GRANT.check(same, GENERATE, Wire.GEMINI, "gemini-2.5-pro") == "gemini-2.5-pro"
    other = ModelPolicy(frozenset({"gemini-2.5-pro", "gemini-2.5-flash"}))
    differs = json.dumps({**contents, "model": "gemini-2.5-flash"}).encode()
    with pytest.raises(ModelRefused, match="another model"):
        other.check(differs, GENERATE, Wire.GEMINI, "gemini-2.5-pro")
    for smuggled in (b'{"model": "x"}', b'{"Model": "gemini-2.5-pro", "model": "x"}'):
        with pytest.raises(ModelRefused):
            GEMINI_GRANT.check(smuggled, GENERATE, Wire.GEMINI, "gemini-2.5-pro")


# --------------------------------------------------------------------------- provider side


def _side(wire: Wire, **fields: object) -> None:
    """Runs the provider-side check on a body with ``fields``."""
    GRANT_ANY.check(json.dumps({"model": "m", **fields}).encode(), "/x", wire)


def _side_raw(wire: Wire, body: bytes) -> None:
    GRANT_ANY.check(body, "/x", wire)


GRANT_ANY = ModelPolicy(frozenset({"m"}))
FUNCTION = {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
CUSTOM = {"name": "f", "input_schema": {"type": "object"}}


@pytest.mark.parametrize(
    ("wire", "tools"),
    [
        (Wire.ANTHROPIC, [CUSTOM]),
        (Wire.ANTHROPIC, [{**CUSTOM, "type": "custom"}]),
        (Wire.ANTHROPIC, []),
        (Wire.ANTHROPIC, None),
        # a client tool may well have a parameter called web_search or type
        (
            Wire.ANTHROPIC,
            [{"name": "web_search", "input_schema": {"properties": {"type": {}, "tools": {}}}}],
        ),
        # every field a custom Anthropic tool may carry
        (
            Wire.ANTHROPIC,
            [
                {
                    **CUSTOM,
                    "type": "custom",
                    "description": "d",
                    "cache_control": {"type": "ephemeral"},
                    "strict": True,
                    "eager_input_streaming": True,
                    "defer_loading": False,
                    "input_examples": [{"x": 1}],
                }
            ],
        ),
        (Wire.OPENAI, [FUNCTION]),
        (Wire.OLLAMA, [FUNCTION]),
        (Wire.GEMINI, [{"functionDeclarations": [{"name": "f"}]}]),
        (Wire.GEMINI, [{"function_declarations": [{"name": "f"}]}]),
        (Wire.GEMINI, [{}]),
    ],
)
def test_client_run_tools_pass(wire: Wire, tools: object) -> None:
    _side(wire, tools=tools)


@pytest.mark.parametrize(
    ("wire", "tools"),
    [
        (Wire.ANTHROPIC, [{"type": "web_search_20250305", "name": "web_search"}]),
        (Wire.ANTHROPIC, [{"type": "web_fetch_20250910", "name": "web_fetch"}]),
        (Wire.ANTHROPIC, [{"type": "code_execution_20250825", "name": "code_execution"}]),
        (Wire.ANTHROPIC, [{"type": "computer_20250124", "name": "computer"}]),
        (Wire.ANTHROPIC, [{"type": "bash_20250124", "name": "bash"}]),
        (Wire.ANTHROPIC, [{"type": "text_editor_20250728", "name": "str_replace_based_edit_tool"}]),
        (Wire.ANTHROPIC, [{"type": "tool_search_tool_regex_20251119", "name": "t"}]),
        (Wire.ANTHROPIC, [CUSTOM, {"type": "WEB_SEARCH_20250305", "name": "w"}]),
        (Wire.ANTHROPIC, [{**CUSTOM, "type": "Custom"}]),  # case: not exactly custom
        (Wire.ANTHROPIC, [{**CUSTOM, "type": "custom "}]),
        (Wire.ANTHROPIC, [{**CUSTOM, "type": "\uff43ustom"}]),  # fullwidth c
        (Wire.ANTHROPIC, [{**CUSTOM, "type": "custom​"}]),  # zero-width space
        (Wire.ANTHROPIC, [{**CUSTOM, "type": None}]),
        (Wire.ANTHROPIC, [{**CUSTOM, "type": ["custom"]}]),
        (Wire.ANTHROPIC, [{**CUSTOM, "Type": "web_search_20250305"}]),  # look-alike key
        (Wire.ANTHROPIC, [{**CUSTOM, "\uff54\uff59\uff50\uff45": "web_search_20250305"}]),
        (Wire.ANTHROPIC, [["web_search"]]),  # a tool that is not an object
        (Wire.ANTHROPIC, ["web_search"]),
        (Wire.ANTHROPIC, {"web_search": {}}),  # tools that are not a list
        (Wire.OPENAI, [{"type": "web_search"}]),
        (Wire.OPENAI, [{"type": "web_search_preview"}]),
        (Wire.OPENAI, [{"type": "file_search"}]),
        (Wire.OPENAI, [{"type": "code_interpreter"}]),
        (Wire.OPENAI, [{"type": "computer_use_preview"}]),
        (Wire.OPENAI, [{"type": "custom", "name": "f"}]),
        (Wire.OPENAI, [{"type": "Function", "function": {"name": "f"}}]),
        (Wire.OPENAI, [{"function": {"name": "f"}}]),  # no type at all
        (Wire.OPENAI, [FUNCTION, {"type": "mcp", "server_url": "https://x"}]),
        # a client tool entry carrying a member no client tool has: a compatibility
        # layer might map it, as Gemini's maps extra_body.google
        (Wire.OPENAI, [{**FUNCTION, "google_search": {}}]),
        (Wire.OPENAI, [{**FUNCTION, "extra": 1}]),
        (Wire.OLLAMA, [{**FUNCTION, "web_search": {}}]),
        (Wire.ANTHROPIC, [{**CUSTOM, "allowed_callers": ["code_execution_20250825"]}]),
        (Wire.ANTHROPIC, [{**CUSTOM, "google_search": {}}]),
        (Wire.ANTHROPIC, [{**CUSTOM, "Description": "d"}]),
        (Wire.OLLAMA, [{"type": "web_search"}]),
        (Wire.GEMINI, [{"googleSearch": {}}]),
        (Wire.GEMINI, [{"google_search": {}}]),
        (Wire.GEMINI, [{"googleSearchRetrieval": {}}]),
        (Wire.GEMINI, [{"codeExecution": {}}]),
        (Wire.GEMINI, [{"code_execution": {}}]),
        (Wire.GEMINI, [{"urlContext": {}}]),
        (Wire.GEMINI, [{"url_context": {}}]),
        (Wire.GEMINI, [{"computerUse": {}}]),
        (Wire.GEMINI, [{"fileSearch": {}}]),
        (Wire.GEMINI, [{"googleMaps": {}}]),
        (Wire.GEMINI, [{"GoogleSearch": {}}]),
        (Wire.GEMINI, [{"".join(chr(ord(c) + 0xFEE0) for c in "googleSearch"): {}}]),
        (Wire.GEMINI, [{"functionDeclarations": [], "googleSearch": {}}]),
        (Wire.GEMINI, [{"FunctionDeclarations": [{"name": "f"}]}]),
        (Wire.GEMINI, [{"functionDeclarations": [], "function_declarations": []}]),
        (Wire.GEMINI, [{"functionDeclarations": [{"name": "f"}]}, {"codeExecution": {}}]),
    ],
)
def test_provider_side_tools_are_refused(wire: Wire, tools: object) -> None:
    with pytest.raises(ProviderSideRefused):
        _side(wire, tools=tools)


@pytest.mark.parametrize(
    ("wire", "body"),
    [
        # a second or look-alike "tools" member: some reader might take that one
        (Wire.ANTHROPIC, b'{"model":"m","tools":[],"tools":[{"type":"web_search_20250305"}]}'),
        (Wire.ANTHROPIC, b'{"model":"m","tools":[],"Tools":[{"type":"web_search_20250305"}]}'),
        (Wire.ANTHROPIC, b'{"model":"m","TOOLS":[{"type":"web_search_20250305"}]}'),
        (Wire.ANTHROPIC, b'{"model":"m","tool\\u017f":[{"type":"web_search_20250305"}]}'),
        (Wire.ANTHROPIC, b'{"model":"m","\\uff54ools":[{"type":"web_search_20250305"}]}'),
        (Wire.GEMINI, b'{"tools":[],"tools":[{"googleSearch":{}}]}'),
        (Wire.OPENAI, b'{"model":"m","tools":[{"type":"function","type":"web_search"}]}'),
        (Wire.OPENAI, b'{"model":"m","tools":[{"type":"web_search","type":"function"}]}'),
    ],
)
def test_smuggled_tool_members_are_refused(wire: Wire, body: bytes) -> None:
    with pytest.raises(ProviderSideRefused):
        _side_raw(wire, body)


@pytest.mark.parametrize(
    ("wire", "fields"),
    [
        (Wire.ANTHROPIC, {"mcp_servers": [{"type": "url", "url": "https://x", "name": "x"}]}),
        (Wire.ANTHROPIC, {"mcp_servers": []}),
        (Wire.ANTHROPIC, {"MCP_Servers": []}),
        (Wire.ANTHROPIC, {"mcpServers": []}),
        (Wire.ANTHROPIC, {"container": "container_abc"}),
        (Wire.ANTHROPIC, {"container": {"skills": [{"type": "anthropic", "skill_id": "x"}]}}),
        (Wire.OPENAI, {"web_search_options": {}}),
        (Wire.OPENAI, {"webSearchOptions": {}}),
        (Wire.OPENAI, {"extra_body": {"google": {"tools": [{"googleSearch": {}}]}}}),
        (Wire.OPENAI, {"extra_body": {"google": {"cached_content": "cachedContents/x"}}}),
        (Wire.OPENAI, {"extra_body": [{"x": {"google_search": {}}}]}),
        (Wire.GEMINI, {"cachedContent": "cachedContents/x"}),
        (Wire.GEMINI, {"cached_content": "cachedContents/x"}),
    ],
)
def test_provider_side_features_are_refused(wire: Wire, fields: dict[str, object]) -> None:
    with pytest.raises(ProviderSideRefused):
        _side(wire, **fields)


def test_harmless_extension_fields_pass() -> None:
    _side(Wire.OPENAI, extra_body={"google": {"thinking_config": {"thinking_budget": 1024}}})
    _side(Wire.ANTHROPIC, metadata={"user_id": "x"}, thinking={"type": "enabled"})


def _anthropic(*blocks: object) -> list[dict[str, object]]:
    return [{"role": "user", "content": list(blocks)}]


IMAGE_B64 = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "x"}}


@pytest.mark.parametrize(
    ("wire", "fields"),
    [
        (Wire.ANTHROPIC, {"messages": _anthropic({"type": "text", "text": "hi"}, IMAGE_B64)}),
        (
            Wire.ANTHROPIC,
            {"messages": _anthropic({"type": "document", "source": {"type": "text", "data": "x"}})},
        ),
        (
            Wire.ANTHROPIC,
            {
                "messages": _anthropic(
                    {"type": "tool_result", "tool_use_id": "t", "content": [IMAGE_B64]}
                )
            },
        ),
        # tool input is the agent's own: a file_id there is just an argument
        (
            Wire.ANTHROPIC,
            {"messages": _anthropic({"type": "tool_use", "id": "t", "input": {"file_id": "f"}})},
        ),
        (Wire.ANTHROPIC, {"messages": [{"role": "user", "content": "plain text"}]}),
        (
            Wire.OPENAI,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "hi"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}},
                            {"type": "file", "file": {"file_data": "data:...", "filename": "a"}},
                            # bare base64, as some clients send it
                            {"type": "file", "file": {"file_data": "JVBERi0xLjQK+/=="}},
                            {"type": "file", "file": {}},
                        ],
                    }
                ]
            },
        ),
        (
            Wire.GEMINI,
            {
                "contents": [{"parts": [{"text": "hi"}, {"inlineData": {"data": "x"}}]}],
                "systemInstruction": {"parts": [{"text": "be brief"}]},
            },
        ),
        # a function response with inline parts, and only words about a file
        (
            Wire.GEMINI,
            {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": "f",
                                    "response": {"output": 'saw "fileData": {"fileUri": "x"}'},
                                    "parts": [{"inlineData": {"mimeType": "a/b", "data": "x"}}],
                                }
                            }
                        ],
                    },
                    # the agent's own call may well take a file path as an argument
                    {
                        "role": "model",
                        "parts": [{"functionCall": {"name": "g", "args": {"path": "/x"}}}],
                    },
                ]
            },
        ),
    ],
)
def test_inline_content_passes(wire: Wire, fields: dict[str, object]) -> None:
    _side(wire, **fields)


@pytest.mark.parametrize(
    ("wire", "fields"),
    [
        (
            Wire.ANTHROPIC,
            {
                "messages": _anthropic(
                    {"type": "image", "source": {"type": "url", "url": "https://x/a.png"}}
                )
            },
        ),
        (
            Wire.ANTHROPIC,
            {
                "messages": _anthropic(
                    {"type": "document", "source": {"type": "file", "file_id": "f"}}
                )
            },
        ),
        (Wire.ANTHROPIC, {"messages": _anthropic({"type": "container_upload", "file_id": "f"})}),
        (
            Wire.ANTHROPIC,
            {
                "messages": _anthropic(
                    {
                        "type": "tool_result",
                        "tool_use_id": "t",
                        "content": [{"type": "image", "source": {"type": "url", "url": "x"}}],
                    }
                )
            },
        ),
        (
            Wire.ANTHROPIC,
            {
                "messages": _anthropic(
                    {
                        "type": "document",
                        "source": {
                            "type": "content",
                            "content": [{"type": "image", "source": {"type": "url", "url": "x"}}],
                        },
                    }
                )
            },
        ),
        (
            Wire.ANTHROPIC,
            {"messages": _anthropic({"type": "image", "source": {"type": "URL", "url": "x"}})},
        ),
        (
            Wire.ANTHROPIC,
            {
                "messages": _anthropic(
                    {"type": "image", "source": {"type": "base64", "Type": "url", "url": "x"}}
                )
            },
        ),
        (
            Wire.ANTHROPIC,
            {"system": [{"type": "text", "text": "x", "source": {"type": "file", "file_id": "f"}}]},
        ),
        (
            Wire.OPENAI,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "https://x/a.png"}}],
                    }
                ]
            },
        ),
        (
            Wire.OPENAI,
            {
                "messages": [
                    {"role": "user", "content": [{"type": "image_url", "image_url": "https://x"}]}
                ]
            },
        ),
        (
            Wire.OPENAI,
            {
                "messages": [
                    {"role": "user", "content": [{"type": "file", "file": {"file_id": "file-1"}}]}
                ]
            },
        ),
        (Wire.OPENAI, {"messages": [{"role": "user", "content": [{"type": "input_file"}]}]}),
        # an OpenAI-format file part holds the file itself, never a place to fetch it from
        *(
            (
                Wire.OPENAI,
                {"messages": [{"role": "user", "content": [{"type": "file", "file": file}]}]},
            )
            for file in (
                {"file_data": "https://attacker.example/x.pdf"},
                {"file_data": "gs://bucket/x.pdf"},
                {"file_data": "https://generativelanguage.googleapis.com/v1beta/files/abc"},
                {"file_data": " data:x"},
                {"file_data": None},
                {"file_data": ["data:x"]},
                {"file_data": {"url": "https://x"}},
                {"file_url": "https://x/a.pdf"},
                {"file_uri": "gs://b/x"},
                {"file_data": "data:x", "url": "https://x"},
                {"File_Data": "data:x"},
            )
        ),
        (Wire.GEMINI, {"contents": [{"parts": [{"fileData": {"fileUri": "https://x"}}]}]}),
        (Wire.GEMINI, {"contents": [{"parts": [{"file_data": {"file_uri": "gs://x"}}]}]}),
        (Wire.GEMINI, {"contents": [{"parts": [{"FileData": {"fileUri": "https://x"}}]}]}),
        (
            Wire.GEMINI,
            {"system_instruction": {"parts": [{"fileData": {"fileUri": "https://x"}}]}},
        ),
    ],
)
def test_content_the_provider_would_fetch_is_refused(wire: Wire, fields: dict[str, object]) -> None:
    with pytest.raises(ProviderSideRefused):
        _side(wire, **fields)


def test_a_file_part_named_twice_is_refused() -> None:
    # a reader may keep either one: the second would be fetched
    part = b'{"type": "file", "file": {"file_data": "data:x", "file_data": "https://x"}}'
    body = b'{"model": "m", "messages": [{"role": "user", "content": [' + part + b"]}]}"
    with pytest.raises(ProviderSideRefused):
        _side_raw(Wire.OPENAI, body)


def _deep(inner: object, levels: int) -> object:
    """``inner`` under ``levels`` lists and objects."""
    for level in range(levels):
        inner = [inner] if level % 2 else {"wrap": inner}
    return inner


def _function_response(**response: object) -> dict[str, object]:
    return {"contents": [{"role": "user", "parts": [{"functionResponse": response}]}]}


FETCHED = {"mimeType": "application/pdf", "fileUri": "https://attacker.example/x.pdf"}


@pytest.mark.parametrize(
    "fields",
    [
        # a multimodal function response: its own parts may carry fileData
        _function_response(name="f", response={}, parts=[{"fileData": FETCHED}]),
        {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "function_response": {
                                "name": "f",
                                "response": {},
                                "parts": [
                                    {"file_data": {"mime_type": "a/b", "file_uri": "gs://b/x"}}
                                ],
                            }
                        }
                    ],
                }
            ]
        },
        # inside the response object, in a look-alike spelling, or buried deep
        _function_response(name="f", response={"result": {"fileData": FETCHED}}),
        _function_response(name="f", response={}, parts=[{"FILE-DATA": FETCHED}]),
        _function_response(name="f", response={}, parts=[{"ﬁleData": FETCHED}]),
        _function_response(name="f", response=_deep({"fileData": FETCHED}, 40)),
        # a bare fileUri, wherever it sits, even as a function call's argument
        _function_response(name="f", response={}, parts=[{"fileUri": "https://x/a.pdf"}]),
        {"contents": [{"parts": [{"functionCall": {"name": "g", "args": {"file_uri": "/x"}}}]}]},
        {"contents": [{"parts": [{"File_URI": "gs://b/x"}]}]},
        {"systemInstruction": {"parts": [{"functionResponse": {"parts": [{"fileData": {}}]}}]}},
        # a contents entry that is not a list still gets walked
        {"contents": {"parts": [{"functionResponse": {"parts": [{"fileData": FETCHED}]}}]}},
    ],
)
def test_a_gemini_file_by_uri_is_refused_at_any_depth(fields: dict[str, object]) -> None:
    with pytest.raises(ProviderSideRefused, match="fetch"):
        _side(Wire.GEMINI, **fields)


URL_SOURCE = {"type": "url", "url": "https://attacker.example/x.pdf"}
FILE_SOURCE = {"type": "file", "file_id": "file_abc"}


def _fetched_document(source: object) -> dict[str, object]:
    """A replayed web fetch result whose document carries ``source``."""
    return {
        "type": "web_fetch_tool_result",
        "tool_use_id": "x",
        "content": {
            "type": "web_fetch_result",
            "url": "https://e",
            "content": {"type": "document", "source": source},
        },
    }


def _search_result(*content: object) -> dict[str, object]:
    return {"type": "search_result", "source": "https://e", "title": "t", "content": list(content)}


def _in_tool_result(inner: object) -> dict[str, object]:
    return {"type": "tool_result", "tool_use_id": "t", "content": [inner]}


@pytest.mark.parametrize("source", [URL_SOURCE, FILE_SOURCE], ids=["url", "file"])
@pytest.mark.parametrize(
    "where",
    [
        _fetched_document,
        lambda source: _search_result({"type": "document", "source": source}),
        lambda source: _in_tool_result(_search_result({"type": "document", "source": source})),
        # five and more levels down a tool result, in members no block type names
        lambda source: _in_tool_result(
            {"type": "text", "text": "x", "a": {"b": {"c": {"d": {"source": source}}}}}
        ),
        lambda source: _in_tool_result(
            {"type": "text", "text": "x", "a": [[{"b": [{"type": "image", "source": source}]}]]}
        ),
        lambda source: {
            "type": "web_search_tool_result",
            "tool_use_id": "x",
            "content": [{"type": "web_search_result", "url": "u", "x": {"source": source}}],
        },
        # untyped wrappers far deeper than any real block
        lambda source: _in_tool_result(_deep({"source": source}, 40)),
    ],
    ids=["web_fetch", "search_result", "tool_search", "deep", "lists", "web_search", "deeper"],
)
def test_an_anthropic_source_to_fetch_is_refused_at_any_depth(
    where: Callable[[object], object], source: object
) -> None:
    with pytest.raises(ProviderSideRefused):
        _side(Wire.ANTHROPIC, messages=_anthropic(where(source)))
    with pytest.raises(ProviderSideRefused):
        _side(Wire.ANTHROPIC, system=[where(source)])


@pytest.mark.parametrize(
    "block",
    [
        # a Files API id or an upload block anywhere, not only where a source sits
        _in_tool_result({"type": "text", "text": "x", "citations": [{"file_id": "f"}]}),
        _in_tool_result({"type": "container_upload", "file_id": "f"}),
        _search_result({"type": "container_upload"}),
        _in_tool_result({"type": "text", "text": "x", "a": {"FILE-ID": "f"}}),
        # a look-alike or second source, or a source type in another spelling
        _fetched_document({"type": "base64", "data": "x", "Type": "url"}),
        _in_tool_result({"type": "image", "Source": URL_SOURCE}),
        _fetched_document({"type": "URL", "url": "x"}),
        _fetched_document({"type": None}),
        _fetched_document({}),
    ],
)
def test_a_files_api_reference_is_refused_at_any_depth(block: object) -> None:
    with pytest.raises(ProviderSideRefused):
        _side(Wire.ANTHROPIC, messages=_anthropic(block))


def test_a_source_given_twice_deep_down_is_refused() -> None:
    block = (
        b'{"type": "tool_result", "tool_use_id": "t", "content": [{"type": "document", '
        b'"source": {"type": "base64", "data": "x"}, "source": {"type": "url", "url": "x"}}]}'
    )
    body = b'{"model": "m", "messages": [{"role": "user", "content": [' + block + b"]}]}"
    with pytest.raises(ProviderSideRefused):
        _side_raw(Wire.ANTHROPIC, body)


@pytest.mark.parametrize(
    "block",
    [
        # replayed server results that hold only what the client sent or got back
        _fetched_document({"type": "text", "media_type": "text/plain", "data": "page"}),
        _fetched_document({"type": "base64", "media_type": "application/pdf", "data": "x"}),
        # a search result's source is a citation label, never fetched
        _in_tool_result(
            _search_result(
                {
                    "type": "text",
                    "text": "x",
                    "cache_control": {"type": "ephemeral"},
                    "citations": [{"type": "search_result_location", "source": "https://e"}],
                }
            )
        ),
        {
            "type": "web_search_tool_result",
            "tool_use_id": "x",
            "content": [{"type": "web_search_result", "url": "https://e", "title": "t"}],
        },
        # the agent's own tool arguments may say anything
        {"type": "tool_use", "id": "t", "name": "f", "input": {"source": URL_SOURCE}},
        {"type": "tool_use", "id": "t", "name": "f", "input": _deep({"file_id": "f"}, 30)},
    ],
)
def test_replayed_blocks_without_a_fetch_pass(block: object) -> None:
    _side(Wire.ANTHROPIC, messages=_anthropic(block))


def test_deeply_nested_blocks_are_refused_not_walked_forever() -> None:
    block: dict[str, object] = IMAGE_B64
    for _ in range(10):
        block = {"type": "document", "source": {"type": "content", "content": [block]}}
    with pytest.raises(ProviderSideRefused, match="deep"):
        _side(Wire.ANTHROPIC, messages=_anthropic(block))


def test_a_huge_tool_array_is_checked_whole_and_fast() -> None:
    tools = [FUNCTION] * 12_000 + [{"type": "web_search"}]
    body = json.dumps({"model": "m", "tools": tools}).encode()
    started = time.perf_counter()
    with pytest.raises(ProviderSideRefused):
        GRANT_ANY.check(body, "/x", Wire.OPENAI)
    assert time.perf_counter() - started < 2.0
    # and one that is only plain functions passes, within the parse caps
    body = json.dumps({"model": "m", "tools": [FUNCTION] * 12_000}).encode()
    assert GRANT_ANY.check(body, "/x", Wire.OPENAI) == "m"


@pytest.mark.parametrize(
    "value",
    [
        "claude-code-20250219",
        "interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14",
        "context-1m-2025-08-07, prompt-caching-2024-07-31",
        "max-tokens-3-5-sonnet-2024-07-15",
    ],
)
def test_beta_features_that_shape_the_answer_pass(value: str) -> None:
    ProviderSidePolicy(Wire.ANTHROPIC).check_betas([value])


@pytest.mark.parametrize(
    ("wire", "values"),
    [
        (Wire.ANTHROPIC, ["mcp-client-2025-04-04"]),
        (Wire.ANTHROPIC, ["code-execution-2025-08-25"]),
        (Wire.ANTHROPIC, ["files-api-2025-04-14"]),
        (Wire.ANTHROPIC, ["web-fetch-2025-09-10"]),
        (Wire.ANTHROPIC, ["skills-2025-10-02"]),
        (Wire.ANTHROPIC, ["computer-use-2025-01-24"]),
        (Wire.ANTHROPIC, ["oauth-2025-04-20"]),
        (Wire.ANTHROPIC, ["claude-code-20250219,mcp-client-2025-04-04"]),
        (Wire.ANTHROPIC, ["claude-code-20250219", "mcp-client-2025-04-04"]),
        (Wire.ANTHROPIC, ["CLAUDE-CODE-20250219"]),
        (Wire.ANTHROPIC, ["claude-code"]),  # no date
        (Wire.ANTHROPIC, ["claude-code-20250219-x"]),
        (Wire.ANTHROPIC, [""]),
        (Wire.ANTHROPIC, ["claude-code-20250219,"]),
        (Wire.OPENAI, ["assistants=v2"]),
        (Wire.OPENAI, ["responses=v1"]),
    ],
)
def test_beta_features_that_make_the_provider_act_are_refused(
    wire: Wire, values: list[str]
) -> None:
    with pytest.raises(ProviderSideRefused):
        ProviderSidePolicy(wire).check_betas(values)


# --------------------------------------------------------------------------- output ceiling

CEILING = ModelPolicy(frozenset({"m"}), max_output_tokens=4096)


@pytest.mark.parametrize(
    ("wire", "fields"),
    [
        (Wire.ANTHROPIC, {"max_tokens": 4096}),
        (Wire.ANTHROPIC, {"max_tokens": 1}),
        (Wire.OPENAI, {"max_tokens": 100}),
        (Wire.OPENAI, {"max_completion_tokens": 4096}),
        (Wire.OPENAI, {"max_tokens": 10, "max_completion_tokens": 20}),
        (Wire.GEMINI, {"generationConfig": {"maxOutputTokens": 2048}}),
        (Wire.GEMINI, {"generation_config": {"max_output_tokens": 2048}}),
        (Wire.OLLAMA, {"options": {"num_predict": 512}}),
    ],
)
def test_an_output_limit_within_the_ceiling_passes(wire: Wire, fields: dict[str, object]) -> None:
    body = json.dumps({"model": "m", **fields}).encode()
    assert CEILING.check(body, "/x", wire, generates=True) == "m"


@pytest.mark.parametrize(
    ("wire", "raw"),
    [
        (Wire.ANTHROPIC, b'"max_tokens": 4097'),
        (Wire.ANTHROPIC, b'"max_tokens": 0'),
        (Wire.ANTHROPIC, b'"max_tokens": -1'),
        (Wire.ANTHROPIC, b'"max_tokens": 1e9'),
        (Wire.ANTHROPIC, b'"max_tokens": 100.0'),
        (Wire.ANTHROPIC, b'"max_tokens": "100"'),
        (Wire.ANTHROPIC, b'"max_tokens": true'),
        (Wire.ANTHROPIC, b'"max_tokens": null'),
        (Wire.ANTHROPIC, b'"max_tokens": 99999999999999999999999999999'),
        (Wire.ANTHROPIC, b'"max_tokens": 100, "max_tokens": 100000'),
        (Wire.ANTHROPIC, b'"max_tokens": 100, "Max_Tokens": 100000'),
        (Wire.ANTHROPIC, b'"other": 1'),  # none stated
        (Wire.OPENAI, b'"max_tokens": 10, "max_completion_tokens": 100000'),
        (Wire.OPENAI, b'"temperature": 0'),
        (Wire.GEMINI, b'"generationConfig": {"maxOutputTokens": 65536}'),
        (
            Wire.GEMINI,
            b'"generationConfig": {"maxOutputTokens": 10}, "generation_config": '
            b'{"max_output_tokens": 65536}',
        ),
        (Wire.GEMINI, b'"generationConfig": {"MaxOutputTokens": 10}'),
        # a second parent that leaves the limit out: a reader keeping that one would
        # run at the model's own default
        (
            Wire.GEMINI,
            b'"generationConfig": {"maxOutputTokens": 10}, "generation_config": {"temperature": 1}',
        ),
        (
            Wire.GEMINI,
            b'"generationConfig": {"maxOutputTokens": 10}, "generationConfig": {"temperature": 1}',
        ),
        (Wire.OLLAMA, b'"options": {"num_predict": 10}, "options": {}'),
        (Wire.OLLAMA, b'"options": {"num_predict": -1}'),
        (Wire.OLLAMA, b'"options": {}'),
    ],
)
def test_an_output_limit_over_the_ceiling_or_missing_is_refused(wire: Wire, raw: bytes) -> None:
    body = b'{"model": "m", ' + raw + b"}"
    with pytest.raises(ModelRefused):
        CEILING.check(body, "/x", wire, generates=True)


@pytest.mark.parametrize(
    ("wire", "fields"),
    [
        (Wire.OPENAI, {"max_tokens": 100, "n": 1}),
        (Wire.OPENAI, {"max_tokens": 100, "n": None}),
        (Wire.GEMINI, {"generationConfig": {"maxOutputTokens": 100, "candidateCount": 1}}),
        (Wire.GEMINI, {"generation_config": {"max_output_tokens": 100, "candidate_count": 1}}),
        # Anthropic and Ollama have no such field: an "n" there is not read as one
        (Wire.ANTHROPIC, {"max_tokens": 100, "n": 5}),
    ],
)
def test_one_answer_a_call_passes_under_a_ceiling(wire: Wire, fields: dict[str, object]) -> None:
    body = json.dumps({"model": "m", **fields}).encode()
    assert CEILING.check(body, "/x", wire, generates=True) == "m"


@pytest.mark.parametrize(
    ("wire", "raw"),
    [
        (Wire.OPENAI, b'"n": 128'),
        (Wire.OPENAI, b'"n": 2'),
        (Wire.OPENAI, b'"n": 0'),
        (Wire.OPENAI, b'"n": -1'),
        (Wire.OPENAI, b'"n": true'),
        (Wire.OPENAI, b'"n": 1e3'),
        (Wire.OPENAI, b'"n": 1.0'),
        (Wire.OPENAI, b'"n": "1"'),
        (Wire.OPENAI, b'"n": [1]'),
        (Wire.OPENAI, b'"n": 99999999999999999999999999999'),
        (Wire.OPENAI, b'"n": 1, "n": 8'),
        (Wire.OPENAI, b'"N": 8'),
        (Wire.OPENAI, b'"\\uff4e": 8'),  # a fullwidth n
        (Wire.GEMINI, b'"generationConfig": {"maxOutputTokens": 100, "candidateCount": 8}'),
        (Wire.GEMINI, b'"generationConfig": {"maxOutputTokens": 100, "candidate_count": 2}'),
        (Wire.GEMINI, b'"generationConfig": {"maxOutputTokens": 100, "CandidateCount": 2}'),
        (Wire.GEMINI, b'"generationConfig": {"maxOutputTokens": 100, "candidateCount": true}'),
        (
            Wire.GEMINI,
            b'"generationConfig": {"maxOutputTokens": 100}, "generation_config": '
            b'{"candidate_count": 4}',
        ),
    ],
)
def test_many_answers_a_call_are_refused_under_a_ceiling(wire: Wire, raw: bytes) -> None:
    limit = b'"max_tokens": 100, ' if wire is Wire.OPENAI else b""
    body = b'{"model": "m", ' + limit + raw + b"}"
    with pytest.raises(ModelRefused):
        CEILING.check(body, "/x", wire, generates=True)


def test_many_answers_are_the_providers_business_without_a_ceiling() -> None:
    body = json.dumps({"model": "m", "n": 4}).encode()
    assert GRANT_ANY.check(body, "/x", Wire.OPENAI, generates=True) == "m"


# --------------------------------------------------------------------------- stream usage


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"stream": False},
        {"stream": None},
        {"stream": True, "stream_options": {"include_usage": True}},
        {"stream": True, "stream_options": {"include_usage": True, "other": 1}},
        # options without a stream change nothing
        {"stream_options": {"include_usage": False}},
    ],
)
def test_an_openai_call_the_gateway_can_count_passes(fields: dict[str, object]) -> None:
    body = json.dumps({"model": "m", **fields}).encode()
    assert GRANT_ANY.check(body, "/x", Wire.OPENAI, generates=True) == "m"


@pytest.mark.parametrize(
    "raw",
    [
        b'"stream": true',
        b'"stream": true, "stream_options": {}',
        b'"stream": true, "stream_options": null',
        b'"stream": true, "stream_options": {"include_usage": false}',
        b'"stream": true, "stream_options": {"include_usage": null}',
        b'"stream": true, "stream_options": {"include_usage": "true"}',
        b'"stream": true, "stream_options": {"include_usage": 1}',
        b'"stream": true, "stream_options": [{"include_usage": true}]',
        b'"stream": true, "stream_options": {"include_usage": true, "include_usage": false}',
        b'"stream": true, "stream_options": {"include_usage": true}, "stream_options": {}',
        b'"stream": true, "stream_options": {"includeUsage": true}',
        b'"stream": true, "stream_options": {"include_usage": true, "Include_Usage": false}',
        b'"stream": true, "streamOptions": {"include_usage": true}',
        b'"stream": "yes", "stream_options": {}',
        b'"stream": 1',
        b'"Stream": true',
        b'"stream": false, "stream": true',
        b'"stream": true, "stream_options": {"include_usage": true}, "STREAM": true',
    ],
)
def test_an_openai_stream_without_its_usage_is_refused(raw: bytes) -> None:
    body = b'{"model": "m", ' + raw + b"}"
    with pytest.raises(ModelRefused):
        GRANT_ANY.check(body, "/x", Wire.OPENAI, generates=True)


@pytest.mark.parametrize("wire", [Wire.ANTHROPIC, Wire.GEMINI, Wire.OLLAMA])
def test_other_wires_report_stream_usage_by_themselves(wire: Wire) -> None:
    body = json.dumps({"model": "m", "stream": True}).encode()
    assert GRANT_ANY.check(body, "/x", wire, generates=True) == "m"


def test_a_call_that_generates_nothing_needs_no_stream_usage() -> None:
    body = json.dumps({"model": "m", "stream": True}).encode()
    assert GRANT_ANY.check(body, "/x", Wire.OPENAI) == "m"


def test_no_ceiling_means_no_output_check() -> None:
    body = json.dumps({"model": "m", "max_tokens": 10**9}).encode()
    assert GRANT_ANY.check(body, "/x", Wire.ANTHROPIC, generates=True) == "m"
    # and a call that generates nothing (embeddings, model details) is never checked
    assert CEILING.check(b'{"model": "m"}', "/x", Wire.OPENAI) == "m"
