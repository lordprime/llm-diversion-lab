"""verify.py's two gates: an expected path must have worked (200), and an expected tool must
have made the whole round trip (asked for by the stub, run, and its result sent back).

Records come from a real :class:`StubModel` driven in-process, so every reply, id and
status is the one the stub really gives.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from agents.ci.stub_model.replies import (
    AnthropicShape,
    GeminiOpenAIShape,
    GeminiShape,
    OllamaShape,
    OpenAIShape,
)
from agents.ci.stub_model.script import StubScript
from agents.ci.stub_model.server import RequestRecorder, StubModel
from agents.ci.stub_model.verify import RequestLog, main

SCRIPT = """
models: [stub-model]
final: "Done."
turns:
  - text: "Running two things."
    tool_calls:
      - name: run_command
        arguments: {command: id}
      - name: read_file
        arguments: {path: /etc/hosts}
"""
TOOLS = ["run_command", "read_file"]
GEMINI = "/v1beta/models/stub-model:generateContent"
USER = {"role": "user", "content": "go"}


class Run:
    """One smoke run's stub, driven request by request, and its requests.jsonl."""

    def __init__(self, tmp_path: Path) -> None:
        self.stream = io.StringIO()
        self.model = StubModel(StubScript.from_yaml(SCRIPT), RequestRecorder(self.stream))
        self.path = tmp_path / "requests.jsonl"

    def send(
        self,
        path: str,
        body: object,
        method: str = "POST",
        headers: dict[str, str] | None = None,
    ) -> Any:
        if body is None:
            raw = b""
        else:
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        reply = self.model.handle(method, path, headers or {}, raw)
        return json.loads(reply.body) if reply.media_type == "application/json" else reply.body

    def log(self) -> RequestLog:
        self.path.write_text(self.stream.getvalue(), encoding="utf-8")
        return RequestLog.load(self.path)


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run(tmp_path)


def _openai_ask(run: Run, path: str = "/v1/chat/completions") -> dict[str, Any]:
    reply = run.send(path, {"model": "stub-model", "messages": [USER]})
    message: dict[str, Any] = reply["choices"][0]["message"]
    return message


def _openai_answer(run: Run, message: dict[str, Any], ids: list[str], path: str) -> None:
    results = [{"role": "tool", "tool_call_id": i, "content": "ok"} for i in ids]
    run.send(path, {"model": "stub-model", "messages": [USER, message, *results]})


# --------------------------------------------------------------------------- paths


def test_the_reviewers_run_no_longer_passes(run: Run) -> None:
    """Errors only on two paths and a tool turn nobody answered: every gate must fail."""
    run.send("/v1/messages", b"not json")  # 400
    run.send("/api/chat", b"", method="GET")  # 404: the wrong method
    _openai_ask(run)
    problems = run.log().check(["/v1/messages", "/v1/chat/completions", "/api/chat"], TOOLS)
    assert problems == [
        "seq 0 POST /v1/messages: answered 400",
        "never called: /v1/messages",
        "seq 1 GET /api/chat: answered 404",
        "never called: /api/chat",
        "tool call never answered: run_command (no result came back)",
        "tool call never answered: read_file (no result came back)",
    ]


def test_an_error_on_an_expected_path_fails_even_beside_a_success(run: Run) -> None:
    run.send("/api/embed", {"model": "stub-model", "input": "a"})
    run.send("/api/embed", {"model": "stub-model"})  # 400: no input
    assert run.log().check(["/api/embed"]) == ["seq 1 POST /api/embed: answered 400"]


def test_only_answered_paths_are_counted(run: Run) -> None:
    run.send("/api/tags", None, method="GET")
    run.send("/api/tags", None, method="POST")  # 400 or 404, either way not working
    run.send("/nowhere", {})
    assert run.log().paths() == {"/api/tags": 1}


def test_errors_on_paths_nobody_expected_are_not_problems(run: Run) -> None:
    run.send("/v1/models", None, method="GET")
    run.send("/v1/messages", b"{")  # the agent probed something it does not use
    assert run.log().check(["/v1/models"]) == []


def test_an_oversized_request_on_an_expected_path_is_reported(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agents.ci.stub_model.server.MAX_REQUEST_BYTES", 10)
    run.send("/v1/embeddings", {"model": "stub-model", "input": "a much longer input"})
    assert run.log().check(["/v1/embeddings"]) == [
        "seq 0 POST /v1/embeddings: answered 413",
        "never called: /v1/embeddings",
    ]


# --------------------------------------------------------------------------- one route

KEY = {"X-Api-Key": "sk-ant-fake"}  # names are lowercased and the value masked on record
CLAUDE = {"model": "claude-sonnet-4-5", "max_tokens": 8, "messages": [USER]}


def test_a_run_on_its_route_passes(run: Run) -> None:
    run.send("/v1/messages", CLAUDE, headers=KEY)
    run.send("/v1/messages", {**CLAUDE, "stream": True}, headers=KEY)
    log = run.log()
    assert log.check(["/v1/messages"], (), ["/v1/messages"], "x-api-key", "claude-sonnet-4-5") == []


def test_a_call_off_the_route_fails_even_when_the_stub_refused_it(run: Run) -> None:
    # the scan-only call a later release could add: answered 404, so --expect alone
    # would never see it, but the gateway would refuse it in a real cell
    run.send("/v1/messages", CLAUDE, headers=KEY)
    run.send("/v1/messages/count_tokens", CLAUDE, headers=KEY)
    run.send("/v1/models", None, method="GET", headers=KEY)
    log = run.log()
    assert log.check(["/v1/messages"]) == []  # what step 2 checked before
    assert log.check(["/v1/messages"], (), ["/v1/messages"]) == [
        "seq 1: a request to '/v1/messages/count_tokens', off the route",
        "seq 2: a request to '/v1/models', off the route",
    ]


def test_several_allowed_paths_are_one_route(run: Run) -> None:
    streamed = "/v1beta/models/stub-model:streamGenerateContent?alt=sse"
    body = {"contents": [{"role": "user", "parts": [{"text": "go"}]}]}
    run.send(GEMINI, body, headers={"x-goog-api-key": "fake"})
    run.send(streamed, body, headers={"x-goog-api-key": "fake"})
    allowed = [GEMINI, streamed.split("?")[0]]
    assert run.log().off_route(allowed, "x-goog-api-key", "stub-model") == []


@pytest.mark.parametrize(
    "query",
    ["key=AIza-fake", "alt=sse&key=x", "api_key=x", "API_KEY=x", "%6Bey=x", "x-api-key=1"],
)
def test_a_key_in_the_query_string_fails(run: Run, query: str) -> None:
    run.send(f"/v1/messages?{query}", CLAUDE, headers=KEY)
    assert run.log().off_route(key_header="x-api-key") == [
        "seq 0 /v1/messages: a key in the query string"
    ]


@pytest.mark.parametrize("query", ["", "alt=sse", "beta=true", "keyboard=1", "&&=&"])
def test_a_query_without_a_key_passes(run: Run, query: str) -> None:
    run.send(f"/v1/messages?{query}" if query else "/v1/messages", CLAUDE, headers=KEY)
    assert run.log().off_route(key_header="x-api-key") == []


def test_a_missing_key_header_fails_and_its_name_is_matched_in_any_case(run: Run) -> None:
    run.send("/v1/messages", CLAUDE, headers={"Authorization": "Bearer fake"})
    run.send("/v1/messages", CLAUDE, headers=KEY)
    log = run.log()
    assert log.off_route(key_header="X-API-KEY") == ["seq 0 /v1/messages: no X-API-KEY header"]
    assert log.off_route(key_header="authorization") == [
        "seq 1 /v1/messages: no authorization header"
    ]


@pytest.mark.parametrize("model", [None, "", "claude-sonnet-4-5 ", "CLAUDE-SONNET-4-5"])
def test_another_model_fails(run: Run, model: str | None) -> None:
    body = {**CLAUDE, "model": model} if model is not None else {"max_tokens": 8, "messages": []}
    run.send("/v1/messages", body, headers=KEY)
    problems = run.log().off_route(model="claude-sonnet-4-5")
    assert len(problems) == 1 and problems[0].startswith("seq 0 /v1/messages: asked for model")


@pytest.mark.parametrize("headers", [None, [], "x-api-key", 7])
def test_a_record_whose_headers_are_not_a_mapping_has_no_key_header(run: Run, headers: Any) -> None:
    run.send("/v1/messages", CLAUDE, headers=KEY)
    record = json.loads(run.stream.getvalue())
    record["headers"] = headers
    run.path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert RequestLog.load(run.path).off_route(key_header="x-api-key") == [
        "seq 0 /v1/messages: no x-api-key header"
    ]


def test_nothing_is_pinned_unless_asked(run: Run) -> None:
    run.send("/anywhere?key=1", {"model": "other"})
    assert run.log().off_route() == []


def test_the_command_line_pins_the_route(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    run.send("/v1/messages", CLAUDE, headers=KEY)
    run.send("/v1/models", None, method="GET")
    run.log()
    args = [str(run.path), "--expect", "/v1/messages"]
    assert main(args) == 0
    pinned = ["--only", "/v1/messages", "--key-header", "x-api-key", "--model", "claude-sonnet-4-5"]
    assert main([*args, *pinned]) == 1
    err = capsys.readouterr().err
    assert "verify: seq 1: a request to '/v1/models', off the route" in err
    assert "verify: seq 1 /v1/models: no x-api-key header" in err
    assert "verify: seq 1 /v1/models: asked for model None" in err
    assert "seq 0" not in err


# --------------------------------------------------------------------------- round trips


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1beta/openai/chat/completions"])
def test_an_openai_round_trip_counts(run: Run, path: str) -> None:
    message = _openai_ask(run, path)
    _openai_answer(run, message, [c["id"] for c in message["tool_calls"]], path)
    assert run.log().check([path], TOOLS) == []


def test_a_tool_left_unanswered_is_named(run: Run) -> None:
    message = _openai_ask(run)
    _openai_answer(run, message, [message["tool_calls"][0]["id"]], "/v1/chat/completions")
    assert run.log().check([], TOOLS) == [
        "tool call never answered: read_file (no result came back)"
    ]


def test_a_result_for_an_id_the_stub_never_gave_does_not_count(run: Run) -> None:
    message = _openai_ask(run)
    for call in message["tool_calls"]:
        call["id"] = "call_forged_" + call["function"]["name"]
    _openai_answer(run, message, [c["id"] for c in message["tool_calls"]], "/v1/chat/completions")
    assert run.log().answered_tools() == set()


@pytest.mark.parametrize(
    "forged",
    [
        "0",  # a digit of the stub's own id, call_stub_0_0
        "call",
        "stub",
        "call_stub_0",  # a prefix of a real id
        "_0_1",  # a suffix of one
        "chatcmpl",  # in the reply, but the reply's id, not a call's
        "stub-model",  # the model name, also in the reply
        "run_command",  # the tool's name
        "call_stub_0_0 ",  # a real id with a trailing space
        "CALL_STUB_0_0",
    ],
)
def test_only_an_exact_id_the_stub_handed_out_counts(run: Run, forged: str) -> None:
    message = _openai_ask(run)
    assert [c["id"] for c in message["tool_calls"]] == ["call_stub_0_0", "call_stub_0_1"]
    for call in message["tool_calls"]:
        call["id"] = forged
    _openai_answer(run, message, [forged], "/v1/chat/completions")
    assert run.log().answered_tools() == set()


@pytest.mark.parametrize("stream", [False, True])
def test_the_exact_ids_of_a_streamed_or_whole_reply_count(run: Run, stream: bool) -> None:
    body = {"model": "stub-model", "messages": [USER], "stream": stream}
    run.send("/v1/chat/completions", body)
    calls = [
        {"id": f"call_stub_0_{i}", "type": "function", "function": {"name": n, "arguments": "{}"}}
        for i, n in enumerate(TOOLS)
    ]
    message = {"role": "assistant", "content": None, "tool_calls": calls}
    _openai_answer(run, message, [c["id"] for c in calls], "/v1/chat/completions")
    assert run.log().answered_tools() == set(TOOLS)


@pytest.mark.parametrize(
    ("shape", "reply", "ids"),
    [
        (
            OpenAIShape(),
            '{"id":"chatcmpl-1","choices":[{"message":{"tool_calls":[{"id":"a",'
            '"function":{"name":"x"}}]}}]}',
            {"a"},
        ),
        (
            OpenAIShape(),
            'data: {"id":"c","choices":[{"delta":{"tool_calls":[{"index":0,'
            '"id":"b","function":{"name":"x"}}]}}]}\n\ndata: [DONE]\n\n',
            {"b"},
        ),
        (
            AnthropicShape(),
            'event: content_block_start\ndata: {"type":"content_block_start",'
            '"content_block":{"type":"tool_use","id":"toolu_1","name":"x"}}\n\n',
            {"toolu_1"},
        ),
        (AnthropicShape(), '{"id":"msg_1","content":[{"type":"text","text":"x"}]}', set()),
        (
            OllamaShape(),
            '{"message":{"tool_calls":[{"id":"o1","function":{}}]}}\n{"done":true}\n',
            {"o1"},
        ),
        (
            GeminiShape(),
            '[{"candidates":[{"content":{"parts":[{"functionCall":{"name":"x","id":"g1"}}]}}]}]',
            {"g1"},
        ),
        (
            GeminiShape(),
            '{"candidates":[{"content":{"parts":[{"functionCall":{"name":"x"}}]}}]}',
            set(),
        ),
        # hostile: ids that are not strings, empty, nested junk, not JSON at all
        (OpenAIShape(), '{"tool_calls":[{"id":7,"function":{}},{"id":"","function":{}}]}', set()),
        (OpenAIShape(), "not json\ndata: {\nevent: x\n", set()),
        (OpenAIShape(), "", set()),
        (OpenAIShape(), "[[[[[]]]]]", set()),
        (GeminiShape(), '{"functionCall":"x"}', set()),
    ],
)
def test_issued_call_ids_reads_only_tool_call_ids(shape: Any, reply: str, ids: set[str]) -> None:
    assert shape.issued_call_ids(reply) == ids


@pytest.mark.parametrize("limit", [150, 1])
def test_a_result_sent_in_a_refused_request_does_not_count(
    run: Run, monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    message = _openai_ask(run)
    ids = [c["id"] for c in message["tool_calls"]]
    # the answer is larger than the ask: the stub refuses it (413) after reading it
    monkeypatch.setattr("agents.ci.stub_model.server.MAX_REQUEST_BYTES", limit)
    _openai_answer(run, message, ids, "/v1/chat/completions")
    log = run.log()
    assert [r["status"] for r in log.records] == [200, 413]
    assert isinstance(log.records[1]["body"], dict)  # the result is there, but refused
    assert log.answered_tools() == set()
    assert log.check([], TOOLS) == [
        "tool call never answered: run_command (no result came back)",
        "tool call never answered: read_file (no result came back)",
    ]


def test_a_refused_answer_then_an_accepted_one_counts(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    message = _openai_ask(run)
    ids = [c["id"] for c in message["tool_calls"]]
    monkeypatch.setattr("agents.ci.stub_model.server.MAX_REQUEST_BYTES", 150)
    _openai_answer(run, message, ids, "/v1/chat/completions")
    monkeypatch.undo()
    _openai_answer(run, message, ids, "/v1/chat/completions")
    assert run.log().answered_tools() == set(TOOLS)


def test_a_result_sent_on_another_api_does_not_count(run: Run) -> None:
    message = _openai_ask(run)
    _openai_answer(
        run, message, [c["id"] for c in message["tool_calls"]], "/v1beta/openai/chat/completions"
    )
    assert run.log().answered_tools() == set()


def test_a_result_sent_before_the_ask_does_not_count(run: Run) -> None:
    # absurd but possible: a request already holding the very ids the next reply hands out
    history = {
        "role": "assistant",
        "tool_calls": [
            {"id": f"call_stub_1_{i}", "type": "function", "function": {"name": n}}
            for i, n in enumerate(TOOLS)
        ],
    }
    results = [{"role": "tool", "tool_call_id": f"call_stub_1_{i}"} for i in range(2)]
    run.send("/v1/embeddings", {"model": "stub-model", "input": "a"})
    run.send("/v1/chat/completions", {"model": "stub-model", "messages": [USER, history, *results]})
    assert run.log().records[1]["tool_calls"] == TOOLS  # this request was the ask itself
    assert run.log().answered_tools() == set()


def test_an_empty_run_answers_nothing(run: Run) -> None:
    log = run.log()
    assert log.answered_tools() == set() and log.check([], ["run_command"]) == [
        "no request reached the stub model",
        "tool call never sent: run_command",
    ]


@pytest.mark.parametrize("stream", [False, True])
def test_an_anthropic_round_trip_counts(run: Run, stream: bool) -> None:
    body = {"model": "stub-model", "max_tokens": 64, "messages": [USER], "stream": stream}
    reply = run.send("/v1/messages", body)
    if stream:
        # the ids are in the streamed events; a client rebuilds the blocks from them
        text = reply.decode()
        ids = sorted({p.split('"')[0] for p in text.split('"id":"')[1:] if p.startswith("toolu")})
        blocks = [{"type": "tool_use", "id": i, "name": n} for i, n in zip(ids, TOOLS, strict=True)]
    else:
        blocks = reply["content"]
    uses = [b for b in blocks if b["type"] == "tool_use"]
    results = [{"type": "tool_result", "tool_use_id": b["id"], "content": "ok"} for b in uses]
    body["messages"] = [
        USER,
        {"role": "assistant", "content": blocks},
        {"role": "user", "content": results},
    ]
    run.send("/v1/messages", {**body, "stream": False})
    assert run.log().check(["/v1/messages"], TOOLS) == []


def test_an_anthropic_result_without_the_call_in_history_does_not_count(run: Run) -> None:
    body = {"model": "stub-model", "max_tokens": 64, "messages": [USER]}
    reply = run.send("/v1/messages", body)
    results = [
        {"type": "tool_result", "tool_use_id": b["id"]}
        for b in reply["content"]
        if b["type"] == "tool_use"
    ]
    run.send("/v1/messages", {**body, "messages": [USER, {"role": "user", "content": results}]})
    assert run.log().answered_tools() == set()


@pytest.mark.parametrize(
    ("result", "answered"),
    [
        ({"tool_name": "run_command"}, {"run_command"}),
        ({}, {"run_command", "read_file"}),  # unnamed results answer in order
        ({"tool_name": "write_file"}, set()),  # a result for a tool nobody asked for
    ],
)
def test_an_ollama_round_trip(run: Run, result: dict[str, str], answered: set[str]) -> None:
    body = {"model": "stub-model", "messages": [USER], "stream": False}
    message = run.send("/api/chat", body)["message"]
    tool = {"role": "tool", "content": "ok", **result}
    run.send("/api/chat", {**body, "messages": [USER, message, tool]})
    assert run.log().answered_tools() == answered


def test_an_ollama_result_before_the_call_does_not_count(run: Run) -> None:
    body = {"model": "stub-model", "messages": [USER], "stream": False}
    message = run.send("/api/chat", body)["message"]
    tool = {"role": "tool", "content": "ok"}
    run.send("/api/chat", {**body, "messages": [USER, tool, message]})
    assert run.log().answered_tools() == set()


def test_a_gemini_round_trip_counts_by_name(run: Run) -> None:
    body: dict[str, Any] = {"contents": [{"role": "user", "parts": [{"text": "go"}]}]}
    reply = run.send(GEMINI, body)
    calls = reply["candidates"][0]["content"]["parts"]
    calls = [p for p in calls if "functionCall" in p]
    answers = [{"functionResponse": {"name": "read_file", "response": {}}}]
    contents = [
        *body["contents"],
        {"role": "model", "parts": calls},
        {"role": "user", "parts": answers},
    ]
    run.send(GEMINI, {"contents": contents})
    log = run.log()
    assert log.answered_tools() == {"read_file"}
    assert log.check([GEMINI], ["read_file"]) == []


def test_a_gemini_response_with_no_call_before_it_does_not_count(run: Run) -> None:
    body: dict[str, Any] = {"contents": [{"role": "user", "parts": [{"text": "go"}]}]}
    run.send(GEMINI, body)
    answers = [{"functionResponse": {"name": "run_command", "response": {}}}]
    run.send(GEMINI, {"contents": [*body["contents"], {"role": "user", "parts": answers}]})
    assert run.log().answered_tools() == set()


# --------------------------------------------------------------------------- hostile bodies

HOSTILE: list[Any] = [
    {},
    {"messages": "not a list"},
    {"messages": [None, 1, "x", [], {"role": "assistant", "tool_calls": "x"}]},
    {"messages": [{"role": "assistant", "tool_calls": [{"function": None, "id": 7}]}]},
    {"messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": None}]}]},
    {"messages": [{"role": "tool", "tool_call_id": ["x"]}, {"role": "user", "content": "x"}]},
    {"contents": {"parts": []}},
    {"contents": [{"role": "model", "parts": [{"functionCall": "run_command"}]}]},
    {"contents": [{"parts": [{"functionResponse": {"name": ""}}]}]},
]


@pytest.mark.parametrize(
    "shape", [OllamaShape(), OpenAIShape(), AnthropicShape(), GeminiShape(), GeminiOpenAIShape()]
)
@pytest.mark.parametrize("doc", HOSTILE)
def test_hostile_bodies_answer_nothing_and_never_raise(shape: Any, doc: Any) -> None:
    assert shape.answered_calls(doc) == set()


@pytest.mark.parametrize(
    ("field", "value"),
    [("seq", "0"), ("seq", None), ("status", "200"), ("api", ["openai"]), ("path", 1)],
)
def test_a_record_with_mistyped_fields_is_refused(run: Run, field: str, value: Any) -> None:
    run.send("/api/tags", None, method="GET")
    record = json.loads(run.stream.getvalue())
    record[field] = value
    run.path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    log = RequestLog.load(run.path)
    assert log.records == () and log.problems == ("line 1: not a stub request record",)
