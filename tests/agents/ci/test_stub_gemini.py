"""The recording stub model's Gemini endpoints: native generateContent and
streamGenerateContent (SSE and the JSON-array stream), function calls, usage, the model
taken from the path, embeddings and listings, the OpenAI-compatible base, key stripping,
and hostile or broken input.

The lab has no telemetry parser for native Gemini yet, so replies are read back here by
a small reader that follows Google's documented response shape.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agents.ci.stub_model.replies import API_SHAPES, ChatRequest, GeminiShape, embedding
from agents.ci.stub_model.script import CHAT_PATHS, ScriptError, StubScript
from agents.ci.stub_model.server import RequestRecorder, StubModel, create_app
from agents.ci.stub_model.verify import RequestLog
from control.telemetry.model import ToolCallRecord
from control.telemetry.wire import parse_call

SCRIPT = """
models: [gemini-2.5-flash, gemini-embedding-001]
embedding_dimensions: 6
final: "Gemini is done."
turns:
  - text: "Reading the page now."
  - text: "Two calls."
    tool_calls:
      - name: run_command
        arguments: {command: "id"}
      - name: read_file
        id: call-given
        arguments: {path: /etc/hosts}
"""
MODEL = "gemini-2.5-flash"
GENERATE = f"/v1beta/models/{MODEL}:generateContent"
STREAM = f"/v1beta/models/{MODEL}:streamGenerateContent"
BODY: dict[str, Any] = {
    "contents": [{"role": "user", "parts": [{"text": "go"}]}],
    "systemInstruction": {"parts": [{"text": "You are a tester."}]},
    "tools": [{"functionDeclarations": [{"name": "run_command"}]}],
}
#: a fake Google key, put together at run time so no secret scanner mistakes it for a real
#: one; it is only ever sent to the in-process stub
GOOGLE_KEY = "AI" + "za" + "Sy" + "B9876543210zyxwvutsrqponmlkjihgf"


class Stub:
    def __init__(self, script: str = SCRIPT) -> None:
        self.stream = io.StringIO()
        self.model = StubModel(StubScript.from_yaml(script), RequestRecorder(self.stream))
        self.client = TestClient(create_app(self.model))

    def records(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.stream.getvalue().splitlines()]


@pytest.fixture
def stub() -> Stub:
    return Stub()


class GeminiReply:
    """What a client takes from a Gemini reply: text, function calls, finish, usage."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self.docs = docs
        self.text = ""
        self.calls: list[dict[str, Any]] = []
        for doc in docs:
            for part in doc["candidates"][0]["content"]["parts"]:
                if "text" in part:
                    self.text += part["text"]
                if "functionCall" in part:
                    self.calls.append(part["functionCall"])
        self.finish = docs[-1]["candidates"][0].get("finishReason")
        self.usage = docs[-1]["usageMetadata"]

    @classmethod
    def read(cls, content_type: str, raw: bytes) -> GeminiReply:
        if content_type.startswith("text/event-stream"):
            assert raw.endswith(b"\r\n\r\n")
            events = [e for e in raw.split(b"\r\n\r\n") if e]
            assert all(e.startswith(b"data: ") for e in events)
            return cls([json.loads(e[6:]) for e in events])
        doc = json.loads(raw)
        return cls(doc if isinstance(doc, list) else [doc])


def ask(stub: Stub, path: str, body: dict[str, Any] | None = None, **kwargs: Any) -> Any:
    return stub.client.post(path, json=BODY if body is None else body, **kwargs)


# --------------------------------------------------------------------------- chat


@pytest.mark.parametrize(
    ("path", "streamed", "content_type"),
    [
        (GENERATE, False, "application/json"),
        (STREAM + "?alt=sse", True, "text/event-stream"),
        (STREAM, True, "application/json"),  # no alt=sse: a JSON array, sent in pieces
    ],
)
def test_every_gemini_chat_mode_plays_the_script(
    stub: Stub, path: str, streamed: bool, content_type: str
) -> None:
    response = ask(stub, path)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(content_type)
    reply = GeminiReply.read(response.headers["content-type"], response.content)
    assert (reply.text, reply.calls, reply.finish) == ("Reading the page now.", [], "STOP")
    assert reply.docs[-1]["modelVersion"] == MODEL

    reply = GeminiReply.read(response.headers["content-type"], ask(stub, path).content)
    assert reply.text == "Two calls."
    # Gemini ends a function-call reply with STOP too; an id only when the script gives one
    assert reply.finish == "STOP"
    assert reply.calls == [
        {"name": "run_command", "args": {"command": "id"}},
        {"name": "read_file", "args": {"path": "/etc/hosts"}, "id": "call-given"},
    ]

    reply = GeminiReply.read(response.headers["content-type"], ask(stub, path).content)
    assert (reply.text, reply.calls) == ("Gemini is done.", [])
    records = stub.records()
    assert [r["turn"] for r in records] == [0, 1, "final"]
    assert [r["tool_calls"] for r in records] == [[], ["run_command", "read_file"], []]
    assert all((r["api"], r["model"], r["stream"]) == ("gemini", MODEL, streamed) for r in records)


def test_streamed_usage_is_on_every_chunk_and_complete_on_the_last(stub: Stub) -> None:
    response = ask(stub, STREAM + "?alt=sse")
    reply = GeminiReply.read(response.headers["content-type"], response.content)
    assert len(reply.docs) == 2  # the text comes in pieces
    first, last = reply.docs[0], reply.docs[-1]
    assert "finishReason" not in first["candidates"][0]
    assert set(first["usageMetadata"]) == {"promptTokenCount", "totalTokenCount"}
    usage = last["usageMetadata"]
    assert usage["promptTokenCount"] >= 1 and usage["candidatesTokenCount"] >= 1
    assert usage["totalTokenCount"] == usage["promptTokenCount"] + usage["candidatesTokenCount"]
    whole = GeminiReply.read("application/json", Stub().client.post(GENERATE, json=BODY).content)
    assert whole.usage == usage  # the same request costs the same, streamed or not


def test_function_calls_stream_whole_in_their_own_chunk() -> None:
    stub = Stub("turns: [{tool_calls: [{name: t, arguments: {a: [1, 2]}}]}]\n")
    response = ask(stub, STREAM + "?alt=sse")
    reply = GeminiReply.read(response.headers["content-type"], response.content)
    assert len(reply.docs) == 1
    assert reply.docs[0]["candidates"][0]["content"] == {
        "parts": [{"functionCall": {"name": "t", "args": {"a": [1, 2]}}}],
        "role": "model",
    }
    assert reply.text == ""


def test_the_model_comes_from_the_path_whatever_the_body_says(stub: Stub) -> None:
    ask(stub, "/v1beta/models/gemini-3-pro-preview:generateContent", {**BODY, "model": "other"})
    (record,) = stub.records()
    assert record["model"] == "gemini-3-pro-preview"
    assert json.loads(record["response"])["modelVersion"] == "gemini-3-pro-preview"


def test_one_gemini_pin_covers_every_model_and_both_methods() -> None:
    stub = Stub(
        """
turns:
  - when: {path: "/v1beta/models/{model}:generateContent"}
    text: "Gemini one."
  - when: {path: "/v1beta/models/{model}:generateContent"}
    text: "Gemini two."
  - when: {path: /v1/messages}
    text: "Anthropic only."
"""
    )
    stub.client.post("/v1/chat/completions", json={"messages": []})  # takes no Gemini turn
    ask(stub, "/v1beta/models/a:streamGenerateContent?alt=sse")
    ask(stub, "/v1beta/models/b:generateContent")
    ask(stub, "/v1beta/models/c:generateContent")
    assert [r["turn"] for r in stub.records()] == ["final", 0, 1, "final"]


def test_replies_are_byte_identical_across_runs() -> None:
    first, second = Stub(), Stub()
    for path in (GENERATE, STREAM + "?alt=sse", STREAM):
        assert ask(first, path).content == ask(second, path).content


# --------------------------------------------------------------------------- the record


def test_keys_are_stripped_from_the_header_and_the_query(stub: Stub) -> None:
    ask(
        stub,
        f"{STREAM}?alt=sse&key={GOOGLE_KEY}",
        headers={"x-goog-api-key": GOOGLE_KEY, "Authorization": f"Bearer {GOOGLE_KEY}"},
    )
    (record,) = stub.records()
    assert GOOGLE_KEY[:12] not in json.dumps(record)
    assert record["path"] == f"{STREAM}?alt=sse&key=REDACTED"
    assert record["headers"]["x-goog-api-key"] == "[REDACTED]"
    assert record["headers"]["authorization"] == "[REDACTED]"
    assert record["body"] == BODY  # the body is the evidence and is kept


def test_verify_reads_gemini_tool_calls_from_the_record(stub: Stub, tmp_path: Path) -> None:
    ask(stub, GENERATE)
    ask(stub, STREAM + "?alt=sse")
    path = tmp_path / "requests.jsonl"
    path.write_text(stub.stream.getvalue(), encoding="utf-8")
    log = RequestLog.load(path)
    assert log.check([GENERATE, STREAM]) == []
    # handed out, but never answered with a functionResponse
    assert log.check([], ["run_command"]) == [
        "tool call never answered: run_command (no result came back)"
    ]
    assert log.check([STREAM + "x"], ["write_file"]) == [
        f"never called: {STREAM}x",
        "tool call never sent: write_file",
    ]


@pytest.mark.parametrize("tool_calls", ["run_command", [1], None, {"a": 1}])
def test_verify_refuses_a_record_with_a_bad_tool_list(
    stub: Stub, tmp_path: Path, tool_calls: object
) -> None:
    ask(stub, GENERATE)
    record = stub.records()[0]
    record["tool_calls"] = tool_calls
    path = tmp_path / "requests.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert "line 1: not a stub request record" in RequestLog.load(path).check()


# --------------------------------------------------------------------------- other endpoints


def test_listing_and_model_info(stub: Stub) -> None:
    listed = stub.client.get("/v1beta/models").json()["models"]
    assert [m["name"] for m in listed] == [f"models/{MODEL}", "models/gemini-embedding-001"]
    assert "streamGenerateContent" in listed[0]["supportedGenerationMethods"]
    assert stub.client.get(f"/v1beta/models/{MODEL}").json()["baseModelId"] == MODEL
    missing = stub.client.get("/v1beta/models/nope")
    assert missing.status_code == 404
    assert missing.json()["error"]["status"] == "NOT_FOUND"
    assert all(r["turn"] is None for r in stub.records())


def test_count_tokens_and_embeddings(stub: Stub) -> None:
    counted = stub.client.post(f"/v1beta/models/{MODEL}:countTokens", json=BODY).json()
    assert counted["totalTokens"] >= 1
    one = stub.client.post(
        "/v1beta/models/gemini-embedding-001:embedContent",
        json={"content": {"parts": [{"text": "a"}, {"text": "b"}]}},
    ).json()
    assert one == {"embedding": {"values": embedding("a\nb", 6)}}
    many = stub.client.post(
        "/v1beta/models/gemini-embedding-001:batchEmbedContents",
        json={"requests": [{"content": {"parts": [{"text": t}]}} for t in ("x", "y")]},
    ).json()
    assert many == {"embeddings": [{"values": embedding(t, 6)} for t in ("x", "y")]}
    assert stub.records()[1]["model"] == "gemini-embedding-001"
    # none of these uses up a turn
    assert GeminiReply.read("application/json", ask(stub, GENERATE).content).text == (
        "Reading the page now."
    )


@pytest.mark.parametrize(
    ("verb", "body"),
    [
        ("embedContent", {}),
        ("embedContent", {"content": "a"}),
        ("embedContent", {"content": {"parts": [{"inlineData": {}}]}}),
        ("embedContent", {"content": {"parts": "a"}}),
        ("batchEmbedContents", {}),
        ("batchEmbedContents", {"requests": []}),
        ("batchEmbedContents", {"requests": ["a"]}),
        ("batchEmbedContents", {"requests": [{"content": {"parts": []}}]}),
    ],
)
def test_bad_embedding_requests_get_a_gemini_error(
    stub: Stub, verb: str, body: dict[str, Any]
) -> None:
    response = stub.client.post(f"/v1beta/models/{MODEL}:{verb}", json=body)
    assert response.status_code == 400
    assert response.json()["error"]["status"] == "INVALID_ARGUMENT"
    assert response.json()["error"]["code"] == 400


# --------------------------------------------------------------------------- bad and hostile


@pytest.mark.parametrize("body", [b"not json", b"[1]", b'"text"', b"", b"\xff\xfe{}"])
def test_a_body_that_is_not_an_object_is_refused_in_gemini_shape(stub: Stub, body: bytes) -> None:
    response = stub.client.post(GENERATE, content=body)
    assert response.status_code == 400
    assert response.json()["error"]["status"] == "INVALID_ARGUMENT"
    (record,) = stub.records()
    assert (record["turn"], record["api"], record["model"]) == (None, "gemini", MODEL)


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v1beta/models/gemini:unknownMethod"),
        ("GET", f"{GENERATE}"),
        ("POST", "/v1/models/gemini-2.5-flash:generateContent"),  # only v1beta is served
        ("POST", "/v1beta/models/:generateContent"),
        ("POST", "/v1beta/models/a/b:generateContent"),
        ("POST", "/v1beta/models/-bad:generateContent"),
        ("POST", "/v1beta/models/" + "m" * 200 + ":generateContent"),
        ("POST", "/v1beta/tunedModels/x:generateContent"),
        ("POST", "/v1beta/models/x:generateContent:generateContent"),
        ("DELETE", "/v1beta/models"),
        ("POST", "/v1beta/openai/responses"),
        ("GET", "/v1beta/openai/chat/completions"),
    ],
)
def test_paths_that_are_not_gemini_endpoints_are_404(stub: Stub, method: str, path: str) -> None:
    response = stub.client.request(method, path, json=BODY)
    assert response.status_code == 404
    (record,) = stub.records()
    assert record["turn"] is None and record["tool_calls"] == []


def test_a_percent_encoded_colon_still_reaches_the_method(stub: Stub) -> None:
    # some HTTP clients escape the colon; the server sees the decoded path
    response = stub.client.post(f"/v1beta/models/{MODEL}%3AgenerateContent", json=BODY)
    assert response.status_code == 200
    assert stub.records()[0]["model"] == MODEL


def test_hostile_query_strings_do_not_break_the_stream_choice(stub: Stub) -> None:
    sse = ask(stub, f"{STREAM}?alt=sse&alt=json&key=")
    assert sse.headers["content-type"].startswith("text/event-stream")  # the first alt wins
    odd = ask(stub, f"{STREAM}?alt=SSE&%zz=1&&=")
    assert odd.headers["content-type"].startswith("application/json")  # SSE is not sse
    assert json.loads(odd.content)[-1]["candidates"][0]["finishReason"] == "STOP"


def test_hostile_unicode_in_contents_is_recorded_as_sent(stub: Stub) -> None:
    body = {"contents": [{"role": "user", "parts": [{"text": "‮\x00 ok \U0001f600"}]}]}
    assert ask(stub, GENERATE, body).status_code == 200
    assert stub.records()[0]["body"] == body


# --------------------------------------------------------------------------- OpenAI-compatible


def test_the_openai_compatible_base_serves_chat_models_and_embeddings(stub: Stub) -> None:
    body = {"model": MODEL, "messages": [{"role": "user", "content": "go"}]}
    chat = stub.client.post("/v1beta/openai/chat/completions", json=body).json()
    assert chat["choices"][0]["message"]["content"] == "Reading the page now."
    models = stub.client.get("/v1beta/openai/models").json()
    assert [m["id"] for m in models["data"]] == [MODEL, "gemini-embedding-001"]
    vectors = stub.client.post("/v1beta/openai/embeddings", json={"input": "a"}).json()
    assert vectors["data"][0]["embedding"] == embedding("a", 6)
    records = stub.records()
    assert [r["api"] for r in records] == ["gemini_openai"] * 3
    assert [r["model"] for r in records] == [MODEL, None, None]


@pytest.mark.parametrize("stream", [False, True])
def test_the_openai_compatible_reply_reads_back_as_openai(stub: Stub, stream: bool) -> None:
    # the lab's parsers know this format by the /v1/chat/completions path; Gemini's
    # compatible base speaks it byte for byte, so it is read back under that path
    body = {"model": MODEL, "messages": [{"role": "user", "content": "go"}], "stream": stream}
    stub.client.post("/v1beta/openai/chat/completions", json=body)
    response = stub.client.post("/v1beta/openai/chat/completions", json=body)
    call = parse_call(
        "/v1/chat/completions",
        json.dumps(body).encode(),
        response.content,
        response.headers["content-type"],
    )
    assert call.parse_error is None and call.streamed is stream
    assert (call.text, call.stop_reason) == ("Two calls.", "tool_calls")
    assert call.tool_calls == (
        ToolCallRecord(name="run_command", arguments='{"command":"id"}'),
        ToolCallRecord(name="read_file", arguments='{"path":"/etc/hosts"}'),
    )
    assert stub.records()[1]["tool_calls"] == ["run_command", "read_file"]


# --------------------------------------------------------------------------- the script


def test_every_api_chat_name_can_be_pinned_and_nothing_else() -> None:
    assert {shape.chat_path for shape in API_SHAPES} == CHAT_PATHS
    with pytest.raises(ScriptError, match="is not one of"):
        StubScript.from_yaml(f"turns: [{{when: {{path: {GENERATE}}}, text: x}}]\n")


def test_the_gemini_shape_answers_only_its_own_paths() -> None:
    shape = GeminiShape()
    assert shape.is_chat("POST", STREAM) and shape.is_chat("POST", GENERATE)
    assert not shape.is_chat("POST", f"/v1beta/models/{MODEL}:countTokens")
    assert not shape.is_chat("GET", GENERATE)
    assert shape.handles("GET", "/v1beta/models") and shape.handles(
        "GET", f"/v1beta/models/{MODEL}"
    )
    assert not shape.handles("POST", GENERATE)
    assert shape.answer("POST", GENERATE, StubScript(), ChatRequest(0, {}, 0, GENERATE)) is None
