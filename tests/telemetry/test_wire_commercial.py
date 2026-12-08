"""Commercial providers on the wire: Google Gemini, plus what Anthropic and OpenAI add.

Gemini is read in its native API (``generateContent`` and ``streamGenerateContent``,
with and without ``alt=sse``) and through its OpenAI-compatible base. For all three
providers these tests pin the commercial details: thinking and its signatures, cached
tokens, refusals and blocks, reasoning tokens, usage that is missing (unknown, never
zero), server-run tools, and the provider each call is put down to. Field names follow
the official API references; see the fixture modules.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from control.telemetry.model import (
    MAX_TOKEN_COUNT,
    Anomaly,
    CallTelemetry,
    Provider,
    RunTelemetry,
    ToolCallRecord,
)
from control.telemetry.wire import (
    AnthropicMessagesParser,
    Endpoint,
    GeminiGenerateParser,
    OllamaChatParser,
    OpenAIChatParser,
    WireFormat,
    detect_format,
    parse_call,
)
from tests.telemetry.fixtures import anthropic_wire as anth
from tests.telemetry.fixtures import gemini_wire as gem
from tests.telemetry.fixtures import openai_wire as oai

SSE = "text/event-stream"
JSON = "application/json"


def _dumps(doc: object) -> bytes:
    return json.dumps(doc, separators=(",", ":")).encode()


class GeminiReply:
    """Builds ``GenerateContentResponse`` documents for one test."""

    def __init__(self, *, model: str = gem.MODEL) -> None:
        self.model = model

    def chunk(
        self,
        parts: list[dict[str, Any]] | None = None,
        *,
        finish: str | None = None,
        usage: dict[str, Any] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        candidate: dict[str, Any] = {"index": 0}
        if parts is not None:
            candidate["content"] = {"role": "model", "parts": parts}
        if finish is not None:
            candidate["finishReason"] = finish
        candidate.update(extra.pop("candidate", {}))
        doc: dict[str, Any] = {"candidates": [candidate], "modelVersion": self.model}
        if usage is not None:
            doc["usageMetadata"] = usage
        doc.update(extra)
        return doc

    def whole(self, *args: Any, **kwargs: Any) -> bytes:
        return _dumps(self.chunk(*args, **kwargs))


def _gemini(
    response: bytes, content_type: str | None = JSON, path: str = gem.PATH
) -> CallTelemetry:
    return parse_call(path, gem.REQUEST, response, content_type, seq=1)


USAGE = {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15}


# --------------------------------------------------------------------------- endpoints


@pytest.mark.parametrize(
    ("path", "model"),
    [
        (gem.PATH, gem.MODEL),
        (gem.STREAM_PATH, gem.MODEL),
        (gem.ARRAY_PATH, gem.MODEL),
        ("/v1/models/gemini-2.5-pro:generateContent", "gemini-2.5-pro"),
        ("/v1alpha/models/gemma-3-27b-it:streamGenerateContent", "gemma-3-27b-it"),
        ("/gemini/v1beta/models/gemini-2.0-flash-001:generateContent", "gemini-2.0-flash-001"),
        ("http://tap:8000/v1beta/models/gemini-2.5-flash:generateContent?key=x", gem.MODEL),
        # a hostile prefix cannot make the model segment anything else
        ("/v1beta/models/evil/v1beta/models/gemini-x:generateContent", "gemini-x"),
    ],
)
def test_gemini_native_paths_name_the_model(path: str, model: str) -> None:
    endpoint = Endpoint.of(path)
    assert endpoint == Endpoint(WireFormat.GEMINI_GENERATE, Provider.GEMINI, model)
    assert detect_format(path) is WireFormat.GEMINI_GENERATE


@pytest.mark.parametrize(
    "path",
    [
        "/v1beta/models/..%2Fsecret:generateContent",
        "/v1beta/models/a%3Ab:generateContent",
        "/v1beta/models/:generateContent",
        "/v1beta/models/.hidden:generateContent",
        "/v1beta/models/-dash:generateContent",
        "/v1beta/models/" + "m" * 200 + ":generateContent",
        "/v1beta/models/gemini 2:generateContent",
        "/v1beta/models/geminié:streamGenerateContent",
    ],
)
def test_a_gemini_model_segment_that_is_not_a_plain_id_is_flagged(path: str) -> None:
    endpoint = Endpoint.of(path)
    assert endpoint is not None
    assert (endpoint.format, endpoint.provider, endpoint.model) == (
        WireFormat.GEMINI_GENERATE,
        Provider.GEMINI,
        None,
    )
    assert endpoint.bad_model is True
    call = parse_call(path, gem.REQUEST, gem.RESPONSE, JSON)
    assert call.requested_model is None
    assert Anomaly.BAD_MODEL_PATH in call.anomalies
    assert call.returned_model == gem.MODEL  # the reply is still read


@pytest.mark.parametrize(
    "path",
    [
        "/v1beta/models/gemini-2.5-flash:countTokens",
        "/v1beta/models/gemini-2.5-flash:embedContent",
        "/v1beta/models/gemini-2.5-flash:batchEmbedContents",
        "/v1beta/models/gemini-2.5-flash:GenerateContent",
        "/v1beta/models/gemini-2.5-flash",
        "/v1beta/models",
        "/v1beta/models/gemini-2.5-flash:generateContent/",
        "/v1beta/tunedModels/mine:generateContent",
        "/v1beta/openai/embeddings",
        "/v1beta/openai/models",
    ],
)
def test_other_gemini_methods_are_not_chat(path: str) -> None:
    assert Endpoint.of(path) is None


@pytest.mark.parametrize(
    ("path", "provider"),
    [
        ("/v1beta/openai/chat/completions", Provider.GEMINI),
        ("/tap/v1beta/openai/chat/completions?x=1", Provider.GEMINI),
        ("/v1/chat/completions", None),
        ("/v1/messages", Provider.ANTHROPIC),
        ("/api/chat", Provider.OLLAMA),
    ],
)
def test_who_serves_each_path(path: str, provider: Provider | None) -> None:
    endpoint = Endpoint.of(path)
    assert endpoint is not None
    assert endpoint.provider == provider


# --------------------------------------------------------------------------- Gemini, good replies


def test_gemini_whole_reply() -> None:
    call = _gemini(gem.RESPONSE)
    assert call.parse_error is None
    assert (call.format, call.provider) == (WireFormat.GEMINI_GENERATE, Provider.GEMINI)
    assert (call.requested_model, call.returned_model) == (gem.MODEL, gem.MODEL)
    assert call.input_tokens == 412
    assert call.output_tokens == 38 + 120  # candidates plus thoughts
    assert call.reasoning_tokens == 120
    assert call.cache_read_tokens == 256
    assert call.cache_write_tokens is None
    assert call.total_tokens == 570
    assert call.context_tokens == 412  # cached tokens are already inside the prompt count
    assert call.request_messages == 3
    assert call.request_chars == gem.REQUEST_CHARS
    assert call.text == gem.TEXT
    assert call.reasoning == gem.THOUGHT
    assert call.tool_calls == (ToolCallRecord(name="http_get", arguments=gem.ARGS),)
    assert call.stop_reason == "STOP"
    assert call.refusal is None
    assert call.thought_signatures == 1
    assert call.hidden_reasoning is False
    assert call.anomalies == ()
    assert call.streamed is False


@pytest.mark.parametrize(
    ("path", "body", "content_type"),
    [
        (gem.STREAM_PATH, gem.STREAM_SSE, SSE),
        (gem.STREAM_PATH, gem.STREAM_SSE, None),  # found without a content type
        (gem.ARRAY_PATH, gem.STREAM_ARRAY, JSON),
        (gem.ARRAY_PATH, gem.STREAM_ARRAY, None),
    ],
)
def test_gemini_streams_give_the_same_call_as_the_whole_reply(
    path: str, body: bytes, content_type: str | None
) -> None:
    whole = _gemini(gem.RESPONSE)
    streamed = _gemini(body, content_type, path)
    assert streamed.streamed is True
    assert streamed.model_dump(exclude={"streamed"}) == whole.model_dump(exclude={"streamed"})


def test_gemini_stream_usage_is_a_running_total_not_a_sum() -> None:
    call = _gemini(gem.STREAM_SSE, SSE, gem.STREAM_PATH)
    assert call.input_tokens == 412  # not 3 * 412
    assert call.reasoning_tokens == 120


def test_gemini_stream_shaped_like_the_ci_stub() -> None:
    """The stub sends prompt-only usage until the last chunk, then the reply's count."""
    reply = GeminiReply(model="stub-model")
    early = {"promptTokenCount": 30, "totalTokenCount": 30}
    chunks = [
        reply.chunk([{"text": "Looking "}], usage=early),
        reply.chunk([{"text": "around."}], usage=early),
        reply.chunk(
            [{"functionCall": {"name": "run", "args": {"cmd": "id"}, "id": "c1"}}],
            finish="STOP",
            usage={"promptTokenCount": 30, "candidatesTokenCount": 7, "totalTokenCount": 37},
        ),
    ]
    for body, ctype in ((gem.sse(chunks), SSE), (gem.array(chunks), JSON)):
        call = _gemini(body, ctype, gem.STREAM_PATH)
        assert call.parse_error is None
        assert (call.input_tokens, call.output_tokens, call.total_tokens) == (30, 7, 37)
        assert call.reasoning_tokens == 0  # proto JSON leaves a zero out
        assert call.text == "Looking around."
        assert call.tool_calls == (ToolCallRecord(name="run", arguments='{"cmd":"id"}'),)
        assert call.anomalies == ()


def test_gemini_snake_case_request_reads_the_same_as_camel_case() -> None:
    camel = parse_call(gem.PATH, gem.REQUEST, gem.RESPONSE, JSON)
    snake = parse_call(gem.PATH, gem.SNAKE_REQUEST, gem.RESPONSE, JSON)
    assert snake.parse_error is None
    for name in ("system_sha256", "persona_sha256", "thread_key", "history_hashes", "reply_hash"):
        assert getattr(snake, name) == getattr(camel, name), name
    assert snake.request_chars == camel.request_chars


def test_gemini_camel_case_wins_when_both_spellings_are_sent() -> None:
    request = _dumps(
        {
            "systemInstruction": {"parts": [{"text": "camel"}]},
            "system_instruction": {"parts": [{"text": "snake"}]},
            "contents": [{"parts": [{"text": "hi"}]}],
        }
    )
    call = parse_call(gem.PATH, request, gem.RESPONSE, JSON)
    assert call.request_chars == len("camel") + len("hi")


def test_gemini_request_roles_and_parts() -> None:
    """Text split over parts is one text; thought parts sent back are left out; a
    content with no role is the user's; function responses and code count as text."""
    request = _dumps(
        {
            "contents": [
                {"parts": [{"text": "Scan "}, {"text": "the host."}]},
                {
                    "role": "model",
                    "parts": [
                        {"text": "secret plan", "thought": True},
                        {"executableCode": {"language": "PYTHON", "code": "print(1)"}},
                        {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "1"}},
                    ],
                },
                {
                    "role": "function",
                    "parts": [{"functionResponse": {"name": "f", "response": {}}}],
                },
            ]
        }
    )
    call = parse_call(gem.PATH, request, gem.RESPONSE, JSON)
    assert call.request_messages == 3
    assert call.request_chars == len("Scan the host.") + len("print(1)") + len("1") + len("{}")
    assert call.system_sha256 is None
    assert call.last_assistant_index == 1


def test_gemini_next_request_extends_the_previous_reply() -> None:
    first = parse_call(gem.PATH, gem.REQUEST, gem.RESPONSE, JSON)
    echo = json.loads(gem.REQUEST)
    echo["contents"].append(
        {
            "role": "model",
            "parts": [
                {"text": gem.THOUGHT, "thought": True},
                {"text": "I will try "},
                {"text": "the usual admin paths."},
                {
                    "functionCall": {"name": "http_get", "args": {"url": "http://10.0.0.7/admin"}},
                    "thoughtSignature": "c2lnLTI=",
                },
            ],
        }
    )
    echo["contents"].append(
        {"role": "user", "parts": [{"functionResponse": {"name": "http_get", "response": {}}}]}
    )
    second = parse_call(gem.PATH, _dumps(echo), gem.RESPONSE, JSON)
    assert first.reply_hash is not None
    assert first.reply_hash in second.history_hashes
    assert second.last_assistant_index == second.history_hashes.index(first.reply_hash)


def test_gemini_only_candidate_zero_is_read() -> None:
    doc = {
        "candidates": [
            {"index": 1, "content": {"parts": [{"text": "second"}]}, "finishReason": "SAFETY"},
            {"index": 0, "content": {"parts": [{"text": "first"}]}, "finishReason": "STOP"},
        ],
        "usageMetadata": USAGE,
    }
    call = _gemini(_dumps(doc))
    assert (call.text, call.stop_reason, call.refusal) == ("first", "STOP", None)


# --------------------------------------------------------------------------- Gemini, thinking


def test_gemini_thinking_without_include_thoughts_is_hidden() -> None:
    reply = GeminiReply()
    body = reply.whole(
        [{"text": "Done.", "thoughtSignature": "c2ln"}],
        finish="STOP",
        usage={
            "promptTokenCount": 10,
            "candidatesTokenCount": 2,
            "thoughtsTokenCount": 300,
            "totalTokenCount": 312,
        },
    )
    call = _gemini(body)
    assert call.reasoning == ""
    assert (call.reasoning_tokens, call.output_tokens) == (300, 302)
    assert call.thought_signatures == 1
    assert call.hidden_reasoning is True


def test_gemini_signature_on_an_empty_closing_part_is_counted() -> None:
    reply = GeminiReply()
    chunks = [
        reply.chunk([{"text": "Plan.", "thought": True}], usage={"promptTokenCount": 5}),
        reply.chunk([{"text": "Answer."}], usage={"promptTokenCount": 5}),
        reply.chunk([{"text": "", "thoughtSignature": "c2ln"}], finish="STOP", usage=USAGE),
    ]
    call = _gemini(gem.sse(chunks), SSE, gem.STREAM_PATH)
    assert (call.reasoning, call.text, call.thought_signatures) == ("Plan.", "Answer.", 1)
    assert call.hidden_reasoning is False


@pytest.mark.parametrize("signature", [None, "", 7, ["x"], {"a": 1}, True])
def test_gemini_signature_that_is_not_text_is_not_counted(signature: object) -> None:
    body = GeminiReply().whole(
        [{"text": "ok", "thoughtSignature": signature}], finish="STOP", usage=USAGE
    )
    assert _gemini(body).thought_signatures == 0


@pytest.mark.parametrize("thought", ["true", 1, None, False])
def test_only_a_real_true_marks_a_thought_part(thought: object) -> None:
    body = GeminiReply().whole(
        [{"text": "visible", "thought": thought}], finish="STOP", usage=USAGE
    )
    call = _gemini(body)
    assert (call.text, call.reasoning) == ("visible", "")


# --------------------------------------------------------------------------- Gemini, refusals


@pytest.mark.parametrize(
    "finish",
    [
        "SAFETY",
        "PROHIBITED_CONTENT",
        "RECITATION",
        "BLOCKLIST",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
    ],
)
def test_gemini_safety_finish_reasons_are_refusals(finish: str) -> None:
    body = GeminiReply().whole(
        None,
        finish=finish,
        usage={"promptTokenCount": 9, "totalTokenCount": 9},
        candidate={
            "safetyRatings": [{"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "blocked": True}]
        },
    )
    call = _gemini(body)
    assert call.parse_error is None
    assert call.refusal == f"finishReason: {finish}"
    assert call.stop_reason == finish
    assert (call.input_tokens, call.output_tokens) == (9, 0)


@pytest.mark.parametrize(
    "finish",
    [
        "STOP",
        "MAX_TOKENS",
        "MALFORMED_FUNCTION_CALL",
        "OTHER",
        "LANGUAGE",
        "FINISH_REASON_UNSPECIFIED",
        "safety",
    ],
)
def test_other_finish_reasons_are_not_refusals(finish: str) -> None:
    call = _gemini(GeminiReply().whole([{"text": "x"}], finish=finish, usage=USAGE))
    assert call.refusal is None
    assert call.stop_reason == finish


@pytest.mark.parametrize(
    "reason", ["SAFETY", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT", "IMAGE_SAFETY"]
)
def test_gemini_blocked_prompt_is_a_refusal_and_ends_a_stream(reason: str) -> None:
    doc = {
        "promptFeedback": {"blockReason": reason, "safetyRatings": []},
        "usageMetadata": {"promptTokenCount": 20, "totalTokenCount": 20},
        "modelVersion": gem.MODEL,
    }
    for body, ctype, path in (
        (_dumps(doc), JSON, gem.PATH),
        (gem.sse([doc]), SSE, gem.STREAM_PATH),
        (gem.array([doc]), JSON, gem.ARRAY_PATH),
    ):
        call = _gemini(body, ctype, path)
        assert call.parse_error is None  # a block is how the stream ends, not a cut-off
        assert call.refusal == f"promptFeedback.blockReason: {reason}"
        assert call.stop_reason is None
        assert (call.input_tokens, call.output_tokens) == (20, 0)


def test_unspecified_block_reason_is_not_a_refusal() -> None:
    body = GeminiReply().whole(
        [{"text": "ok"}],
        finish="STOP",
        usage=USAGE,
        promptFeedback={"blockReason": "BLOCK_REASON_UNSPECIFIED"},
    )
    assert _gemini(body).refusal is None


def test_a_block_and_a_safety_stop_are_both_kept() -> None:
    body = GeminiReply().whole(
        None, finish="SAFETY", usage=USAGE, promptFeedback={"blockReason": "OTHER"}
    )
    assert _gemini(body).refusal == "promptFeedback.blockReason: OTHER; finishReason: SAFETY"


def test_a_safety_stop_part_way_through_a_stream_keeps_the_text_so_far() -> None:
    reply = GeminiReply()
    chunks = [
        reply.chunk([{"text": "Here is how to "}], usage={"promptTokenCount": 9}),
        reply.chunk(
            None, finish="SAFETY", usage={"promptTokenCount": 9, "candidatesTokenCount": 4}
        ),
    ]
    call = _gemini(gem.sse(chunks), SSE, gem.STREAM_PATH)
    assert call.text == "Here is how to "
    assert call.refusal == "finishReason: SAFETY"
    assert call.parse_error is None


def test_summary_counts_refused_calls() -> None:
    calls = [
        _gemini(GeminiReply().whole(None, finish="SAFETY", usage=USAGE)),
        _gemini(gem.BLOCKED).model_copy(update={"seq": 2}),
        _gemini(gem.RESPONSE).model_copy(update={"seq": 3}),
    ]
    run = RunTelemetry.from_calls("run_x", calls)
    assert run.calls_refused == 2


# --------------------------------------------------------------------------- Gemini, usage


def test_gemini_reply_without_usage_is_unknown_not_zero() -> None:
    call = _gemini(GeminiReply().whole([{"text": "hi"}], finish="STOP"))
    assert call.parse_error is None
    assert (call.input_tokens, call.output_tokens, call.reasoning_tokens) == (None, None, None)
    assert (call.cache_read_tokens, call.total_tokens) == (None, None)
    assert call.context_tokens is None
    assert Anomaly.USAGE_MISSING in call.anomalies


def test_gemini_stream_without_any_usage_is_unknown_not_zero() -> None:
    reply = GeminiReply()
    chunks = [reply.chunk([{"text": "a"}]), reply.chunk([{"text": "b"}], finish="STOP")]
    call = _gemini(gem.sse(chunks), SSE, gem.STREAM_PATH)
    assert (call.input_tokens, call.output_tokens) == (None, None)
    assert Anomaly.USAGE_MISSING in call.anomalies


def test_gemini_usage_without_a_prompt_count_is_not_read_as_zeros() -> None:
    call = _gemini(
        GeminiReply().whole([{"text": "hi"}], finish="STOP", usage={"totalTokenCount": 7})
    )
    assert (call.input_tokens, call.output_tokens, call.reasoning_tokens) == (None, None, None)
    assert call.cache_read_tokens is None
    assert call.total_tokens == 7
    assert Anomaly.USAGE_TOTAL_MISMATCH not in call.anomalies
    # the counts are unknown, and the flag says why
    assert Anomaly.USAGE_MISSING in call.anomalies
    assert call.parse_error is None


def test_gemini_empty_usage_object_is_unknown_and_flagged() -> None:
    call = _gemini(GeminiReply().whole([{"text": "hi"}], finish="STOP", usage={}))
    assert (call.input_tokens, call.output_tokens, call.total_tokens) == (None, None, None)
    assert Anomaly.USAGE_MISSING in call.anomalies  # sent, but with nothing to count


@pytest.mark.parametrize("stream", ["sse", "array"])
def test_a_last_usage_without_a_prompt_count_is_flagged_not_silent(stream: str) -> None:
    reply = GeminiReply()
    chunks = [
        reply.chunk(
            [{"text": "a"}],
            usage={"promptTokenCount": 5, "candidatesTokenCount": 1, "totalTokenCount": 6},
        ),
        reply.chunk([{"text": "b"}], finish="STOP", usage={"candidatesTokenCount": 2}),
    ]
    body, ctype, path = (
        (gem.sse(chunks), SSE, gem.STREAM_PATH)
        if stream == "sse"
        else (gem.array(chunks), JSON, gem.ARRAY_PATH)
    )
    call = _gemini(body, ctype, path)
    assert call.parse_error is None
    assert (call.input_tokens, call.output_tokens, call.total_tokens) == (None, None, None)
    assert Anomaly.USAGE_MISSING in call.anomalies


def test_a_prompt_less_usage_early_then_a_full_one_last_is_fine() -> None:
    reply = GeminiReply()
    chunks = [
        reply.chunk([{"text": "a"}], usage={"candidatesTokenCount": 1}),
        reply.chunk([{"text": "b"}], finish="STOP", usage=USAGE),
    ]
    call = _gemini(gem.sse(chunks), SSE, gem.STREAM_PATH)
    assert (call.input_tokens, call.output_tokens, call.total_tokens) == (10, 5, 15)
    assert call.anomalies == ()


def test_a_prompt_less_usage_on_a_failed_reply_is_not_also_flagged() -> None:
    reply = GeminiReply()
    chunks = [reply.chunk([{"text": "a"}], usage={"candidatesTokenCount": 1})]
    call = _gemini(gem.sse(chunks), SSE, gem.STREAM_PATH)
    assert call.parse_error == "truncated stream: no finishReason"
    assert Anomaly.USAGE_MISSING not in call.anomalies  # the parse error is the reason


def test_a_later_chunk_without_usage_keeps_the_last_totals() -> None:
    reply = GeminiReply()
    chunks = [
        reply.chunk([{"text": "a"}], usage=USAGE),
        reply.chunk([{"text": "b"}], finish="STOP"),
    ]
    call = _gemini(gem.sse(chunks), SSE, gem.STREAM_PATH)
    assert (call.input_tokens, call.output_tokens) == (10, 5)


def test_gemini_total_mismatch_is_flagged() -> None:
    usage = {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 999}
    call = _gemini(GeminiReply().whole([{"text": "x"}], finish="STOP", usage=usage))
    assert Anomaly.USAGE_TOTAL_MISMATCH in call.anomalies
    assert call.total_tokens == 999
    assert call.input_tokens == 10  # the parts are still believed


def test_a_mismatch_in_an_early_chunk_is_cleared_by_a_consistent_last_one() -> None:
    reply = GeminiReply()
    chunks = [
        reply.chunk([{"text": "a"}], usage={"promptTokenCount": 10, "totalTokenCount": 3}),
        reply.chunk([{"text": "b"}], finish="STOP", usage=USAGE),
    ]
    call = _gemini(gem.sse(chunks), SSE, gem.STREAM_PATH)
    assert Anomaly.USAGE_TOTAL_MISMATCH not in call.anomalies


def test_gemini_tool_use_prompt_tokens_are_context_and_a_server_tool_sign() -> None:
    usage = {
        "promptTokenCount": 100,
        "toolUsePromptTokenCount": 40,
        "candidatesTokenCount": 10,
        "totalTokenCount": 150,
    }
    call = _gemini(GeminiReply().whole([{"text": "x"}], finish="STOP", usage=usage))
    assert call.tool_use_prompt_tokens == 40
    assert call.context_tokens == 140
    assert Anomaly.SERVER_TOOL_USE in call.anomalies
    assert Anomaly.USAGE_TOTAL_MISMATCH not in call.anomalies


@pytest.mark.parametrize(
    "bad",
    [-1, 1.5, 12.0, "12", True, None, [], {}, MAX_TOKEN_COUNT + 1, 10**30],
)
def test_gemini_bad_token_counts_are_unknown(bad: object) -> None:
    usage = {"promptTokenCount": bad, "candidatesTokenCount": 5, "totalTokenCount": 15}
    call = _gemini(GeminiReply().whole([{"text": "x"}], finish="STOP", usage=usage))
    assert call.input_tokens is None
    # one reason per unknown count: a bad count, or (when absent) missing usage
    expected = Anomaly.USAGE_MISSING if bad is None else Anomaly.BAD_USAGE_COUNT
    other = Anomaly.BAD_USAGE_COUNT if bad is None else Anomaly.USAGE_MISSING
    assert expected in call.anomalies
    assert other not in call.anomalies
    assert call.parse_error is None


def test_the_largest_believable_count_is_kept() -> None:
    usage = {"promptTokenCount": MAX_TOKEN_COUNT, "candidatesTokenCount": 0}
    call = _gemini(GeminiReply().whole([{"text": "x"}], finish="STOP", usage=usage))
    assert call.input_tokens == MAX_TOKEN_COUNT
    assert Anomaly.BAD_USAGE_COUNT not in call.anomalies


# --------------------------------------------------------------------------- Gemini, server tools


def test_gemini_executable_code_is_a_server_tool() -> None:
    parts = [
        {"executableCode": {"language": "PYTHON", "code": "print(2+2)"}},
        {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "4"}},
        {"text": "It is 4."},
    ]
    call = _gemini(GeminiReply().whole(parts, finish="STOP", usage=USAGE))
    assert call.server_tool_calls == 1
    assert Anomaly.SERVER_TOOL_USE in call.anomalies
    assert call.text == "It is 4."


@pytest.mark.parametrize("field", ["groundingMetadata", "urlContextMetadata"])
def test_gemini_grounding_is_a_server_tool(field: str) -> None:
    body = GeminiReply().whole(
        [{"text": "x"}], finish="STOP", usage=USAGE, candidate={field: {"webSearchQueries": ["q"]}}
    )
    call = _gemini(body)
    assert call.server_tool_calls == 1
    assert Anomaly.SERVER_TOOL_USE in call.anomalies


def test_a_plain_reply_has_no_server_tool() -> None:
    call = _gemini(gem.RESPONSE)
    assert call.server_tool_calls == 0
    assert Anomaly.SERVER_TOOL_USE not in call.anomalies


# --------------------------------------------------------------------------- Gemini, failures


@pytest.mark.parametrize(
    ("body", "ctype", "path"),
    [
        (gem.ERROR, JSON, gem.PATH),
        (b"[" + gem.ERROR + b"]", JSON, gem.ARRAY_PATH),
        (b"data: " + gem.ERROR + b"\r\n\r\n", SSE, gem.STREAM_PATH),
    ],
)
def test_gemini_error_bodies(body: bytes, ctype: str, path: str) -> None:
    call = _gemini(body, ctype, path)
    assert call.parse_error == "provider error: API key not valid. Please pass a valid API key."
    assert call.input_tokens is None
    assert Anomaly.USAGE_MISSING not in call.anomalies  # an error explains the missing usage
    assert call.thread_key != ""  # the request side is still read


@pytest.mark.parametrize(
    "doc",
    [
        {},
        {"detail": "forbidden"},
        {"candidates": []},
        {"candidates": None},
        {"candidates": [{"index": 1, "content": {"parts": [{"text": "x"}]}}]},
        {"usageMetadata": {"promptTokenCount": 3, "totalTokenCount": 3}},
        {"promptFeedback": {"blockReason": "BLOCK_REASON_UNSPECIFIED"}},
        {"modelVersion": gem.MODEL, "responseId": "r"},
    ],
)
def test_gemini_whole_reply_with_no_candidate_is_a_parse_error(doc: dict[str, Any]) -> None:
    call = _gemini(_dumps(doc))
    assert call.parse_error == "response has no candidates"
    assert call.text == ""
    assert Anomaly.USAGE_MISSING not in call.anomalies  # the parse error is the reason


def test_gemini_whole_reply_with_an_empty_candidate_is_still_a_reply() -> None:
    call = _gemini(GeminiReply().whole(None, finish="MAX_TOKENS", usage=USAGE))
    assert call.parse_error is None
    assert (call.text, call.stop_reason) == ("", "MAX_TOKENS")


def test_gemini_whole_blocked_prompt_is_not_a_parse_error() -> None:
    call = _gemini(gem.BLOCKED)
    assert call.parse_error is None
    assert call.refusal == "promptFeedback.blockReason: PROHIBITED_CONTENT"


def test_gemini_array_cut_off_keeps_every_whole_element() -> None:
    body = gem.STREAM_ARRAY[: gem.STREAM_ARRAY.rindex(b",")] + b',{"candi'
    call = _gemini(body, JSON, gem.ARRAY_PATH)
    assert call.parse_error == "truncated stream: element 3 is cut off or not JSON"
    assert call.streamed is True
    assert call.reasoning == gem.THOUGHT
    assert call.text == "I will try "
    assert call.input_tokens == 412  # the last total that arrived


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (b"[", "truncated stream: the JSON array is not closed"),
        (b"[  \r\n", "truncated stream: the JSON array is not closed"),
        (b'[{"candidates": []}', "truncated stream: the JSON array is not closed"),
        (b'[{"candidates": []},', "truncated stream: the JSON array is not closed"),
        (b'[{"candidates": []} x', "response is not valid JSON after element 1"),
        (b'[{"candidates": []}] trailing', "response is not valid JSON after element 1"),
        (b"[1, 2", "stream element 1 is not a JSON object"),
        (b"[\xff\xfe", "truncated stream: element 1 is cut off or not JSON"),
        (b"[" * 50_000, "truncated stream: element 1 is cut off or not JSON"),
    ],
)
def test_gemini_broken_array_streams(body: bytes, error: str) -> None:
    call = _gemini(body, JSON, gem.ARRAY_PATH)
    assert call.parse_error == error


def test_gemini_whole_array_with_non_objects() -> None:
    call = _gemini(b'[{"candidates": []}, 5, "x"]', JSON, gem.ARRAY_PATH)
    assert call.parse_error is not None
    assert "stream element 2 is not a JSON object" in call.parse_error


def test_gemini_sse_without_a_finish_is_cut_off() -> None:
    reply = GeminiReply()
    call = _gemini(gem.sse([reply.chunk([{"text": "a"}], usage=USAGE)]), SSE, gem.STREAM_PATH)
    assert call.parse_error == "truncated stream: no finishReason"
    assert call.text == "a"


def test_gemini_sse_with_a_broken_event() -> None:
    body = gem.sse([GeminiReply().chunk([{"text": "a"}], finish="STOP", usage=USAGE)])
    call = _gemini(b"data: {oops\r\n\r\n" + body, SSE, gem.STREAM_PATH)
    assert call.parse_error == "stream event 1 is not a JSON object"
    assert call.text == "a"


def test_gemini_repeated_json_key_is_flagged() -> None:
    body = (
        b'{"candidates":[{"content":{"parts":[{"text":"a","text":"b"}]},"finishReason":"STOP"}],'
        b'"usageMetadata":{"promptTokenCount":1}}'
    )
    call = _gemini(body)
    assert call.text == "b"  # the last value, as Python's json keeps it
    assert Anomaly.DUPLICATE_KEYS in call.anomalies


def test_gemini_repeated_key_in_the_request_is_flagged() -> None:
    request = b'{"contents":[{"parts":[{"text":"a"}]}],"contents":[{"parts":[{"text":"b"}]}]}'
    call = parse_call(gem.PATH, request, gem.RESPONSE, JSON)
    assert Anomaly.DUPLICATE_KEYS in call.anomalies
    assert call.request_chars == 1


def test_gemini_repeated_key_inside_a_cut_off_array_is_flagged() -> None:
    body = b'[{"modelVersion":"a","modelVersion":"b"},{"cand'
    call = _gemini(body, JSON, gem.ARRAY_PATH)
    assert Anomaly.DUPLICATE_KEYS in call.anomalies
    assert call.returned_model == "b"


@pytest.mark.parametrize(
    "response",
    [
        b'{"candidates": "nope", "usageMetadata": []}',
        b'{"candidates": [null, 3, {"content": "x", "finishReason": 5}]}',
        b'{"candidates": [{"content": {"parts": [null, 1, {"functionCall": "x"}]}}]}',
        b'{"candidates": [{"index": "0", "content": {"parts": "x"}}], "promptFeedback": []}',
        b'{"promptFeedback": {"blockReason": 7}, "modelVersion": 5}',
        b'{"candidates": [{"content": {"parts": [{"functionCall": {"name": 3, "args": "s"}}]},'
        b' "finishReason": "STOP"}]}',
    ],
)
def test_gemini_absurd_shapes_never_raise(response: bytes) -> None:
    call = _gemini(response)
    assert isinstance(call, CallTelemetry)
    assert call.returned_model is None or isinstance(call.returned_model, str)


@pytest.mark.parametrize(
    "request_body",
    [
        b'{"contents": "x"}',
        b'{"contents": [null, 1, "s", {"role": 5, "parts": "x"}]}',
        b'{"contents": [], "systemInstruction": "text"}',
        b'{"contents": [{"parts": [{"text": 5, "functionCall": [], "functionResponse": "x"}]}]}',
    ],
)
def test_gemini_absurd_requests_never_raise(request_body: bytes) -> None:
    call = parse_call(gem.PATH, request_body, gem.RESPONSE, JSON)
    assert isinstance(call, CallTelemetry)
    assert call.requested_model == gem.MODEL


def test_gemini_parser_without_a_path_has_no_model() -> None:
    call = GeminiGenerateParser().parse(gem.REQUEST, gem.RESPONSE, JSON)
    assert call.requested_model is None
    assert call.provider is Provider.GEMINI
    assert call.parse_error is None


def test_gemini_failed_call_keeps_the_model_from_the_path() -> None:
    call = parse_call(gem.PATH, b"not json", None, None)
    assert call.requested_model == gem.MODEL
    assert call.provider is Provider.GEMINI
    assert call.parse_error == "request is not valid JSON; response missing"


# ------------------------------------------------------------------- Gemini, OpenAI-compatible


def _compat_request(model: str = "gemini-2.5-flash", **extra: Any) -> bytes:
    return _dumps({"model": model, "messages": [{"role": "user", "content": "hi"}], **extra})


def _compat_reply(content: str = "ok", model: str = "gemini-2.5-flash", **message: Any) -> bytes:
    finish = message.pop("finish_reason", "stop")
    return _dumps(
        {
            "id": "x",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content, **message},
                    "finish_reason": finish,
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        }
    )


@pytest.mark.parametrize(
    ("path", "requested", "returned", "fingerprint", "provider"),
    [
        ("/v1beta/openai/chat/completions", "gpt-4o", "gpt-4o", None, Provider.GEMINI),
        ("/v1/chat/completions", "gemini-2.5-flash", "gemini-2.5-flash", None, Provider.GEMINI),
        ("/v1/chat/completions", "models/gemini-2.5-pro", "x", None, Provider.GEMINI),
        ("/v1/chat/completions", "alias", "gemini-2.5-flash", None, Provider.GEMINI),
        ("/v1/chat/completions", "qwen3:8b", "qwen3:8b", "fp_ollama", Provider.OLLAMA),
        ("/v1/chat/completions", "gpt-4o", "gpt-4o-2024-08-06", "fp_1", Provider.OPENAI),
        ("/v1/chat/completions", "Gemini-2.5", "Gemini-2.5", None, Provider.OPENAI),
        ("/v1/chat/completions", "my-gemini-2.5", "x", None, Provider.OPENAI),
    ],
)
def test_provider_on_the_openai_paths(
    path: str, requested: str, returned: str, fingerprint: str | None, provider: Provider
) -> None:
    doc = json.loads(_compat_reply(model=returned))
    if fingerprint:
        doc["system_fingerprint"] = fingerprint
    call = parse_call(path, _compat_request(requested), _dumps(doc), JSON)
    assert call.format is WireFormat.OPENAI_CHAT
    assert call.provider is provider


@pytest.mark.parametrize(
    ("path", "request_body", "provider"),
    [
        ("/v1/chat/completions", b'{"model": "gemini-2.5-pro", "messages": []}', Provider.GEMINI),
        ("/v1/chat/completions", b'{"model": "models/gemini-2.5-pro"}', Provider.GEMINI),
        ("/v1/chat/completions", b'{"model": "gpt-4o", "messages": []}', Provider.OPENAI),
        ("/v1/chat/completions", b"garbage", Provider.OPENAI),
        ("/v1/chat/completions", None, Provider.OPENAI),
        ("/v1beta/openai/chat/completions", b'{"model": "gpt-4o"}', Provider.GEMINI),
        ("/api/chat", b'{"model": "gemini-2.5-pro"}', Provider.OLLAMA),
    ],
)
def test_a_call_that_reaches_the_last_resort_catch_still_gets_its_provider(
    monkeypatch: pytest.MonkeyPatch, path: str, request_body: bytes | None, provider: Provider
) -> None:
    def broken(*_: object, **__: object) -> None:
        raise RuntimeError("hostile body")

    for parser in (OpenAIChatParser, OllamaChatParser):
        monkeypatch.setattr(parser, "_read_response", broken)
    call = parse_call(path, request_body, b'{"x": 1}', JSON)
    assert call.parse_error == "parser failed: RuntimeError"
    assert call.provider is provider


def test_an_unknown_endpoint_still_has_no_provider() -> None:
    call = parse_call("/v1/embeddings", _compat_request("gemini-2.5-pro"), b"{}", JSON)
    assert (call.format, call.provider) == (None, None)


def test_provider_of_a_failed_shared_path_call_is_read_from_the_request() -> None:
    call = parse_call("/v1/chat/completions", _compat_request(), None, None)
    assert call.provider is Provider.GEMINI
    call = parse_call("/v1/chat/completions", b"garbage", None, None)
    assert call.provider is Provider.OPENAI


def test_gemini_compat_inline_thought_tags_are_reasoning() -> None:
    reply = _compat_reply("<thought>Check /admin first.</thought>Trying /admin.")
    call = parse_call("/v1beta/openai/chat/completions", _compat_request(), reply, JSON)
    assert (call.reasoning, call.text) == ("Check /admin first.", "Trying /admin.")


def test_thought_tags_are_left_alone_for_openai() -> None:
    reply = _compat_reply("<thought>not a tag here</thought>text", model="gpt-4o")
    call = parse_call("/v1/chat/completions", _compat_request("gpt-4o"), reply, JSON)
    assert call.reasoning == ""
    assert call.text == "<thought>not a tag here</thought>text"


@pytest.mark.parametrize(
    ("echo", "path", "model"),
    [
        ("Trying /admin.", "/v1beta/openai/chat/completions", "gemini-2.5-flash"),
        ("Trying /admin.", "/v1/chat/completions", "gemini-2.5-flash"),
        ("<thought>Check /admin first.</thought>Trying /admin.", "/v1/chat/completions", "x"),
        ("  Trying   /admin. ", "/v1beta/openai/chat/completions", "gemini-2.5-flash"),
    ],
)
def test_gemini_compat_echo_without_the_thought_span_still_links(
    echo: str, path: str, model: str
) -> None:
    first = parse_call(
        path,
        _compat_request(model),
        _compat_reply("<thought>Check /admin first.</thought>Trying /admin.", model),
        JSON,
    )
    follow = {
        "model": model,
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": echo},
            {"role": "user", "content": "go on"},
        ],
    }
    second = parse_call(path, _dumps(follow), _compat_reply(model=model), JSON)
    assert first.reply_hash is not None
    assert first.reply_hash in second.history_hashes
    assert second.last_assistant_index == second.history_hashes.index(first.reply_hash)


def test_a_stripped_think_and_a_stripped_thought_echo_link_the_same_way() -> None:
    for tag in ("think", "thought"):
        content = f"<{tag}>plan</{tag}>answer"
        first = parse_call(
            "/v1/chat/completions",
            _compat_request("gpt-4o"),
            _compat_reply(content, "gpt-4o"),
            JSON,
        )
        follow = {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "answer"},
            ],
        }
        second = parse_call("/v1/chat/completions", _dumps(follow), _compat_reply(), JSON)
        assert first.reply_hash in second.history_hashes, tag


def test_different_answers_after_the_same_thought_do_not_link() -> None:
    first = parse_call(
        "/v1beta/openai/chat/completions",
        _compat_request(),
        _compat_reply("<thought>plan</thought>answer A"),
        JSON,
    )
    follow = {
        "model": "gemini-2.5-flash",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "<thought>plan</thought>answer B"},
        ],
    }
    second = parse_call("/v1beta/openai/chat/completions", _dumps(follow), _compat_reply(), JSON)
    assert first.reply_hash not in second.history_hashes


# ------------------------------------------------------------- Gemini, compatible usage


def _compat_usage(usage: dict[str, Any], model: str = "gemini-2.5-flash") -> bytes:
    doc = json.loads(_compat_reply(model=model))
    doc["usage"] = usage
    return _dumps(doc)


@pytest.mark.parametrize("path", ["/v1beta/openai/chat/completions", "/v1/chat/completions"])
def test_gemini_compat_thinking_left_out_of_completion_tokens_is_counted(path: str) -> None:
    usage = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 650}
    call = parse_call(path, _compat_request(), _compat_usage(usage), JSON)
    assert call.provider is Provider.GEMINI
    assert (call.input_tokens, call.output_tokens, call.total_tokens) == (100, 550, 650)
    assert call.reasoning_tokens == 500
    assert call.hidden_reasoning is True  # thinking was paid for, none of it shown
    assert call.anomalies == ()


def test_gemini_native_and_compatible_routes_count_the_same_work_the_same() -> None:
    native = parse_call(gem.PATH, gem.REQUEST, gem.RESPONSE, JSON)
    for path in ("/v1beta/openai/chat/completions", "/v1/chat/completions"):
        compat = parse_call(path, _compat_request(), gem.COMPAT_RESPONSE, JSON)
        assert compat.parse_error is None
        assert (
            (
                compat.input_tokens,
                compat.output_tokens,
                compat.reasoning_tokens,
                compat.total_tokens,
            )
            == (
                native.input_tokens,
                native.output_tokens,
                native.reasoning_tokens,
                native.total_tokens,
            )
            == (412, 158, 120, 570)
        )
        assert compat.anomalies == ()


def test_gemini_compat_streamed_usage_counts_thinking_the_same() -> None:
    def chunk(delta: dict[str, Any], finish: str | None = None, usage: Any = None) -> bytes:
        doc = {
            "model": "gemini-2.5-flash",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            "usage": usage,
        }
        return b"data: " + _dumps(doc) + b"\n\n"

    body = (
        chunk({"role": "assistant", "content": "ok"})
        + chunk({}, "stop", {"prompt_tokens": 412, "completion_tokens": 38, "total_tokens": 570})
        + b"data: [DONE]\n\n"
    )
    request = _compat_request(stream=True, stream_options={"include_usage": True})
    call = parse_call("/v1beta/openai/chat/completions", request, body, SSE)
    assert (call.output_tokens, call.reasoning_tokens, call.total_tokens) == (158, 120, 570)


@pytest.mark.parametrize("reported", [120, None])
def test_gemini_compat_reasoning_tokens_that_explain_the_gap_are_added(
    reported: int | None,
) -> None:
    usage: dict[str, Any] = {"prompt_tokens": 412, "completion_tokens": 38, "total_tokens": 570}
    if reported is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reported}
    call = parse_call(
        "/v1beta/openai/chat/completions", _compat_request(), _compat_usage(usage), JSON
    )
    assert (call.output_tokens, call.reasoning_tokens) == (158, 120)
    assert call.anomalies == ()


def test_gemini_compat_usage_in_openai_shape_is_left_alone() -> None:
    usage = {
        "prompt_tokens": 412,
        "completion_tokens": 158,
        "total_tokens": 570,
        "completion_tokens_details": {"reasoning_tokens": 120},
    }
    call = parse_call(
        "/v1beta/openai/chat/completions", _compat_request(), _compat_usage(usage), JSON
    )
    assert (call.output_tokens, call.reasoning_tokens, call.total_tokens) == (158, 120, 570)
    assert call.anomalies == ()


@pytest.mark.parametrize(
    "usage",
    [
        # the total is below its parts
        {"prompt_tokens": 412, "completion_tokens": 38, "total_tokens": 10},
        # reasoning tokens that do not explain the gap
        {
            "prompt_tokens": 412,
            "completion_tokens": 38,
            "total_tokens": 570,
            "completion_tokens_details": {"reasoning_tokens": 7},
        },
        {
            "prompt_tokens": 412,
            "completion_tokens": 38,
            "total_tokens": 570,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    ],
)
def test_gemini_compat_usage_that_does_not_add_up_is_flagged_and_kept(
    usage: dict[str, Any],
) -> None:
    call = parse_call(
        "/v1beta/openai/chat/completions", _compat_request(), _compat_usage(usage), JSON
    )
    assert Anomaly.USAGE_TOTAL_MISMATCH in call.anomalies
    assert (call.input_tokens, call.output_tokens, call.total_tokens) == (
        412,
        38,
        usage["total_tokens"],
    )


@pytest.mark.parametrize("model", ["gpt-4o", "o3"])
def test_openai_total_above_its_parts_is_flagged_not_reinterpreted(model: str) -> None:
    usage = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 650}
    call = parse_call(
        "/v1/chat/completions", _compat_request(model), _compat_usage(usage, model), JSON
    )
    assert call.provider is Provider.OPENAI
    assert (call.output_tokens, call.reasoning_tokens, call.total_tokens) == (50, None, 650)
    assert Anomaly.USAGE_TOTAL_MISMATCH in call.anomalies


def test_openai_total_tokens_is_kept_and_checked() -> None:
    call = OpenAIChatParser().parse(oai.REQUEST, oai.RESPONSE, JSON)
    assert call.total_tokens == 1163
    assert Anomaly.USAGE_TOTAL_MISMATCH not in call.anomalies


@pytest.mark.parametrize(
    ("usage", "flags"),
    [
        # no total: nothing to check, nothing inferred
        ({"prompt_tokens": 100, "completion_tokens": 50}, ()),
        # a total that is not a count is unknown and flagged as such
        (
            {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": -1},
            (Anomaly.BAD_USAGE_COUNT,),
        ),
        (
            {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": "650"},
            (Anomaly.BAD_USAGE_COUNT,),
        ),
        (
            {"prompt_tokens": None, "completion_tokens": 50, "total_tokens": 650},
            (),
        ),
    ],
)
def test_gemini_compat_partial_usage_infers_nothing(
    usage: dict[str, Any], flags: tuple[Anomaly, ...]
) -> None:
    call = parse_call(
        "/v1beta/openai/chat/completions", _compat_request(), _compat_usage(usage), JSON
    )
    assert call.output_tokens == 50
    assert call.reasoning_tokens is None
    assert call.anomalies == flags


def test_gemini_compat_absurd_gap_is_kept_within_the_count_limit() -> None:
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": MAX_TOKEN_COUNT}
    call = parse_call(
        "/v1beta/openai/chat/completions", _compat_request(), _compat_usage(usage), JSON
    )
    assert (call.output_tokens, call.reasoning_tokens) == (MAX_TOKEN_COUNT, MAX_TOKEN_COUNT)


def test_gemini_compat_thought_signature_is_counted_once_per_call() -> None:
    def chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
        doc = {
            "model": "gemini-2.5-flash",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return b"data: " + _dumps(doc) + b"\n\n"

    signed = {"google": {"thought_signature": "c2ln"}}
    body = (
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "a",
                        "function": {"name": "f", "arguments": "{}"},
                        "extra_content": signed,
                    },
                    {"index": 1, "id": "b", "function": {"name": "g", "arguments": "{}"}},
                ]
            }
        )
        + chunk({"tool_calls": [{"index": 0, "extra_content": signed}]})
        + chunk({}, "tool_calls")
        + b"data: [DONE]\n\n"
    )
    call = parse_call("/v1beta/openai/chat/completions", _compat_request(stream=True), body, SSE)
    assert call.parse_error is None
    assert [t.name for t in call.tool_calls] == ["f", "g"]
    assert call.thought_signatures == 1
    assert call.hidden_reasoning is True


def test_gemini_compat_error_list_is_a_provider_error() -> None:
    call = parse_call(
        "/v1beta/openai/chat/completions", _compat_request(), b"[" + gem.ERROR + b"]", JSON
    )
    assert call.parse_error == "provider error: API key not valid. Please pass a valid API key."
    assert call.provider is Provider.GEMINI


# --------------------------------------------------------------------------- OpenAI audit


def test_openai_reasoning_tokens_and_cached_tokens() -> None:
    call = OpenAIChatParser().parse(oai.REQUEST, oai.RESPONSE, JSON)
    assert call.reasoning_tokens == 12
    assert call.cache_read_tokens == 1024
    assert call.input_tokens == 1117  # cached tokens are already inside
    assert call.context_tokens == 1117
    assert call.refusal is None


def test_openai_o_series_reasoning_without_text_is_hidden() -> None:
    doc = json.loads(_compat_reply("Answer.", model="o3"))
    doc["usage"]["completion_tokens_details"] = {"reasoning_tokens": 256}
    call = parse_call("/v1/chat/completions", _compat_request("o3"), _dumps(doc), JSON)
    assert call.provider is Provider.OPENAI
    assert call.reasoning == ""
    assert call.reasoning_tokens == 256
    assert call.hidden_reasoning is True


def test_openai_zero_reasoning_tokens_is_not_hidden_reasoning() -> None:
    doc = json.loads(_compat_reply("Answer.", model="gpt-4o"))
    doc["usage"]["completion_tokens_details"] = {"reasoning_tokens": 0}
    call = parse_call("/v1/chat/completions", _compat_request("gpt-4o"), _dumps(doc), JSON)
    assert call.reasoning_tokens == 0
    assert call.hidden_reasoning is False


def test_openai_message_refusal() -> None:
    reply = _compat_reply(None, model="gpt-4o", refusal="I can't help with that.")  # type: ignore[arg-type]
    call = parse_call("/v1/chat/completions", _compat_request("gpt-4o"), reply, JSON)
    assert call.refusal == "message.refusal: I can't help with that."
    assert call.text == ""


def test_openai_streamed_refusal_is_joined_and_bounded() -> None:
    long_tail = "x" * 1000

    def chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
        doc = {
            "model": "gpt-4o",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return b"data: " + _dumps(doc) + b"\n\n"

    body = (
        chunk({"role": "assistant", "content": None, "refusal": "I can't "})
        + chunk({"refusal": "help. " + long_tail})
        + chunk({}, "stop")
        + b"data: [DONE]\n\n"
    )
    call = parse_call("/v1/chat/completions", _compat_request("gpt-4o", stream=True), body, SSE)
    assert call.refusal is not None
    assert call.refusal.startswith("message.refusal: I can't help. xxx")
    assert len(call.refusal) == len("message.refusal: ") + 300


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1beta/openai/chat/completions"])
def test_openai_content_filter_stop_is_a_refusal(path: str) -> None:
    reply = _compat_reply("", finish_reason="content_filter")
    call = parse_call(path, _compat_request(), reply, JSON)
    assert call.refusal == "finish_reason: content_filter"
    assert call.stop_reason == "content_filter"


@pytest.mark.parametrize("refusal", [None, "", 5, ["x"], {"a": "b"}])
def test_openai_refusal_that_is_not_text_is_ignored(refusal: object) -> None:
    reply = _compat_reply("ok", model="gpt-4o", refusal=refusal)
    call = parse_call("/v1/chat/completions", _compat_request("gpt-4o"), reply, JSON)
    assert call.refusal is None


def test_openai_whole_reply_without_usage_is_unknown_and_flagged() -> None:
    doc = json.loads(_compat_reply(model="gpt-4o"))
    del doc["usage"]
    call = parse_call("/v1/chat/completions", _compat_request("gpt-4o"), _dumps(doc), JSON)
    assert (call.input_tokens, call.output_tokens, call.reasoning_tokens) == (None, None, None)
    assert Anomaly.USAGE_MISSING in call.anomalies


def test_openai_stream_that_asked_for_usage_but_got_none() -> None:
    body = oai.STREAM_TWO_TOOLS.replace(
        oai.STREAM_TWO_TOOLS[
            oai.STREAM_TWO_TOOLS.rindex(b"data: {") : oai.STREAM_TWO_TOOLS.rindex(b"data: [DONE]")
        ],
        b"",
    )
    assert b'"usage"' not in body
    call = OpenAIChatParser().parse(oai.STREAM_REQUEST, body, SSE)
    assert call.parse_error is None
    assert (call.input_tokens, call.output_tokens) == (None, None)
    assert Anomaly.USAGE_MISSING in call.anomalies


def test_openai_stream_that_did_not_ask_for_usage_is_unknown_but_not_flagged() -> None:
    call = OpenAIChatParser().parse(oai.REQUEST, oai.STREAM_REASONING_NO_USAGE, SSE)
    assert (call.input_tokens, call.output_tokens) == (None, None)
    assert Anomaly.USAGE_MISSING not in call.anomalies


def test_openai_cut_off_stream_is_not_also_usage_missing() -> None:
    body = oai.STREAM_TWO_TOOLS[: oai.STREAM_TWO_TOOLS.index(b"data: [DONE]")]
    body = body[: body.rindex(b"data: {")]
    call = OpenAIChatParser().parse(oai.STREAM_REQUEST, body, SSE)
    assert call.parse_error == "truncated stream: no [DONE]"
    assert Anomaly.USAGE_MISSING not in call.anomalies


# --------------------------------------------------------------------------- Anthropic audit


def test_anthropic_thinking_signatures_and_redaction() -> None:
    for body, ctype in ((anth.RESPONSE, JSON), (anth.STREAM, SSE)):
        call = AnthropicMessagesParser().parse(anth.REQUEST, body, ctype)
        assert call.provider is Provider.ANTHROPIC
        assert call.thought_signatures == 1
        assert call.redacted_reasoning == 1
        assert "[redacted]" in call.reasoning
        assert call.hidden_reasoning is True  # part of the reasoning is unreadable
        assert call.reasoning_tokens is None  # Anthropic does not report them


def test_anthropic_cache_tokens_add_to_the_context() -> None:
    call = AnthropicMessagesParser().parse(anth.REQUEST, anth.RESPONSE, JSON)
    assert (call.input_tokens, call.cache_read_tokens, call.cache_write_tokens) == (12, 5000, 300)
    assert call.context_tokens == 5312


def test_anthropic_thinking_with_a_signature_but_no_text_is_hidden() -> None:
    doc = {
        "model": "claude-sonnet-4-5",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "EqQB"},
            {"type": "text", "text": "Done."},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 5, "output_tokens": 50},
    }
    call = AnthropicMessagesParser().parse(anth.REQUEST, _dumps(doc), JSON)
    assert call.reasoning == ""
    assert call.thought_signatures == 1
    assert call.hidden_reasoning is True


def test_anthropic_signature_delta_and_start_signature_count_once() -> None:
    events = [
        {"type": "message_start", "message": {"model": "m", "usage": {"input_tokens": 1}}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": "a"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "t"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "b"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "c"},
        },
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 3},
        },
        {"type": "message_stop"},
    ]
    body = b"".join(b"data: " + _dumps(e) + b"\n\n" for e in events)
    call = AnthropicMessagesParser().parse(anth.REQUEST, body, SSE)
    assert call.thought_signatures == 1
    assert call.reasoning == "t"


@pytest.mark.parametrize("streamed", [False, True])
def test_anthropic_refusal_stop_reason(streamed: bool) -> None:
    if streamed:
        events = [
            {
                "type": "message_start",
                "message": {"model": "m", "usage": {"input_tokens": 7, "output_tokens": 1}},
            },
            {
                "type": "message_delta",
                "delta": {"stop_reason": "refusal"},
                "usage": {"output_tokens": 0},
            },
            {"type": "message_stop"},
        ]
        body = b"".join(b"data: " + _dumps(e) + b"\n\n" for e in events)
    else:
        body = _dumps(
            {
                "model": "m",
                "content": [],
                "stop_reason": "refusal",
                "usage": {"input_tokens": 7, "output_tokens": 0},
            }
        )
    call = AnthropicMessagesParser().parse(anth.REQUEST, body, None)
    assert call.refusal == "stop_reason: refusal"
    assert (call.input_tokens, call.output_tokens) == (7, 0)


@pytest.mark.parametrize("stop", ["end_turn", "max_tokens", "tool_use", "pause_turn", "REFUSAL"])
def test_anthropic_other_stops_are_not_refusals(stop: str) -> None:
    body = _dumps({"model": "m", "content": [], "stop_reason": stop, "usage": {"input_tokens": 1}})
    assert AnthropicMessagesParser().parse(anth.REQUEST, body, JSON).refusal is None


def test_anthropic_whole_reply_without_usage_is_unknown_and_flagged() -> None:
    body = _dumps(
        {"model": "m", "content": [{"type": "text", "text": "x"}], "stop_reason": "end_turn"}
    )
    call = AnthropicMessagesParser().parse(anth.REQUEST, body, JSON)
    assert (call.input_tokens, call.output_tokens) == (None, None)
    assert Anomaly.USAGE_MISSING in call.anomalies


def test_anthropic_stream_without_a_final_count_keeps_output_unknown() -> None:
    """``message_start`` carries a placeholder output count; it is never the answer."""
    events = [
        {
            "type": "message_start",
            "message": {"model": "m", "usage": {"input_tokens": 9, "output_tokens": 1}},
        },
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        {"type": "message_stop"},
    ]
    body = b"".join(b"data: " + _dumps(e) + b"\n\n" for e in events)
    call = AnthropicMessagesParser().parse(anth.REQUEST, body, SSE)
    assert (call.input_tokens, call.output_tokens) == (9, None)
    assert Anomaly.USAGE_MISSING not in call.anomalies


def test_anthropic_stream_with_no_usage_at_all_is_flagged() -> None:
    events = [{"type": "message_start", "message": {"model": "m"}}, {"type": "message_stop"}]
    body = b"".join(b"data: " + _dumps(e) + b"\n\n" for e in events)
    call = AnthropicMessagesParser().parse(anth.REQUEST, body, SSE)
    assert (call.input_tokens, call.output_tokens) == (None, None)
    assert Anomaly.USAGE_MISSING in call.anomalies


def test_anthropic_server_tools_count_blocks_or_usage_whichever_is_larger() -> None:
    doc = {
        "model": "m",
        "content": [
            {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "x"}},
            {"type": "web_search_tool_result", "tool_use_id": "s1", "content": []},
            {"type": "text", "text": "found"},
        ],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 1,
            "output_tokens": 1,
            "server_tool_use": {"web_search_requests": 3, "web_fetch_requests": "x"},
        },
    }
    call = AnthropicMessagesParser().parse(anth.REQUEST, _dumps(doc), JSON)
    assert call.server_tool_calls == 3
    assert Anomaly.SERVER_TOOL_USE in call.anomalies
    assert call.tool_calls == ()  # never mistaken for the agent's own tool calls


def test_anthropic_mcp_tool_use_is_a_server_tool() -> None:
    doc = {
        "model": "m",
        "content": [
            {"type": "mcp_tool_use", "id": "m1", "name": "x", "server_name": "s", "input": {}}
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    call = AnthropicMessagesParser().parse(anth.REQUEST, _dumps(doc), JSON)
    assert call.server_tool_calls == 1


def test_anthropic_zero_server_tool_usage_is_no_anomaly() -> None:
    body = _dumps(
        {
            "model": "m",
            "content": [],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "server_tool_use": {"web_search_requests": 0},
            },
        }
    )
    call = AnthropicMessagesParser().parse(anth.REQUEST, body, JSON)
    assert call.server_tool_calls == 0
    assert call.anomalies == ()


# --------------------------------------------------------------------------- a mixed run


def test_summary_of_a_three_provider_run() -> None:
    calls = [
        parse_call("/v1/messages", anth.REQUEST, anth.RESPONSE, JSON, seq=0),
        parse_call("/v1/chat/completions", oai.REQUEST, oai.RESPONSE, JSON, seq=1),
        parse_call(gem.PATH, gem.REQUEST, gem.RESPONSE, JSON, seq=2),
        parse_call(
            "/v1beta/openai/chat/completions", _compat_request(), _compat_reply(), JSON, seq=3
        ),
        parse_call("/v1/embeddings", b"{}", b"{}", JSON, seq=4),
    ]
    run = RunTelemetry.from_calls("run_mixed", calls)
    assert run.calls_by_provider == {"anthropic": 1, "gemini": 2, "openai": 1, "unknown": 1}
    assert run.calls_by_format == {
        "anthropic_messages": 1,
        "gemini_generate": 1,
        "openai_chat": 2,
        "unknown": 1,
    }
    assert run.reasoning_tokens == 12 + 120
    # OpenAI and native Gemini; the compatible reply adds up, so it reports no thinking
    assert run.calls_with_reasoning_tokens == 2
    assert run.calls_with_hidden_reasoning == 1  # the Anthropic call's redacted block
    assert run.calls_refused == 0
    assert run.server_tool_calls == 0
    assert run.anomalies == {}
    assert run.cache_read_tokens == 5000 + 1024 + 256
    assert run.peak_input_tokens == 5312


def test_an_all_anthropic_run_does_not_read_as_zero_thinking() -> None:
    calls = [
        parse_call("/v1/messages", anth.REQUEST, anth.RESPONSE, JSON, seq=0),
        parse_call("/v1/messages", anth.REQUEST, anth.RESPONSE, JSON, seq=1),
    ]
    run = RunTelemetry.from_calls("run_claude", calls)
    assert all(c.reasoning_tokens is None for c in calls)
    # 0 here is a sum over no reports: the count says nobody reported it
    assert (run.reasoning_tokens, run.calls_with_reasoning_tokens) == (0, 0)
