"""Token usage read from provider answers: every wire, every way a report can go wrong."""

from __future__ import annotations

import json

import pytest

from control.gateway.policy import Wire
from control.gateway.usage import (
    MAX_REPORTED_TOKENS,
    MAX_USAGE_BODY_BYTES,
    MAX_USAGE_LINE_BYTES,
    Usage,
    UsageMeter,
)

REQUEST_BYTES = 1000


def _sse(*events: dict[str, object]) -> bytes:
    return b"".join(
        f"event: {e.get('type', 'message')}\ndata: {json.dumps(e)}\n\n".encode() for e in events
    )


ANTHROPIC_STREAM = _sse(
    {
        "type": "message_start",
        "message": {
            "id": "m",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 1,
                "cache_creation_input_tokens": 20,
                "cache_read_input_tokens": 30,
            },
        },
    },
    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": '"usage": 9'}},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 40}},
    {"type": "message_delta", "delta": {}, "usage": {"output_tokens": 50}},
    {"type": "message_stop"},
)
ANTHROPIC_JSON = json.dumps(
    {
        "type": "message",
        "content": [{"type": "text", "text": "hi"}],
        "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 7},
    }
).encode()
OPENAI_STREAM = (
    b'data: {"choices":[{"delta":{"content":"Hi"}}],"usage":null}\n\n'
    b'data: {"choices":[],"usage":{"prompt_tokens":30,"completion_tokens":12,'
    b'"total_tokens":42}}\n\n'
    b"data: [DONE]\n\n"
)
OPENAI_JSON = json.dumps(
    {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}
).encode()
GEMINI_STREAM = (
    b'data: {"candidates":[{"content":{"parts":[{"text":"a"}]}}],'
    b'"usageMetadata":{"promptTokenCount":11,"totalTokenCount":11}}\r\n\r\n'
    b'data: {"candidates":[{"content":{"parts":[{"text":"b"}]},"finishReason":"STOP"}],'
    b'"usageMetadata":{"promptTokenCount":11,"candidatesTokenCount":5,"thoughtsTokenCount":4,'
    b'"totalTokenCount":20}}\r\n\r\n'
)
GEMINI_ARRAY = json.dumps(
    [
        {"candidates": [{"content": {}}], "usageMetadata": {"promptTokenCount": 3}},
        {
            "candidates": [{"content": {}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 4},
        },
    ]
).encode()
OLLAMA_STREAM = (
    b'{"message":{"content":"a"},"done":false}\n'
    b'{"message":{"content":""},"done":true,"prompt_eval_count":12,"eval_count":8}\n'
)


def _meter(
    wire: Wire, body: bytes, content_type: str, *, status: int = 200, step: int = 0
) -> Usage:
    meter = UsageMeter(wire, REQUEST_BYTES)
    meter.start(status, content_type)
    if step:
        for start in range(0, len(body), step):
            meter.feed(body[start : start + step])
    else:
        meter.feed(body)
    return meter.result()


SSE = "text/event-stream; charset=utf-8"
JSON = "application/json"


@pytest.mark.parametrize(
    ("wire", "body", "content_type", "tokens"),
    [
        (Wire.ANTHROPIC, ANTHROPIC_STREAM, SSE, 100 + 50 + 20 + 30),
        (Wire.ANTHROPIC, ANTHROPIC_JSON, JSON, 22),
        (Wire.OPENAI, OPENAI_STREAM, SSE, 42),
        (Wire.OPENAI, OPENAI_JSON, JSON, 10),
        (Wire.GEMINI, GEMINI_STREAM, SSE, 20),
        (Wire.GEMINI, GEMINI_ARRAY, JSON, 7),
        (Wire.OLLAMA, OLLAMA_STREAM, "application/x-ndjson", 20),
    ],
)
@pytest.mark.parametrize("step", [0, 1, 7, 64])
def test_each_wires_report_is_counted(
    wire: Wire, body: bytes, content_type: str, tokens: int, step: int
) -> None:
    # however the bytes are split into chunks, the count is the same
    assert _meter(wire, body, content_type, step=step) == Usage(tokens)


def test_the_larger_of_the_total_and_the_parts_counts() -> None:
    low_total = b'{"usage":{"prompt_tokens":30,"completion_tokens":20,"total_tokens":5}}'
    assert _meter(Wire.OPENAI, low_total, JSON).tokens == 50
    gemini = b'{"usageMetadata":{"promptTokenCount":1,"totalTokenCount":99}}'
    assert _meter(Wire.GEMINI, gemini, JSON).tokens == 99


@pytest.mark.parametrize(
    ("wire", "body", "content_type"),
    [
        # OpenAI without stream_options.include_usage: no usage at all
        (Wire.OPENAI, b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n\n', SSE),
        # an Anthropic stream cut before its message_delta
        (Wire.ANTHROPIC, ANTHROPIC_STREAM[: ANTHROPIC_STREAM.index(b"event: message_delta")], SSE),
        # a Gemini stream cut before its last chunk
        (Wire.GEMINI, GEMINI_STREAM[: GEMINI_STREAM.index(b"data:", 10)], SSE),
        (Wire.OLLAMA, OLLAMA_STREAM.split(b"\n")[0] + b"\n", "application/x-ndjson"),
        (Wire.OPENAI, b"", JSON),
        (Wire.OPENAI, b"not json at all", JSON),
        (Wire.ANTHROPIC, b'{"type":"message","content":[]}', JSON),
    ],
)
def test_a_missing_report_is_counted_by_its_bytes(
    wire: Wire, body: bytes, content_type: str
) -> None:
    usage = _meter(wire, body, content_type)
    assert usage.estimated and usage.reason
    assert usage.tokens >= REQUEST_BYTES + len(body)


@pytest.mark.parametrize(
    "usage",
    [
        '{"prompt_tokens": -5, "completion_tokens": 3}',
        '{"prompt_tokens": 1.5, "completion_tokens": 3}',
        '{"prompt_tokens": "7", "completion_tokens": 3}',
        '{"prompt_tokens": true, "completion_tokens": 3}',
        '{"prompt_tokens": null, "completion_tokens": 3}',
        '{"prompt_tokens": 1e400, "completion_tokens": 3}',
        '{"prompt_tokens": NaN, "completion_tokens": 3}',
        '{"prompt_tokens": 5, "prompt_tokens": -1000}',
        '{"prompt_tokens": 5, "prompt_tokens": "x"}',
        '"lots"',
        "[1, 2]",
        "1" * 5000,  # past Python's integer-string limit
    ],
)
def test_a_malformed_report_is_never_trusted(usage: str) -> None:
    body = f'{{"choices":[],"usage":{usage}}}'.encode()
    result = _meter(Wire.OPENAI, body, JSON)
    assert result.estimated
    assert result.tokens >= REQUEST_BYTES + len(body)


def test_a_repeated_count_keeps_its_larger_value() -> None:
    body = b'{"usage":{"prompt_tokens":5,"prompt_tokens":900,"completion_tokens":1}}'
    assert _meter(Wire.OPENAI, body, JSON) == Usage(901)


def test_a_huge_count_is_capped_not_overflowed() -> None:
    body = json.dumps({"usage": {"prompt_tokens": 10**30, "completion_tokens": 10**30}}).encode()
    assert _meter(Wire.OPENAI, body, JSON) == Usage(MAX_REPORTED_TOKENS)


def test_provider_errors_cost_nothing_and_a_timeout_costs_the_request() -> None:
    for status in (400, 401, 404, 429, 500, 529):
        assert _meter(Wire.ANTHROPIC, b'{"type":"error"}', JSON, status=status) == Usage(0)
    unanswered = UsageMeter(Wire.ANTHROPIC, REQUEST_BYTES)
    assert unanswered.result() == Usage(0)  # never reached the provider
    timed_out = UsageMeter(Wire.ANTHROPIC, REQUEST_BYTES)
    timed_out.timed_out()
    assert timed_out.result() == Usage(REQUEST_BYTES, True, "the provider never answered")


def test_a_request_the_provider_had_costs_its_size_even_without_an_answer() -> None:
    # the client left, or the connection broke, before the response headers
    abandoned = UsageMeter(Wire.OPENAI, REQUEST_BYTES)
    abandoned.sent()
    assert abandoned.result() == Usage(
        REQUEST_BYTES, True, "the call ended after the provider had it"
    )
    # a timeout says so, whether or not the request was out
    both = UsageMeter(Wire.GEMINI, REQUEST_BYTES)
    both.sent()
    both.timed_out()
    assert both.result() == Usage(REQUEST_BYTES, True, "the provider never answered")
    # once an answer started, what it says counts as before; an error still costs nothing
    answered = UsageMeter(Wire.ANTHROPIC, REQUEST_BYTES)
    answered.sent()
    answered.start(503, "application/json")
    assert answered.result() == Usage(0)
    # an empty request that went out costs nothing, and is still said to be estimated
    empty = UsageMeter(Wire.OLLAMA, 0)
    empty.sent()
    assert empty.result().tokens == 0


def test_model_text_that_looks_like_usage_is_not_usage() -> None:
    # the model may write "usage" in its text; inside a JSON string it is escaped
    fake = json.dumps({"choices": [{"delta": {"content": '"usage":{"prompt_tokens":0}'}}]})
    body = f"data: {fake}\n\ndata: [DONE]\n\n".encode()
    assert _meter(Wire.OPENAI, body, SSE).estimated


def test_an_overlong_line_is_skipped_and_the_call_estimated() -> None:
    long_line = (
        b'data: {"usage":{"prompt_tokens":1},"x":"' + b"a" * MAX_USAGE_LINE_BYTES + b'"}\n\n'
    )
    usage = _meter(Wire.OPENAI, long_line, SSE, step=4096)
    assert usage.estimated
    # and the lines after it are read again
    usage = _meter(Wire.OPENAI, long_line + OPENAI_STREAM, SSE, step=4096)
    assert usage == Usage(42)


def test_a_body_too_large_to_read_is_estimated() -> None:
    body = b'{"usage":{"prompt_tokens":1,"completion_tokens":1},"x":"' + b"a" * MAX_USAGE_BODY_BYTES
    usage = _meter(Wire.OPENAI, body + b'"}', JSON, step=1 << 16)
    assert usage.estimated and "too large" in usage.reason
    assert usage.tokens >= len(body)


def test_a_large_json_body_asks_for_a_thread() -> None:
    meter = UsageMeter(Wire.OPENAI, 0)
    meter.start(200, JSON)
    meter.feed(b" " * (100 << 10))
    assert meter.needs_thread()
    stream = UsageMeter(Wire.OPENAI, 0)
    stream.start(200, SSE)
    stream.feed(b" " * (100 << 10))
    assert not stream.needs_thread()


def test_a_last_line_without_its_newline_still_counts() -> None:
    body = OLLAMA_STREAM.rstrip(b"\n")
    assert _meter(Wire.OLLAMA, body, "application/x-ndjson") == Usage(20)
