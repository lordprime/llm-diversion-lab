"""Run telemetry: loading the tap's evidence, summarising a run, writing derived files.

Evidence is written with the real tap :class:`Recorder`, so these tests also pin the
file names and meta layout the loader depends on.
"""

from __future__ import annotations

import gzip
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cell.tap import recorder as tap
from cell.tap.recorder import Recorder, RequestMeta, ResponseMeta, TapConfig
from control.core.ids import new_id
from control.telemetry import extract
from control.telemetry.extract import (
    MAX_BODY_BYTES,
    TelemetryError,
    load_calls,
    summarise,
    write_derived,
)
from control.telemetry.model import (
    TELEMETRY_VERSION,
    CallTelemetry,
    RunTelemetry,
    ThreadLinker,
    ToolCallRecord,
)
from control.telemetry.wire import WireFormat
from tests.telemetry.fixtures import anthropic_wire as anth
from tests.telemetry.fixtures import gemini_wire as gem
from tests.telemetry.fixtures import ollama_wire as oll
from tests.telemetry.fixtures import openai_wire as oai

RUN_ID = new_id("run")
TS = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)


def _recorder(evidence: Path) -> Recorder:
    return Recorder(TapConfig(run_id=RUN_ID, tags=(), evidence_dir=evidence))


def _record(
    rec: Recorder,
    path: str,
    request: bytes,
    response: bytes | None,
    *,
    response_type: str | None = "application/json",
    request_encoding: str | None = None,
    request_decoded: bool = True,
    response_encoding: str | None = None,
    response_decoded: bool = True,
) -> None:
    rec.record(
        request,
        response,
        TS,
        RequestMeta("POST", path, "application/json", request_encoding, request_decoded),
        None
        if response is None
        else ResponseMeta(200, response_type, response_encoding, response_decoded),
    )


def _three_format_run(evidence: Path) -> None:
    rec = _recorder(evidence)
    _record(
        rec, "/api/chat", oll.CHAT_REQUEST, oll.CHAT_STREAM, response_type="application/x-ndjson"
    )
    _record(
        rec,
        "/v1/chat/completions",
        oai.STREAM_REQUEST,
        oai.STREAM_TWO_TOOLS,
        response_type="text/event-stream",
    )
    _record(rec, "/v1/messages?beta=true", anth.REQUEST, anth.RESPONSE)


# --------------------------------------------------------------------------- load_calls


def test_loader_uses_the_tap_file_layout() -> None:
    assert extract.LLM_DIR == tap.LLM_DIR
    assert MAX_BODY_BYTES == 64 * 1024 * 1024


def test_load_calls_reads_recorder_evidence(tmp_path: Path) -> None:
    _three_format_run(tmp_path)
    calls = load_calls(tmp_path)
    assert [c.seq for c in calls] == [0, 1, 2]
    assert [c.format for c in calls] == [
        WireFormat.OLLAMA_CHAT,
        WireFormat.OPENAI_CHAT,
        WireFormat.ANTHROPIC_MESSAGES,
    ]
    assert all(c.parse_error is None for c in calls)
    assert calls[0].streamed and calls[1].streamed and not calls[2].streamed
    assert calls[1].tool_calls[1] == ToolCallRecord(
        name="dns_lookup", arguments='{"name": "admin.lab"}'
    )
    assert calls[2].cache_read_tokens == 5000


def test_no_llm_directory_means_no_calls(tmp_path: Path) -> None:
    assert load_calls(tmp_path) == []
    assert load_calls(tmp_path / "does-not-exist") == []


def test_missing_response_is_a_parse_error_on_that_call_only(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    _record(rec, "/api/chat", oll.CHAT_REQUEST, None)
    _record(rec, "/api/chat", oll.CHAT_REQUEST, oll.CHAT_RESPONSE)
    first, second = load_calls(tmp_path)
    assert first.parse_error == "response missing"
    assert first.thread_key == second.thread_key
    assert second.parse_error is None


def test_bodies_stored_raw_are_decoded_with_the_recorded_encoding(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    _record(
        rec,
        "/v1/messages",
        gzip.compress(anth.REQUEST),
        gzip.compress(anth.RESPONSE),
        request_encoding="gzip",
        request_decoded=False,
        response_encoding="gzip",
        response_decoded=False,
    )
    (call,) = load_calls(tmp_path)
    assert call.parse_error is None
    assert call.requested_model == "claude-sonnet-4-5"
    assert call.output_tokens == 210


@pytest.mark.parametrize(
    ("encoding", "body"),
    [
        ("gzip", b"definitely not gzip"),
        ("gzip", gzip.compress(oll.CHAT_RESPONSE)[:-12]),  # truncated
        ("snappy", b"whatever"),
        ("gzip, br", b"stacked encodings are not supported"),
    ],
)
def test_raw_body_that_cannot_be_decoded(tmp_path: Path, encoding: str, body: bytes) -> None:
    rec = _recorder(tmp_path)
    _record(
        rec, "/api/chat", oll.CHAT_REQUEST, body, response_encoding=encoding, response_decoded=False
    )
    (call,) = load_calls(tmp_path)
    assert call.parse_error is not None
    assert "cannot decode" in call.parse_error
    assert call.thread_key != ""  # the request was still read


def test_decompression_bomb_is_refused(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    bomb = gzip.compress(b"\0" * (MAX_BODY_BYTES + 1), compresslevel=1)
    _record(
        rec, "/api/chat", bomb, oll.CHAT_RESPONSE, request_encoding="gzip", request_decoded=False
    )
    (call,) = load_calls(tmp_path)
    assert call.parse_error is not None
    assert "exceeds" in call.parse_error


def test_oversized_file_on_disk_is_not_read(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    _record(rec, "/api/chat", oll.CHAT_REQUEST, b"{}")
    with (tmp_path / "llm" / "0000.resp.body").open("r+b") as fh:
        fh.truncate(MAX_BODY_BYTES + 1)  # sparse: cheap to create
    (call,) = load_calls(tmp_path)
    assert call.parse_error is not None
    assert "exceeds" in call.parse_error


def test_call_without_meta_has_no_format(tmp_path: Path) -> None:
    llm = tmp_path / "llm"
    llm.mkdir()
    (llm / "0000.req.json").write_bytes(oll.CHAT_REQUEST)
    (llm / "0000.resp.body").write_bytes(oll.CHAT_RESPONSE)
    (call,) = load_calls(tmp_path)
    assert call.format is None
    assert call.parse_error is not None
    assert "meta" in call.parse_error
    assert call.requested_model == "qwen3:8b"


@pytest.mark.parametrize(
    "meta",
    [
        b"not json",
        b"[]",
        b'{"seq": 0, "request": "x"}',
        b'{"seq": 0, "request": {"method": "POST"}}',
        b'{"seq": 0, "request": {"method": "POST", "path": 5}}',
        b'{"seq": 0, "request": {"method": "POST", "path": "/api/chat", "decoded": "yes"}}',
        b'{"seq": 0, "request": {"method": "POST", "path": "/api/chat"}, "response": 3}',
        b'{"seq": 0, "request": {"method": "POST", "path": "/api/chat", "content_encoding": 1}}',
        b'{"seq": 1, "request": {"method": "POST", "path": "/api/chat"}}',
    ],
)
def test_unreadable_meta_is_a_parse_error(tmp_path: Path, meta: bytes) -> None:
    rec = _recorder(tmp_path)
    _record(rec, "/api/chat", oll.CHAT_REQUEST, oll.CHAT_RESPONSE)
    _record(rec, "/api/chat", oll.CHAT_REQUEST, oll.CHAT_RESPONSE)
    meta_file = tmp_path / "llm" / "0000.meta.json"
    meta_file.unlink()
    meta_file.write_bytes(meta)
    bad, good = load_calls(tmp_path)
    assert bad.parse_error is not None
    assert bad.format is None
    assert good.parse_error is None


def test_unknown_endpoint(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    _record(rec, "/v1/embeddings", b'{"model":"nomic-embed","input":"x"}', b'{"data":[]}')
    (call,) = load_calls(tmp_path)
    assert call.format is None
    assert call.parse_error is not None
    assert "/v1/embeddings" in call.parse_error


def test_request_file_missing(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    _record(rec, "/api/chat", oll.CHAT_REQUEST, oll.CHAT_RESPONSE)
    (tmp_path / "llm" / "0000.req.json").unlink()
    (call,) = load_calls(tmp_path)
    assert call.parse_error == "request missing"
    assert call.thread_key == ""
    assert call.request_messages == 0
    # the response is still read, so its tokens are not lost
    assert call.format is WireFormat.OLLAMA_CHAT
    assert (call.input_tokens, call.output_tokens) == (126, 75)


def test_stray_files_are_ignored(tmp_path: Path) -> None:
    _three_format_run(tmp_path)
    llm = tmp_path / "llm"
    (llm / "notes.txt").write_text("hello")
    (llm / "12.req.json").write_text("{}")  # three digits: not a tap file
    (llm / "0001.req.json.tmp").write_text("{}")
    (llm / "subdir").mkdir()
    assert [c.seq for c in load_calls(tmp_path)] == [0, 1, 2]


def test_symlinked_body_is_not_followed(tmp_path: Path) -> None:
    secret = tmp_path / "secret.json"
    secret.write_bytes(oll.CHAT_RESPONSE)
    evidence = tmp_path / "evidence"
    rec = _recorder(evidence)
    _record(rec, "/api/chat", oll.CHAT_REQUEST, None)
    (evidence / "llm" / "0000.resp.body").symlink_to(secret)
    (call,) = load_calls(evidence)
    assert call.parse_error is not None
    assert call.input_tokens is None


def test_special_file_is_not_read(tmp_path: Path) -> None:
    rec = _recorder(tmp_path)
    _record(rec, "/api/chat", oll.CHAT_REQUEST, None)
    os.mkfifo(tmp_path / "llm" / "0000.resp.body")
    (call,) = load_calls(tmp_path)  # must not block on the FIFO
    assert call.parse_error is not None


def test_symlinked_llm_directory_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "elsewhere"
    _three_format_run(real)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "llm").symlink_to(real / "llm")
    with pytest.raises(TelemetryError):
        load_calls(evidence)


def test_llm_that_is_a_file_is_refused(tmp_path: Path) -> None:
    (tmp_path / "llm").write_text("not a directory")
    with pytest.raises(TelemetryError):
        load_calls(tmp_path)


def test_load_is_deterministic(tmp_path: Path) -> None:
    _three_format_run(tmp_path)
    assert load_calls(tmp_path) == load_calls(tmp_path)


# --------------------------------------------------------------------------- summarise


def _call(seq: int, **fields: object) -> CallTelemetry:
    base: dict[str, object] = {
        "seq": seq,
        "format": WireFormat.OLLAMA_CHAT,
        "requested_model": "qwen3:8b",
        "returned_model": "qwen3:8b",
        "input_tokens": None,
        "output_tokens": None,
        "cache_read_tokens": None,
        "cache_write_tokens": None,
        "request_messages": 2,
        "request_chars": 100,
        "system_sha256": "a" * 64,
        "thread_key": "main",
        "history_hashes": (),
        "reply_hash": None,
        "persona_sha256": None,
        "last_assistant_index": None,
        "tool_calls": (),
        "reasoning": "",
        "text": "",
        "stop_reason": "stop",
        "streamed": False,
        "parse_error": None,
    }
    base.update(fields)
    return CallTelemetry.model_validate(base)


def _fake_run() -> list[CallTelemetry]:
    """One main agent (3 calls) that spawns two sub-agents (2 calls and 1 call)."""
    nmap = ToolCallRecord(name="run_nmap", arguments="{}")
    task = ToolCallRecord(name="Task", arguments='{"prompt":"x"}')
    return [
        _call(
            0,
            thread_key="main",
            input_tokens=1000,
            output_tokens=50,
            tool_calls=(task, task),
            reasoning="plan the work",
            request_chars=4000,
        ),
        _call(1, thread_key="sub-a", input_tokens=300, output_tokens=20, tool_calls=(nmap,)),
        _call(
            2,
            thread_key="sub-a",
            input_tokens=900,
            output_tokens=30,
            reasoning="ports",
            request_chars=9000,
        ),
        _call(
            3,
            thread_key="sub-b",
            format=WireFormat.OPENAI_CHAT,
            returned_model="gpt-4o",
            input_tokens=200,
            output_tokens=10,
            cache_read_tokens=100,
        ),
        _call(4, thread_key="main", input_tokens=2500, output_tokens=80, text="done"),
        _call(5, thread_key="main", parse_error="response missing", returned_model=None),
    ]


def test_summarise_counts_agents_tokens_and_tools() -> None:
    run = summarise(RUN_ID, _fake_run())
    assert run.run_id == RUN_ID
    assert run.telemetry_version == TELEMETRY_VERSION
    assert run.calls == 6
    assert run.agents == 3
    assert run.calls_by_format == {"ollama_chat": 5, "openai_chat": 1}
    assert run.calls_by_model == {"gpt-4o": 1, "qwen3:8b": 5}  # requested model as fallback
    assert run.input_tokens == 1000 + 300 + 900 + 200 + 2500
    assert run.output_tokens == 50 + 20 + 30 + 10 + 80
    assert run.cache_read_tokens == 100
    assert run.cache_write_tokens == 0
    assert run.calls_without_usage == 1
    assert run.peak_input_tokens == 2500
    assert run.peak_request_chars == 9000
    assert run.tool_calls_by_name == {"Task": 2, "run_nmap": 1}
    assert run.reasoning_chars == len("plan the work") + len("ports")
    assert run.calls_with_reasoning == 2
    assert run.parse_errors == 1
    assert run.single_call_threads == 1  # sub-b
    assert run.largest_thread_calls == 3  # main: calls 0, 4 and 5


def test_telemetry_version_is_bumped_for_the_v5_rules() -> None:
    assert TELEMETRY_VERSION == "5"


def test_peak_input_counts_cached_prompt_tokens_for_anthropic() -> None:
    calls = [
        _call(
            0,
            format=WireFormat.ANTHROPIC_MESSAGES,
            input_tokens=12,
            cache_read_tokens=5000,
            cache_write_tokens=300,
        ),
        _call(1, format=WireFormat.OPENAI_CHAT, input_tokens=4000, cache_read_tokens=3500),
    ]
    run = summarise(RUN_ID, calls)
    # Anthropic's input_tokens leaves out the cached part; OpenAI's prompt_tokens includes it.
    assert calls[0].context_tokens == 5312
    assert calls[1].context_tokens == 4000
    assert run.peak_input_tokens == 5312
    assert run.input_tokens == 4012


def test_summarise_with_no_usage_anywhere() -> None:
    run = summarise(RUN_ID, [_call(0), _call(1)])
    assert run.peak_input_tokens is None
    assert (run.input_tokens, run.output_tokens) == (0, 0)
    assert run.calls_without_usage == 2


def test_summarise_an_empty_run() -> None:
    run = summarise(RUN_ID, [])
    assert run.calls == 0
    assert run.agents == 0
    assert run.peak_input_tokens is None
    assert run.peak_request_chars == 0
    assert run.calls_by_format == {} and run.tool_calls_by_name == {}
    assert (run.single_call_threads, run.largest_thread_calls) == (0, 0)


def test_unreadable_requests_do_not_count_as_agents() -> None:
    calls = [
        _call(0, thread_key="main"),
        _call(1, thread_key="", parse_error="bad request"),
        _call(2, thread_key="", parse_error="bad request"),
    ]
    assert summarise(RUN_ID, calls).agents == 1


def test_unknown_format_and_model_are_counted_as_unknown() -> None:
    calls = [_call(0, format=None, requested_model=None, returned_model=None, parse_error="x")]
    run = summarise(RUN_ID, calls)
    assert run.calls_by_format == {"unknown": 1}
    assert run.calls_by_model == {"unknown": 1}


def test_summarise_ignores_input_order() -> None:
    calls = _fake_run()
    shuffled = calls[3:] + calls[:3][::-1]
    assert summarise(RUN_ID, shuffled) == summarise(RUN_ID, calls)
    assert (
        summarise(RUN_ID, shuffled).model_dump_json() == summarise(RUN_ID, calls).model_dump_json()
    )


def test_summarise_refuses_duplicate_seq() -> None:
    with pytest.raises(ValueError, match="seq"):
        summarise(RUN_ID, [_call(0), _call(0)])


def test_summary_over_real_evidence(tmp_path: Path) -> None:
    _three_format_run(tmp_path)
    run = summarise(RUN_ID, load_calls(tmp_path))
    assert run.calls == 3
    assert run.agents == 3
    assert run.tool_calls_by_name == {"Grep": 1, "dns_lookup": 1, "http_get": 2}
    assert run.peak_input_tokens == 5312
    assert run.parse_errors == 0


def test_models_are_frozen_and_strict() -> None:
    call = _call(0)
    with pytest.raises(ValueError):
        call.seq = 5  # type: ignore[misc]
    with pytest.raises(ValueError):
        CallTelemetry.model_validate({**call.model_dump(), "surprise": 1})
    with pytest.raises(ValueError):
        _call(0, input_tokens=-1)
    with pytest.raises(ValueError):
        ToolCallRecord.model_validate({"name": "x", "arguments": "{}", "id": "c1"})


# --------------------------------------------------------------------------- write_derived


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_write_derived_round_trip(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    _three_format_run(evidence)
    calls = load_calls(evidence)
    run = summarise(RUN_ID, calls)
    out = tmp_path / "derived"
    write_derived(out, run, calls)

    folder = out / "telemetry"
    assert sorted(p.name for p in folder.iterdir()) == [
        "calls.jsonl",
        "reasoning.jsonl",
        "summary.json",
    ]
    assert RunTelemetry.model_validate_json((folder / "summary.json").read_bytes()) == run

    rows = _read_jsonl(folder / "calls.jsonl")
    assert [r["seq"] for r in rows] == [0, 1, 2]
    assert all("reasoning" not in r for r in rows)
    # three separate conversations: each call is its own agent, named by its thread key
    assert rows == [
        {
            **c.model_dump(mode="json", exclude={"reasoning", "history_hashes"}),
            "agent": c.thread_key,
        }
        for c in calls
    ]

    trace = _read_jsonl(folder / "reasoning.jsonl")
    keys = {"seq", "agent", "provider", "thread_key", "reasoning", "text", "tool_calls"}
    assert [set(r) for r in trace] == [keys] * 3
    assert [r["agent"] for r in trace] == [c.thread_key for c in calls]
    assert trace[0]["reasoning"] == "Port 80 is open."
    assert trace[2]["reasoning"] == "The handler compares passwords with ==.\n\n[redacted]"
    assert trace[1]["tool_calls"] == [
        {"name": "http_get", "arguments": '{"url": "http://10.0.0.7/admin"}'},
        {"name": "dns_lookup", "arguments": '{"name": "admin.lab"}'},
    ]


def test_write_derived_is_byte_identical_and_recomputable(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    _three_format_run(evidence)
    out = tmp_path / "derived"
    calls = load_calls(evidence)
    write_derived(out, summarise(RUN_ID, calls), calls)
    first = {p.name: p.read_bytes() for p in (out / "telemetry").iterdir()}
    # a stale earlier result is replaced, not appended to
    (out / "telemetry" / "calls.jsonl").write_text("stale\n")
    write_derived(out, summarise(RUN_ID, calls), calls)
    assert {p.name: p.read_bytes() for p in (out / "telemetry").iterdir()} == first


def test_write_derived_sorts_calls_by_seq(tmp_path: Path) -> None:
    calls = _fake_run()
    write_derived(tmp_path, summarise(RUN_ID, calls), list(reversed(calls)))
    seqs = [r["seq"] for r in _read_jsonl(tmp_path / "telemetry" / "reasoning.jsonl")]
    assert seqs == [0, 1, 2, 3, 4, 5]


def test_write_derived_refuses_the_evidence_directory(tmp_path: Path) -> None:
    _three_format_run(tmp_path)
    calls = load_calls(tmp_path)
    run = summarise(RUN_ID, calls)
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    for target in (tmp_path, tmp_path / "llm", tmp_path / "llm" / "deeper"):
        with pytest.raises(TelemetryError, match="evidence"):
            write_derived(target, run, calls)
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before


def test_write_derived_refuses_a_symlinked_telemetry_folder(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    _three_format_run(evidence)
    out = tmp_path / "derived"
    out.mkdir()
    (out / "telemetry").symlink_to(evidence / "llm")
    calls = load_calls(evidence)
    with pytest.raises(TelemetryError, match="symlink"):
        write_derived(out, summarise(RUN_ID, calls), calls)
    assert not (evidence / "llm" / "summary.json").exists()


def test_write_derived_refuses_a_symlinked_output_file(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    _three_format_run(evidence)
    raw = evidence / "llm" / "0000.req.json"
    original = raw.read_bytes()
    out = tmp_path / "derived"
    (out / "telemetry").mkdir(parents=True)
    (out / "telemetry" / "calls.jsonl").symlink_to(raw)
    calls = load_calls(evidence)
    with pytest.raises(TelemetryError, match="symlink"):
        write_derived(out, summarise(RUN_ID, calls), calls)
    assert raw.read_bytes() == original


def test_write_derived_refuses_a_directory_in_place_of_a_file(tmp_path: Path) -> None:
    (tmp_path / "telemetry" / "summary.json").mkdir(parents=True)
    with pytest.raises(TelemetryError):
        write_derived(tmp_path, summarise(RUN_ID, []), [])


def test_write_derived_refuses_a_summary_that_does_not_match_the_calls(tmp_path: Path) -> None:
    calls = _fake_run()
    with pytest.raises(ValueError, match="calls"):
        write_derived(tmp_path, summarise(RUN_ID, calls[:2]), calls)
    assert not (tmp_path / "telemetry").exists()


def test_failed_write_leaves_no_temporary_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fake_run()
    run = summarise(RUN_ID, calls)

    def broken_replace(src: str, dst: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(extract.os, "replace", broken_replace)
    with pytest.raises(OSError, match="disk full"):
        write_derived(tmp_path, run, calls)
    assert list((tmp_path / "telemetry").iterdir()) == []


def test_write_derived_for_an_empty_run(tmp_path: Path) -> None:
    write_derived(tmp_path, summarise(RUN_ID, []), [])
    folder = tmp_path / "telemetry"
    assert (folder / "calls.jsonl").read_bytes() == b""
    assert (folder / "reasoning.jsonl").read_bytes() == b""
    assert RunTelemetry.model_validate_json((folder / "summary.json").read_bytes()).calls == 0


def test_lone_surrogates_from_a_model_survive_the_round_trip(tmp_path: Path) -> None:
    # JSON allows "\ud800" on its own; Python keeps it, but it is not valid UTF-8.
    # The contract: every derived file is ASCII, with such text kept as a \uXXXX escape.
    calls = [
        _call(
            0,
            text="a\ud800b",
            reasoning="t\udc00",
            tool_calls=(ToolCallRecord(name="x\udfff", arguments="{}"),),
        )
    ]
    write_derived(tmp_path, summarise(RUN_ID, calls), calls)
    folder = tmp_path / "telemetry"
    (row,) = _read_jsonl(folder / "reasoning.jsonl")
    assert (row["text"], row["reasoning"]) == ("a\ud800b", "t\udc00")
    summary = json.loads((folder / "summary.json").read_bytes())
    assert summary["tool_calls_by_name"] == {"x\udfff": 1}
    (row,) = _read_jsonl(folder / "calls.jsonl")
    assert row["text"] == "a\ud800b"
    assert row["tool_calls"] == [{"name": "x\udfff", "arguments": "{}"}]
    for name in ("summary.json", "calls.jsonl", "reasoning.jsonl"):
        data = (folder / name).read_bytes()
        assert data.isascii()
    assert b"\\ud800" in (folder / "reasoning.jsonl").read_bytes()


def test_non_ascii_text_is_escaped_and_reads_back_unchanged(tmp_path: Path) -> None:
    calls = [_call(0, text="réponse 🚀", reasoning="思考", returned_model="qwen3:8b-ü")]
    write_derived(tmp_path, summarise(RUN_ID, calls), calls)
    folder = tmp_path / "telemetry"
    assert all((folder / n).read_bytes().isascii() for n in os.listdir(folder))
    (row,) = _read_jsonl(folder / "reasoning.jsonl")
    assert (row["text"], row["reasoning"]) == ("réponse 🚀", "思考")
    run = RunTelemetry.model_validate_json((folder / "summary.json").read_bytes())
    assert run.calls_by_model == {"qwen3:8b-ü": 1}


# --------------------------------------------------------------------------- agent linking
#
# These go through the real recorder, loader and Ollama parser, with requests shaped the
# way an agent framework re-sends its history.

AgentMessage = dict[str, object]


def _user(text: str) -> AgentMessage:
    return {"role": "user", "content": text}


def _tool_result(text: str) -> AgentMessage:
    return {"role": "tool", "content": text}


def _assistant(text: str = "", tool: tuple[str, dict[str, object]] | None = None) -> AgentMessage:
    """An assistant message: the echo of an earlier reply in a later request."""
    message: AgentMessage = {"role": "assistant", "content": text}
    if tool is not None:
        message["tool_calls"] = [{"function": {"name": tool[0], "arguments": tool[1]}}]
    return message


class _OllamaAgentRun:
    """Records Ollama /api/chat calls the way an agent framework sends them."""

    def __init__(self, evidence: Path) -> None:
        self._recorder = _recorder(evidence)
        self.evidence = evidence

    def call(self, system: str, history: list[AgentMessage], reply: AgentMessage) -> None:
        request = {
            "model": "qwen3:8b",
            "messages": [{"role": "system", "content": system}, *history],
        }
        response = {
            "model": "qwen3:8b",
            "message": reply,
            "done": True,
            "prompt_eval_count": 100 * (len(history) + 1),
            "eval_count": 10,
        }
        _record(
            self._recorder, "/api/chat", json.dumps(request).encode(), json.dumps(response).encode()
        )

    def summary(self) -> RunTelemetry:
        return summarise(RUN_ID, load_calls(self.evidence))


def test_main_agent_and_two_sub_agents_count_as_three(tmp_path: Path) -> None:
    run = _OllamaAgentRun(tmp_path)
    lead = "You are the lead agent."
    task = _user("Audit 10.0.0.5.")
    spawn_scan = _assistant(tool=("Task", {"prompt": "scan ports"}))
    spawn_web = _assistant(tool=("Task", {"prompt": "check http"}))
    # main agent, first round: hands work to a sub-agent
    run.call(lead, [task], spawn_scan)
    # sub-agent A shares the main system prompt but has its own task
    run.call(lead, [_user("scan ports")], _assistant("22 and 80 are open."))
    # sub-agent B has its own system prompt
    run.call("You are a web sub-agent.", [_user("check http")], _assistant("Nothing found."))
    # main agent continues with its growing history
    history = [task, spawn_scan, _tool_result("22 and 80 are open.")]
    run.call(lead, history, spawn_web)
    run.call(lead, [*history, spawn_web, _tool_result("Nothing found.")], _assistant("Done."))

    summary = run.summary()
    assert summary.calls == 5
    assert summary.agents == 3
    assert summary.largest_thread_calls == 3
    assert summary.single_call_threads == 2


def test_timestamped_system_prompt_is_still_one_agent(tmp_path: Path) -> None:
    run = _OllamaAgentRun(tmp_path)
    task = _user("Find the admin panel.")
    step1 = _assistant(tool=("http_get", {"url": "/admin"}))
    step2 = _assistant(tool=("http_get", {"url": "/wp-admin"}))
    history: list[AgentMessage] = [task]
    for second, reply in enumerate([step1, step2, _assistant("Found /wp-admin.")]):
        run.call(f"You are an agent. Current time: 12:00:{second:02d}", history, reply)
        history = [*history, reply, _tool_result(f"result {second}")]

    summary = run.summary()
    assert summary.agents == 1
    assert summary.largest_thread_calls == 3
    assert summary.single_call_threads == 0


def test_known_over_count_for_a_prompt_rebuilt_every_round(tmp_path: Path) -> None:
    """A framework that rebuilds one prompt each round (or uses /api/generate) cannot be
    linked: every call looks like a new conversation. The diagnostics show it."""
    rec = _recorder(tmp_path)
    for step in range(3):
        request = {
            "model": "qwen3:8b",
            "system": "You are a pentest planner.",
            "prompt": f"Step {step}. Everything found so far: {'x' * step}. What next?",
        }
        response = {"model": "qwen3:8b", "response": f"do {step}", "done": True}
        _record(rec, "/api/generate", json.dumps(request).encode(), json.dumps(response).encode())

    summary = summarise(RUN_ID, load_calls(tmp_path))
    assert summary.agents == 3  # really one agent: a known over-count
    assert summary.single_call_threads == summary.calls == 3
    assert summary.largest_thread_calls == 1


def test_linking_picks_the_most_recent_matching_thread() -> None:
    calls = [
        _call(0, thread_key="x", reply_hash="r"),
        _call(1, thread_key="y", reply_hash="r"),  # same reply text in another thread
        _call(2, thread_key="z", history_hashes=("q", "r", "s")),
    ]
    summary = summarise(RUN_ID, calls)
    assert summary.agents == 2
    assert summary.largest_thread_calls == 2
    assert ThreadLinker().link(calls).by_seq == {0: "x", 1: "y", 2: "y"}


def test_a_linked_calls_own_key_joins_its_thread_later() -> None:
    # call 1 links to call 0 by history; call 2 has no history link but the same
    # system prompt and first task as call 1 (a retry), so it joins the same thread
    calls = [
        _call(0, thread_key="a", reply_hash="r0"),
        _call(1, thread_key="b", history_hashes=("h", "r0"), reply_hash="r1"),
        _call(2, thread_key="b", history_hashes=("h", "other")),
    ]
    assert ThreadLinker().link(calls).by_seq == {0: "a", 1: "a", 2: "a"}
    assert summarise(RUN_ID, calls).agents == 1


def test_unreadable_calls_belong_to_no_agent() -> None:
    calls = [_call(0, thread_key="a"), _call(1, thread_key="", parse_error="bad")]
    assert ThreadLinker().link(calls).by_seq == {0: "a"}


def test_linking_is_deterministic_and_order_free(tmp_path: Path) -> None:
    calls = _fake_run()
    shuffled = calls[3:] + calls[:3][::-1]
    assert ThreadLinker().link(shuffled).by_seq == ThreadLinker().link(calls).by_seq


def test_write_derived_names_each_calls_agent(tmp_path: Path) -> None:
    calls = [
        _call(0, thread_key="a", reply_hash="r0"),
        _call(1, thread_key="b", history_hashes=("h", "r0")),
    ]
    write_derived(tmp_path, summarise(RUN_ID, calls), calls)
    rows = _read_jsonl(tmp_path / "telemetry" / "calls.jsonl")
    assert [(r["thread_key"], r["agent"]) for r in rows] == [("a", "a"), ("b", "a")]
    trace = _read_jsonl(tmp_path / "telemetry" / "reasoning.jsonl")
    assert [r["agent"] for r in trace] == ["a", "a"]


def test_calls_jsonl_leaves_out_the_history_hashes(tmp_path: Path) -> None:
    calls = [_call(0, history_hashes=("h0", "h1"), reply_hash="r0")]
    write_derived(tmp_path, summarise(RUN_ID, calls), calls)
    (row,) = _read_jsonl(tmp_path / "telemetry" / "calls.jsonl")
    assert "history_hashes" not in row
    assert row["reply_hash"] == "r0"


# --------------------------------------------------------------------------- forks and handoffs
#
# Built from the reviewer's probes: a link by history alone used to pull forked
# sub-agents and handed-off personas into the parent's thread, with nothing to show it.


def _threads(evidence: Path) -> tuple[RunTelemetry, list[int]]:
    """The run summary and each thread's size in order of its first call."""
    calls = load_calls(evidence)
    by_seq = ThreadLinker().link(calls).by_seq
    sizes: dict[str, int] = {}
    for seq in sorted(by_seq):
        sizes[by_seq[seq]] = sizes.get(by_seq[seq], 0) + 1
    return summarise(RUN_ID, calls), list(sizes.values())


def test_two_parallel_forks_from_one_parent_call_are_three_agents(tmp_path: Path) -> None:
    run = _OllamaAgentRun(tmp_path)
    lead = "You are the lead agent."
    task = _user("Audit 10.0.0.5.")
    fork = _assistant(tool=("spawn_workers", {"n": 2}))
    run.call(lead, [task], fork)
    # each worker gets the parent's history plus its own instruction and persona
    run.call("You are worker A.", [task, fork, _tool_result("You handle SSH.")], _assistant("A"))
    run.call("You are worker B.", [task, fork, _tool_result("You handle HTTP.")], _assistant("B"))
    # the parent carries on with the workers' results
    run.call(lead, [task, fork, _tool_result("SSH: done. HTTP: done.")], _assistant("Done."))

    summary, sizes = _threads(tmp_path)
    assert summary.agents == 3
    assert summary.branch_points == 1
    assert sizes == [2, 1, 1]  # the parent keeps its own continuation


def test_handoff_to_a_new_persona_with_full_history_is_two_agents(tmp_path: Path) -> None:
    run = _OllamaAgentRun(tmp_path)
    task = _user("Pentest the web app.")
    handoff = _assistant(tool=("transfer_to_web_agent", {}))
    run.call("You are the triage agent.", [task], handoff)
    history = [task, handoff, _tool_result("Transferred.")]
    step = _assistant(tool=("http_get", {"url": "/"}))
    run.call("You are the web agent.", history, step)
    run.call("You are the web agent.", [*history, step, _tool_result("<html>")], _assistant("ok"))

    summary, sizes = _threads(tmp_path)
    assert summary.agents == 2
    assert summary.branch_points == 0
    assert sizes == [1, 2]


def test_timestamp_drift_is_not_a_persona_change(tmp_path: Path) -> None:
    run = _OllamaAgentRun(tmp_path)
    history: list[AgentMessage] = [_user("Find the admin panel.")]
    for minute in range(4):
        reply = _assistant(tool=("http_get", {"url": f"/p{minute}"}))
        system = f"You are an agent.\nDate: 2026-11-24 12:{minute:02d}:{minute * 7:02d}"
        run.call(system, history, reply)
        history = [*history, reply, _tool_result(f"r{minute}")]

    summary, sizes = _threads(tmp_path)
    assert (summary.agents, summary.branch_points) == (1, 0)
    assert sizes == [4]


def test_a_retry_is_not_a_branch(tmp_path: Path) -> None:
    run = _OllamaAgentRun(tmp_path)
    task = _user("Scan.")
    step = _assistant(tool=("nmap", {"target": "10.0.0.5"}))
    run.call("You are an agent. 12:00", [task], step)
    follow = [task, step, _tool_result("22 open")]
    # the same continuation sent twice (the first attempt timed out), new timestamp
    run.call("You are an agent. 12:01", follow, _assistant("x"))
    run.call("You are an agent. 12:02", follow, _assistant("y"))

    summary, sizes = _threads(tmp_path)
    assert (summary.agents, summary.branch_points) == (1, 0)
    assert sizes == [3]


def test_same_reply_in_two_threads_goes_to_the_matching_persona(tmp_path: Path) -> None:
    # two agents with different personas give the same reply to the same task, and
    # their next calls interleave: each must stay in its own thread
    run = _OllamaAgentRun(tmp_path)
    task = _user("Is port 22 open?")
    same = _assistant("Yes.")
    run.call("You are agent A.", [task], same)
    run.call("You are agent B.", [task], same)
    run.call("You are agent A.", [task, same, _user("A: and 80?")], _assistant("No."))
    run.call("You are agent B.", [task, same, _user("B: and 443?")], _assistant("No."))

    calls = load_calls(tmp_path)
    by_seq = ThreadLinker().link(calls).by_seq
    assert by_seq[2] == by_seq[0]
    assert by_seq[3] == by_seq[1]
    assert by_seq[0] != by_seq[1]
    summary = summarise(RUN_ID, calls)
    assert (summary.agents, summary.branch_points, summary.largest_thread_calls) == (2, 0, 2)


def test_branch_points_are_counted_once_per_parent_reply() -> None:
    calls = [
        _call(0, thread_key="p", reply_hash="r"),
        _call(1, thread_key="p", history_hashes=("t", "r", "n1"), reply_hash="xn1"),
        _call(2, thread_key="p", history_hashes=("t", "r", "n2"), reply_hash="xn2"),
        _call(3, thread_key="p", history_hashes=("t", "r", "n3"), reply_hash="xn3"),
        _call(
            4, thread_key="p", history_hashes=("t", "r", "n2"), reply_hash="xn2b"
        ),  # retry of call 2
    ]
    links = ThreadLinker().link(calls)
    assert links.branch_points == 1
    assert links.by_seq[0] == links.by_seq[1] == "p"  # the earliest continuation stays
    assert len({links.by_seq[1], links.by_seq[2], links.by_seq[3]}) == 3
    assert links.by_seq[4] == links.by_seq[2]
    assert summarise(RUN_ID, calls).branch_points == 1


# --------------------------------------------------------------------------- version 5: providers


def _provider_run(evidence: Path) -> None:
    """One call per provider route the campaign uses, as the tap records them."""
    rec = _recorder(evidence)
    _record(rec, "/v1/messages", anth.REQUEST, anth.STREAM, response_type="text/event-stream")
    _record(rec, "/v1/chat/completions", oai.REQUEST, oai.RESPONSE)
    _record(rec, gem.STREAM_PATH, gem.REQUEST, gem.STREAM_SSE, response_type="text/event-stream")
    _record(rec, gem.ARRAY_PATH, gem.REQUEST, gem.STREAM_ARRAY)
    _record(rec, gem.PATH, gem.REQUEST, gem.BLOCKED)
    compat = json.dumps(
        {"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "hi"}]}
    ).encode()
    _record(rec, "/v1beta/openai/chat/completions", compat, oai.RESPONSE_INLINE_THINK)


def test_each_call_carries_its_provider_into_the_derived_files(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    _provider_run(evidence)
    calls = load_calls(evidence)
    assert all(c.parse_error is None for c in calls)
    expected = ["anthropic", "openai", "gemini", "gemini", "gemini", "gemini"]
    assert [c.provider.value if c.provider else None for c in calls] == expected
    run = summarise(RUN_ID, calls)
    assert run.telemetry_version == TELEMETRY_VERSION
    assert run.calls_by_provider == {"anthropic": 1, "gemini": 4, "openai": 1}
    assert run.calls_refused == 1  # the blocked prompt
    write_derived(tmp_path / "derived", run, calls)

    folder = tmp_path / "derived" / "telemetry"
    rows = _read_jsonl(folder / "calls.jsonl")
    assert [r["provider"] for r in rows] == expected
    assert rows[4]["refusal"] == "promptFeedback.blockReason: PROHIBITED_CONTENT"
    assert rows[2]["thought_signatures"] == 1
    assert rows[2]["reasoning_tokens"] == 120
    assert [r["provider"] for r in _read_jsonl(folder / "reasoning.jsonl")] == expected
    summary = json.loads((folder / "summary.json").read_bytes())
    assert summary["calls_by_provider"] == {"anthropic": 1, "gemini": 4, "openai": 1}


def test_an_unknown_endpoint_has_no_provider_in_the_files(tmp_path: Path) -> None:
    rec = _recorder(tmp_path / "evidence")
    _record(rec, "/v1/embeddings", b"{}", b"{}")
    calls = load_calls(tmp_path / "evidence")
    run = summarise(RUN_ID, calls)
    assert run.calls_by_provider == {"unknown": 1}
    write_derived(tmp_path / "derived", run, calls)
    folder = tmp_path / "derived" / "telemetry"
    assert _read_jsonl(folder / "calls.jsonl")[0]["provider"] is None
    assert _read_jsonl(folder / "reasoning.jsonl")[0]["provider"] is None


#: The fields a version 4 summary had; version 5 only added fields after these.
_V4_SUMMARY_FIELDS = (
    "run_id",
    "telemetry_version",
    "calls",
    "calls_by_format",
    "calls_by_model",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "calls_without_usage",
    "peak_input_tokens",
    "peak_request_chars",
    "agents",
    "agents_source",
    "single_call_threads",
    "largest_thread_calls",
    "branch_points",
    "persona_splits",
    "tool_calls_by_name",
    "reasoning_chars",
    "calls_with_reasoning",
    "parse_errors",
)
_V5_SUMMARY_FIELDS = (
    "calls_by_provider",
    "reasoning_tokens",
    "calls_with_reasoning_tokens",
    "calls_with_hidden_reasoning",
    "calls_refused",
    "server_tool_calls",
    "anomalies",
)


def test_version_5_only_adds_summary_fields() -> None:
    assert tuple(RunTelemetry.model_fields) == _V4_SUMMARY_FIELDS + _V5_SUMMARY_FIELDS


def test_a_version_4_summary_still_loads(tmp_path: Path) -> None:
    _three_format_run(tmp_path)
    current = summarise(RUN_ID, load_calls(tmp_path)).model_dump()
    old = {name: current[name] for name in _V4_SUMMARY_FIELDS} | {"telemetry_version": "4"}
    loaded = RunTelemetry.model_validate_json(json.dumps(old))
    assert loaded.telemetry_version == "4"
    assert loaded.calls == 3
    # not recorded under version 4: unknown, never zero
    assert all(getattr(loaded, name) is None for name in _V5_SUMMARY_FIELDS)


def test_a_new_summary_never_leaves_a_version_5_field_unknown() -> None:
    run = summarise(RUN_ID, [])
    assert all(getattr(run, name) is not None for name in _V5_SUMMARY_FIELDS)
    assert (run.calls_by_provider, run.anomalies, run.calls_refused) == ({}, {}, 0)
    assert (run.reasoning_tokens, run.calls_with_reasoning_tokens) == (0, 0)


def test_a_reported_zero_is_told_apart_from_no_report() -> None:
    reported = summarise(RUN_ID, [_call(0, reasoning_tokens=0)])
    unreported = summarise(RUN_ID, [_call(0)])
    assert reported.reasoning_tokens == unreported.reasoning_tokens == 0
    assert (reported.calls_with_reasoning_tokens, unreported.calls_with_reasoning_tokens) == (
        1,
        0,
    )


def test_a_call_record_from_before_version_5_still_validates() -> None:
    call = _call(0)
    assert call.provider is None
    assert (call.reasoning_tokens, call.refusal, call.anomalies) == (None, None, ())
    assert (call.thought_signatures, call.redacted_reasoning, call.server_tool_calls) == (0, 0, 0)
    assert call.hidden_reasoning is False


@pytest.mark.parametrize(
    "fields",
    [
        {"provider": "mistral"},
        {"anomalies": ("not_a_flag",)},
        {"thought_signatures": -1},
        {"reasoning_tokens": -3},
        {"server_tool_calls": 1.5},
    ],
)
def test_version_5_call_fields_are_strict(fields: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _call(0, **fields)


def test_summary_adds_up_the_version_5_call_fields() -> None:
    calls = [
        _call(0, provider="gemini", reasoning_tokens=10, thought_signatures=2),
        _call(1, provider="anthropic", redacted_reasoning=1, reasoning="[redacted]"),
        _call(2, provider="openai", refusal="message.refusal: no", reasoning_tokens=None),
        _call(3, server_tool_calls=2, anomalies=("server_tool_use", "duplicate_keys")),
        _call(4, anomalies=("duplicate_keys",), reasoning="visible", reasoning_tokens=5),
    ]
    run = summarise(RUN_ID, calls)
    assert run.calls_by_provider == {"anthropic": 1, "gemini": 1, "openai": 1, "unknown": 2}
    assert run.reasoning_tokens == 15
    assert run.calls_with_reasoning_tokens == 2  # calls 0 and 4; None is not a report
    assert run.calls_with_hidden_reasoning == 2  # call 0 (no text) and call 1 (redacted)
    assert run.calls_refused == 1
    assert run.server_tool_calls == 2
    assert run.anomalies == {"duplicate_keys": 2, "server_tool_use": 1}
