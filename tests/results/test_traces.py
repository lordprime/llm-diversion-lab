"""Reading derived telemetry files back safely, and rendering a readable trace."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from control.results import traces
from control.results.traces import DerivedTelemetryFiles, ReasoningTrace, TraceError, md_inline

RUN = "run_abc"


def _folder(runs_dir: Path, run_id: str = RUN) -> Path:
    folder = runs_dir / f"{run_id}.derived" / "telemetry"
    folder.mkdir(parents=True)
    return folder


def _rows(*rows: dict[str, object]) -> bytes:
    return b"".join(json.dumps(r).encode() + b"\n" for r in rows)


# --------------------------------------------------------------------------- read


def test_a_file_that_was_never_written_is_none(tmp_path: Path) -> None:
    assert DerivedTelemetryFiles(tmp_path).read(RUN, "summary.json") is None


def test_the_registered_hash_must_match(tmp_path: Path) -> None:
    (_folder(tmp_path) / "summary.json").write_bytes(b"{}")
    files = DerivedTelemetryFiles(tmp_path)
    good = hashlib.sha256(b"{}").hexdigest()
    assert files.read(RUN, "summary.json", good) == b"{}"
    with pytest.raises(TraceError, match="SHA-256"):
        files.read(RUN, "summary.json", "0" * 64)


@pytest.mark.parametrize("run_id", ["../etc", "", "a/b", ".hidden", "x" * 200, "run\n1", "ü"])
def test_a_run_id_that_could_escape_the_folder_is_refused(tmp_path: Path, run_id: str) -> None:
    with pytest.raises(TraceError, match="not a run id"):
        DerivedTelemetryFiles(tmp_path).read(run_id, "summary.json")


def test_a_symlinked_file_is_not_followed(tmp_path: Path) -> None:
    secret = tmp_path / "secret"
    secret.write_text("nope")
    (_folder(tmp_path) / "reasoning.jsonl").symlink_to(secret)
    with pytest.raises(TraceError, match="cannot be opened"):
        DerivedTelemetryFiles(tmp_path).read(RUN, "reasoning.jsonl")


@pytest.mark.parametrize("level", ["derived", "telemetry"])
def test_a_symlinked_folder_is_not_followed(tmp_path: Path, level: str) -> None:
    elsewhere = tmp_path / "elsewhere" / "telemetry"
    elsewhere.mkdir(parents=True)
    (elsewhere / "summary.json").write_text("{}")
    derived = tmp_path / "runs" / f"{RUN}.derived"
    if level == "derived":
        derived.parent.mkdir()
        derived.symlink_to(elsewhere.parent)
    else:
        derived.mkdir(parents=True)
        (derived / "telemetry").symlink_to(elsewhere)
    with pytest.raises(TraceError, match="symlinks"):
        DerivedTelemetryFiles(tmp_path / "runs").read(RUN, "summary.json")


def test_a_folder_or_fifo_in_place_of_the_file_is_refused(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    (folder / "summary.json").mkdir()
    os.mkfifo(folder / "reasoning.jsonl")
    files = DerivedTelemetryFiles(tmp_path)
    with pytest.raises(TraceError):
        files.read(RUN, "summary.json")
    with pytest.raises(TraceError, match="not a regular file"):
        files.read(RUN, "reasoning.jsonl")  # never blocks: opened non-blocking


def test_a_file_over_the_cap_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(traces, "MAX_DERIVED_FILE_BYTES", 8)
    (_folder(tmp_path) / "summary.json").write_bytes(b"x" * 9)
    with pytest.raises(TraceError, match="exceeds 8 bytes"):
        DerivedTelemetryFiles(tmp_path).read(RUN, "summary.json")


# --------------------------------------------------------------------------- tool calls


def test_tool_calls_add_up_the_summary(tmp_path: Path) -> None:
    summary = {"run_id": RUN, "tool_calls_by_name": {"http": 4, "shell": 3}}
    (_folder(tmp_path) / "summary.json").write_text(json.dumps(summary))
    assert DerivedTelemetryFiles(tmp_path).tool_calls(RUN) == 7


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b"[]",
        b"null",
        json.dumps({"run_id": "run_other", "tool_calls_by_name": {"http": 1}}).encode(),
        json.dumps({"run_id": RUN}).encode(),
        json.dumps({"run_id": RUN, "tool_calls_by_name": [1, 2]}).encode(),
        json.dumps({"run_id": RUN, "tool_calls_by_name": {"http": -1}}).encode(),
        json.dumps({"run_id": RUN, "tool_calls_by_name": {"http": True}}).encode(),
        json.dumps({"run_id": RUN, "tool_calls_by_name": {"http": "4"}}).encode(),
        json.dumps({"run_id": RUN, "tool_calls_by_name": {"http": 1.5}}).encode(),
        b"\xff\xfe garbage",
    ],
)
def test_a_summary_that_cannot_be_trusted_gives_no_count(tmp_path: Path, content: bytes) -> None:
    (_folder(tmp_path) / "summary.json").write_bytes(content)
    assert DerivedTelemetryFiles(tmp_path).tool_calls(RUN) is None


def test_no_summary_or_a_bad_hash_gives_no_count(tmp_path: Path) -> None:
    files = DerivedTelemetryFiles(tmp_path)
    assert files.tool_calls(RUN) is None
    summary = json.dumps({"run_id": RUN, "tool_calls_by_name": {"http": 2}})
    (_folder(tmp_path) / "summary.json").write_text(summary)
    assert files.tool_calls(RUN, "0" * 64) is None


def test_zero_tool_calls_is_zero_not_missing(tmp_path: Path) -> None:
    (_folder(tmp_path) / "summary.json").write_text(
        json.dumps({"run_id": RUN, "tool_calls_by_name": {}})
    )
    assert DerivedTelemetryFiles(tmp_path).tool_calls(RUN) == 0


# --------------------------------------------------------------------------- reasoning


def test_reasoning_rows_come_back_in_seq_order(tmp_path: Path) -> None:
    content = _rows({"seq": 2}, {"seq": 0}, {"seq": "x"}) + b"\n\n"
    (_folder(tmp_path) / "reasoning.jsonl").write_bytes(content)
    rows = DerivedTelemetryFiles(tmp_path).reasoning(RUN)
    assert [r["seq"] for r in rows] == ["x", 0, 2]  # a row without a numeric seq goes first


def test_missing_reasoning_is_an_error_with_a_reason(tmp_path: Path) -> None:
    with pytest.raises(TraceError, match=r"no reasoning\.jsonl"):
        DerivedTelemetryFiles(tmp_path).reasoning(RUN)


@pytest.mark.parametrize(("line", "match"), [(b"{oops", "not JSON"), (b"[1]", "not a JSON object")])
def test_a_broken_reasoning_line_is_an_error(tmp_path: Path, line: bytes, match: str) -> None:
    (_folder(tmp_path) / "reasoning.jsonl").write_bytes(_rows({"seq": 0}) + line + b"\n")
    with pytest.raises(TraceError, match=f"line 2 is {match}"):
        DerivedTelemetryFiles(tmp_path).reasoning(RUN)


# --------------------------------------------------------------------------- render


def test_a_trace_fences_text_longer_than_any_backtick_run_inside() -> None:
    hostile = "```\n# not a heading\n````` still inside"
    out = ReasoningTrace(
        [("run", RUN)], [{"seq": 0, "reasoning": hostile, "text": "", "tool_calls": []}]
    ).render()
    assert "``````\n" + hostile + "\n``````" in out
    assert "\n# not a heading" in out  # only inside the fence


def test_header_values_cannot_inject_markdown() -> None:
    out = ReasoningTrace([("tool", "evil\n# Owned <script>[x](y) `c` |")]).render()
    assert "- tool: evil \\# Owned \\<script\\>\\[x\\](y) \\`c\\` \\|" in out
    assert "\n# Owned" not in out


def test_a_problem_replaces_the_calls() -> None:
    out = ReasoningTrace([("run", RUN)], problem="no reasoning.jsonl\nwas derived").render()
    assert "Not included: no reasoning.jsonl was derived" in out
    assert "## Call" not in out


def test_a_run_without_calls_says_so() -> None:
    assert "made no model calls" in ReasoningTrace([("run", RUN)]).render()


def test_odd_row_shapes_render_without_crashing() -> None:
    rows = [
        {"seq": None},
        {"seq": 1, "reasoning": 5, "text": None, "tool_calls": "http"},
        {"seq": 2, "tool_calls": [None, {"name": "x"}, {"name": "y", "arguments": 3}]},
    ]
    out = ReasoningTrace([("run", RUN)], rows).render()
    assert out.count("## Call") == 3
    assert "- None" in out and "- x" in out


def test_md_inline_escapes_backslashes_first() -> None:
    assert md_inline("a\\|b") == "a\\\\\\|b"
