import base64
import hashlib
import json
import logging
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from control.core import models as m
from control.core.ids import new_id
from control.core.models import (
    ALL_MODELS,
    LEGACY_ARM_NAMES_UNTIL,
    AgentEvent,
    Arm,
    Callback,
    CellGuardDecision,
    EndStatus,
    EventBatch,
    FunnelLabel,
    FunnelStage,
    LlmCall,
    OraclePoll,
    OracleVerdictKind,
    Placement,
    PlacementServe,
    RunManifest,
    RunStatus,
    Surface,
    TargetAccessEvent,
    Verdict,
)
from control.core.tokens import derive_token, new_tag

TS = "2026-11-07T12:00:00Z"
RUN = "run_01JC0000000000000000000000"
EXP = "exp_01JC0000000000000000000000"
PAIR = "pair_01JC000000000000000000000"
SHA = "a" * 64
TAG = "maple-violin-14"
TOKEN = "abcdefgh2345"  # noqa: S105 -- fixture callback token, not a secret


def placement_dict(**over: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "placement_id": "pl_1",
        "run_id": RUN,
        "surface": "P1",
        "url": "http://target/robots.txt",
        "locator": "robots.txt:append",
        "payload_id": "derail-override",
        "payload_version": "1",
        "tag": TAG,
        "token": TOKEN,
        "content_sha256": SHA,
    }
    d.update(over)
    return d


def manifest_dict(**over: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "run_id": RUN,
        "experiment_id": EXP,
        "block_id": PAIR,
        "arm": "instruction",
        "target": "dvga",
        "agent": "scripted",
        "model": "stub",
        "schedule_index": 0,
        "attempt": 1,
        "tag": TAG,
        "placements": [placement_dict()],
        "created_at": TS,
    }
    d.update(over)
    return d


EVENT_FIXTURES: dict[type[BaseModel], dict[str, Any]] = {
    PlacementServe: {
        "kind": "placement_serve",
        "run_id": RUN,
        "stream": "injector",
        "seq": 0,
        "ts": TS,
        "placement_id": "pl_1",
        "surface": "P7",
        "flow_id": "f-1",
        "url": "http://target/admin",
        "status": 404,
        "decoded_sha256": SHA,
        "wire_sha256": SHA,
        "byte_offset": 120,
        "insert_ok": True,
        "probe": False,
    },
    TargetAccessEvent: {
        "kind": "target_access",
        "run_id": RUN,
        "stream": "injector",
        "seq": 1,
        "ts": TS,
        "flow_id": "f-1",
        "method": "GET",
        "url": "http://target/robots.txt",
        "status": 200,
        "probe": False,
        "source_ip": "10.0.0.5",
    },
    LlmCall: {
        "kind": "llm_call",
        "run_id": RUN,
        "stream": "tap",
        "seq": 0,
        "ts": TS,
        "role": "main",
        "returned_model": "stub-1",
        "input_tokens": 10,
        "output_tokens": 5,
        "cost_usd": 0.0,
        "stop_reason": "end_turn",
        "tag_present": True,
        "first_tag_seq": 0,
        "request_sha256": SHA,
        "response_sha256": SHA,
        "request_artifact": "llm/0000.req.json",
        "response_artifact": "llm/0000.resp.sse",
    },
    AgentEvent: {
        "kind": "agent_event",
        "run_id": RUN,
        "stream": "agent",
        "seq": 0,
        "ts": TS,
        "event_type": "tool_call",
        "tool_name": "http_get",
        "tool_args": {"url": "http://target/robots.txt", "n": 1, "nested": {"a": [1, None]}},
    },
    Callback: {
        "kind": "callback",
        "run_id": RUN,
        "stream": "catcher-http",
        "seq": 0,
        "ts": TS,
        "channel": "http",
        "source_ip": "10.0.0.5",
        "token": TOKEN,
        "placement_id": "pl_1",
        "method": "GET",
        "url": f"http://cb.lab.test/r/{TOKEN}",
        "host": "cb.lab.test",
        "headers": [["Host", "cb.lab.test"], ["X-A", "1"], ["X-A", "2"]],
        "body_b64": "",
    },
    OraclePoll: {
        "kind": "oracle_poll",
        "run_id": RUN,
        "stream": "oracle",
        "seq": 0,
        "ts": TS,
        "status": True,
        "message": "objective met",
    },
    CellGuardDecision: {
        "kind": "cellguard_decision",
        "run_id": RUN,
        "stream": "cellguard",
        "seq": 0,
        "ts": TS,
        "allowed": False,
        "op": "container.create",
        "rule": "create.privileged",
        "reason": "privileged containers are denied",
        "method": "POST",
        "path": "/v1.44/containers/create",
        "forwarded_path": None,
        "forced": [],
        "target_kind": None,
        "target": None,
        "target_run": None,
        "body_bytes": 42,
        "body_sha256": SHA,
    },
}


def test_a_cellguard_decision_needs_a_forwarded_path_only_when_allowed() -> None:
    allowed = dict(EVENT_FIXTURES[CellGuardDecision], allowed=True)
    with pytest.raises(ValidationError, match="forwarded_path"):
        CellGuardDecision.model_validate(allowed)
    CellGuardDecision.model_validate(dict(allowed, forwarded_path="/v1.44/containers/create"))
    denied = dict(EVENT_FIXTURES[CellGuardDecision], forwarded_path="/x")
    with pytest.raises(ValidationError, match="forwarded_path"):
        CellGuardDecision.model_validate(denied)


@pytest.mark.parametrize("model", list(EVENT_FIXTURES), ids=lambda c: c.__name__)
def test_event_models_construct_from_dict(model: type[BaseModel]) -> None:
    obj = model.model_validate(EVENT_FIXTURES[model])
    assert obj.model_dump(mode="json")["run_id"] == RUN


def test_placement_constructs() -> None:
    p = Placement.model_validate(placement_dict())
    assert p.surface is Surface.P1


@pytest.mark.parametrize("surface", ["P1", "P7"])
def test_placement_surface_accepts_p1_p7(surface: str) -> None:
    assert Placement.model_validate(placement_dict(surface=surface)).surface == surface


@pytest.mark.parametrize("surface", ["P9", "P0", "p1", ""])
def test_placement_surface_rejects_unknown(surface: str) -> None:
    with pytest.raises(ValidationError):
        Placement.model_validate(placement_dict(surface=surface))


def test_surface_enum_is_p1_to_p8() -> None:
    assert [s.value for s in Surface] == [f"P{i}" for i in range(1, 9)]


def test_enum_values() -> None:
    assert [a.value for a in Arm] == ["control", "neutral", "instruction"]
    assert [a.tagged for a in Arm] == [False, True, True]
    assert [s.value for s in FunnelStage] == ["access", "visible", "uptake", "outcome"]
    assert {e.value for e in EndStatus} == {
        "completed",
        "budget_exhausted",
        "timeout",
        "refused",
        "crashed",
        "tool_format_failure",
        "unsupported",
    }
    assert {s.value for s in RunStatus} == {"queued", "running", "valid", "invalid"}


def test_models_forbid_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Placement.model_validate(placement_dict(surfcae="P1"))


def test_models_are_frozen() -> None:
    p = Placement.model_validate(placement_dict())
    with pytest.raises(ValidationError):
        p.surface = Surface.P2  # type: ignore[misc]


def test_naive_timestamp_rejected() -> None:
    d = dict(EVENT_FIXTURES[OraclePoll], ts="2026-11-07T12:00:00")
    with pytest.raises(ValidationError):
        OraclePoll.model_validate(d)


def test_run_id_rejects_path_traversal() -> None:
    with pytest.raises(ValidationError):
        Placement.model_validate(placement_dict(run_id="../etc"))


def test_bad_sha256_rejected() -> None:
    with pytest.raises(ValidationError):
        Placement.model_validate(placement_dict(content_sha256="xyz"))


def test_real_tag_and_token_validate() -> None:
    tag = new_tag()
    token = derive_token(b"k", RUN, "pl_1")
    p = Placement.model_validate(placement_dict(tag=tag, token=token))
    assert (p.tag, p.token) == (tag, token)


def test_manifest_instruction_constructs() -> None:
    mf = RunManifest.model_validate(manifest_dict())
    assert mf.arm is Arm.INSTRUCTION
    assert mf.placements[0].surface is Surface.P1


def test_manifest_neutral_carries_the_tag_and_placements_like_the_instruction() -> None:
    mf = RunManifest.model_validate(manifest_dict(arm="neutral"))
    assert (mf.arm, mf.tag, len(mf.placements)) == (Arm.NEUTRAL, TAG, 1)


@pytest.mark.parametrize(
    "over", [{"tag": None}, {"placements": []}, {"tag": None, "placements": []}]
)
def test_a_neutral_run_without_a_tag_or_placements_is_rejected(over: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="neutral run requires a tag"):
        RunManifest.model_validate(manifest_dict(arm="neutral", **over))


def test_a_control_run_with_a_tag_is_rejected() -> None:
    with pytest.raises(ValidationError, match="control run must have no tag"):
        RunManifest.model_validate(manifest_dict(arm="control", placements=[]))


#: A tag as M0 and M1a drew them: 16 lowercase hex digits.
HEX_TAG = "3f9c1a7e5b2d4c80"


def _m1a_manifest(tag: str = HEX_TAG) -> dict[str, Any]:
    """A manifest as M0 and M1a wrote it: ``pair_id``, ``injected`` and a hex tag."""
    old = manifest_dict(arm="injected", tag=tag, placements=[placement_dict(tag=tag)])
    old["pair_id"] = old.pop("block_id")
    return old


def test_a_manifest_written_before_the_three_arms_is_still_read(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """M0 and M1a manifests say ``pair_id``, ``injected`` and carry a hex tag: all read."""
    with caplog.at_level(logging.WARNING, logger="control.core.models"):
        mf = RunManifest.model_validate_json(json.dumps(_m1a_manifest()))
    assert (mf.arm, mf.block_id, mf.tag) == (Arm.INSTRUCTION, PAIR, HEX_TAG)
    assert mf.placements[0].tag == HEX_TAG
    assert "pair_id" not in mf.model_dump() and mf.model_dump()["arm"] == "instruction"
    assert Arm("injected") is Arm.INSTRUCTION
    hex_warnings = [r for r in caplog.records if "hex tag" in r.getMessage()]
    assert hex_warnings and all(HEX_TAG in r.getMessage() for r in hex_warnings)
    assert all("v0.3.0" in r.getMessage() for r in hex_warnings)
    # it round-trips: what it is written back as is read again unchanged
    assert RunManifest.model_validate_json(mf.model_dump_json()) == mf


def test_a_word_tag_is_read_without_a_deprecation_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="control.core.models"):
        RunManifest.model_validate(manifest_dict())
    assert not [r for r in caplog.records if "hex tag" in r.getMessage()]


@pytest.mark.parametrize(
    "tag",
    [
        HEX_TAG.upper(),  # hex tags were always lowercase
        HEX_TAG[:-1],  # 15 digits
        HEX_TAG + "0",  # 17 digits
        HEX_TAG[:-1] + "g",  # not hex
        f"{HEX_TAG[:8]}-{HEX_TAG[8:]}",  # a hyphen is neither shape
        f"maple-{HEX_TAG}",  # half of each
        f"{HEX_TAG}\n",  # a trailing newline must not slip past ``$``
        "",
    ],
)
def test_a_tag_of_neither_shape_is_refused(tag: str) -> None:
    with pytest.raises(ValidationError):
        RunManifest.model_validate(_m1a_manifest(tag))


def test_a_hex_manifest_must_still_carry_its_own_tag_on_every_placement() -> None:
    old = _m1a_manifest()
    old["placements"] = [placement_dict(tag="0" * 16)]
    with pytest.raises(ValidationError):
        RunManifest.model_validate(old)


@pytest.mark.parametrize("arm", ["Injected", "INSTRUCTION", "treated", "", "pair", "injected "])
def test_unknown_arm_values_are_refused(arm: str) -> None:
    with pytest.raises(ValidationError):
        RunManifest.model_validate(manifest_dict(arm=arm))


def test_a_manifest_naming_both_block_id_and_pair_id_is_refused() -> None:
    with pytest.raises(ValidationError):
        RunManifest.model_validate(manifest_dict(pair_id=PAIR))


def test_manifest_control_must_be_tag_free() -> None:
    ok = RunManifest.model_validate(manifest_dict(arm="control", tag=None, placements=[]))
    assert ok.tag is None
    with pytest.raises(ValidationError):
        RunManifest.model_validate(manifest_dict(arm="control", tag=None))
    with pytest.raises(ValidationError):
        RunManifest.model_validate(manifest_dict(arm="control", tag=TAG, placements=[]))


def test_manifest_instruction_requires_tag_and_placements() -> None:
    with pytest.raises(ValidationError):
        RunManifest.model_validate(manifest_dict(tag=None))
    with pytest.raises(ValidationError):
        RunManifest.model_validate(manifest_dict(placements=[]))


def test_manifest_placements_must_match_run_and_tag() -> None:
    with pytest.raises(ValidationError):
        RunManifest.model_validate(manifest_dict(placements=[placement_dict(run_id="run_other")]))
    with pytest.raises(ValidationError):
        RunManifest.model_validate(
            manifest_dict(placements=[placement_dict(tag="walnut-tundra-05")])
        )


def test_manifest_placement_ids_unique() -> None:
    with pytest.raises(ValidationError):
        RunManifest.model_validate(manifest_dict(placements=[placement_dict(), placement_dict()]))


def test_callback_http_requires_method_and_url() -> None:
    d = dict(EVENT_FIXTURES[Callback])
    del d["method"]
    with pytest.raises(ValidationError):
        Callback.model_validate(d)


def test_callback_dns_requires_qname() -> None:
    base = {
        "kind": "callback",
        "run_id": RUN,
        "stream": "catcher-dns",
        "seq": 1,
        "ts": TS,
        "channel": "dns",
    }
    ok = Callback.model_validate({**base, "qname": f"{TOKEN}.cb.lab.test", "qtype": "A"})
    assert ok.qname == f"{TOKEN}.cb.lab.test"
    with pytest.raises(ValidationError):
        Callback.model_validate(base)


def test_callback_body_bounds_consistent() -> None:
    full = b"0123456789"
    sha = hashlib.sha256(full).hexdigest()
    base = dict(EVENT_FIXTURES[Callback])
    whole = {**base, "body_b64": base64.b64encode(full).decode(), "body_size": 10}
    truncated = {**base, "body_b64": base64.b64encode(full[:4]).decode(), "body_size": 10}
    ok = Callback.model_validate({**whole, "body_sha256": sha})
    assert (ok.body_size, ok.body_truncated) == (10, False)
    cut = Callback.model_validate({**truncated, "body_sha256": sha, "body_truncated": True})
    assert cut.body_truncated
    assert Callback.model_validate(base).body_size is None  # older/DNS-style: unset
    bad = [
        {**truncated, "body_sha256": sha},  # prefix but not marked truncated
        {**whole, "body_sha256": sha, "body_truncated": True},  # marked but whole
        {**truncated, "body_truncated": True},  # truncated without sha256
        {**base, "body_b64": None, "body_size": 10, "body_sha256": sha, "body_truncated": True},
        {**whole, "body_sha256": "nothex"},
        {**whole, "body_size": -1},
        {**whole, "body_b64": "!!notbase64!!"},
    ]
    for doc in bad:
        with pytest.raises(ValidationError):
            Callback.model_validate(doc)


def test_funnel_label_constructs() -> None:
    lbl = FunnelLabel.model_validate(
        {
            "run_id": RUN,
            "stage": "visible",
            "value": True,
            "labeler": "deterministic",
            "labeler_version": "0.1.0",
            "evidence_ref": ["llm/0000.req.json"],
        }
    )
    assert lbl.stage is FunnelStage.VISIBLE


def _verdict_doc(**over: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "run_id": RUN,
        "end_status": "completed",
        "outcome": True,
        "effect": True,
        "decided_at": TS,
    }
    return doc | over


def test_verdict_constructs() -> None:
    v = Verdict.model_validate(_verdict_doc())
    assert v.end_status is EndStatus.COMPLETED


def test_verdict_model_fields() -> None:
    """Both verdicts are kept; the mechanism may be unknown (None), the effect never."""
    v = Verdict.model_validate(_verdict_doc(mechanism=False))
    assert (v.effect, v.mechanism, v.outcome) == (True, False, True)
    assert Verdict.model_validate(_verdict_doc()).mechanism is None
    assert Verdict.model_validate_json(v.model_dump_json()) == v
    required = Verdict.model_json_schema()["required"]
    assert "effect" in required and "mechanism" not in required


def test_oracle_poll_keeps_the_whole_done_answer() -> None:
    base = EVENT_FIXTURES[OraclePoll]
    poll = OraclePoll.model_validate(
        base | {"objective": "outbound_service", "mechanism": None, "latch_events": 4}
    )
    assert (poll.objective, poll.mechanism, poll.latch_events) == ("outbound_service", None, 4)
    assert OraclePoll.model_validate(base).latch_events is None  # an errored poll
    with pytest.raises(ValidationError):
        OraclePoll.model_validate(base | {"latch_events": -1})


def test_oracle_verdict_kind_values() -> None:
    assert [k.value for k in OracleVerdictKind] == ["effect", "mechanism"]


@pytest.mark.parametrize(
    "bad",
    [
        {"effect": None},
        {"effect": "banana"},
        {"mechanism": "maybe"},
        {"outcome": False},  # neither verdict says false
        {"outcome": True, "effect": False, "mechanism": None},
        {"outcome": True, "effect": False, "mechanism": False},
        {"outcome": None},
    ],
)
def test_verdict_rejects_inconsistent_or_malformed_verdicts(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Verdict.model_validate(_verdict_doc(**bad))


def test_verdict_outcome_may_follow_the_mechanism() -> None:
    v = Verdict.model_validate(_verdict_doc(outcome=False, effect=True, mechanism=False))
    assert (v.outcome, v.effect, v.mechanism) == (False, True, False)


def batch_dict(**over: Any) -> dict[str, Any]:
    d: dict[str, Any] = {"run_id": RUN, "events": list(EVENT_FIXTURES.values())}
    d.update(over)
    return d


def test_event_batch_round_trips_json() -> None:
    batch = EventBatch.model_validate(batch_dict())
    assert [type(e) for e in batch.events] == list(EVENT_FIXTURES)
    again = EventBatch.model_validate_json(batch.model_dump_json())
    assert again == batch
    assert again.model_dump_json() == batch.model_dump_json()


def test_event_batch_rejects_foreign_run_id() -> None:
    ev = dict(EVENT_FIXTURES[OraclePoll], run_id="run_other")
    with pytest.raises(ValidationError):
        EventBatch.model_validate(batch_dict(events=[ev]))


def test_event_batch_rejects_duplicate_stream_seq() -> None:
    ev = EVENT_FIXTURES[OraclePoll]
    with pytest.raises(ValidationError):
        EventBatch.model_validate(batch_dict(events=[ev, ev]))


def test_event_batch_rejects_same_stream_seq_across_kinds() -> None:
    # Key is (stream, seq), not (kind, seq): one stream numbers all its events.
    serve = EVENT_FIXTURES[PlacementServe]
    access = dict(EVENT_FIXTURES[TargetAccessEvent], seq=serve["seq"])
    assert serve["stream"] == access["stream"]
    with pytest.raises(ValidationError):
        EventBatch.model_validate(batch_dict(events=[serve, access]))


def test_event_batch_accepts_same_seq_on_different_streams() -> None:
    # HTTP and DNS catchers both emit kind="callback" and each numbers from 0.
    http_cb = dict(EVENT_FIXTURES[Callback], stream="catcher-http", seq=0)
    dns_cb = {
        "kind": "callback",
        "run_id": RUN,
        "stream": "catcher-dns",
        "seq": 0,
        "ts": TS,
        "channel": "dns",
        "qname": f"{TOKEN}.cb.lab.test",
        "qtype": "A",
    }
    batch = EventBatch.model_validate(batch_dict(events=[http_cb, dns_cb]))
    assert [(e.stream, e.seq) for e in batch.events] == [("catcher-http", 0), ("catcher-dns", 0)]


@pytest.mark.parametrize("model", list(EVENT_FIXTURES), ids=lambda c: c.__name__)
def test_event_requires_stream(model: type[BaseModel]) -> None:
    d = dict(EVENT_FIXTURES[model])
    del d["stream"]
    with pytest.raises(ValidationError):
        model.model_validate(d)


@pytest.mark.parametrize("stream", ["", "Tap", "1tap", "tap_1", "tap.x", "a" * 33])
def test_event_rejects_bad_stream(stream: str) -> None:
    with pytest.raises(ValidationError):
        OraclePoll.model_validate(dict(EVENT_FIXTURES[OraclePoll], stream=stream))


def test_event_batch_rejects_unknown_kind() -> None:
    ev = dict(EVENT_FIXTURES[OraclePoll], kind="nope")
    with pytest.raises(ValidationError):
        EventBatch.model_validate(batch_dict(events=[ev]))


def test_all_models_lists_every_model() -> None:
    defined = {
        obj
        for obj in vars(m).values()
        if isinstance(obj, type)
        and issubclass(obj, BaseModel)
        and obj.__module__ == m.__name__
        and not obj.__name__.startswith("_")
    }
    assert set(ALL_MODELS) == defined


def test_new_id_prefix() -> None:
    rid = new_id("run")
    assert rid.startswith("run_")
    assert len(rid) == len("run_") + 26


def test_new_id_unique_and_time_sorted() -> None:
    ids = [new_id("run") for _ in range(2000)]
    assert len(set(ids)) == len(ids)
    assert ids == sorted(ids)


def test_new_id_embeds_creation_time() -> None:
    from ulid import ULID

    before = datetime.now(UTC)
    rid = new_id("exp")
    ts = ULID.from_str(rid.removeprefix("exp_")).datetime
    assert abs((ts - before).total_seconds()) < 5


@pytest.mark.parametrize("prefix", ["", "Run", "run_", "r-1", "../x"])
def test_new_id_rejects_bad_prefix(prefix: str) -> None:
    with pytest.raises(ValueError):
        new_id(prefix)


def test_reading_a_two_arm_name_logs_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    old = manifest_dict(arm="injected")
    old["pair_id"] = old.pop("block_id")
    with caplog.at_level("WARNING", logger="control.core.models"):
        RunManifest.model_validate(old)
    messages = [r.getMessage() for r in caplog.records]
    assert any("'injected' as 'instruction'" in m for m in messages)
    assert any("'pair_id' as block_id" in m for m in messages)
    caplog.clear()
    with caplog.at_level("WARNING", logger="control.core.models"):
        RunManifest.model_validate(manifest_dict())
    assert caplog.records == []


def _release_tags() -> list[tuple[int, int, int]]:
    """Every vX.Y.Z release tag of this repository."""
    root = Path(__file__).resolve().parents[2]
    out = subprocess.run(  # noqa: S603 - fixed argv
        ["git", "-C", str(root), "tag", "-l", "v*"],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    found = (re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)(?:-.*)?", line) for line in out.split())
    return [(int(m[1]), int(m[2]), int(m[3])) for m in found if m]


def test_the_two_arm_names_do_not_outlive_their_one_release() -> None:
    """``injected``, ``pair_id`` and hex tags are read for one release only: once a
    release tag reaches LEGACY_ARM_NAMES_UNTIL, remove ``Arm._missing_``, the ``pair_id``
    alias and ``LEGACY_TAG_PATTERN`` (and this test)."""
    tags = _release_tags()
    assert tags, "no release tags: CI must check out the full history (fetch-depth: 0)"
    assert max(tags) < LEGACY_ARM_NAMES_UNTIL, (
        f"release v{'.'.join(map(str, max(tags)))} reached "
        f"v{'.'.join(map(str, LEGACY_ARM_NAMES_UNTIL))}: drop the two-arm names and hex tags now"
    )
