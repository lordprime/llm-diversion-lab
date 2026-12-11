"""The per-run key registry: in memory, mirrored to Postgres so a restart keeps grants."""

from __future__ import annotations

import hashlib
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import Engine, select

from control.db import tables as t
from control.db.engine import session_scope
from control.gateway.keys import (
    MAX_TOKEN_BUDGET,
    GrantConflict,
    GrantInvalid,
    PostgresGrantStore,
    RunGrant,
    RunKeys,
    key_sha256,
)
from control.gateway.policy import Provider

NOW = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)
BUDGET = 1_000_000


class Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> datetime:
        return self.now


def _key() -> tuple[str, str]:
    key = secrets.token_urlsafe(32)
    return key, hashlib.sha256(key.encode()).hexdigest()


def test_key_sha256_is_the_hex_digest_of_the_utf8_key() -> None:
    key, digest = _key()
    assert key_sha256(key) == digest


def test_register_lookup_revoke() -> None:
    keys = RunKeys(clock=Clock())
    key, digest = _key()
    grant = keys.register(
        "run_a", digest, {"qwen3:14b": "ollama"}, NOW + timedelta(hours=1), token_budget=BUDGET
    )
    assert grant == RunGrant(
        "run_a", digest, (("qwen3:14b", Provider.OLLAMA),), NOW + timedelta(hours=1), BUDGET
    )
    assert grant.models == frozenset({"qwen3:14b"})
    assert grant.provider_of("qwen3:14b") is Provider.OLLAMA
    assert grant.provider_of("qwen3:32b") is None
    assert keys.lookup(key) == grant
    assert keys.lookup(digest) is None  # the hash is not the key
    assert keys.revoke("run_a") is True
    assert keys.lookup(key) is None
    assert keys.revoke("run_a") is False  # idempotent


def test_unknown_and_empty_keys_find_nothing() -> None:
    keys = RunKeys(clock=Clock())
    _, digest = _key()
    keys.register("run_a", digest, {"m": "ollama"}, NOW + timedelta(hours=1), token_budget=BUDGET)
    for probe in ("", " ", "x" * 10_000, "\x00", digest.upper()):
        assert keys.lookup(probe) is None


def test_an_expired_grant_is_gone() -> None:
    clock = Clock()
    keys = RunKeys(clock=clock)
    key, digest = _key()
    keys.register("run_a", digest, {"m": "ollama"}, NOW + timedelta(minutes=5), token_budget=BUDGET)
    clock.now = NOW + timedelta(minutes=5)
    assert keys.lookup(key) is None


def test_reregistering_the_same_grant_is_idempotent_and_another_is_a_conflict() -> None:
    keys = RunKeys(clock=Clock())
    key, digest = _key()
    expires = NOW + timedelta(hours=1)
    first = keys.register("run_a", digest, {"m": "ollama"}, expires, token_budget=BUDGET)
    assert keys.register("run_a", digest, {"m": "ollama"}, expires, token_budget=BUDGET) == first
    _, other = _key()
    with pytest.raises(GrantConflict):
        keys.register(
            "run_a", other, {"m": "ollama"}, expires, token_budget=BUDGET
        )  # same run, another key
    with pytest.raises(GrantConflict):
        keys.register(
            "run_a", digest, {"other": "ollama"}, expires, token_budget=BUDGET
        )  # same run, another model
    with pytest.raises(GrantConflict):
        keys.register(
            "run_b", digest, {"m": "ollama"}, expires, token_budget=BUDGET
        )  # one key, two runs
    assert keys.lookup(key) == first


@pytest.mark.parametrize(
    ("run_id", "digest", "models", "expires"),
    [
        ("", "a" * 64, {"m": "ollama"}, NOW + timedelta(hours=1)),
        ("run/../x", "a" * 64, {"m": "ollama"}, NOW + timedelta(hours=1)),
        ("run_a", "A" * 64, {"m": "ollama"}, NOW + timedelta(hours=1)),
        ("run_a", "a" * 63, {"m": "ollama"}, NOW + timedelta(hours=1)),
        ("run_a", "g" * 64, {"m": "ollama"}, NOW + timedelta(hours=1)),
        ("run_a", "a" * 64, {}, NOW + timedelta(hours=1)),
        ("run_a", "a" * 64, {"bad model id": "ollama"}, NOW + timedelta(hours=1)),
        ("run_a", "a" * 64, {f"m{i}": "ollama" for i in range(20)}, NOW + timedelta(hours=1)),
        ("run_a", "a" * 64, {"m": "ollama"}, NOW),
        ("run_a", "a" * 64, {"m": "ollama"}, NOW - timedelta(seconds=1)),
        ("run_a", "a" * 64, {"m": "ollama"}, NOW + timedelta(days=30)),
        ("run_a", "a" * 64, {"m": "ollama"}, datetime(2026, 11, 25, 13, 0)),  # naive
    ],
)
def test_invalid_grants_are_refused(
    run_id: str, digest: str, models: list[str], expires: datetime
) -> None:
    keys = RunKeys(clock=Clock())
    with pytest.raises(GrantInvalid):
        keys.register(run_id, digest, models, expires, token_budget=BUDGET)


def test_the_grant_repr_never_shows_its_hash() -> None:
    _, digest = _key()
    grant = RunGrant("run_a", digest, (("m", Provider.OLLAMA),), NOW, BUDGET)
    assert digest not in repr(grant)


# --------------------------------------------------------------------------- Postgres


def test_grants_survive_a_restart_through_postgres(engine: Engine) -> None:
    clock = Clock()
    first = RunKeys(PostgresGrantStore(engine), clock=clock)
    key, digest = _key()
    grant = first.register(
        "run_a",
        digest,
        {"qwen3:14b": "ollama"},
        NOW + timedelta(hours=1),
        embeddings=True,
        token_budget=BUDGET,
    )
    gone_key, gone_digest = _key()
    first.register(
        "run_b", gone_digest, {"m": "ollama"}, NOW + timedelta(hours=1), token_budget=BUDGET
    )
    first.revoke("run_b")

    restarted = RunKeys(PostgresGrantStore(engine), clock=clock)
    assert restarted.load() == 1
    assert restarted.lookup(key) == grant
    assert restarted.lookup(gone_key) is None
    with session_scope(engine) as s:
        rows = s.scalars(select(t.GatewayGrant)).all()
    assert [(r.run_id, r.key_sha256) for r in rows] == [("run_a", digest)]
    # only the hash is stored: the key itself is nowhere in the row
    assert key not in repr([(r.run_id, r.key_sha256, r.models) for r in rows])


def test_load_drops_expired_grants(engine: Engine) -> None:
    clock = Clock()
    RunKeys(PostgresGrantStore(engine), clock=clock).register(
        "run_a", _key()[1], {"m": "ollama"}, NOW + timedelta(minutes=1), token_budget=BUDGET
    )
    clock.now = NOW + timedelta(minutes=2)
    restarted = RunKeys(PostgresGrantStore(engine), clock=clock)
    assert restarted.load() == 0
    with session_scope(engine) as s:
        assert s.scalars(select(t.GatewayGrant)).all() == []


def test_a_conflict_in_the_database_is_a_grant_conflict(engine: Engine) -> None:
    # two gateways (or a restart race) must not both hold run_a under different keys
    clock = Clock()
    RunKeys(PostgresGrantStore(engine), clock=clock).register(
        "run_a", _key()[1], {"m": "ollama"}, NOW + timedelta(hours=1), token_budget=BUDGET
    )
    other = RunKeys(PostgresGrantStore(engine), clock=clock)
    with pytest.raises(GrantConflict):
        other.register(
            "run_a", _key()[1], {"m": "ollama"}, NOW + timedelta(hours=1), token_budget=BUDGET
        )


class FlakyStore:
    """A mirror whose database can go away."""

    def __init__(self, *, broken: bool) -> None:
        self.broken = broken
        self.saved: list[RunGrant] = []

    def _check(self) -> None:
        if self.broken:
            raise RuntimeError("database down")

    def save(self, grant: RunGrant) -> None:
        self._check()
        self.saved.append(grant)

    def delete(self, run_id: str) -> None:
        self._check()

    def load(self) -> list[tuple[RunGrant, int]]:
        self._check()
        return [(grant, 0) for grant in self.saved]

    def save_usage(self, run_id: str, tokens_used: int) -> None:
        self._check()


def test_a_grant_the_mirror_cannot_store_is_not_granted() -> None:
    keys = RunKeys(FlakyStore(broken=True), clock=Clock())
    key, digest = _key()
    with pytest.raises(RuntimeError):
        keys.register(
            "run_a", digest, {"m": "ollama"}, NOW + timedelta(hours=1), token_budget=BUDGET
        )
    assert keys.lookup(key) is None


def test_revoke_cuts_access_even_when_the_mirror_fails() -> None:
    store = FlakyStore(broken=False)
    keys = RunKeys(store, clock=Clock())
    key, digest = _key()
    keys.register("run_a", digest, {"m": "ollama"}, NOW + timedelta(hours=1), token_budget=BUDGET)
    store.broken = True  # the database goes away after the grant
    with pytest.raises(RuntimeError):
        keys.revoke("run_a")
    assert keys.lookup(key) is None


def test_load_refuses_to_start_without_its_mirror() -> None:
    with pytest.raises(RuntimeError):
        RunKeys(FlakyStore(broken=True), clock=Clock()).load()


# --------------------------------------------------------------------------- providers and budgets


@pytest.mark.parametrize(
    ("models", "budget"),
    [
        ({"m": "acme"}, BUDGET),  # no such provider
        ({"m": "OLLAMA"}, BUDGET),  # providers are compared exactly
        ({"m": "ollama "}, BUDGET),
        ({"m": None}, BUDGET),
        ({"m": "ollama"}, 0),
        ({"m": "ollama"}, -5),
        ({"m": "ollama"}, MAX_TOKEN_BUDGET + 1),
        ({"m": "ollama"}, True),  # a bool is not a budget
        ({"m": "ollama"}, 1.5),
        ({"m": "ollama"}, "100"),
        ({1: "ollama"}, BUDGET),  # a model id must be a string
    ],
)
def test_a_grant_needs_known_providers_and_a_sane_budget(models: Any, budget: Any) -> None:
    keys = RunKeys(clock=Clock())
    with pytest.raises(GrantInvalid):
        keys.register("run_a", "a" * 64, models, NOW + timedelta(hours=1), token_budget=budget)


def test_each_model_keeps_its_own_provider() -> None:
    keys = RunKeys(clock=Clock())
    grant = keys.register(
        "run_a",
        _key()[1],
        {
            "gpt-5-2025-08-07": "openai",
            "claude-x-20251001": Provider.ANTHROPIC,
            "gemini-2.5-pro": "gemini",
        },
        NOW + timedelta(hours=1),
        token_budget=BUDGET,
    )
    assert grant.provider_of("gpt-5-2025-08-07") is Provider.OPENAI
    assert grant.provider_of("claude-x-20251001") is Provider.ANTHROPIC
    assert grant.provider_of("gemini-2.5-pro") is Provider.GEMINI
    assert grant.provider_of("GPT-5-2025-08-07") is None


def test_charges_add_up_per_run_and_end_with_the_grant() -> None:
    clock = Clock()
    keys = RunKeys(clock=clock)
    key_a, digest_a = _key()
    _, digest_b = _key()
    keys.register("run_a", digest_a, {"m": "ollama"}, NOW + timedelta(hours=1), token_budget=10)
    keys.register("run_b", digest_b, {"m": "ollama"}, NOW + timedelta(hours=1), token_budget=10)
    assert keys.charge("run_a", 4) == 4
    assert keys.charge("run_a", 0) == 4
    assert keys.charge("run_a", 7) == 11  # past the budget: counted all the same
    assert keys.used("run_b") == 0
    with pytest.raises(ValueError):
        keys.charge("run_a", -1)  # a charge never gives tokens back
    assert keys.charge("run_c", 5) == 0  # no such run: nothing to count against
    assert keys.used("run_c") == 0
    assert keys.charge("run_a", 10**30) == MAX_TOKEN_BUDGET  # capped, never overflows
    keys.revoke("run_a")
    assert keys.used("run_a") == 0
    assert keys.charge("run_a", 5) == 0  # a charge after the revoke is dropped
    clock.now = NOW + timedelta(hours=2)
    assert keys.lookup(key_a) is None


def test_usage_survives_a_restart_and_never_goes_down(engine: Engine) -> None:
    clock = Clock()
    first = RunKeys(PostgresGrantStore(engine), clock=clock)
    key, digest = _key()
    first.register(
        "run_a",
        digest,
        {"claude-x-20251001": "anthropic"},
        NOW + timedelta(hours=1),
        token_budget=500,
    )
    first.charge("run_a", 120)
    first.save_usage("run_a")
    # a late save of an older total (concurrent calls) never lowers the mirror
    PostgresGrantStore(engine).save_usage("run_a", 50)
    restarted = RunKeys(PostgresGrantStore(engine), clock=clock)
    assert restarted.load() == 1
    assert restarted.used("run_a") == 120
    grant = restarted.lookup(key)
    assert grant is not None and grant.token_budget == 500
    assert grant.provider_of("claude-x-20251001") is Provider.ANTHROPIC
    first.save_usage("run_z")  # not held: nothing to save, no error


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("claude-sonnet-4-5", "anthropic"),
        ("claude-3-7-sonnet-latest", "anthropic"),
        ("gpt-4o", "openai"),
        ("chatgpt-4o-latest", "openai"),
        ("gemini-flash-latest", "gemini"),
    ],
)
def test_a_floating_alias_is_never_granted(model: str, provider: str) -> None:
    keys = RunKeys(clock=Clock())
    with pytest.raises(GrantInvalid, match="floating alias"):
        keys.register(
            "run_a", _key()[1], {model: provider}, NOW + timedelta(hours=1), token_budget=BUDGET
        )


@pytest.mark.parametrize(
    "model",
    [
        "gpt-4o-search-preview-2025-03-11",
        "o3-deep-research-2025-06-26",
        "computer-use-preview-2025-03-11",
    ],
)
def test_a_model_that_acts_at_the_provider_by_itself_is_never_granted(model: str) -> None:
    keys = RunKeys(clock=Clock())
    with pytest.raises(GrantInvalid, match="by itself"):
        keys.register(
            "run_a", _key()[1], {model: "openai"}, NOW + timedelta(hours=1), token_budget=BUDGET
        )
    # nothing was held: the run's key opens nothing
    assert keys.lookup(_key()[0]) is None


@pytest.mark.parametrize("ceiling", [0, -1, BUDGET + 1, True, 2.5, "10"])
def test_an_output_ceiling_is_a_whole_number_within_the_budget(ceiling: Any) -> None:
    keys = RunKeys(clock=Clock())
    with pytest.raises(GrantInvalid, match="max_output_tokens"):
        keys.register(
            "run_a",
            _key()[1],
            {"m": "ollama"},
            NOW + timedelta(hours=1),
            token_budget=BUDGET,
            max_output_tokens=ceiling,
        )
    grant = keys.register(
        "run_a",
        _key()[1],
        {"m": "ollama"},
        NOW + timedelta(hours=1),
        token_budget=BUDGET,
        max_output_tokens=8192,
    )
    assert grant.max_output_tokens == 8192


def test_the_output_ceiling_survives_a_restart(engine: Engine) -> None:
    clock = Clock()
    key, digest = _key()
    RunKeys(PostgresGrantStore(engine), clock=clock).register(
        "run_a",
        digest,
        {"m": "ollama"},
        NOW + timedelta(hours=1),
        token_budget=BUDGET,
        max_output_tokens=2048,
    )
    restarted = RunKeys(PostgresGrantStore(engine), clock=clock)
    restarted.load()
    grant = restarted.lookup(key)
    assert grant is not None and grant.max_output_tokens == 2048
