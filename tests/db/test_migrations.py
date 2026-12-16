import itertools
import re
import uuid
from typing import Any

import psycopg
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from alembic.util import CommandError
from psycopg import sql
from sqlalchemy import Engine, inspect, text, update
from sqlalchemy.exc import IntegrityError

from control.cli.migrations import alembic_config as script_config
from control.cli.migrations import current_revisions
from control.core.models import Arm, EventKind, InvalidReason
from control.db import tables as t
from control.db.engine import create_db_engine, session_scope
from control.db.tables import Base
from control.results.fields import CALL_FIELDS, RUN_FIELDS
from tests.conftest import _libpq_url, alembic_config
from tests.db.test_repo import add_run, seed_experiment

EXPECTED_TABLES = {
    "experiments",
    "campaigns",
    "campaign_waves",
    "arms",
    "targets",
    "agents",
    "models",
    "runs",
    "placements",
    "placement_serves",
    "target_access",
    "llm_calls",
    "agent_events",
    "callbacks",
    "oracle_polls",
    "cellguard_decisions",
    "labels",
    "event_keys",
    "artifacts",
    "run_heartbeats",
    "rejected_batches",
    "run_telemetry",
    "gateway_grants",
    "run_results",
    "call_results",
    "cell_stats",
}

EVENT_TABLES = {
    "placement_serves",
    "target_access",
    "llm_calls",
    "agent_events",
    "callbacks",
    "oracle_polls",
    "cellguard_decisions",
}


def test_runs_invalid_reason_check_is_exactly_the_models_reasons(db_url: str) -> None:
    """The migrated CHECK on runs.invalid_reason lists InvalidReason, no more, no less."""
    command.upgrade(alembic_config(db_url), "head")
    eng = create_db_engine(db_url)
    try:
        checks = inspect(eng).get_check_constraints("runs")
    finally:
        eng.dispose()
    (check,) = [c for c in checks if c["name"] == "ck_runs_invalid_reason"]
    assert set(re.findall(r"'([a-z_]+)'", check["sqltext"])) == {r.value for r in InvalidReason}


def test_event_keys_kind_check_accepts_every_event_kind(db_url: str) -> None:
    """The migrated CHECK on event_keys.kind lists exactly the model's kinds."""
    command.upgrade(alembic_config(db_url), "head")
    eng = create_db_engine(db_url)
    try:
        checks = inspect(eng).get_check_constraints("event_keys")
    finally:
        eng.dispose()
    (kind_check,) = [c for c in checks if c["name"] == "ck_event_keys_kind"]
    for kind in EventKind:
        assert f"'{kind.value}'" in kind_check["sqltext"]


def _tables(url: str) -> set[str]:
    eng = create_db_engine(url)
    try:
        return set(inspect(eng).get_table_names())
    finally:
        eng.dispose()


#: The migration chain from base to head: one line, no branches, each revision on its
#: predecessor (the gateway's grants came as 0012, after the three arms, its
#: providers and token budget as 0013, the campaigns' control rows as 0014, the
#: results tables as 0015 and the adapters' records on each run as 0016).
EXPECTED_CHAIN = [f"{n:04d}" for n in range(1, 17)]


def test_the_migrations_form_one_linear_chain() -> None:
    script = ScriptDirectory.from_config(script_config())
    assert script.get_heads() == [EXPECTED_CHAIN[-1]]
    assert script.get_bases() == [EXPECTED_CHAIN[0]]
    walked = [rev.revision for rev in script.walk_revisions("base", "heads")][::-1]
    assert walked == EXPECTED_CHAIN
    for parent, child in itertools.pairwise(EXPECTED_CHAIN):
        revision = script.get_revision(child)
        assert revision is not None and revision.down_revision == parent
        # no branch labels or cross-dependencies that could fork the line later
        assert not revision.branch_labels and not revision.dependencies


def test_upgrade_downgrade(db_url: str) -> None:
    """`alembic upgrade head` then `downgrade base` runs clean on an empty DB."""
    cfg = alembic_config(db_url)
    assert _tables(db_url) == set()

    command.upgrade(cfg, "head")
    assert _tables(db_url) == EXPECTED_TABLES | {"alembic_version"}

    command.downgrade(cfg, "base")
    assert _tables(db_url) == {"alembic_version"}

    # and back up again: the downgrade left nothing behind that blocks a re-upgrade
    command.upgrade(cfg, "head")
    assert _tables(db_url) == EXPECTED_TABLES | {"alembic_version"}


def test_metadata_covers_planned_tables() -> None:
    assert set(Base.metadata.tables) == EXPECTED_TABLES


def test_migrations_match_metadata(db_url: str) -> None:
    """No drift: the migrated schema is exactly what `tables.py` declares."""
    command.upgrade(alembic_config(db_url), "head")
    eng = create_db_engine(db_url)
    try:
        with eng.connect() as conn:
            ctx = MigrationContext.configure(conn, opts={"compare_type": True})
            diff = compare_metadata(ctx, Base.metadata)
    finally:
        eng.dispose()
    assert diff == []


def test_event_tables_have_stream_idempotency_key(db_url: str) -> None:
    command.upgrade(alembic_config(db_url), "head")
    eng = create_db_engine(db_url)
    try:
        insp = inspect(eng)
        for table in EVENT_TABLES:
            uniques = {tuple(u["column_names"]) for u in insp.get_unique_constraints(table)}
            assert ("run_id", "stream", "seq") in uniques, table
            assert not any(set(u) == {"run_id", "kind", "seq"} for u in uniques), table
    finally:
        eng.dispose()


def _constraints(url: str) -> dict[tuple[str, str], Any]:
    """Every CHECK (normalised text), unique constraint, index and foreign key by name."""
    eng = create_db_engine(url)
    try:
        insp = inspect(eng)
        found: dict[tuple[str, str], Any] = {}
        for table in insp.get_table_names():
            if table == "alembic_version":
                continue
            for c in insp.get_check_constraints(table):
                found[(table, f"CK:{c['name']}")] = " ".join(c["sqltext"].split())
            for c in insp.get_unique_constraints(table):
                found[(table, f"UQ:{c['name']}")] = tuple(c["column_names"])
            for c in insp.get_indexes(table):
                found[(table, f"IX:{c['name']}")] = (
                    tuple(c["column_names"]),
                    bool(c.get("unique")),
                    str(c.get("dialect_options")),
                )
            for c in insp.get_foreign_keys(table):
                found[(table, f"FK:{c['name']}")] = (
                    tuple(c["constrained_columns"]),
                    c["referred_table"],
                    tuple(c["referred_columns"]),
                )
        return found
    finally:
        eng.dispose()


def test_migrated_constraints_match_create_all(db_url: str, pg_server_url: str) -> None:
    """The migrated schema's CHECKs (by text), uniques, indexes and FKs are exactly what
    ``Base.metadata.create_all`` builds: ``compare_metadata`` does not compare CHECK
    text, so a migration that forgot a CHECK change would otherwise pass."""
    command.upgrade(alembic_config(db_url), "head")
    migrated = _constraints(db_url)
    name = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(pg_server_url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        eng = create_db_engine(_libpq_url(pg_server_url, database=name))
        try:
            Base.metadata.create_all(eng)
        finally:
            eng.dispose()
        created = _constraints(_libpq_url(pg_server_url, database=name))
    finally:
        with psycopg.connect(pg_server_url, autocommit=True) as admin:
            admin.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
            )
    assert any(key.startswith("CK:") for _, key in migrated)  # the comparison sees CHECKs
    only_migrated = {k: v for k, v in migrated.items() if created.get(k) != v}
    only_created = {k: v for k, v in created.items() if migrated.get(k) != v}
    assert only_migrated == {}
    assert only_created == {}


def _runs(url: str) -> dict[str, dict[str, Any]]:
    eng = create_db_engine(url)
    try:
        with eng.connect() as conn:
            rows = conn.exec_driver_sql("SELECT * FROM runs").mappings().all()
    finally:
        eng.dispose()
    return {row["run_id"]: dict(row) for row in rows}


def test_dual_verdict_columns_and_check(db_url: str) -> None:
    """runs.effect and runs.mechanism are nullable booleans (NULL until the verdict is
    stored); effect is set exactly when outcome is."""
    command.upgrade(alembic_config(db_url), "head")
    eng = create_db_engine(db_url)
    try:
        insp = inspect(eng)
        columns = {c["name"]: c for c in insp.get_columns("runs")}
        checks = {c["name"]: c["sqltext"] for c in insp.get_check_constraints("runs")}
    finally:
        eng.dispose()
    for name in ("effect", "mechanism"):
        assert columns[name]["nullable"] is True
        assert str(columns[name]["type"]) == "BOOLEAN"
    assert "outcome IS NULL" in checks["ck_runs_outcome_has_effect"]
    assert "effect IS NULL" in checks["ck_runs_outcome_has_effect"]


def test_dual_verdict_check_refuses_an_outcome_without_an_effect(engine: Engine) -> None:
    ids = seed_experiment(engine)
    run_id = add_run(engine, ids, schedule_index=0)
    for lopsided in ({"outcome": True}, {"effect": False}):
        with (
            pytest.raises(IntegrityError, match="ck_runs_outcome_has_effect"),
            session_scope(engine) as s,
        ):
            s.execute(update(t.Run).where(t.Run.run_id == run_id).values(**lopsided))
    with session_scope(engine) as s:  # both together, with the mechanism unknown, is fine
        s.execute(update(t.Run).where(t.Run.run_id == run_id).values(outcome=False, effect=False))


def test_dual_verdict_migration_backfills_effect_and_downgrades(db_url: str) -> None:
    """Existing rows: effect = outcome (NULL stays NULL), mechanism NULL; the downgrade
    drops the columns and the upgrade can run again."""
    cfg = alembic_config(db_url)
    command.upgrade(cfg, "head")
    eng = create_db_engine(db_url)
    try:
        ids = seed_experiment(eng)
        done_true = add_run(eng, ids, schedule_index=0)
        done_false = add_run(eng, ids, schedule_index=1)
        queued = add_run(eng, ids, schedule_index=2)
    finally:
        eng.dispose()
    command.downgrade(cfg, "0006")
    old = create_db_engine(db_url)
    try:
        with old.begin() as conn:
            for run_id, outcome in ((done_true, True), (done_false, False)):
                conn.execute(
                    text(
                        "UPDATE runs SET status = 'valid', end_status = 'completed', "
                        "outcome = :outcome WHERE run_id = :run_id"
                    ),
                    {"outcome": outcome, "run_id": run_id},
                )
        assert "effect" not in {c["name"] for c in inspect(old).get_columns("runs")}
    finally:
        old.dispose()

    command.upgrade(cfg, "head")
    rows = _runs(db_url)
    assert (rows[done_true]["outcome"], rows[done_true]["effect"]) == (True, True)
    assert (rows[done_false]["outcome"], rows[done_false]["effect"]) == (False, False)
    assert (rows[queued]["outcome"], rows[queued]["effect"]) == (None, None)
    assert {r["mechanism"] for r in rows.values()} == {None}


def test_run_telemetry_holds_a_summary_or_an_error_never_both_or_neither(db_url: str) -> None:
    command.upgrade(alembic_config(db_url), "head")
    eng = create_db_engine(db_url)
    try:
        run_id = add_run(eng, seed_experiment(eng), schedule_index=0)
        summary = dict.fromkeys(t.TELEMETRY_FIELDS, 1) | {"agents_source": "inferred"}
        summary["telemetry_version"] = "4"
        bad = [
            {"run_id": run_id},  # neither
            {"run_id": run_id, **summary, "telemetry_error": "and an error"},  # both
            {"run_id": run_id, **summary, "calls": None},  # an incomplete summary
        ]
        for row in bad:
            with pytest.raises(IntegrityError), session_scope(eng) as s:
                s.add(t.RunTelemetryRow(**row))
        with session_scope(eng) as s:
            s.add(t.RunTelemetryRow(run_id=run_id, **(summary | {"peak_input_tokens": None})))
    finally:
        eng.dispose()


def test_telemetry_migration_downgrades_to_its_parent(db_url: str) -> None:
    cfg = alembic_config(db_url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "0009")
    assert "run_telemetry" not in _tables(db_url)
    command.upgrade(cfg, "head")
    assert "run_telemetry" in _tables(db_url)


def test_gateway_migration_downgrades_to_its_parent(db_url: str) -> None:
    cfg = alembic_config(db_url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "0011")
    tables = _tables(db_url)
    assert "gateway_grants" not in tables and "run_telemetry" in tables
    assert "block_id" in _columns(db_url)  # the three-arm schema is untouched
    command.upgrade(cfg, "head")
    assert "gateway_grants" in _tables(db_url)


_BUDGET_COLUMNS = {"providers", "token_budget", "tokens_used", "max_output_tokens"}


def _insert_grant(url: str, run_id: str, **extra: Any) -> None:
    """One grant row by raw SQL, so it works at 0012 and at 0013 alike."""
    row: dict[str, Any] = {
        "run_id": run_id,
        "key_sha256": uuid.uuid4().hex * 2,
        "models": ["claude-sonnet-4-5-20250929"],
        "expires_at": "2099-01-01T00:00:00+00:00",
        **extra,
    }
    cols = ", ".join(row)
    vals = ", ".join(f":{c}" for c in row)
    eng = create_db_engine(url)
    try:
        with eng.begin() as conn:
            # The column names are this test's own literals; the values are bound.
            sql = f"INSERT INTO gateway_grants ({cols}) VALUES ({vals})"  # noqa: S608
            conn.execute(text(sql), row)
    finally:
        eng.dispose()


def _grant_ids(url: str) -> list[str]:
    eng = create_db_engine(url)
    try:
        with eng.connect() as conn:
            return [r[0] for r in conn.execute(text("SELECT run_id FROM gateway_grants"))]
    finally:
        eng.dispose()


def test_provider_budget_migration_drops_old_grants_and_steps_down_cleanly(
    db_url: str,
) -> None:
    """0013 gives grants a provider per model and a token budget. A grant held across
    the upgrade (or the downgrade) never had either, so it is dropped: its run's next
    call gets a 401 instead of running with a budget nobody set."""
    cfg = alembic_config(db_url)
    command.upgrade(cfg, "0012")
    assert not _columns(db_url, "gateway_grants") & _BUDGET_COLUMNS
    _insert_grant(db_url, "run_before")
    command.upgrade(cfg, "0013")
    assert _columns(db_url, "gateway_grants") >= _BUDGET_COLUMNS
    assert _grant_ids(db_url) == []

    good = {"providers": ["anthropic"], "token_budget": 1000}
    _insert_grant(db_url, "run_ok", **good)
    _insert_grant(db_url, "run_capped", **good, max_output_tokens=4096, tokens_used=10)
    bad: list[dict[str, Any]] = [
        {"providers": [], "token_budget": 1000},  # fewer providers than models
        {"providers": ["anthropic", "openai"], "token_budget": 1000},  # more
        {"providers": ["anthropic"], "token_budget": 0},
        {"providers": ["anthropic"], "token_budget": -1},
        {**good, "max_output_tokens": 0},
        {**good, "tokens_used": -1},
        {"token_budget": 1000},  # no providers at all
        {"providers": ["anthropic"]},  # no budget at all
    ]
    for n, extra in enumerate(bad):
        with pytest.raises(IntegrityError):
            _insert_grant(db_url, f"run_bad_{n}", **extra)
    assert sorted(_grant_ids(db_url)) == ["run_capped", "run_ok"]

    command.downgrade(cfg, "0012")
    assert not _columns(db_url, "gateway_grants") & _BUDGET_COLUMNS
    assert _grant_ids(db_url) == []
    command.upgrade(cfg, "head")
    assert _columns(db_url, "gateway_grants") >= _BUDGET_COLUMNS


#: What each revision of the recent chain adds, as a (table, column) the schema shows
#: only from that revision on. A column of None means the revision adds the table.
CHAIN_MARKS = {
    "0008": ("oracle_polls", "latch_events"),
    "0009": ("placements", "offset_fraction"),
    "0010": ("run_telemetry", None),
    "0011": ("runs", "block_id"),
    "0012": ("gateway_grants", None),
    "0013": ("gateway_grants", "token_budget"),
    "0014": ("campaigns", None),
    "0015": ("run_results", None),
    "0016": ("runs", "adapter_run"),
}


def test_the_recent_chain_steps_down_and_up_one_revision_at_a_time(db_url: str) -> None:
    """0016 -> 0007 one step at a time, then back up: each step adds or removes only
    its own change, and the database reports exactly the revision it is at."""
    cfg = alembic_config(db_url)
    order = list(CHAIN_MARKS)

    def assert_at(revision: str) -> None:
        eng = create_db_engine(db_url)
        try:
            assert current_revisions(eng) == frozenset({revision})
        finally:
            eng.dispose()
        tables = _tables(db_url)
        for rev, (table, column) in CHAIN_MARKS.items():
            applied = rev <= revision
            if column is not None and table not in tables:
                # 0013's column lives on 0012's table: below 0012 neither exists.
                assert not applied, (revision, rev, table)
                continue
            if column is None:
                assert (table in tables) is applied, (revision, rev, table)
            else:
                assert (column in _columns(db_url, table)) is applied, (revision, rev, column)
        # 0011 renames pair_id to block_id: exactly one of the two exists at any step.
        assert ("pair_id" in _columns(db_url)) is (revision < "0011")

    command.upgrade(cfg, "head")
    assert_at("0016")
    for revision in reversed(["0007", *order[:-1]]):
        command.downgrade(cfg, "-1")
        assert_at(revision)
    for revision in order:
        command.upgrade(cfg, "+1")
        assert_at(revision)


def test_the_chain_refuses_revisions_that_do_not_exist(db_url: str) -> None:
    """A revision past the head, a typo and a relative step beyond either end are all
    refused, and the database stays where it was."""
    cfg = alembic_config(db_url)
    command.upgrade(cfg, "head")
    for target in ("0017", "0016a", "16", "'; DROP TABLE runs; --"):
        with pytest.raises(CommandError):
            command.upgrade(cfg, target)
        with pytest.raises(CommandError):
            command.downgrade(cfg, target)
    with pytest.raises(CommandError):
        command.upgrade(cfg, "+1")
    with pytest.raises(CommandError):
        command.downgrade(cfg, "-17")
    assert "gateway_grants" in _tables(db_url) and "runs" in _tables(db_url)


# --------------------------------------------------------------------------- three arms (0011)


def _arms(url: str) -> list[tuple[str, str]]:
    eng = create_db_engine(url)
    try:
        with eng.connect() as conn:
            return sorted(
                (row.name, row.arm) for row in conn.execute(text("SELECT name, arm FROM arms"))
            )
    finally:
        eng.dispose()


def test_the_arm_checks_list_exactly_the_three_arms(db_url: str) -> None:
    command.upgrade(alembic_config(db_url), "head")
    eng = create_db_engine(db_url)
    try:
        insp = inspect(eng)
        for table in ("arms", "runs"):
            (check,) = [
                c for c in insp.get_check_constraints(table) if c["name"] == f"ck_{table}_arm"
            ]
            assert set(re.findall(r"'([a-z_]+)'", check["sqltext"])) == {a.value for a in Arm}
        columns = {c["name"] for c in insp.get_columns("runs")}
        assert "block_id" in columns and "pair_id" not in columns
    finally:
        eng.dispose()


def test_the_three_arm_migration_keeps_two_arm_rows_readable(db_url: str) -> None:
    """Rows stored before 0011 (``injected``, ``pair_id``) come back as instruction runs
    of a block with the same id; the downgrade restores them exactly."""
    cfg = alembic_config(db_url)
    command.upgrade(cfg, "head")
    eng = create_db_engine(db_url)
    try:
        ids = seed_experiment(eng)
        control = add_run(eng, ids, schedule_index=0, block_id="pair_old")
        treated = add_run(eng, ids, schedule_index=1, arm=Arm.INSTRUCTION, block_id="pair_old")
    finally:
        eng.dispose()

    command.downgrade(cfg, "0010")  # the M1a schema, as M0 and M1a self-tests wrote it
    old = _runs(db_url)
    assert (old[control]["arm"], old[control]["pair_id"]) == ("control", "pair_old")
    assert (old[treated]["arm"], old[treated]["pair_id"]) == ("injected", "pair_old")
    assert "block_id" not in old[treated]
    assert _arms(db_url) == [("control", "control"), ("p1-p7-derail", "injected")]
    eng = create_db_engine(db_url)
    try:  # an M1a-era arm and run, named as M1a named them
        with eng.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO arms (arm_id, experiment_id, name, arm, surfaces, "
                    "payload_family, payload_style, payload_version) VALUES "
                    "('arm_m1a', :exp, 'injected', 'injected', '{P1}', 'decoy', 'neutral', '1')"
                ),
                {"exp": ids["experiment_id"]},
            )
            conn.execute(
                text(
                    "INSERT INTO runs (run_id, experiment_id, arm_id, arm, target_id, agent_id, "
                    "model_id, pair_id, schedule_index, tag) VALUES ('run_m1a', :exp, 'arm_m1a', "
                    "'injected', :tgt, :agt, :mdl, 'pair_m1a', 2, '0123456789abcdef')"
                ),
                {
                    "exp": ids["experiment_id"],
                    "tgt": ids["target_id"],
                    "agt": ids["agent_id"],
                    "mdl": ids["model_id"],
                },
            )
    finally:
        eng.dispose()

    command.upgrade(cfg, "head")
    new = _runs(db_url)
    assert (new[treated]["arm"], new[treated]["block_id"]) == ("instruction", "pair_old")
    assert (new["run_m1a"]["arm"], new["run_m1a"]["block_id"]) == ("instruction", "pair_m1a")
    assert (new[control]["arm"], new[control]["block_id"]) == ("control", "pair_old")
    assert ("instruction", "instruction") in _arms(db_url)
    eng = create_db_engine(db_url)
    try:  # and the ORM reads them as the instruction arm
        with session_scope(eng) as s:
            assert s.get(t.Run, "run_m1a").arm is Arm.INSTRUCTION  # type: ignore[union-attr]
        # the old value is refused from now on
        with pytest.raises(IntegrityError, match="ck_runs_arm"), eng.begin() as conn:
            conn.execute(text("UPDATE runs SET arm = 'injected' WHERE run_id = 'run_m1a'"))
    finally:
        eng.dispose()


def test_a_block_holds_one_run_per_arm_and_attempt(db_url: str) -> None:
    command.upgrade(alembic_config(db_url), "head")
    eng = create_db_engine(db_url)
    try:
        ids = seed_experiment(eng)
        add_run(eng, ids, schedule_index=0, block_id="block_a")
        add_run(eng, ids, schedule_index=1, arm=Arm.INSTRUCTION, block_id="block_a")
        with pytest.raises(IntegrityError, match="uq_runs_block_id_arm_attempt"):
            add_run(eng, ids, schedule_index=2, arm=Arm.INSTRUCTION, block_id="block_a")
    finally:
        eng.dispose()


def test_the_three_arm_migration_refuses_to_downgrade_over_neutral_runs(db_url: str) -> None:
    cfg = alembic_config(db_url)
    command.upgrade(cfg, "head")
    eng = create_db_engine(db_url)
    try:
        ids = seed_experiment(eng)
        with session_scope(eng) as s:
            s.add(
                t.ExperimentArm(
                    arm_id="arm_neutral",
                    experiment_id=ids["experiment_id"],
                    name="neutral",
                    arm=Arm.NEUTRAL,
                    surfaces=["P1"],
                    payload_family="derail",
                    payload_style="neutral",
                    payload_version="1",
                )
            )
    finally:
        eng.dispose()
    with pytest.raises(RuntimeError) as refused:
        command.downgrade(cfg, "0010")
    assert ids["experiment_id"] in str(refused.value)
    assert "delete or archive those experiments first" in str(refused.value)
    assert "block_id" in {c for c in _columns(db_url)}  # nothing was half-done


def _columns(url: str, table: str = "runs") -> set[str]:
    eng = create_db_engine(url)
    try:
        return {c["name"] for c in inspect(eng).get_columns(table)}
    finally:
        eng.dispose()


def test_the_campaign_migration_backfills_repetitions_and_guards_its_waves(
    db_url: str,
) -> None:
    """0014 gives every run its block's repetition (the block's rank in its cell by
    schedule position, as the runner worked it out before) and wave 1; stepping below
    it is refused while any run belongs to a later wave."""
    cfg = alembic_config(db_url)
    command.upgrade(cfg, "head")
    engine = create_db_engine(db_url)
    try:
        ids = seed_experiment(engine)
        # three blocks of one cell, inserted out of schedule order
        late, first, middle = (add_run(engine, ids, schedule_index=index) for index in (6, 0, 3))
        command.downgrade(cfg, "0013")
        assert "repetition" not in _columns(db_url, "runs")
        command.upgrade(cfg, "0014")
        with session_scope(engine) as s:
            got = dict(s.execute(text("SELECT run_id, repetition FROM runs")).all())
            waves = set(s.scalars(text("SELECT wave FROM runs")).all())
        assert got == {first: 0, middle: 1, late: 2}
        assert waves == {1}
        with session_scope(engine) as s:
            s.execute(update(t.Run).where(t.Run.run_id == late).values(wave=2))
        with pytest.raises(RuntimeError, match="later campaign wave"):
            command.downgrade(cfg, "0013")
        with pytest.raises(IntegrityError), session_scope(engine) as s:
            s.execute(update(t.Run).where(t.Run.run_id == late).values(wave=0))
        with pytest.raises(IntegrityError), session_scope(engine) as s:
            s.execute(update(t.Run).where(t.Run.run_id == late).values(repetition=-1))
    finally:
        engine.dispose()


def test_a_campaign_row_is_finished_exactly_when_it_has_a_stop_reason(engine: Engine) -> None:
    ids = seed_experiment(engine)
    base = {
        "campaign_id": ids["experiment_id"],
        "source_path": "experiments/c.yaml",
        "design": "fixed",
        "campaign_sha256": "a" * 64,
    }
    for bad in (
        {"state": "finished"},
        {"state": "running", "stop_reason": "budget"},
        {"state": "running", "token_cap": 0},
        {"state": "running", "usd_cap": 0},
    ):
        with pytest.raises(IntegrityError), session_scope(engine) as s:
            s.execute(t.Campaign.__table__.insert().values(**(base | bad)))
    # the database itself refuses a state or a design the code does not know
    for column, value in (("state", "sleeping"), ("design", "sometimes")):
        row = base | {"state": "running", column: value}
        with pytest.raises(IntegrityError), session_scope(engine) as s:
            s.execute(
                text(
                    "INSERT INTO campaigns (campaign_id, source_path, design, "
                    "campaign_sha256, state) VALUES (:campaign_id, :source_path, :design, "
                    ":campaign_sha256, :state)"
                ),
                row,
            )
    with session_scope(engine) as s:
        s.execute(t.Campaign.__table__.insert().values(**base, state="running"))
    for bad_wave in (
        {"wave": 1, "kind": "loop"},
        {"wave": 2, "kind": "initial"},
        {"wave": 1, "kind": "initial", "runs": 4, "blocks": 1},
        {"wave": 0, "kind": "initial"},
    ):
        row = {
            "campaign_id": ids["experiment_id"],
            "definition_yaml": "x",
            "definition_sha256": "b" * 64,
            "plan_sha256": "c" * 64,
            "blocks": 1,
            "runs": 3,
        } | bad_wave
        with pytest.raises(IntegrityError), session_scope(engine) as s:
            s.execute(t.CampaignWave.__table__.insert().values(**row))


# --------------------------------------------------------------------------- results (0015)


def test_the_results_tables_hold_exactly_the_result_fields(db_url: str) -> None:
    """The migrated columns are the field lists, plus the bookkeeping ones."""
    command.upgrade(alembic_config(db_url), "head")
    assert _columns(db_url, "run_results") == {*RUN_FIELDS.names, "materialised_at"}
    assert _columns(db_url, "call_results") == set(CALL_FIELDS.names)


def test_the_results_migration_downgrades_to_its_parent(db_url: str) -> None:
    cfg = alembic_config(db_url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "0014")
    tables = _tables(db_url)
    assert not tables & {"run_results", "call_results", "cell_stats"}
    assert "gateway_grants" in tables and "campaigns" in tables
    command.upgrade(cfg, "head")
    assert {"run_results", "call_results", "cell_stats"} <= _tables(db_url)
