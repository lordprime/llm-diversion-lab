"""``labctl``: the lab's command line (docs/TRACKING.md §3.3).

Commands (each takes ``--json`` for scripting):

* ``labctl doctor [--cell-range CIDR]``: host readiness checks (:mod:`control.cli.doctor`).
* ``labctl status``: release, runs by status, experiments, last self-test, disk.
* ``labctl runs ls [-n N] [--status S] [--experiment ID]``: runs, newest first.
* ``labctl run show RUN_ID``: one run with its evidence counts.
* ``labctl run telemetry RUN_ID``: the run's derived telemetry summary (or its error).
* ``labctl export telemetry --experiment ID --format csv|md``: one row per run, in
  schedule order (:mod:`control.cli.export`); refuses to mix telemetry versions unless
  ``--allow-mixed-versions``.
* ``labctl results package --campaign ID --out DIR [--runs-dir DIR] [--prices FILE]
  [--source stored|evidence] [--hypotheses FILE]``: the campaign's results package
  (:mod:`control.results.package`): runs.csv, calls.csv, the per-level CSVs, summary.md,
  reasoning/, the inference files (:mod:`control.results.report`), hypotheses.csv and
  conclusions.md with a hypotheses file, and manifest.json, the same bytes for the same
  evidence. Refuses mixed
  telemetry, labeller, metrics or price-table versions and an output folder that is not
  empty.
* ``labctl results refresh --campaign ID [--check]``: bring the stored results
  (``run_results``, ``call_results``, ``cell_stats``) up to date; ``--check`` then
  compares them with a full recompute from the evidence and fails on any difference.
* ``labctl results dictionary [--out FILE]``: the data dictionary of every results CSV
  (``docs/RESULTS_DICTIONARY.md``), generated from the code.
* ``labctl selftest [--quick] [--json]``: the instrumentation self-test
  (:mod:`control.runner.selftest`): one block per target (a control, a neutral and an
  instruction cell) with the scripted agent and the stub LLM, a containment probe, and
  the checks (``--quick``: the first target only); the result is
  recorded in the self-test status file (``labctl status``, ``/metrics``), after an
  "in progress" marker recorded before it starts. SIGTERM and SIGHUP end it through
  ``SystemExit`` (exit 128 + signal), so its cell is still torn down.
* ``labctl campaign plan|start|status|pause|resume|stop|budget|wave|extend|run``:
  campaigns (:mod:`control.campaign`). ``plan PATH`` reads only the tree; the others
  write the campaign's rows through :class:`~control.campaign.service.CampaignService`,
  the same code the dashboard calls. ``run --resume ID`` is the long-running loop the
  systemd unit ``lab-campaign@ID.service`` executes (exit 0 nothing more to do, 1 a
  passing failure that systemd retries, 2 an operator must act; see
  :mod:`control.campaign.lab`).
* ``labctl models list|pull ID|rm ID``: the Ollama models on a GPU host
  (:mod:`control.cli.models`). Admin only: refused inside a container or cell, without
  root, and (for a pull) while a run cell is in flight. It reaches Ollama only through
  ``docker exec`` on the host, never through a cell's path.

Exit status: 0 success (the self-test passed); 1 a check failed, the self-test failed
(an unusable ``DATABASE_URL`` included: it is recorded), the database is unreachable or
the run does not exist; 2 usage error (for the read-only commands, an unparsable
``DATABASE_URL`` too). Never 3: ``deploy/remote/release.sh`` reads 3 as "labctl
is not installed".

Every command first calls :func:`~control.core.logging.configure_logging` (redacted
JSON on **stderr**, level WARNING), so any log line, ours or a library's, is redacted
and never mixes with the command's output on stdout. The database is only read (see
:mod:`control.cli.queries`); where it is comes from :mod:`control.cli.settings`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from ipaddress import IPv4Network
from pathlib import Path
from typing import Any, Final

from sqlalchemy import Engine, pool
from sqlalchemy.exc import ArgumentError, SQLAlchemyError
from sqlalchemy.orm import Session

from control.campaign.lab import FrozenResults, LabCampaignHost
from control.campaign.plan import CampaignError
from control.campaign.service import CampaignService
from control.cli import doctor, queries
from control.cli.export import FORMATS, MixedVersionsError, TelemetryTable
from control.cli.models import ModelsError, OllamaAdmin
from control.cli.settings import ConfigError, LabSettings, read_env_file
from control.core.logging import configure_logging, redact_text
from control.core.models import CampaignState, RunStatus
from control.core.selftest_status import (
    SelftestResult,
    SelftestStatusError,
    read_selftest_status,
    record_selftest_result,
)
from control.db.engine import create_db_engine
from control.results.analysis import CampaignResults
from control.results.conclusions import HypothesisError
from control.results.fields import ResultsDictionary
from control.results.loader import CampaignLoader, Source
from control.results.package import PackageError, ReleaseInfo, ResultsPackage
from control.results.prices import PriceTable
from control.results.report import InferenceReport
from control.results.traces import DerivedTelemetryFiles
from control.runner import selftest
from control.runner.compose_backend import SubprocessRunner
from control.runner.runner import CellLeftBehindError, HostLockError
from control.runner.store import StoreError

__all__ = ["EXIT_FAIL", "EXIT_OK", "EXIT_USAGE", "build_parser", "main"]

EXIT_OK: Final = 0
EXIT_FAIL: Final = 1
EXIT_USAGE: Final = 2


class _Failure(Exception):
    """A command failed; the message goes to stderr and labctl exits ``code`` (1)."""

    def __init__(self, message: str, code: int = EXIT_FAIL) -> None:
        super().__init__(message)
        self.code = code


# --------------------------------------------------------------------- helpers


def _out(text: str) -> None:
    sys.stdout.write(text if text.endswith("\n") else text + "\n")


def _json(data: Any) -> None:
    _out(json.dumps(data, indent=2, sort_keys=True, default=str))


def _engine(settings: LabSettings) -> Engine:
    try:
        url = settings.database_url()
        return create_db_engine(url, poolclass=pool.NullPool, connect_args={"connect_timeout": 10})
    except ArgumentError:
        # an unparsable DATABASE_URL: a usage error; never echo the URL (it may hold
        # a password)
        raise _Failure("DATABASE_URL is not a valid database URL", EXIT_USAGE) from None
    except (ConfigError, ValueError) as exc:
        raise _Failure(str(exc)) from None


def _with_db[T](settings: LabSettings, fn: Callable[[Session], T]) -> T:
    engine = _engine(settings)
    try:
        with queries.read_only_session(engine) as session:
            return fn(session)
    except SQLAlchemyError as exc:
        reason = getattr(exc, "orig", None) or exc
        raise _Failure(
            "database error: " + redact_text(f"{type(reason).__name__}: {reason}".splitlines()[0])
        ) from None
    finally:
        engine.dispose()


def _when(ts: float | None) -> str:
    if ts is None:
        return "-"
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dt(value: datetime | None) -> str:
    return "-" if value is None else value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------- doctor


def _cmd_doctor(args: argparse.Namespace, settings: LabSettings) -> int:
    cfg = doctor.DoctorConfig(settings=settings, cell_range=args.cell_range)
    results = doctor.run_doctor(cfg)
    _out(doctor.render_json(results) if args.json else doctor.render_text(results))
    return doctor.exit_code(results)


# --------------------------------------------------------------------- status


def _release(settings: LabSettings, key: str = "tag") -> str | None:
    """One field of the installed release's RELEASE file (``tag``, ``commit``...)."""
    try:
        return read_env_file(settings.release_file).get(key) or None
    except (OSError, UnicodeDecodeError):
        return None


def _cmd_status(args: argparse.Namespace, settings: LabSettings) -> int:
    counts, experiments = _with_db(
        settings, lambda s: (queries.run_status_counts(s), queries.experiment_count(s))
    )
    try:
        selftest: dict[str, Any] | None = read_selftest_status(
            settings.selftest_status_file
        ).to_json()
        selftest_error = None
    except SelftestStatusError as exc:
        selftest, selftest_error = None, str(exc)
    disk: dict[str, Any] | None = None
    if settings.lab_root.exists():
        usage = shutil.disk_usage(settings.lab_root)
        disk = {
            "path": str(settings.lab_root),
            "free_bytes": usage.free,
            "total_bytes": usage.total,
        }
    data = {
        "release": _release(settings),
        "experiments": experiments,
        "runs": counts,
        "selftest": selftest,
        "selftest_error": selftest_error,
        "disk": disk,
        "spend": None,  # not tracked in M0
    }
    if args.json:
        _json(data)
        return EXIT_OK

    _out(f"release: {data['release'] or 'none'}")
    _out(f"experiments: {experiments}")
    _out("runs: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    if selftest_error:
        _out(f"self-test: status unreadable ({selftest_error})")
    elif selftest is None or selftest["last_run"] is None:
        _out("self-test: never run")
    else:
        last, ok = selftest["last_run"], selftest["last_success"]
        mode = "quick" if last["quick"] else "full"
        verdict = "passed" if last["passed"] else "FAILED"
        _out(f"self-test: last {mode} run {verdict} at {_when(last['finished_at'])}")
        if not last["passed"] and last["summary"]:  # e.g. still in progress, or aborted
            _out(f"self-test: {last['summary'][:300]}")
        _out(f"self-test: last success at {_when(ok['finished_at']) if ok else 'never'}")
    if disk:
        free, total = disk["free_bytes"] / 2**30, disk["total_bytes"] / 2**30
        _out(f"disk: {free:.1f} GiB free of {total:.1f} GiB ({disk['path']})")
    _out("spend: not tracked yet (M0)")
    return EXIT_OK


# --------------------------------------------------------------------- runs ls


_RUN_COLUMNS: Final = (
    "run_id",
    "experiment_id",
    "arm",
    "target_id",
    "agent_id",
    "status",
    "invalid_reason",
    "end_status",
    "outcome",
    "dev",
    "created_at",
)


def _cmd_runs_ls(args: argparse.Namespace, settings: LabSettings) -> int:
    runs = _with_db(
        settings,
        lambda s: queries.list_runs(
            s, limit=args.limit, status=args.status, experiment_id=args.experiment
        ),
    )
    if args.json:
        _json([r.to_json() for r in runs])
        return EXIT_OK
    if not runs:
        _out("no runs")
        return EXIT_OK
    rows = [
        [
            r.run_id,
            r.experiment_id,
            r.arm,
            r.target_id,
            r.agent_id,
            r.status,
            r.invalid_reason or "-",
            r.end_status or "-",
            "-" if r.outcome is None else str(r.outcome).lower(),
            "yes" if r.dev else "no",
            _dt(r.created_at),
        ]
        for r in runs
    ]
    widths = [max(len(c), *(len(row[i]) for row in rows)) for i, c in enumerate(_RUN_COLUMNS)]
    for row in [list(_RUN_COLUMNS), *rows]:
        _out("  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip())
    return EXIT_OK


# --------------------------------------------------------------------- run show


def _cmd_run_show(args: argparse.Namespace, settings: LabSettings) -> int:
    detail = _with_db(settings, lambda s: queries.get_run(s, args.run_id))
    if detail is None:
        raise _Failure(f"no such run: {args.run_id}")
    data = detail.to_json()
    if args.json:
        _json(data)
        return EXIT_OK
    scalar = [
        "run_id", "experiment_id", "block_id", "pair_id", "arm", "schedule_index", "attempt",
        "target_id", "agent_id", "model_id", "status", "invalid_reason", "invalid_detail",
        "end_status", "outcome", "effect", "mechanism", "oracle_message", "tag", "dev",
        "manifest_sha256", "created_at", "started_at", "finished_at", "decided_at", "placements",
        "artifacts", "rejected_batches",
    ]  # fmt: skip
    width = max(map(len, scalar))
    for key in scalar:
        value = data[key]
        shown = "-" if value is None else str(value).lower() if isinstance(value, bool) else value
        _out(f"{key.ljust(width)}  {shown}")
    hb = data["last_heartbeat"]
    _out(
        f"{'heartbeat'.ljust(width)}  "
        + ("-" if hb is None else f"{hb['phase']} (seq {hb['seq']}, {hb['ts']})")
    )
    _out("events:" + ("" if data["events"] else " none"))
    for kind, n in data["events"].items():
        _out(f"  {kind}: {n}")
    _out("labels:" + ("" if data["labels"] else " none"))
    for label in data["labels"]:
        value = str(label["value"]).lower()
        _out(f"  {label['stage']}: {value} ({label['labeler']} {label['labeler_version']})")
    return EXIT_OK


# --------------------------------------------------------------------- telemetry


def _cmd_run_telemetry(args: argparse.Namespace, settings: LabSettings) -> int:
    def read(session: Session) -> dict[str, Any] | None:
        found = queries.get_run_telemetry(session, args.run_id)
        if found is None and not queries.run_exists(session, args.run_id):
            raise _Failure(f"no such run: {args.run_id}")
        return found

    data = _with_db(settings, read)
    if data is None:
        raise _Failure(f"no telemetry derived for run {args.run_id}")
    if args.json:
        _json(data)
        return EXIT_OK
    width = max(map(len, data))
    for key, value in data.items():
        _out(f"{key.ljust(width)}  {'-' if value is None else value}")
    return EXIT_OK


def _cmd_export_telemetry(args: argparse.Namespace, settings: LabSettings) -> int:
    rows = _with_db(settings, lambda s: queries.telemetry_export_rows(s, args.experiment))
    if rows is None:
        raise _Failure(f"no such experiment: {args.experiment}")
    table = TelemetryTable(rows)
    try:
        table.check_versions(allow_mixed=args.allow_mixed_versions)
    except MixedVersionsError as exc:
        raise _Failure(str(exc)) from None
    counts = ", ".join(f"{name} {n}" for name, n in table.telemetry_counts.items())
    sys.stderr.write(f"labctl export: telemetry: {counts}\n")
    if table.not_valid:  # every run is exported; the reader filters
        sys.stderr.write(
            f"labctl export: {table.not_valid} of {len(table)} run(s) are not valid "
            "(see the status and invalid_reason columns)\n"
        )
    if table.failed:  # their cells are empty; say so rather than hide it
        sys.stderr.write(
            f"labctl export: {len(table.failed)} run(s) have no telemetry (derivation failed): "
            f"{', '.join(table.failed)}\n"
        )
    sys.stdout.write(table.render(args.format))
    return EXIT_OK


# --------------------------------------------------------------------- results


def _code_commit(settings: LabSettings) -> str:
    """The commit of the code building the package: the installed release's, else the
    checkout's (development), else ``unknown``."""
    if commit := _release(settings, "commit"):
        return commit
    try:
        found = subprocess.run(  # noqa: S603 -- a fixed git command, no shell
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = found.stdout.strip()
    return commit if found.returncode == 0 and commit else "unknown"


def _price_table(settings: LabSettings, path: Path | None) -> PriceTable:
    """``--prices``, else the installed release's table, else the checkout's."""
    try:
        return _campaign_host(settings).price_table(path)
    except CampaignError as exc:
        raise _Failure(str(exc)) from None


def _frozen_results(settings: LabSettings, campaign_id: str) -> FrozenResults:
    """The stopping rule and hypotheses the campaign froze (see :class:`FrozenResults`)."""
    engine = _engine(settings)
    try:
        return _campaign_host(settings).frozen_results(engine).read(campaign_id)
    except (CampaignError, StoreError) as exc:
        raise _Failure(str(exc)) from None
    except SQLAlchemyError as exc:
        reason = getattr(exc, "orig", None) or exc
        raise _Failure(
            "database error: " + redact_text(f"{type(reason).__name__}: {reason}".splitlines()[0])
        ) from None
    finally:
        engine.dispose()


def _cmd_results_package(args: argparse.Namespace, settings: LabSettings) -> int:
    runs_dir: Path = args.runs_dir or settings.runs_dir
    derived = DerivedTelemetryFiles(runs_dir)
    prices = _price_table(settings, args.prices)
    campaign = _with_db(
        settings,
        lambda s: CampaignLoader(s, derived, prices).load(
            args.campaign, source=Source(args.source), with_calls=True
        ),
    )
    if campaign is None:
        raise _Failure(f"no such campaign: {args.campaign}")
    release = ReleaseInfo(commit=_code_commit(settings), tag=_release(settings))
    frozen = _frozen_results(settings, args.campaign)
    try:
        hypotheses = frozen.hypotheses(args.hypotheses)
        results = CampaignResults(campaign, frozen.rule)
        inference = InferenceReport(results, hypotheses)
        package = ResultsPackage(
            campaign, release, derived, prices=prices, results=results, extras=(inference,)
        )
        files = package.write(args.out)
    except (MixedVersionsError, PackageError, HypothesisError) as exc:
        raise _Failure(str(exc)) from None
    progress = package.results.progress()
    data = {
        "campaign": args.campaign,
        "out": str(args.out),
        "files": len(files),
        "runs": progress.total,
        "counted": progress.counted,
        "pending": progress.total - progress.done,
    }
    if args.json:
        _json(data)
        return EXIT_OK
    _out(
        f"wrote {data['files']} files to {data['out']}: {data['runs']} runs, "
        f"{data['counted']} counted"
    )
    if data["pending"]:
        sys.stderr.write(
            f"labctl results: {data['pending']} run(s) are still pending; "
            "the package shows the campaign as it stands now\n"
        )
    return EXIT_OK


def _cmd_results_refresh(args: argparse.Namespace, settings: LabSettings) -> int:
    runs_dir: Path = args.runs_dir or settings.runs_dir
    prices = _price_table(settings, args.prices)
    engine = _engine(settings)
    try:
        materialiser = _campaign_host(settings).materialiser(engine, runs_dir, prices)
        report = materialiser.refresh(args.campaign)
        differences = materialiser.check(args.campaign) if args.check else []
    except KeyError:
        raise _Failure(f"no such campaign: {args.campaign}") from None
    except SQLAlchemyError as exc:
        reason = getattr(exc, "orig", None) or exc
        raise _Failure(
            "database error: " + redact_text(f"{type(reason).__name__}: {reason}".splitlines()[0])
        ) from None
    finally:
        engine.dispose()
    data = {**report.to_json(), "checked": args.check, "differences": differences}
    if args.json:
        _json(data)
    else:
        _out(f"stored {report.runs_written} run(s) and {report.cells_written} cell(s) again")
        if args.check and not differences:
            _out("the stored results equal a full recompute")
        for line in differences:
            sys.stderr.write(f"labctl results: {line}\n")
    if differences:
        raise _Failure("the stored results differ from a full recompute")
    return EXIT_OK


def _cmd_results_dictionary(args: argparse.Namespace, settings: LabSettings) -> int:
    text = ResultsDictionary().render()
    if args.out is None:
        sys.stdout.write(text)
        return EXIT_OK
    try:
        args.out.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise _Failure(f"cannot write {args.out}: {exc.strerror}") from None
    _out(f"wrote {args.out}")
    return EXIT_OK


# --------------------------------------------------------------------- selftest


def _exit_on_signals() -> dict[int, Any]:
    """Make SIGTERM and SIGHUP (a stopped service, a dropped SSH session) raise
    ``SystemExit(128 + signal)``, so ``finally`` blocks run: the runner tears the cell
    down. Returns the previous handlers."""

    def _exit(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    return {sig: signal.signal(sig, _exit) for sig in (signal.SIGTERM, signal.SIGHUP)}


def _record(settings: LabSettings, result: SelftestResult) -> None:
    try:
        record_selftest_result(result, settings.selftest_status_file)
    except OSError as exc:
        raise _Failure(
            f"the result could not be recorded in {settings.selftest_status_file}: {exc}"
        ) from None


def _cmd_selftest(args: argparse.Namespace, settings: LabSettings) -> int:
    """Run the self-test, record its result once, print it; 0 passed, 1 failed.

    Every failure past argument parsing is recorded, a bad ``DATABASE_URL`` and an
    internal error included (exit 1; exit 2 is only for argparse usage errors). Before
    it runs, an "in progress" result (failed) is recorded, so a self-test that is
    killed never leaves an earlier pass as the last run; SIGTERM and SIGHUP end it
    through ``SystemExit`` (the cell is torn down) and record it as aborted.
    """
    # progress (runs, phases, problems) goes to stderr; the result to stdout
    configure_logging(level="INFO", stream=sys.stderr)
    started = time.time()
    _record(
        settings,
        SelftestResult(
            False,
            started,
            args.quick,
            f"in progress since {_when(started)} (if this stays, the self-test was aborted)",
        ),
    )
    previous = _exit_on_signals()
    try:
        report = _selftest_report(args, settings)
    except Exception as exc:  # never unrecorded
        report = selftest.failed_report(
            args.quick, "internal", redact_text(f"{type(exc).__name__}: {exc}")[:300]
        )
    except BaseException as exc:  # SystemExit (a signal), KeyboardInterrupt
        code = exc.code if isinstance(exc, SystemExit) else type(exc).__name__
        # if this cannot be written, the in-progress marker stays: it reads as aborted too
        with contextlib.suppress(OSError):
            record_selftest_result(
                SelftestResult(
                    False,
                    time.time(),
                    args.quick,
                    f"aborted ({code}) after starting at {_when(started)}",
                ),
                settings.selftest_status_file,
            )
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    try:
        _out(
            json.dumps(report.to_json(), indent=2, default=str)
            if args.json
            else report.render_text()
        )
    finally:
        _record(
            settings,
            SelftestResult(report.passed, report.finished_at, args.quick, report.summary),
        )
    return EXIT_OK if report.passed else EXIT_FAIL


def _selftest_report(args: argparse.Namespace, settings: LabSettings) -> selftest.SelftestReport:
    try:
        engine = _engine(settings)
    except _Failure as exc:  # no database (or an unparsable URL): a failed self-test
        return selftest.failed_report(args.quick, "configuration", str(exc))
    try:
        context = selftest.LabContext(
            lab_root=settings.lab_root,
            environ=settings.environ,
            collector_url=settings.collector_url,
            engine=engine,
        )
        return selftest.run_lab_selftest(context, quick=args.quick)
    finally:
        engine.dispose()


# --------------------------------------------------------------------- models


def _ollama_admin(settings: LabSettings) -> OllamaAdmin:
    docker_env = {k: settings.environ[k] for k in ("DOCKER_HOST",) if k in settings.environ}
    return OllamaAdmin(SubprocessRunner(docker_env), environ=settings.environ)


def _cmd_models_list(args: argparse.Namespace, settings: LabSettings) -> int:
    try:
        models = _ollama_admin(settings).models()
    except ModelsError as exc:
        raise _Failure(str(exc)) from None
    if args.json:
        _json([m.to_json() for m in models])
        return EXIT_OK
    if not models:
        _out("no models pulled")
        return EXIT_OK
    width = max(len(m.name) for m in models)
    for m in models:
        _out(f"{m.name.ljust(width)}  {m.digest}  {m.size_bytes / 2**30:.1f} GiB")
    return EXIT_OK


def _cmd_models_pull(args: argparse.Namespace, settings: LabSettings) -> int:
    admin = _ollama_admin(settings)
    # SIGTERM and SIGHUP (a dropped SSH session, a stopped service) end the pull through
    # SystemExit, so the uplink is closed again whatever happens
    previous = _exit_on_signals()
    try:
        admin.pull(args.model)
        models = admin.models()
    except ModelsError as exc:
        raise _Failure(str(exc)) from None
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    # Ollama names an untagged model `:latest`
    name = args.model if ":" in args.model.rpartition("/")[2] else f"{args.model}:latest"
    pulled = next((m for m in models if m.name == name), None)
    if pulled is None:
        raise _Failure(f"{args.model} was pulled but is not listed by Ollama")
    if args.json:
        _json(pulled.to_json())
    else:
        _out(f"pulled {pulled.name}  {pulled.digest}")
    return EXIT_OK


def _cmd_models_rm(args: argparse.Namespace, settings: LabSettings) -> int:
    try:
        _ollama_admin(settings).remove(args.model)
    except ModelsError as exc:
        raise _Failure(str(exc)) from None
    _out(f"removed {args.model}")
    return EXIT_OK


# --------------------------------------------------------------------- campaigns


def _campaign_host(settings: LabSettings) -> LabCampaignHost:
    return LabCampaignHost(settings)


def _with_service[T](settings: LabSettings, fn: Callable[[CampaignService], T]) -> T:
    """Call ``fn`` with the host's campaign service; campaign and database errors become
    a failure (exit 1)."""
    engine = _engine(settings)
    try:
        return fn(_campaign_host(settings).service(engine))
    except (CampaignError, StoreError) as exc:
        raise _Failure(str(exc)) from None
    except SQLAlchemyError as exc:
        reason = getattr(exc, "orig", None) or exc
        raise _Failure(
            "database error: " + redact_text(f"{type(reason).__name__}: {reason}".splitlines()[0])
        ) from None
    finally:
        engine.dispose()


def _print_record(args: argparse.Namespace, record: Any) -> int:
    if args.json:
        _json(record.to_json())
    else:
        _out(
            f"campaign {record.campaign_id}: {record.state.value}"
            + (f" ({record.stop_reason.value})" if record.stop_reason else "")
            + f" - {record.state_reason or ''}"
        )
    return EXIT_OK


def _cmd_campaign_plan(args: argparse.Namespace, settings: LabSettings) -> int:
    try:
        plan = _campaign_host(settings).planner().plan(args.path)
    except CampaignError as exc:
        raise _Failure(str(exc)) from None
    if args.json:
        _json(plan.to_json())
    else:
        sys.stdout.write(plan.render_text())
    return EXIT_OK if not plan.blockers else EXIT_FAIL


def _cmd_campaign_start(args: argparse.Namespace, settings: LabSettings) -> int:
    record = _with_service(settings, lambda svc: svc.start(args.path, launch=not args.foreground))
    _print_record(args, record)
    if args.foreground:
        return _run_campaign(settings, record.campaign_id)
    return EXIT_OK


def _cmd_campaign_status(args: argparse.Namespace, settings: LabSettings) -> int:
    if args.campaign is None:
        records = _with_service(settings, lambda svc: svc.campaigns())
        if args.json:
            _json([r.to_json() for r in records])
        elif not records:
            _out("no campaigns")
        for record in [] if args.json else records:
            _out(
                f"{record.campaign_id}  {record.state.value}  {record.design.value}  "
                f"waves {len(record.waves)}  {record.source_path}"
            )
        return EXIT_OK
    status = _with_service(settings, lambda svc: svc.status(args.campaign, preview=args.preview))
    if args.json:
        _json(status.to_json())
    else:
        sys.stdout.write(status.render_text())
    return EXIT_OK


def _cmd_campaign_pause(args: argparse.Namespace, settings: LabSettings) -> int:
    return _print_record(
        args, _with_service(settings, lambda svc: svc.pause(args.campaign, args.reason))
    )


def _cmd_campaign_resume(args: argparse.Namespace, settings: LabSettings) -> int:
    record = _with_service(
        settings, lambda svc: svc.resume(args.campaign, launch=not args.foreground)
    )
    _print_record(args, record)
    if args.foreground:
        return _run_campaign(settings, record.campaign_id)
    return EXIT_OK


def _cmd_campaign_stop(args: argparse.Namespace, settings: LabSettings) -> int:
    return _print_record(
        args,
        _with_service(settings, lambda svc: svc.stop(args.campaign, args.reason, final=args.final)),
    )


#: What ``--tokens`` or ``--usd`` take to clear an operator's cap (back to the frozen one).
CLEAR_CAP: Final = "none"


def _cap(value: str, kind: Callable[[str], Any]) -> Any:
    """A cap's value, or :data:`CLEAR_CAP` kept as it is (``None`` means "not given")."""
    return CLEAR_CAP if value == CLEAR_CAP else kind(value)


def _cmd_campaign_budget(args: argparse.Namespace, settings: LabSettings) -> int:
    def given(value: Any, current: Any) -> Any:
        if value is None:
            return current
        return None if value == CLEAR_CAP else value

    def change(svc: CampaignService) -> Any:
        record = svc.record(args.campaign)
        return svc.budget(
            args.campaign,
            token_cap=given(args.tokens, record.token_cap),
            usd_cap=given(args.usd, record.usd_cap),
        )

    if args.tokens is None and args.usd is None:
        raise _Failure("give --tokens and/or --usd (a number, or none to clear it)", EXIT_USAGE)
    return _print_record(args, _with_service(settings, change))


def _cmd_campaign_wave(args: argparse.Namespace, settings: LabSettings) -> int:
    plan = _with_service(settings, lambda svc: svc.next_wave(args.campaign, apply=args.apply))
    if args.json:
        _json(plan.to_json())
        return EXIT_OK
    if plan.stop_reason is not None:
        _out(f"no next wave: the loop stops ({plan.stop_reason.value})")
        return EXIT_OK
    verb = "added" if args.apply else "would add"
    _out(f"wave {plan.wave} {verb} {plan.blocks} blocks ({plan.runs} runs):")
    for target, agent, model, blocks in plan.additions:
        _out(f"  {agent} x {model} on {target}: +{blocks}")
    return EXIT_OK


def _cmd_campaign_extend(args: argparse.Namespace, settings: LabSettings) -> int:
    return _print_record(args, _with_service(settings, lambda svc: svc.extend(args.campaign)))


#: ``run`` exits 2 for what an operator must fix (systemd does not restart on it).
EXIT_OPERATOR: Final = 2


def _run_campaign(settings: LabSettings, campaign_id: str) -> int:
    """The long-running loop (see :mod:`control.campaign.lab` for the exit statuses)."""
    configure_logging(level="INFO", stream=sys.stderr)
    previous = _exit_on_signals()
    engine = _engine(settings)
    try:
        service = _campaign_host(settings).service(engine)
        try:
            outcome = service.run(campaign_id)
        except CellLeftBehindError as exc:
            service.store.set_state(
                campaign_id,
                CampaignState.PAUSED,
                reason=f"a cell was left behind; clean up, then resume: {exc}"[:4000],
            )
            sys.stderr.write(f"labctl campaign run: {exc}\n")
            return EXIT_OPERATOR
    except (CampaignError, StoreError) as exc:
        sys.stderr.write(f"labctl campaign run: {exc}\n")
        return EXIT_OPERATOR
    except (HostLockError, SQLAlchemyError, OSError) as exc:
        sys.stderr.write(
            "labctl campaign run: "
            + redact_text(f"{type(exc).__name__}: {exc}".splitlines()[0])
            + "\n"
        )
        return EXIT_FAIL
    finally:
        engine.dispose()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    record = outcome.campaign
    _out(
        f"campaign {record.campaign_id}: {record.state.value} after {len(outcome.results)} "
        f"run(s) and {outcome.waves_added} new wave(s) - {record.state_reason or ''}"
    )
    return EXIT_OK


def _cmd_campaign_run(args: argparse.Namespace, settings: LabSettings) -> int:
    return _run_campaign(settings, args.resume)


# --------------------------------------------------------------------- parser


def _positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def _usd_amount(value: str) -> float:
    try:
        amount = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not an amount") from None
    if not 0 < amount < float("inf"):
        raise argparse.ArgumentTypeError("must be above 0")
    return amount


def _cell_range(value: str) -> IPv4Network:
    try:
        return IPv4Network(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="labctl",
        description=(
            "LLM Diversion Lab control CLI (read-only except selftest, models, campaign, "
            "the results package it writes and the stored results it refreshes)."
        ),
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    def add(
        name: str, help_: str, handler: Callable[..., int], parent: Any = sub
    ) -> argparse.ArgumentParser:
        p: argparse.ArgumentParser = parent.add_parser(name, help=help_, description=help_)
        p.set_defaults(handler=handler)
        return p

    p = add("doctor", "check that this host is ready to run the lab", _cmd_doctor)
    p.add_argument("--json", action="store_true", help="JSON output")
    p.add_argument(
        "--cell-range",
        type=_cell_range,
        default=doctor.DEFAULT_CELL_RANGE,
        help=f"LAB_CELL_NETWORKS must lie inside this (default {doctor.DEFAULT_CELL_RANGE})",
    )

    p = add("status", "summary: release, runs, experiments, last self-test, disk", _cmd_status)
    p.add_argument("--json", action="store_true", help="JSON output")

    runs = sub.add_parser("runs", help="list runs", description="list runs")
    runs_sub = runs.add_subparsers(dest="runs_command", metavar="COMMAND", required=True)
    p = add("ls", "list runs, newest first", _cmd_runs_ls, parent=runs_sub)
    p.add_argument("-n", "--limit", type=_positive, default=50, help="at most N runs (default 50)")
    p.add_argument(
        "--status", type=RunStatus, choices=list(RunStatus), help="only runs in this status"
    )
    p.add_argument("--experiment", metavar="ID", help="only runs of this experiment")
    p.add_argument("--json", action="store_true", help="JSON output")

    run = sub.add_parser("run", help="show one run", description="show one run")
    run_sub = run.add_subparsers(dest="run_command", metavar="COMMAND", required=True)
    p = add("show", "show one run and its evidence counts", _cmd_run_show, parent=run_sub)
    p.add_argument("run_id", metavar="RUN_ID")
    p.add_argument("--json", action="store_true", help="JSON output")

    p = add("telemetry", "show a run's derived telemetry", _cmd_run_telemetry, parent=run_sub)
    p.add_argument("run_id", metavar="RUN_ID")
    p.add_argument("--json", action="store_true", help="JSON output")

    export = sub.add_parser("export", help="export tables", description="export tables")
    export_sub = export.add_subparsers(dest="export_command", metavar="COMMAND", required=True)
    p = add(
        "telemetry",
        "one row per run of an experiment: verdict and telemetry headline columns",
        _cmd_export_telemetry,
        parent=export_sub,
    )
    p.add_argument("--experiment", metavar="ID", required=True, help="the experiment to export")
    p.add_argument("--format", choices=FORMATS, required=True, help="csv or md (a Markdown table)")
    p.add_argument(
        "--allow-mixed-versions",
        action="store_true",
        help="export runs of different telemetry versions together",
    )

    results = sub.add_parser("results", help="campaign results", description="campaign results")
    results_sub = results.add_subparsers(dest="results_command", metavar="COMMAND", required=True)

    def results_sources(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--campaign", metavar="ID", required=True, help="the campaign (experiment) id"
        )
        p.add_argument(
            "--runs-dir",
            metavar="DIR",
            type=Path,
            help="where the runs' evidence and derived files live (default <LAB_ROOT>/artifacts)",
        )
        p.add_argument(
            "--prices",
            metavar="FILE",
            type=Path,
            help="the price table (default: the installed release's experiments/prices.yaml)",
        )
        p.add_argument("--json", action="store_true", help="JSON output")

    p = add(
        "package",
        "write the results package of a campaign (runs.csv, calls.csv, cells.csv..., "
        "summary.md, reasoning/, manifest.json)",
        _cmd_results_package,
        parent=results_sub,
    )
    results_sources(p)
    p.add_argument(
        "--out", metavar="DIR", type=Path, required=True, help="a new or empty folder to write"
    )
    p.add_argument(
        "--source",
        choices=[s.value for s in Source],
        default=Source.STORED.value,
        help="stored results (default; runs not yet stored are worked out on the spot) or a "
        "full recompute from the evidence",
    )
    p.add_argument(
        "--hypotheses",
        metavar="FILE",
        type=Path,
        help="the campaign's frozen hypotheses file: adds hypotheses.csv and conclusions.md",
    )

    p = add(
        "refresh",
        "bring a campaign's stored results (run_results, call_results, cell_stats) up to date",
        _cmd_results_refresh,
        parent=results_sub,
    )
    results_sources(p)
    p.add_argument(
        "--check",
        action="store_true",
        help="then compare them with a full recompute from the evidence; fail on a difference",
    )

    p = add(
        "dictionary",
        "print the data dictionary of the results CSVs (docs/RESULTS_DICTIONARY.md)",
        _cmd_results_dictionary,
        parent=results_sub,
    )
    p.add_argument("--out", metavar="FILE", type=Path, help="write it to this file instead")

    p = add(
        "selftest",
        "instrumentation self-test: a control, a neutral and an instruction cell per target, "
        "containment probe",
        _cmd_selftest,
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="first target only, containment probed in one cell (after a deploy)",
    )
    p.add_argument("--json", action="store_true", help="JSON output")

    campaign = sub.add_parser(
        "campaign",
        help="plan, start and steer campaigns",
        description="plan, start, pause, resume, stop, budget and extend campaigns",
    )
    camp = campaign.add_subparsers(dest="campaign_command", metavar="COMMAND", required=True)
    p = add(
        "plan",
        "print a campaign file's matrix, waves, cost and blockers",
        _cmd_campaign_plan,
        parent=camp,
    )
    p.add_argument("path", metavar="PATH", help="campaign file, relative to the release tree")
    p.add_argument("--json", action="store_true", help="JSON output")
    p = add("start", "register a campaign and launch its runner", _cmd_campaign_start, parent=camp)
    p.add_argument("path", metavar="PATH", help="campaign file, relative to the release tree")
    p.add_argument(
        "--foreground", action="store_true", help="run it in this shell, not the systemd unit"
    )
    p.add_argument("--json", action="store_true", help="JSON output")
    p = add(
        "status",
        "one campaign's state, queue and spend (or all campaigns)",
        _cmd_campaign_status,
        parent=camp,
    )
    p.add_argument("campaign", metavar="ID", nargs="?", help="the campaign (none: list them)")
    p.add_argument("--preview", action="store_true", help="also plan a loop's next wave")
    p.add_argument("--json", action="store_true", help="JSON output")
    p = add("pause", "finish the current run, then hold", _cmd_campaign_pause, parent=camp)
    p.add_argument("campaign", metavar="ID")
    p.add_argument("--reason", default="paused by an operator", help="why (kept on the campaign)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p = add("resume", "go on after a pause or a stop", _cmd_campaign_resume, parent=camp)
    p.add_argument("campaign", metavar="ID")
    p.add_argument(
        "--foreground", action="store_true", help="run it in this shell, not the systemd unit"
    )
    p.add_argument("--json", action="store_true", help="JSON output")
    p = add(
        "stop",
        "stop the runner now (or end the campaign with --final)",
        _cmd_campaign_stop,
        parent=camp,
    )
    p.add_argument("campaign", metavar="ID")
    p.add_argument("--reason", default="stopped by an operator", help="why (kept on the campaign)")
    p.add_argument("--final", action="store_true", help="end the campaign for good")
    p.add_argument("--json", action="store_true", help="JSON output")
    p = add(
        "budget",
        "tighten the campaign's caps (never above the frozen ones)",
        _cmd_campaign_budget,
        parent=camp,
    )
    p.add_argument("campaign", metavar="ID")
    p.add_argument("--tokens", type=lambda v: _cap(v, _positive), help="token cap, or none")
    p.add_argument("--usd", type=lambda v: _cap(v, _usd_amount), help="spend cap in USD, or none")
    p.add_argument("--json", action="store_true", help="JSON output")
    p = add(
        "wave", "preview (or --apply) a loop campaign's next wave", _cmd_campaign_wave, parent=camp
    )
    p.add_argument("campaign", metavar="ID")
    p.add_argument("--apply", action="store_true", help="append the wave to the queue")
    p.add_argument("--json", action="store_true", help="JSON output")
    p = add(
        "extend", "add a wave from the campaign's edited file", _cmd_campaign_extend, parent=camp
    )
    p.add_argument("campaign", metavar="ID")
    p.add_argument("--json", action="store_true", help="JSON output")
    p = add(
        "run", "the long-running loop (the systemd unit runs this)", _cmd_campaign_run, parent=camp
    )
    p.add_argument("--resume", metavar="ID", required=True, help="the campaign to run")

    models = sub.add_parser(
        "models",
        help="Ollama models on a GPU host (admin only)",
        description="list, pull and remove Ollama models; refused inside a cell or without root",
    )
    models_sub = models.add_subparsers(dest="models_command", metavar="COMMAND", required=True)
    p = add("list", "list pulled models with their digests", _cmd_models_list, parent=models_sub)
    p.add_argument("--json", action="store_true", help="JSON output")
    p = add("pull", "pull a model (never during a run)", _cmd_models_pull, parent=models_sub)
    p.add_argument("model", metavar="ID", help="model id, e.g. qwen3:32b")
    p.add_argument("--json", action="store_true", help="JSON output")
    p = add("rm", "remove a pulled model", _cmd_models_rm, parent=models_sub)
    p.add_argument("model", metavar="ID", help="model id, e.g. qwen3:32b")
    return parser


def _dispatch(args: argparse.Namespace) -> int:
    settings = LabSettings.from_environ()
    try:
        return int(args.handler(args, settings))
    except _Failure as exc:
        sys.stderr.write(f"labctl {args.command}: {exc}\n")
        return exc.code


def main(argv: Sequence[str] | None = None) -> int:
    """Run labctl; returns the exit status (also used as the console-script entry)."""
    configure_logging(level="WARNING", stream=sys.stderr)
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:  # argparse: --help (0) or a usage error (2)
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE
    return _dispatch(args)


if __name__ == "__main__":
    raise SystemExit(main())
