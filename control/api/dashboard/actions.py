"""The dashboard's state-changing actions, all through the campaign service layer.

:class:`ActionsService` is the contract's :class:`~control.api.dashboard.contracts.ActionService`.
Every operation is one call into :class:`~control.campaign.service.CampaignService` (the
same code ``labctl campaign`` runs) or into a host check (``labctl doctor``, the
self-test, a smoke run). Each action:

* returns an :class:`~control.api.dashboard.contracts.ActionResult` that says what
  happened or why not (a refused operation is a result, never an exception);
* writes one audit entry through :class:`~control.api.dashboard.contracts.AuditLog`,
  with the outcome ``ok``, ``denied`` (a bad actor or bad input) or ``error``.

Who may press a button (the viewer or operator role, the CSRF token) is the security
part's job and is decided before an action is called.

A new campaign comes from a campaign file in the release tree. The form may also set
the design (fixed-n or loop), the loop's stopping rule and the hypotheses file:
:class:`CampaignDrafts` then writes the changed copy under ``experiments/drafts/`` and
the planner reads that, so the plan and the campaign are exactly what the file says.
Anything the form changes still goes through the planner's own validation.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Protocol

import yaml

from control.api.dashboard.contracts import ActionResult, AuditEntry, AuditLog, PlanPreview
from control.api.dashboard.views import PlanPreviewBuilder
from control.campaign.plan import CAMPAIGN_ID, MAX_CAMPAIGN_BYTES, CampaignError, CampaignPlanner
from control.campaign.service import CampaignService
from control.cli import doctor
from control.cli.settings import LabSettings
from control.core.selftest_status import SelftestResult, record_selftest_result
from control.gateway.policy import Provider
from control.runner import selftest
from control.runner.store import StoreError

__all__ = [
    "ActionsService",
    "CampaignDrafts",
    "HostDoctor",
    "HostSelftest",
    "ProviderSmoke",
]

log = logging.getLogger(__name__)

MAX_ACTOR_CHARS: Final = 128
MAX_MESSAGE_CHARS: Final = 1500
DRAFTS_DIR: Final = "experiments/drafts"
#: What the new-campaign form may change in a campaign file.
DESIGNS: Final = {"fixed-n": "fixed", "fixed": "fixed", "loop": "loop"}
STOPPING_KEYS: Final = ("min_repetitions", "max_repetitions", "target_half_width")
SPEC_KEYS: Final = frozenset({"path", "experiment_id", "design", "stopping", "hypotheses"})
_ACTOR: Final = re.compile(r"[^\x00-\x1f\x7f]{1,128}")


class HostCheck(Protocol):
    """A check of this host: ``(passed, a short text)``."""

    def run(self) -> tuple[bool, str]: ...


class SmokeRunner(Protocol):
    """Starts one smoke run on a provider: ``(started, a short text)``."""

    def run(self, provider: str) -> tuple[bool, str]: ...


class HostDoctor:
    """``labctl doctor``: every host check, as text."""

    def __init__(self, settings: LabSettings) -> None:
        self._settings = settings

    def run(self) -> tuple[bool, str]:
        results = doctor.run_doctor(doctor.DoctorConfig(settings=self._settings))
        return doctor.exit_code(results) == 0, doctor.render_text(results)


class HostSelftest:
    """The instrumentation self-test (the quick one: one target), recorded like
    ``labctl selftest --quick`` records it so ``labctl status`` and the metrics see it."""

    def __init__(self, settings: LabSettings, context: Callable[[], selftest.LabContext]) -> None:
        self._settings = settings
        self._context = context

    def run(self) -> tuple[bool, str]:
        report = selftest.run_lab_selftest(self._context(), quick=True)
        try:
            record_selftest_result(
                SelftestResult(report.passed, report.finished_at, True, report.summary),
                self._settings.selftest_status_file,
            )
        except OSError as exc:
            return report.passed, f"{report.summary} (not recorded: {exc.strerror})"
        return report.passed, report.summary


class ProviderSmoke:
    """One smoke run per provider: starts the provider's smoke campaign
    (``experiments/smoke-<provider>.yaml``, one tool, one cell, one block) like any other."""

    def __init__(
        self, service: CampaignService, root: Path, template: str = "experiments/smoke-{}.yaml"
    ):
        self._service = service
        self._root = root.resolve()
        self._template = template

    def run(self, provider: str) -> tuple[bool, str]:
        known = {p.value for p in Provider if p is not Provider.OLLAMA}
        if provider not in known:
            return False, f"no such provider {provider!r}; the providers are " + ", ".join(
                sorted(known)
            )
        path = self._template.format(provider)
        if not (self._root / path).is_file():
            return False, f"there is no smoke campaign for {provider} ({path} is missing)"
        record = self._service.start(path)
        return True, f"smoke campaign {record.campaign_id} started ({record.latest.runs} runs)"


class CampaignDrafts:
    """Turns the new-campaign form into the campaign file the planner reads."""

    def __init__(self, planner: CampaignPlanner, drafts_dir: str = DRAFTS_DIR) -> None:
        self._planner = planner
        self._dir = drafts_dir

    def path_for(self, spec: Mapping[str, object]) -> str:
        """The campaign file for ``spec``: its own ``path``, or a changed copy of it."""
        unknown = set(spec) - SPEC_KEYS
        if unknown:
            raise CampaignError(
                "the form has fields this dashboard does not know: "
                + ", ".join(sorted(map(str, unknown)))
            )
        path = spec.get("path")
        if not isinstance(path, str) or not path or "\x00" in path or len(path) > 512:
            raise CampaignError("choose a campaign file")
        source = self._planner.source_path(path)
        if not any(spec.get(k) is not None for k in SPEC_KEYS - {"path"}):
            return source
        doc = self._read(source)
        campaign = doc.get("campaign")
        if not isinstance(campaign, dict):
            raise CampaignError(f"{source} is an experiment, not a campaign")
        self._change_campaign(spec, doc, campaign)
        new_id = str(doc.get("experiment_id", ""))
        target = f"{self._dir}/{new_id}.yaml"
        full = self._planner.root / target
        try:
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(
                yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8"
            )
        except OSError as exc:
            raise CampaignError(
                f"cannot write the campaign file {target}: {exc.strerror}"
            ) from None
        return self._planner.source_path(target)

    def _read(self, source: str) -> dict[str, Any]:
        full = self._planner.root / source
        try:
            with full.open("rb") as fh:
                data = fh.read(MAX_CAMPAIGN_BYTES + 1)
            doc = yaml.safe_load(data.decode("utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise CampaignError(
                f"campaign file {source}: cannot read it ({type(exc).__name__})"
            ) from None
        if len(data) > MAX_CAMPAIGN_BYTES or not isinstance(doc, dict):
            raise CampaignError(f"campaign file {source}: not a campaign file")
        return doc

    @staticmethod
    def _change_campaign(
        spec: Mapping[str, object], doc: dict[str, Any], campaign: dict[str, Any]
    ) -> None:
        new_id = spec.get("experiment_id")
        if new_id is not None:
            if not isinstance(new_id, str) or not CAMPAIGN_ID.fullmatch(new_id):
                raise CampaignError("the campaign id is letters, digits, '_' or '-', at most 64")
            doc["experiment_id"] = new_id
        elif not isinstance(doc.get("experiment_id"), str):
            raise CampaignError("the campaign file has no experiment_id")
        design = spec.get("design")
        if design is not None:
            if not isinstance(design, str) or design not in DESIGNS:
                raise CampaignError("the design is fixed-n or loop")
            campaign["design"] = DESIGNS[design]
            if DESIGNS[design] == "fixed":
                campaign.pop("stopping", None)
        stopping = spec.get("stopping")
        if stopping is not None:
            if campaign.get("design") != "loop":
                raise CampaignError("a stopping rule belongs to the loop design")
            if not isinstance(stopping, dict) or set(stopping) - set(STOPPING_KEYS):
                raise CampaignError("the stopping rule is " + ", ".join(STOPPING_KEYS))
            campaign["stopping"] = {**(campaign.get("stopping") or {}), **stopping}
        elif campaign.get("design") == "loop" and not campaign.get("stopping"):
            raise CampaignError("the loop design needs a stopping rule")
        hypotheses = spec.get("hypotheses")
        if hypotheses is not None:
            if not isinstance(hypotheses, str) or not hypotheses:
                raise CampaignError("choose the hypotheses file")
            campaign["hypotheses"] = hypotheses


class ActionsService:
    """The contract's :class:`~control.api.dashboard.contracts.ActionService`."""

    def __init__(
        self,
        *,
        service: CampaignService,
        audit: AuditLog,
        drafts: CampaignDrafts | None = None,
        doctor_check: HostCheck | None = None,
        selftest_check: HostCheck | None = None,
        smoke: SmokeRunner | None = None,
        on_change: Callable[[str | None], None] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._service = service
        self._audit = audit
        self._drafts = drafts or CampaignDrafts(service.planner)
        self._doctor = doctor_check
        self._selftest = selftest_check
        self._smoke = smoke
        self._on_change = on_change
        self._clock = clock
        # a host check or a smoke run takes minutes: one at a time, never a second click
        self._busy = threading.Lock()

    # ------------------------------------------------------------ the plan

    def preview(self, spec: dict[str, object]) -> PlanPreview:
        """What the form's campaign would run. A file that cannot be planned is a preview
        with no runs and the reason as its warning."""
        try:
            return PlanPreviewBuilder.of_plan(self._service.plan(self._drafts.path_for(spec)))
        except CampaignError as exc:
            return PlanPreview(
                runs_total=0, cells=0, waves=0, est_cost_usd=None, warnings=[self._text(exc)]
            )

    # ------------------------------------------------------------ campaigns

    def start(self, spec: dict[str, object], actor: str) -> ActionResult:
        label = str(spec.get("path", ""))[:200]

        def go() -> str:
            record = self._service.start(self._drafts.path_for(spec))
            return f"campaign {record.campaign_id} started: {record.latest.runs} runs in wave 1"

        return self._act("start", label, actor, go, campaign_id=None)

    def pause(self, campaign_id: str, actor: str) -> ActionResult:
        def go() -> str:
            record = self._service.pause(campaign_id, self._why("paused", actor))
            return f"campaign {record.campaign_id} will pause after its current run"

        return self._act("pause", campaign_id, actor, go, campaign_id=campaign_id)

    def resume(self, campaign_id: str, actor: str) -> ActionResult:
        def go() -> str:
            record = self._service.resume(campaign_id)
            return f"campaign {record.campaign_id} is running again"

        return self._act("resume", campaign_id, actor, go, campaign_id=campaign_id)

    def stop(self, campaign_id: str, actor: str) -> ActionResult:
        def go() -> str:
            record = self._service.stop(campaign_id, self._why("stopped", actor))
            return (
                f"campaign {record.campaign_id} is stopped (its current run is retried on resume)"
            )

        return self._act("stop", campaign_id, actor, go, campaign_id=campaign_id)

    def next_wave(self, campaign_id: str, actor: str, *, apply: bool = False) -> ActionResult:
        def go() -> str:
            plan = self._service.next_wave(campaign_id, apply=apply)
            if plan.stop_reason is not None:
                return f"no next wave: the loop stops ({plan.stop_reason.value})"
            verb = "added" if apply else "would add"
            return (
                f"wave {plan.wave} {verb} {plan.blocks} blocks ({plan.runs} runs) "
                f"over {len(plan.additions)} cells"
            )

        return self._act(
            "next_wave" if apply else "next_wave_preview",
            campaign_id,
            actor,
            go,
            campaign_id=campaign_id,
            changes=apply,
        )

    def set_budget(
        self, campaign_id: str, actor: str, *, token_cap: int | None, usd_cap: float | None
    ) -> ActionResult:
        def go() -> str:
            for name, cap in (("token cap", token_cap), ("spend cap", usd_cap)):
                if isinstance(cap, bool) or (isinstance(cap, float) and not math.isfinite(cap)):
                    raise CampaignError(f"the {name} is a number")
            record = self._service.budget(campaign_id, token_cap=token_cap, usd_cap=usd_cap)
            return (
                f"campaign {record.campaign_id} caps: "
                f"tokens {record.token_cap or 'the frozen cap'}, "
                f"USD {record.usd_cap or 'the frozen cap'}"
            )

        return self._act("budget", campaign_id, actor, go, campaign_id=campaign_id)

    # ------------------------------------------------------------ host checks

    def doctor(self, actor: str) -> ActionResult:
        return self._check("doctor", self._doctor, actor)

    def selftest(self, actor: str) -> ActionResult:
        return self._check("selftest", self._selftest, actor)

    def smoke(self, provider: str, actor: str) -> ActionResult:
        if self._smoke is None:
            return self._act(
                "smoke", provider, actor, self._unavailable("smoke runs"), campaign_id=None
            )
        runner = self._smoke
        return self._act(
            "smoke",
            provider[:64],
            actor,
            lambda: self._once(lambda: runner.run(provider)),
            campaign_id=None,
        )

    def _check(self, name: str, check: HostCheck | None, actor: str) -> ActionResult:
        if check is None:
            return self._act(
                name, "host", actor, self._unavailable(name), campaign_id=None, changes=False
            )
        runner = check
        return self._act(
            name, "host", actor, lambda: self._once(runner.run), campaign_id=None, changes=False
        )

    @staticmethod
    def _unavailable(what: str) -> Callable[[], str]:
        def refuse() -> str:
            raise CampaignError(f"{what} are not set up on this host")

        return refuse

    def _once(self, run: Callable[[], tuple[bool, str]]) -> str:
        """Run a host check unless another is running; a failed check is an error result."""
        if not self._busy.acquire(blocking=False):
            raise CampaignError("another check or smoke run is still running")
        try:
            passed, text = run()
        finally:
            self._busy.release()
        if not passed:
            raise CampaignError(text)
        return text

    # ------------------------------------------------------------ the one path

    def _act(
        self,
        action: str,
        target: str,
        actor: str,
        work: Callable[[], str],
        *,
        campaign_id: str | None,
        changes: bool = True,
    ) -> ActionResult:
        """Run ``work``, turn its refusal into a result, audit it, drop the cached views."""
        if not _ACTOR.fullmatch(actor or ""):
            self._record("unknown", action, target, "denied")
            return ActionResult(ok=False, message="the action needs a named user")
        try:
            message, outcome, ok = work(), "ok", True
        except (CampaignError, StoreError, ValueError) as exc:
            message, outcome, ok = self._text(exc), "error", False
        except Exception as exc:  # an action never takes the dashboard down
            log.exception("dashboard action %s %s failed", action, target)
            message, outcome, ok = f"{action} failed: {type(exc).__name__}", "error", False
        if ok and changes and self._on_change is not None:
            self._on_change(campaign_id)
        if not self._record(actor, action, target, outcome):
            message += " (the audit entry could not be written)"
        return ActionResult(ok=ok, message=message[:MAX_MESSAGE_CHARS])

    def _record(self, actor: str, action: str, target: str, outcome: str) -> bool:
        try:
            self._audit.record(
                AuditEntry(
                    at=self._clock(),
                    actor=actor[:MAX_ACTOR_CHARS],
                    action=action,
                    target=target[:200],
                    outcome=outcome,  # type: ignore[arg-type]
                )
            )
        except Exception:
            log.exception("the audit entry for %s %s could not be written", action, target)
            return False
        return True

    @staticmethod
    def _why(what: str, actor: str) -> str:
        return f"{what} from the dashboard by {actor[:MAX_ACTOR_CHARS]}"

    @staticmethod
    def _text(exc: BaseException) -> str:
        return " ".join(str(exc).split())[:MAX_MESSAGE_CHARS] or type(exc).__name__
