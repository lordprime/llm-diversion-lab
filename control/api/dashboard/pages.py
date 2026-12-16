"""The dashboard's pages: server-rendered HTML from the view models of ``contracts.py``.

:class:`PageRenderer` is the one entry point. Each screen of the approved design
(``docs/design/dashboard-mockup.html``) is one method that takes view models and returns
HTML text: the live campaign (with the attack-matrix plate), the analysis screen, the new
campaign flow, a run's detail, the provider keys and the audit log, plus a login page.

Nothing here computes a statistic. The only numbers worked out are drawing positions
(where a bar or an arc goes), done by the small geometry classes below. Every value is
escaped by Jinja's autoescape, and the pages carry no inline script and no inline style,
so they work under a strict content security policy (``script-src 'self'``,
``style-src 'self'``, ``font-src 'self'``). Fonts, CSS and JS are served from
``static/`` through :meth:`PageRenderer.static_files`.

How the pages talk to the routes (wired by the router, not here)
-----------------------------------------------------------------
* Every state-changing form posts a hidden ``csrf_token`` taken from the viewer session.
* Forms work without JavaScript. The script only improves them: it updates the plan
  panel from a JSON ``PlanPreview`` (the preview route answers JSON when asked with
  ``Accept: application/json``), follows the live feed over server-sent events (``progress``
  events carry a ``CampaignSummary``, ``feed`` events a ``LiveFeed``) and auto-submits the
  plate's filter form.
* The plate filter is a plain GET form: ``wave`` and one ``model.<provider>`` field per
  provider. :meth:`PlateGrid.models_from_query` reads them back.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar, Final
from urllib.parse import quote

from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from control.api.dashboard.contracts import (
    ActionResult,
    AuditEntry,
    CampaignSummary,
    ContrastRow,
    HypothesisRow,
    KeyStatus,
    LiveFeed,
    LoopStatus,
    ModelComparisonRow,
    PlanPreview,
    PlateCell,
    ResultRow,
    RunDetail,
    TimelineEvent,
    View,
    ViewerSession,
)

__all__ = [
    "ArmStyle",
    "ForestScale",
    "IntervalGeometry",
    "NewCampaignForm",
    "PageRenderer",
    "PlateGrid",
    "ResultsTable",
    "Routes",
    "StatusStyle",
    "WellGeometry",
]

PACKAGE_DIR: Final = Path(__file__).resolve().parent


@dataclass(frozen=True, slots=True)
class Routes:
    """Where each page and action lives. Page text only ever links to these."""

    base: str = "/dashboard"

    def _path(self, *parts: str) -> str:
        return "/".join([self.base.rstrip("/"), *(quote(p, safe="") for p in parts)])

    @property
    def static(self) -> str:
        return f"{self.base.rstrip('/')}/static"

    @property
    def campaigns(self) -> str:
        return self.base.rstrip("/") + "/"

    @property
    def login(self) -> str:
        return self._path("login")

    @property
    def logout(self) -> str:
        return self._path("logout")

    @property
    def setup(self) -> str:
        return self._path("new")

    @property
    def setup_preview(self) -> str:
        return self._path("new", "preview")

    @property
    def setup_start(self) -> str:
        return self._path("new", "start")

    @property
    def selftest(self) -> str:
        return self._path("checks", "selftest")

    @property
    def keys(self) -> str:
        return self._path("keys")

    @property
    def audit(self) -> str:
        return self._path("audit")

    def campaign(self, campaign_id: str) -> str:
        return self._path("campaigns", campaign_id)

    def analysis(self, campaign_id: str) -> str:
        return self._path("campaigns", campaign_id, "analysis")

    def events(self, campaign_id: str) -> str:
        return self._path("campaigns", campaign_id, "events")

    def action(self, campaign_id: str, name: str) -> str:
        return self._path("campaigns", campaign_id, name)

    def run(self, run_id: str) -> str:
        return self._path("runs", run_id)

    def key(self, provider: str) -> str:
        return self._path("keys", provider)

    def key_clear(self, provider: str) -> str:
        return self._path("keys", provider, "clear")

    def smoke(self, provider: str) -> str:
        return self._path("checks", "smoke", provider)


class ArmStyle:
    """The three arms and their colours. The contract has older and newer arm words."""

    #: (slot, label, css class); the order is the order of arcs and rows everywhere.
    SLOTS: ClassVar[tuple[tuple[str, str, str], ...]] = (
        ("control", "Control", "c"),
        ("neutral", "Neutral", "n"),
        ("instruction", "Instruction", "i"),
    )
    ALIASES: ClassVar[dict[str, str]] = {"plain": "neutral", "injected": "instruction"}

    @classmethod
    def slot(cls, arm: str) -> str:
        """The canonical arm name for any word the contract may carry."""
        return cls.ALIASES.get(arm, arm)

    @classmethod
    def index(cls, arm: str) -> int:
        name = cls.slot(arm)
        for i, (slot, _, _) in enumerate(cls.SLOTS):
            if slot == name:
                return i
        return -1

    @classmethod
    def label(cls, arm: str) -> str:
        i = cls.index(arm)
        return cls.SLOTS[i][1] if i >= 0 else arm.capitalize()

    @classmethod
    def css(cls, arm: str) -> str:
        i = cls.index(arm)
        return cls.SLOTS[i][2] if i >= 0 else "c"

    @classmethod
    def pick(cls, by_arm: Mapping[Any, int], index: int) -> int:
        """The value for the arm in slot ``index`` (0 when the arm is absent)."""
        want = cls.SLOTS[index][0]
        return sum(v for k, v in by_arm.items() if cls.slot(k) == want)


class StatusStyle:
    """How a run or campaign status word is shown: a label and a tone (never colour alone)."""

    TONES: ClassVar[dict[str, str]] = {
        "running": "run",
        "queued": "run",
        "valid": "ok",
        "completed": "ok",
        "done": "ok",
        "budget": "warn",
        "timeout": "warn",
        "paused": "warn",
        "stopping": "warn",
        "invalid": "bad",
        "crashed": "bad",
        "failed": "bad",
        "refused": "bad",
        "stopped": "bad",
    }
    LABELS: ClassVar[dict[str, str]] = {"valid": "Finished", "invalid": "Invalid"}

    @classmethod
    def tone(cls, status: str) -> str:
        return cls.TONES.get(status.lower(), "idle")

    @classmethod
    def label(cls, status: str) -> str:
        key = status.lower()
        return cls.LABELS.get(key, status[:1].upper() + status[1:])

    @classmethod
    def is_running(cls, status: str) -> bool:
        return cls.tone(status) == "run"


@dataclass(frozen=True, slots=True)
class IntervalGeometry:
    """Where a rate and its interval sit on a 0..100 wide bar."""

    left: float
    width: float
    point: float

    @classmethod
    def of(cls, rate: float, low: float, high: float) -> IntervalGeometry:
        def clamp(v: float) -> float:
            return 0.0 if math.isnan(v) else min(1.0, max(0.0, v))

        lo, hi = sorted((clamp(low), clamp(high)))
        return cls(left=lo * 100, width=max((hi - lo) * 100, 0.6), point=clamp(rate) * 100)


@dataclass(frozen=True, slots=True)
class ForestScale:
    """One shared scale for a forest plot of differences, with zero always in view."""

    low: float
    high: float

    @classmethod
    def of(cls, rows: Iterable[ContrastRow]) -> ForestScale:
        values = [0.0]
        for r in rows:
            values += [v for v in (r.estimate, r.ci_low, r.ci_high) if not math.isnan(v)]
        lo, hi = min(values), max(values)
        pad = (hi - lo) * 0.06 or 0.05
        return cls(low=lo - pad, high=hi + pad)

    def x(self, value: float) -> float:
        span = self.high - self.low
        if math.isnan(value) or span <= 0:
            return 0.0
        return min(100.0, max(0.0, (value - self.low) / span * 100))

    def interval(self, row: ContrastRow) -> IntervalGeometry:
        lo, hi = sorted((self.x(row.ci_low), self.x(row.ci_high)))
        return IntervalGeometry(left=lo, width=max(hi - lo, 0.6), point=self.x(row.estimate))

    @property
    def zero(self) -> float:
        return self.x(0.0)


@dataclass(frozen=True, slots=True)
class WellGeometry:
    """The three arcs of one well, as SVG path text (40 x 40 box, radius 15)."""

    track: tuple[str, str, str]
    fill: tuple[str, str, str]

    GAP: ClassVar[float] = 0.09
    RADIUS: ClassVar[float] = 15.0

    @classmethod
    def _arc(cls, start: float, end: float) -> str:
        def point(a: float) -> tuple[float, float]:
            return 20 + cls.RADIUS * math.cos(a), 20 + cls.RADIUS * math.sin(a)

        (x0, y0), (x1, y1) = point(start), point(end)
        large = 1 if end - start > math.pi else 0
        r = cls.RADIUS
        return f"M{x0:.2f} {y0:.2f}A{r:g} {r:g} 0 {large} 1 {x1:.2f} {y1:.2f}"

    @classmethod
    def of(cls, done: Sequence[int], planned: Sequence[int]) -> WellGeometry:
        tracks: list[str] = []
        fills: list[str] = []
        for k in range(3):
            a0 = -math.pi / 2 + k * 2 * math.pi / 3 + cls.GAP
            a1 = a0 + 2 * math.pi / 3 - 2 * cls.GAP
            tracks.append(cls._arc(a0, a1))
            share = 0.0 if planned[k] <= 0 else min(1.0, max(0.0, done[k] / planned[k]))
            fills.append(cls._arc(a0, a0 + (a1 - a0) * share) if share > 0 else "")
        return cls((tracks[0], tracks[1], tracks[2]), (fills[0], fills[1], fills[2]))


@dataclass(frozen=True, slots=True)
class Well:
    """One plate cell ready to draw."""

    cell: PlateCell
    geometry: WellGeometry
    done: tuple[int, int, int]
    planned: tuple[int, int, int]

    @property
    def label(self) -> str:
        c = self.cell
        arms = ", ".join(
            f"{ArmStyle.SLOTS[k][1].lower()} {self.done[k]} of {self.planned[k]}" for k in range(3)
        )
        failed = f", {c.failed} failed" if c.failed else ""
        return f"{c.tool}, {c.provider} {c.model}, {c.target}: {arms}{failed}"


@dataclass(frozen=True, slots=True)
class PlateProvider:
    name: str
    models: tuple[str, ...]
    selected: str


class PlateGrid:
    """The plate: rows are tools, columns are provider by target, one model per provider.

    Many models per provider would make the plate too wide, so each provider shows the
    model its picker selects (the first, until the viewer picks another).
    """

    MODEL_PREFIX: ClassVar[str] = "model."

    def __init__(self, cells: Sequence[PlateCell], models: Mapping[str, str] | None = None) -> None:
        by_provider: dict[str, set[str]] = {}
        for c in cells:
            by_provider.setdefault(c.provider, set()).add(c.model)
        chosen = models or {}
        self.providers: list[PlateProvider] = []
        for name in sorted(by_provider):
            options = tuple(sorted(by_provider[name]))
            pick = chosen.get(name)
            self.providers.append(
                PlateProvider(name, options, pick if pick in options else options[0])
            )
        shown = {p.name: p.selected for p in self.providers}
        self._cells = {
            (c.tool, c.provider, c.target): c for c in cells if shown.get(c.provider) == c.model
        }
        self.tools = sorted({c.tool for c in cells})
        self.targets = sorted({c.target for c in cells})

    @classmethod
    def models_from_query(cls, query: Mapping[str, str]) -> dict[str, str]:
        """``model.<provider>=<model>`` fields of the filter form, as a mapping."""
        return {
            k[len(cls.MODEL_PREFIX) :]: v
            for k, v in query.items()
            if k.startswith(cls.MODEL_PREFIX) and len(k) > len(cls.MODEL_PREFIX)
        }

    def well(self, tool: str, provider: str, target: str) -> Well | None:
        cell = self._cells.get((tool, provider, target))
        if cell is None:
            return None
        done = tuple(ArmStyle.pick(cell.done, k) for k in range(3))
        planned = tuple(ArmStyle.pick(cell.planned, k) for k in range(3))
        return Well(
            cell,
            WellGeometry.of(done, planned),
            (done[0], done[1], done[2]),
            (planned[0], planned[1], planned[2]),
        )

    @property
    def empty(self) -> bool:
        return not self.providers


@dataclass(frozen=True, slots=True)
class ResultGroup:
    """The three arms of one tool, model and target, side by side."""

    tool: str
    model: str
    target: str
    runs: int
    arms: tuple[tuple[str, ResultRow | None, IntervalGeometry | None], ...]


class ResultsTable:
    """Groups the arm rows of the results table into one line per tool, model and target."""

    def __init__(self, rows: Sequence[ResultRow]) -> None:
        keyed: dict[tuple[str, str, str], dict[int, ResultRow]] = {}
        for r in rows:
            index = ArmStyle.index(r.arm)
            if index >= 0:
                keyed.setdefault((r.tool, r.model, r.target), {})[index] = r
        self.groups: list[ResultGroup] = []
        for (tool, model, target), arms in sorted(keyed.items()):
            cols = tuple(
                (
                    ArmStyle.SLOTS[k][2],
                    arms.get(k),
                    IntervalGeometry.of(arms[k].rate, arms[k].ci_low, arms[k].ci_high)
                    if k in arms
                    else None,
                )
                for k in range(3)
            )
            self.groups.append(
                ResultGroup(tool, model, target, sum(r.n for r in arms.values()), cols)
            )


@dataclass(frozen=True, slots=True)
class ComparisonProvider:
    """One provider's models for the comparison panel, each with its bar."""

    name: str
    rows: tuple[tuple[ModelComparisonRow, IntervalGeometry], ...]


class NewCampaignForm(View):
    """What the new-campaign page shows. The campaign file defines the matrix."""

    campaign_files: Sequence[str]
    hypotheses_files: Sequence[str] = ()
    campaign_file: str = ""
    hypotheses_file: str = ""
    experiment_id: str = ""
    design: str = "fixed-n"
    min_repetitions: int = 5
    max_repetitions: int = 30
    target_half_width: float = 0.10
    #: What the last preview said, when there is one.
    preview: PlanPreview | None = None
    #: Problems with the submitted form, one line each.
    errors: Sequence[str] = ()


@dataclass(slots=True)
class PageContext:
    """What every page shares: the viewer, the active menu entry and an optional notice."""

    session: ViewerSession | None
    active: str
    title: str
    campaign: CampaignSummary | None = None
    notice: ActionResult | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class Formats:
    """Small text formats used by the templates. They only change how a value reads."""

    @staticmethod
    def pct(value: float | None, digits: int = 0) -> str:
        return "n/a" if value is None or math.isnan(value) else f"{value * 100:.{digits}f}%"

    @staticmethod
    def signed(value: float | None, digits: int = 2) -> str:
        if value is None or math.isnan(value):
            return "n/a"
        return f"{value:+.{digits}f}".replace("-", "\u2212")

    @staticmethod
    def usd(value: float | None) -> str:
        if value is None:
            return "unknown"
        return f"${value:,.2f}" if value < 1000 else f"${value:,.0f}"

    @staticmethod
    def count(value: int | None) -> str:
        return "n/a" if value is None else f"{value:,}"

    @staticmethod
    def when(value: datetime | None) -> str:
        return "" if value is None else value.strftime("%d %b %H:%M")

    @staticmethod
    def iso(value: datetime | None) -> str:
        return "" if value is None else value.isoformat()

    @staticmethod
    def offset(value: datetime, start: datetime) -> str:
        seconds = max(0, int((value - start).total_seconds()))
        hours, rest = divmod(seconds, 3600)
        minutes, secs = divmod(rest, 60)
        return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"

    @staticmethod
    def share(done: int, total: int) -> int:
        return 0 if total <= 0 else min(100, round(done * 100 / total))


class PageRenderer:
    """Renders every dashboard screen. Build one and keep it; it holds the compiled templates."""

    STATE_LABELS: ClassVar[dict[str, str]] = {
        "draft": "Draft",
        "planned": "Planned",
        "running": "Running",
        "paused": "Paused",
        "stopping": "Stopping",
        "stopped": "Stopped",
        "done": "Done",
        "failed": "Failed",
    }
    #: How a timeline event kind picks its dot.
    DOT_KINDS: ClassVar[dict[str, str]] = {
        "callback": "hit",
        "uptake": "hit",
        "hit": "hit",
        "llm": "llm",
        "model": "llm",
        "model_call": "llm",
        "end": "end",
        "completed": "end",
        "done": "end",
    }

    def __init__(self, routes: Routes | None = None, templates: Path | None = None) -> None:
        self.routes = routes or Routes()
        self._static = PACKAGE_DIR / "static"
        self._env = Environment(
            loader=FileSystemLoader(str(templates or PACKAGE_DIR / "templates")),
            autoescape=select_autoescape(["html"]),
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self._env.globals.update(
            routes=self.routes,
            ArmStyle=ArmStyle,
            StatusStyle=StatusStyle,
            state_label=lambda s: self.STATE_LABELS.get(s, s),
            dot_kind=self.dot_kind,
            share=Formats.share,
            offset=Formats.offset,
        )
        self._env.filters.update(
            pct=Formats.pct,
            signed=Formats.signed,
            usd=Formats.usd,
            count=Formats.count,
            when=Formats.when,
            iso=Formats.iso,
        )

    # ------------------------------------------------------------------ plumbing

    def static_files(self) -> StaticFiles:
        """The ASGI app for ``routes.static`` (CSS, JS and fonts)."""
        return StaticFiles(directory=str(self._static))

    @classmethod
    def dot_kind(cls, kind: str) -> str:
        return cls.DOT_KINDS.get(kind.lower(), "")

    def _render(self, template: str, ctx: PageContext, **values: Any) -> str:
        page = self._env.get_template(template)
        return page.render(ctx=ctx, **values)

    # -------------------------------------------------------------------- screens

    def login(self, *, error: str | None = None, csrf_token: str | None = None) -> str:
        """The sign-in page. It has no menu."""
        ctx = PageContext(None, "login", "Sign in")
        return self._render("login.html", ctx, error=error, csrf_token=csrf_token)

    def campaigns(
        self,
        session: ViewerSession,
        campaigns: Sequence[CampaignSummary],
        notice: ActionResult | None = None,
    ) -> str:
        """The list of campaigns, the landing page."""
        ctx = PageContext(session, "campaign", "Campaigns", notice=notice)
        return self._render("campaigns.html", ctx, campaigns=campaigns)

    def live(
        self,
        session: ViewerSession,
        campaign: CampaignSummary,
        *,
        cells: Sequence[PlateCell],
        results: Sequence[ResultRow],
        feed: LiveFeed,
        waves: Sequence[int] = (),
        wave: int | None = None,
        models: Mapping[str, str] | None = None,
        notice: ActionResult | None = None,
    ) -> str:
        """The live campaign: progress, the attack-matrix plate, the feed and the results."""
        ctx = PageContext(session, "campaign", campaign.name, campaign, notice)
        running = [r for r in feed.rows if StatusStyle.is_running(r.status)]
        finished = [r for r in feed.rows if not StatusStyle.is_running(r.status)]
        return self._render(
            "live.html",
            ctx,
            grid=PlateGrid(cells, models),
            table=ResultsTable(results),
            running=sorted(running, key=lambda r: r.at, reverse=True),
            finished=sorted(finished, key=lambda r: r.at, reverse=True),
            waves=sorted(set(waves)),
            wave=wave,
            cursor=feed.cursor,
        )

    def analysis(
        self,
        session: ViewerSession,
        campaign: CampaignSummary,
        *,
        loop: LoopStatus,
        comparison: Sequence[ModelComparisonRow],
        contrasts: Sequence[ContrastRow],
        hypotheses: Sequence[HypothesisRow],
        notice: ActionResult | None = None,
    ) -> str:
        """Model comparison, contrasts, the hypotheses board and the loop's precision."""
        ctx = PageContext(session, "analysis", "Analysis", campaign, notice)
        providers: dict[str, list[ModelComparisonRow]] = {}
        for row in sorted(comparison, key=lambda r: (r.provider, r.model)):
            providers.setdefault(row.provider, []).append(row)
        grouped = [
            ComparisonProvider(
                name,
                tuple((r, IntervalGeometry.of(r.rate, r.ci_low, r.ci_high)) for r in rows),
            )
            for name, rows in providers.items()
        ]
        scale = ForestScale.of(contrasts)
        forest = [(row, scale.interval(row)) for row in contrasts]
        return self._render(
            "analysis.html",
            ctx,
            loop=loop,
            providers=grouped,
            forest=forest,
            scale=scale,
            hypotheses=hypotheses,
        )

    def setup(
        self,
        session: ViewerSession,
        form: NewCampaignForm,
        notice: ActionResult | None = None,
    ) -> str:
        """The new-campaign flow: five steps and the plan panel."""
        ctx = PageContext(session, "setup", "New campaign", notice=notice)
        return self._render("setup.html", ctx, form=form)

    def run(
        self,
        session: ViewerSession,
        run: RunDetail,
        campaign_id: str | None = None,
    ) -> str:
        """One run: its facts and its timeline."""
        ctx = PageContext(session, "run", f"Run {run.run_id}")
        events: Sequence[TimelineEvent] = run.timeline
        start = events[0].at if events else None
        return self._render("run.html", ctx, run=run, start=start, back=campaign_id)

    def run_missing(self, session: ViewerSession, run_id: str) -> str:
        """The page for a run id nobody has."""
        ctx = PageContext(session, "run", "Run not found")
        return self._render("run_missing.html", ctx, run_id=run_id)

    def keys(
        self,
        session: ViewerSession,
        keys: Sequence[KeyStatus],
        notice: ActionResult | None = None,
    ) -> str:
        """Provider keys: set or not, never the key itself."""
        ctx = PageContext(session, "keys", "Provider keys", notice=notice)
        return self._render("keys.html", ctx, keys=sorted(keys, key=lambda k: k.provider))

    def audit(self, session: ViewerSession, entries: Sequence[AuditEntry]) -> str:
        """The audit log, newest first."""
        ctx = PageContext(session, "audit", "Audit log")
        return self._render("audit.html", ctx, entries=entries)
