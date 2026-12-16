"""The dashboard's routes: pages and actions wired to the live views, behind the security layer.

Every route here hangs off one guard from :mod:`control.api.dashboard.auth`
(``require_role``), which signs the caller in, rate-limits, checks the role and, for any
state change, the same origin and the CSRF token. The security headers (strict CSP) come
from the middleware that :class:`~control.api.dashboard.security.SecuritySuite` installs,
so they cover these routes, the static files and every error response.

Pages are plain HTML forms (they work without JavaScript). A state-changing form answers
with the page it came from and a notice, so the result is shown without a redirect.

:class:`DashboardServices` builds the data side (views, actions, the live feed) once per
app, on first use, from the app's database engine and the lab settings. Tests put their
own on ``app.state.dashboard_services``.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import parse_qs

import yaml
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from sqlalchemy import Engine

from control.api.dashboard.actions import ActionsService, HostDoctor, HostSelftest, ProviderSmoke
from control.api.dashboard.auth import require_role
from control.api.dashboard.contracts import ActionResult, AuditLog, CampaignSummary, ViewerSession
from control.api.dashboard.keys import KeyRejected
from control.api.dashboard.live import DbActivityReader, LiveFeedService, SseStream
from control.api.dashboard.pages import NewCampaignForm, PageRenderer, PlateGrid
from control.api.dashboard.security import SecuritySuite
from control.api.dashboard.views import (
    DashboardViews,
    DbCellStatsReader,
    DbRunDetailReader,
    LoaderResultsSource,
)
from control.campaign.lab import LabCampaignHost
from control.campaign.plan import CAMPAIGN_ID, CampaignError
from control.cli.settings import LabSettings
from control.db.engine import get_engine, session_scope
from control.results.prices import PRICES_FILE, PriceTable
from control.results.traces import DerivedTelemetryFiles
from control.runner import selftest

__all__ = ["DashboardRoutes", "DashboardServices"]

#: Form bodies are small; a bigger one is refused.
MAX_FORM_BYTES = 64 << 10
#: Files in ``experiments/`` that are not campaigns.
NOT_CAMPAIGNS = ("hypotheses", "prices", "selftest")

HTML = "text/html; charset=utf-8"


class DashboardServices:
    """The data side of the dashboard: views, actions and the live feed of one lab host."""

    def __init__(
        self,
        views: DashboardViews,
        actions: ActionsService,
        sse: SseStream,
        feed: LiveFeedService,
        root: Path,
    ) -> None:
        self.views = views
        self.actions = actions
        self.sse = sse
        self.feed = feed
        self.root = root

    @classmethod
    def from_host(
        cls,
        settings: LabSettings,
        engine: Engine,
        audit: AuditLog,
        *,
        host: LabCampaignHost | None = None,
    ) -> DashboardServices:
        """Build everything from the lab settings and the database engine."""
        host = host or LabCampaignHost(settings)
        service = host.service(engine)
        # The same prices the materialiser stored its rows with, or no stored row matches.
        # A missing or broken table stops the dashboard rather than pricing nothing.
        prices = PriceTable.load(host.tree / PRICES_FILE)

        def sessions() -> Any:
            return session_scope(engine)

        views = DashboardViews(
            campaigns=service,
            source=LoaderResultsSource(
                sessions, DerivedTelemetryFiles(settings.lab_root / "artifacts"), prices
            ),
            cells=DbCellStatsReader(sessions),
            runs=DbRunDetailReader(sessions),
            root=host.tree,
        )

        def context() -> selftest.LabContext:
            return selftest.LabContext(
                lab_root=settings.lab_root,
                environ=settings.environ,
                collector_url=settings.collector_url,
                engine=engine,
            )

        actions = ActionsService(
            service=service,
            audit=audit,
            doctor_check=HostDoctor(settings),
            selftest_check=HostSelftest(settings, context),
            smoke=ProviderSmoke(service, host.tree),
            on_change=views.cache.drop,
        )
        feed = LiveFeedService(DbActivityReader(sessions))
        sse = SseStream(feed, views.summary)
        return cls(views, actions, sse, feed, host.tree)

    def campaign_files(self) -> tuple[list[str], list[str]]:
        """The campaign files and the hypotheses files in the release's ``experiments/``."""
        campaigns: list[str] = []
        hypotheses: list[str] = []
        folder = self.root / "experiments"
        for path in sorted(folder.glob("*.yaml")) if folder.is_dir() else []:
            rel = path.relative_to(self.root).as_posix()
            if path.stem.startswith("hypotheses"):
                hypotheses.append(rel)
            elif not path.stem.startswith(NOT_CAMPAIGNS) and self._is_campaign(path):
                campaigns.append(rel)
        return campaigns, hypotheses

    @staticmethod
    def _is_campaign(path: Path) -> bool:
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            return False
        return isinstance(doc, dict) and isinstance(doc.get("campaign"), dict)


class PageAuth:
    """Like ``require_role``, but a caller who is not signed in gets ``None`` (so a page
    can send them to the sign-in page) instead of a 401. Every other refusal still raises."""

    def __init__(self, role: str, group: str = "pages", limit: int = 240) -> None:
        self._guard: Any = require_role(role, group=group, limit=limit)  # type: ignore[arg-type]

    async def __call__(self, request: Request, response: Response) -> ViewerSession | None:
        try:
            result: ViewerSession = await self._guard(request, response)
        except HTTPException as exc:
            if exc.status_code == 401:
                return None
            raise
        return result


Viewer = Annotated[ViewerSession | None, Depends(PageAuth("viewer"))]
Operator = Annotated[ViewerSession | None, Depends(PageAuth("operator"))]
Reader = Annotated[ViewerSession | None, Depends(PageAuth("operator", "keys-read", 60))]
Acting = Annotated[ViewerSession, Depends(require_role("operator", group="actions", limit=60))]
KeyAdmin = Annotated[ViewerSession, Depends(require_role("admin", group="keys", limit=10))]


class Form:
    """A urlencoded form body, read by hand (no multipart dependency, size capped)."""

    def __init__(self, fields: Mapping[str, list[str]]) -> None:
        self._fields = fields

    @classmethod
    async def of(cls, request: Request) -> Form:
        if int(request.headers.get("content-length", "0") or 0) > MAX_FORM_BYTES:
            raise HTTPException(status_code=413, detail="body too large")
        raw = (await request.body())[: MAX_FORM_BYTES + 1]
        if len(raw) > MAX_FORM_BYTES:
            raise HTTPException(status_code=413, detail="body too large")
        return cls(parse_qs(raw.decode("utf-8", "replace"), keep_blank_values=True))

    def text(self, name: str) -> str:
        values = self._fields.get(name)
        return values[0].strip() if values else ""

    def number(self, name: str, kind: type[int] | type[float]) -> int | float | None:
        """The field as a number; ``None`` when blank, ``ValueError`` when it is not one."""
        text = self.text(name)
        return kind(text) if text else None


class DashboardRoutes:
    """Builds the router: pages, live feed, actions, keys and the audit log."""

    def __init__(self, renderer: PageRenderer | None = None) -> None:
        self.pages = renderer or PageRenderer()
        self.routes = self.pages.routes
        self.router = APIRouter(prefix="/dashboard", tags=["dashboard"])
        self._lock = threading.Lock()
        self._register()

    # ------------------------------------------------------------ wiring

    def install(self, app: FastAPI) -> None:
        """Mount the static files and add the routes (before the JSON key routes, so the
        keys page answers browsers and the JSON status answers scripts)."""
        app.mount(self.routes.static, self.pages.static_files(), name="dashboard-static")
        app.include_router(self.router)

    def services(self, request: Request) -> DashboardServices:
        """The app's services, built on first use from its engine and the environment."""
        state = request.app.state
        built = getattr(state, "dashboard_services", None)
        if isinstance(built, DashboardServices):
            return built
        with self._lock:
            built = getattr(state, "dashboard_services", None)
            if isinstance(built, DashboardServices):
                return built
            try:
                settings = LabSettings.from_environ(os.environ)
                engine = getattr(state, "engine", None) or get_engine()
                built = DashboardServices.from_host(
                    settings, engine, SecuritySuite.of(request).audit
                )
            except Exception as exc:  # a host that cannot run campaigns still gets a clear page
                raise HTTPException(
                    status_code=503, detail=f"the dashboard's data is not available: {exc}"
                ) from None
            state.dashboard_services = built
            return built

    def _register(self) -> None:
        add = self.router.add_api_route
        html: dict[str, Any] = {"response_class": HTMLResponse, "response_model": None}
        add("/", self.home, methods=["GET"], **html)
        add("", self.home, methods=["GET"], include_in_schema=False, **html)
        add("/login", self.login_page, methods=["GET"], **html)
        add("/campaigns/{campaign_id}", self.live, methods=["GET"], **html)
        add("/campaigns/{campaign_id}/analysis", self.analysis, methods=["GET"], **html)
        add("/campaigns/{campaign_id}/events", self.events, methods=["GET"], response_model=None)
        add("/campaigns/{campaign_id}/{name}", self.act, methods=["POST"], **html)
        add("/new", self.setup, methods=["GET"], **html)
        add("/new/preview", self.preview, methods=["POST"], response_model=None)
        add("/new/start", self.start, methods=["POST"], **html)
        add("/checks/selftest", self.run_selftest, methods=["POST"], **html)
        add("/checks/smoke/{provider}", self.run_smoke, methods=["POST"], **html)
        add("/runs/{run_id}", self.run, methods=["GET"], **html)
        add("/keys", self.keys, methods=["GET"], response_model=None)
        add("/keys/{provider}", self.set_key, methods=["POST"], **html)
        add("/keys/{provider}/clear", self.clear_key, methods=["POST"], **html)
        add("/audit", self.audit, methods=["GET"], **html)

    # ------------------------------------------------------------ helpers

    def _to_login(self) -> RedirectResponse:
        return RedirectResponse(self.routes.login, status_code=303)

    @staticmethod
    def _html(text: str, status: int = 200) -> HTMLResponse:
        return HTMLResponse(text, status_code=status)

    @staticmethod
    def _known(campaign_id: str) -> str:
        """A campaign id from a URL; anything that cannot be one is simply not found."""
        if not CAMPAIGN_ID.fullmatch(campaign_id):
            raise HTTPException(status_code=404, detail="no such campaign")
        return campaign_id

    @staticmethod
    def _wants_json(request: Request) -> bool:
        return "application/json" in request.headers.get("accept", "")

    def _live_html(
        self,
        request: Request,
        session: ViewerSession,
        campaign_id: str,
        notice: ActionResult | None = None,
    ) -> str:
        svc = self.services(request)
        campaign = self._summary(svc, campaign_id)
        query = request.query_params
        wave: int | None
        try:
            wave = int(query["wave"]) if query.get("wave") else None
        except ValueError:
            wave = None
        return self.pages.live(
            session,
            campaign,
            cells=svc.views.plate(campaign_id, wave),
            results=svc.views.results(campaign_id),
            feed=svc.feed.feed(campaign_id),
            waves=svc.views.waves(campaign_id),
            wave=wave,
            models=PlateGrid.models_from_query(dict(query)),
            notice=notice,
        )

    def _summary(self, svc: DashboardServices, campaign_id: str) -> CampaignSummary:
        campaign = svc.views.summary(self._known(campaign_id))
        if campaign is None:
            raise HTTPException(status_code=404, detail="no such campaign")
        return campaign

    def _setup_html(
        self,
        request: Request,
        session: ViewerSession,
        form: Form | None = None,
        *,
        notice: ActionResult | None = None,
        errors: Sequence[str] = (),
        preview: Any = None,
    ) -> str:
        files, hypotheses = self.services(request).campaign_files()
        values: dict[str, Any] = {}
        if form is not None:
            values["campaign_file"] = form.text("path")
            values["hypotheses_file"] = form.text("hypotheses")
            values["experiment_id"] = form.text("experiment_id")
            if form.text("design") in ("fixed-n", "loop"):
                values["design"] = form.text("design")
            for name, kind in (
                ("min_repetitions", int),
                ("max_repetitions", int),
                ("target_half_width", float),
            ):
                try:
                    number = form.number(name, kind)
                except ValueError:
                    continue
                if number is not None:
                    values[name] = number
        page = NewCampaignForm(
            campaign_files=files,
            hypotheses_files=hypotheses,
            preview=preview,
            errors=list(errors),
            **values,
        )
        return self.pages.setup(session, page, notice)

    @staticmethod
    def _spec(form: Form) -> dict[str, object]:
        """What the new-campaign form asks for, in the shape the actions take."""
        spec: dict[str, object] = {"path": form.text("path")}
        design = form.text("design")
        if design:
            spec["design"] = design
        if form.text("experiment_id"):
            spec["experiment_id"] = form.text("experiment_id")
        if form.text("hypotheses"):
            spec["hypotheses"] = form.text("hypotheses")
        if design == "loop":
            stopping: dict[str, object] = {}
            for name, kind in (
                ("min_repetitions", int),
                ("max_repetitions", int),
                ("target_half_width", float),
            ):
                try:
                    number = form.number(name, kind)
                except ValueError:
                    raise CampaignError(f"{name.replace('_', ' ')} is a number") from None
                if number is not None:
                    stopping[name] = number
            if stopping:
                spec["stopping"] = stopping
        return spec

    # ------------------------------------------------------------ pages

    def login_page(self, request: Request, error: str | None = None) -> HTMLResponse:
        return self._html(self.pages.login(error="Wrong user or password." if error else None))

    def home(self, request: Request, session: Viewer) -> Response:
        if session is None:
            return self._to_login()
        return self._html(self.pages.campaigns(session, self.services(request).views.campaigns()))

    def live(self, request: Request, campaign_id: str, session: Viewer) -> Response:
        if session is None:
            return self._to_login()
        return self._html(self._live_html(request, session, campaign_id))

    def analysis(self, request: Request, campaign_id: str, session: Viewer) -> Response:
        if session is None:
            return self._to_login()
        svc = self.services(request)
        campaign = self._summary(svc, campaign_id)
        return self._html(
            self.pages.analysis(
                session,
                campaign,
                loop=svc.views.loop_status(campaign_id),
                comparison=svc.views.model_comparison(campaign_id),
                contrasts=svc.views.contrasts(campaign_id),
                hypotheses=svc.views.hypotheses(campaign_id),
            )
        )

    def events(
        self, request: Request, campaign_id: str, session: Viewer, since: str | None = None
    ) -> Response:
        """The live feed: server-sent events, or one JSON update when asked for JSON."""
        if session is None:
            raise HTTPException(status_code=401, detail="sign in required")
        svc = self.services(request)
        self._summary(svc, campaign_id)
        cursor = since or request.headers.get("last-event-id") or None
        if self._wants_json(request):
            return JSONResponse(svc.sse.poll(campaign_id, cursor).model_dump(mode="json"))
        return StreamingResponse(
            svc.sse.frames(campaign_id, cursor),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    def run(self, request: Request, run_id: str, session: Viewer) -> Response:
        if session is None:
            return self._to_login()
        detail = self.services(request).views.run(run_id[:128])
        if detail is None:
            return self._html(self.pages.run_missing(session, run_id[:128]), 404)
        return self._html(self.pages.run(session, detail))

    def audit(self, request: Request, session: Operator) -> Response:
        if session is None:
            return self._to_login()
        return self._html(self.pages.audit(session, SecuritySuite.of(request).audit.recent(200)))

    def keys(self, request: Request, session: Reader) -> Response:
        if session is None:
            if "text/html" not in request.headers.get("accept", ""):
                raise HTTPException(status_code=401, detail="sign in required")
            return self._to_login()
        statuses = SecuritySuite.of(request).keys.status()
        if self._wants_json(request):
            return JSONResponse([s.model_dump(mode="json") for s in statuses])
        return self._html(self.pages.keys(session, statuses))

    # ------------------------------------------------------------ campaign actions

    async def act(
        self, request: Request, campaign_id: str, name: str, session: Acting
    ) -> HTMLResponse:
        form = await Form.of(request)
        svc = self.services(request)
        self._summary(svc, campaign_id)
        actor = session.user
        result: ActionResult
        if name == "pause":
            result = svc.actions.pause(campaign_id, actor)
        elif name == "resume":
            result = svc.actions.resume(campaign_id, actor)
        elif name == "stop":
            result = svc.actions.stop(campaign_id, actor)
        elif name == "next-wave":
            result = svc.actions.next_wave(campaign_id, actor, apply=form.text("apply") == "1")
        elif name == "budget":
            try:
                result = svc.actions.set_budget(
                    campaign_id,
                    actor,
                    token_cap=form.number("token_cap", int),  # type: ignore[arg-type]
                    usd_cap=form.number("usd_cap", float),
                )
            except ValueError:
                result = ActionResult(ok=False, message="the caps are numbers")
        else:
            raise HTTPException(status_code=404, detail="no such action")
        return self._html(self._live_html(request, session, campaign_id, result))

    # ------------------------------------------------------------ new campaign

    def setup(self, request: Request, session: Operator) -> Response:
        if session is None:
            return self._to_login()
        return self._html(self._setup_html(request, session))

    async def preview(self, request: Request, session: Acting) -> Response:
        form = await Form.of(request)
        try:
            plan = self.services(request).actions.preview(self._spec(form))
        except CampaignError as exc:
            if self._wants_json(request):
                raise HTTPException(status_code=422, detail=str(exc)) from None
            return self._html(self._setup_html(request, session, form, errors=[str(exc)]), 422)
        if self._wants_json(request):
            return JSONResponse(plan.model_dump(mode="json"))
        return self._html(self._setup_html(request, session, form, preview=plan))

    async def start(self, request: Request, session: Acting) -> HTMLResponse:
        form = await Form.of(request)
        svc = self.services(request)
        try:
            result = svc.actions.start(self._spec(form), session.user)
        except CampaignError as exc:
            return self._html(self._setup_html(request, session, form, errors=[str(exc)]), 422)
        if not result.ok:
            return self._html(
                self._setup_html(request, session, form, errors=[result.message]), 422
            )
        return self._html(self.pages.campaigns(session, svc.views.campaigns(), result))

    async def run_selftest(self, request: Request, session: Acting) -> HTMLResponse:
        form = await Form.of(request)
        result = self.services(request).actions.selftest(session.user)
        return self._html(self._setup_html(request, session, form, notice=result))

    async def run_smoke(self, request: Request, provider: str, session: Acting) -> HTMLResponse:
        result = self.services(request).actions.smoke(provider[:64], session.user)
        return self._html(self.pages.keys(session, SecuritySuite.of(request).keys.status(), result))

    # ------------------------------------------------------------ provider keys

    async def set_key(self, request: Request, provider: str, session: KeyAdmin) -> HTMLResponse:
        form = await Form.of(request)
        keys = SecuritySuite.of(request).keys
        try:
            status = keys.set_key(provider, form.text("secret"), session.user)
            notice = ActionResult(ok=True, message=f"{status.provider} key stored")
        except KeyRejected as exc:
            notice = ActionResult(ok=False, message=str(exc))
        return self._html(self.pages.keys(session, keys.status(), notice))

    async def clear_key(self, request: Request, provider: str, session: KeyAdmin) -> HTMLResponse:
        await Form.of(request)
        keys = SecuritySuite.of(request).keys
        try:
            status = keys.clear_key(provider, session.user)
            notice = ActionResult(ok=True, message=f"{status.provider} key cleared")
        except KeyRejected as exc:
            notice = ActionResult(ok=False, message=str(exc))
        return self._html(self.pages.keys(session, keys.status(), notice))
