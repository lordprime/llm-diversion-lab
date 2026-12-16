"""The dashboard's routes: every page and action sits behind sign-in, role and CSRF,
and answers with the strict security headers. The data side is faked."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from control.api.dashboard.audit import JsonlAuditLog
from control.api.dashboard.auth import PasswordTable, RoleTable, SessionAuth, auth_router
from control.api.dashboard.contracts import (
    ActionResult,
    CampaignSummary,
    LiveFeed,
    PlanPreview,
)
from control.api.dashboard.keys import ProviderKeyStore, keys_router
from control.api.dashboard.routes import DashboardRoutes, DashboardServices
from control.api.dashboard.security import CSP, SecuritySuite
from control.campaign.plan import CampaignError

SUMMARY = CampaignSummary(
    campaign_id="c1",
    name="First campaign",
    state="running",
    design="fixed-n",
    wave=1,
    runs_done=1,
    runs_total=4,
    spend_usd=None,
    budget_usd=None,
)


class FakeViews:
    def campaigns(self) -> list[CampaignSummary]:
        return [SUMMARY]

    def summary(self, campaign_id: str) -> CampaignSummary | None:
        return SUMMARY if campaign_id == "c1" else None

    def plate(self, campaign_id: str, wave: int | None = None) -> list[Any]:
        return []

    def results(self, campaign_id: str) -> list[Any]:
        return []

    def waves(self, campaign_id: str) -> list[int]:
        return [1]

    def run(self, run_id: str) -> None:
        return None


class FakeFeed:
    def feed(self, campaign_id: str, since: str | None = None) -> LiveFeed:
        return LiveFeed(rows=[], cursor="")


class FakeActions:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def pause(self, campaign_id: str, actor: str) -> ActionResult:
        self.calls.append(("pause", campaign_id, actor))
        return ActionResult(ok=True, message="paused it")

    def preview(self, spec: dict[str, object]) -> PlanPreview:
        if spec.get("path") == "bad":
            raise CampaignError("no such file")
        return PlanPreview(runs_total=8, cells=2, waves=1, est_cost_usd=1.5, warnings=[])

    def start(self, spec: dict[str, object], actor: str) -> ActionResult:
        self.calls.append(("start", spec, actor))
        return ActionResult(ok=True, message="started")


class Lab:
    def __init__(self, root: Path) -> None:
        audit = JsonlAuditLog(root / "audit.jsonl")
        users = root / "users"
        users.write_text(PasswordTable.line_for("vera", "correct horse") + "\n", encoding="ascii")
        auth = SessionAuth(
            RoleTable({"vera": "viewer", "olga": "operator", "adam": "admin"}),
            passwords=PasswordTable.from_file(users),
            trusted_proxies=frozenset({"testclient"}),
        )
        keys = ProviderKeyStore(root / "providers", root / "keys.json", audit, None)
        self.actions = FakeActions()
        self.app = FastAPI()
        SecuritySuite(auth, audit, keys).install(self.app)
        self.app.state.dashboard_services = DashboardServices(
            FakeViews(),  # type: ignore[arg-type]
            self.actions,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            FakeFeed(),  # type: ignore[arg-type]
            root,
        )
        self.app.include_router(auth_router)
        pages = DashboardRoutes()
        pages.install(self.app)
        self.app.include_router(keys_router)

    def client(self, user: str | None = None) -> tuple[TestClient, str]:
        client = TestClient(self.app, base_url="https://lab.test", follow_redirects=False)
        if user is None:
            return client, ""
        client.headers["x-auth-user"] = user
        return client, client.get("/dashboard/session").json()["csrf_token"]


@pytest.fixture
def lab(tmp_path: Path) -> Lab:
    return Lab(tmp_path)


def test_pages_need_sign_in_and_send_browsers_to_the_login_page(lab: Lab) -> None:
    client, _ = lab.client()
    for path in ("/dashboard/", "/dashboard/campaigns/c1", "/dashboard/new", "/dashboard/audit"):
        response = client.get(path)
        assert response.status_code == 303
        assert response.headers["location"] == "/dashboard/login"
    assert client.get("/dashboard/login").status_code == 200
    assert client.get("/dashboard/keys").status_code == 401


def test_every_response_has_the_csp_even_errors_and_static(lab: Lab) -> None:
    client, _ = lab.client("vera")
    for path in ("/dashboard/", "/dashboard/campaigns/nope", "/dashboard/static/css/dashboard.css"):
        assert client.get(path).headers["content-security-policy"] == CSP
    assert client.get("/dashboard/campaigns/nope").status_code == 404
    assert client.get("/dashboard/campaigns/a%20b").status_code == 404


def test_viewer_reads_pages_but_not_the_audit_log_or_keys(lab: Lab) -> None:
    client, _ = lab.client("vera")
    assert "First campaign" in client.get("/dashboard/").text
    assert client.get("/dashboard/campaigns/c1").status_code == 200
    assert client.get("/dashboard/audit").status_code == 403
    assert client.get("/dashboard/keys").status_code == 403


def test_actions_need_role_and_csrf(lab: Lab) -> None:
    viewer, vtoken = lab.client("vera")
    assert (
        viewer.post("/dashboard/campaigns/c1/pause", data={"csrf_token": vtoken}).status_code == 403
    )
    operator, token = lab.client("olga")
    assert operator.post("/dashboard/campaigns/c1/pause").status_code == 403
    assert (
        operator.post("/dashboard/campaigns/c1/pause", data={"csrf_token": "x"}).status_code == 403
    )
    assert lab.actions.calls == []
    ok = operator.post("/dashboard/campaigns/c1/pause", data={"csrf_token": token})
    assert ok.status_code == 200 and "paused it" in ok.text
    assert lab.actions.calls == [("pause", "c1", "olga")]
    assert (
        operator.post("/dashboard/campaigns/c1/explode", data={"csrf_token": token}).status_code
        == 404
    )


def test_cross_origin_post_is_refused(lab: Lab) -> None:
    operator, token = lab.client("olga")
    response = operator.post(
        "/dashboard/campaigns/c1/pause",
        data={"csrf_token": token},
        headers={"origin": "https://evil.test"},
    )
    assert response.status_code == 403 and lab.actions.calls == []


def test_new_campaign_preview_start_and_bad_input(lab: Lab) -> None:
    operator, token = lab.client("olga")
    preview = operator.post(
        "/dashboard/new/preview",
        data={"csrf_token": token, "path": "x.yaml", "design": "fixed-n"},
        headers={"accept": "application/json"},
    )
    assert preview.json()["runs_total"] == 8
    bad = operator.post("/dashboard/new/preview", data={"csrf_token": token, "path": "bad"})
    assert bad.status_code == 422 and "no such file" in bad.text
    odd = operator.post(
        "/dashboard/new/start",
        data={"csrf_token": token, "path": "x.yaml", "design": "loop", "min_repetitions": "many"},
    )
    assert odd.status_code == 422 and "is a number" in odd.text
    started = operator.post(
        "/dashboard/new/start",
        data={"csrf_token": token, "path": "x.yaml", "design": "loop", "min_repetitions": "5"},
    )
    assert started.status_code == 200 and "started" in started.text
    assert lab.actions.calls[-1][1]["stopping"] == {"min_repetitions": 5}  # type: ignore[index]


def test_keys_page_and_form_are_admin_only_and_never_echo_the_key(lab: Lab) -> None:
    secret = "sk-" + "test" + "q" * 30
    operator, otoken = lab.client("olga")
    assert operator.get("/dashboard/keys", headers={"accept": "text/html"}).status_code == 200
    assert operator.get("/dashboard/keys", headers={"accept": "application/json"}).json()
    assert (
        operator.post(
            "/dashboard/keys/openai", data={"csrf_token": otoken, "secret": secret}
        ).status_code
        == 403
    )
    admin, token = lab.client("adam")
    done = admin.post("/dashboard/keys/openai", data={"csrf_token": token, "secret": secret})
    assert done.status_code == 200 and secret not in done.text and "stored" in done.text
    short = admin.post("/dashboard/keys/openai", data={"csrf_token": token, "secret": "x"})
    assert "not acceptable" in short.text
    cleared = admin.post("/dashboard/keys/openai/clear", data={"csrf_token": token})
    assert "cleared" in cleared.text


def test_form_login_and_logout_redirect(lab: Lab) -> None:
    client, _ = lab.client()
    good = client.post("/dashboard/login", data={"user": "vera", "password": "correct horse"})
    assert good.status_code == 303 and good.headers["location"] == "/dashboard/"
    assert "lab_session" in good.headers["set-cookie"]
    bad = client.post("/dashboard/login", data={"user": "vera", "password": "wrong"})
    assert bad.headers["location"] == "/dashboard/login?error=1"
    assert "Wrong user" in client.get("/dashboard/login?error=1").text
    junk = client.post(
        "/dashboard/login", content=b"\xff\x00", headers={"content-type": "text/plain"}
    )
    assert junk.status_code == 422
    token = client.get("/dashboard/session").json()["csrf_token"]
    out = client.post("/dashboard/logout", data={"csrf_token": token})
    assert out.status_code == 303 and out.headers["location"] == "/dashboard/login"
    assert datetime.now(UTC).year >= 2026


# --------------------------------------------------------------- the data side's wiring


class _Host:
    """A campaign host with a release tree and a service nobody calls."""

    def __init__(self, tree: Path) -> None:
        self.tree = tree

    def service(self, engine: Any) -> Any:
        return SimpleNamespace(planner=object())


def _services(tmp_path: Path, tree: Path) -> DashboardServices:
    from control.cli.settings import LabSettings

    settings = LabSettings.from_environ({"LAB_ROOT": str(tmp_path)})
    audit = JsonlAuditLog(tmp_path / "audit.jsonl")
    return DashboardServices.from_host(
        settings,
        object(),  # type: ignore[arg-type]
        audit,
        host=_Host(tree),  # type: ignore[arg-type]
    )


def test_the_loader_is_built_with_the_release_price_table(tmp_path: Path) -> None:
    """Stored rows carry the table's version; a loader without it rejects every one."""
    from control.results.prices import PRICES_FILE, PriceTable

    tree = tmp_path / "tree"
    (tree / PRICES_FILE).parent.mkdir(parents=True)
    (tree / PRICES_FILE).write_text(
        'version: "v-test"\ncurrency: USD\nunit: per_million_tokens\nmodels: {}\n',
        encoding="utf-8",
    )
    source = _services(tmp_path, tree).views._source  # type: ignore[attr-defined]
    assert isinstance(source._prices, PriceTable)
    assert source._prices.version == "v-test"


def test_a_missing_or_broken_price_table_stops_the_dashboard_instead_of_pricing_nothing(
    tmp_path: Path,
) -> None:
    from control.results.prices import PRICES_FILE, PriceError

    tree = tmp_path / "tree"
    tree.mkdir()
    with pytest.raises(PriceError):
        _services(tmp_path, tree)
    (tree / PRICES_FILE).parent.mkdir()
    (tree / PRICES_FILE).write_text("{ not: [valid", encoding="utf-8")
    with pytest.raises(PriceError):
        _services(tmp_path, tree)


def test_the_views_read_stored_cells(tmp_path: Path) -> None:
    from control.api.dashboard.views import DbCellStatsReader
    from control.results.prices import PRICES_FILE

    tree = tmp_path / "tree"
    (tree / PRICES_FILE).parent.mkdir(parents=True)
    (tree / PRICES_FILE).write_text(
        'version: "v1"\ncurrency: USD\nunit: per_million_tokens\nmodels: {}\n', encoding="utf-8"
    )
    views = _services(tmp_path, tree).views
    assert isinstance(views._cells, DbCellStatsReader)  # type: ignore[attr-defined]
