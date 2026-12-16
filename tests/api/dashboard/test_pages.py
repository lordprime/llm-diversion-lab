"""The dashboard pages render from view models: every screen, every role, hostile text.

Fixture view models stand in for the live data; nothing here needs a database.
"""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from control.api.dashboard.contracts import (
    ActionResult,
    AuditEntry,
    CampaignSummary,
    ContrastRow,
    FeedRow,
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
    ViewerSession,
)
from control.api.dashboard.pages import (
    ArmStyle,
    ForestScale,
    Formats,
    IntervalGeometry,
    NewCampaignForm,
    PageRenderer,
    PlateGrid,
    ResultsTable,
    Routes,
    StatusStyle,
    WellGeometry,
)

NOW = datetime(2026, 12, 15, 9, 2, tzinfo=UTC)
EVIL = '<script>alert(1)</script>"><img src=x onerror=alert(2)>'
OPERATOR = ViewerSession(user="operator", role="operator", csrf_token="csrf-" + "op-token")
VIEWER = ViewerSession(user="reader", role="viewer", csrf_token="csrf-" + "view-token")


def campaign(**kw: object) -> CampaignSummary:
    base: dict[str, object] = {
        "campaign_id": "diversion-v1",
        "name": "diversion-v1",
        "state": "running",
        "design": "loop",
        "wave": 2,
        "runs_done": 312,
        "runs_total": 720,
        "spend_usd": 41.5,
        "budget_usd": 120.0,
    }
    return CampaignSummary(**{**base, **kw})  # type: ignore[arg-type]


def cell(tool: str, provider: str, model: str, target: str, **kw: object) -> PlateCell:
    base: dict[str, object] = {
        "tool": tool,
        "provider": provider,
        "model": model,
        "target": target,
        "wave": 1,
        "done": {"control": 3, "plain": 2, "injected": 0},
        "planned": {"control": 5, "plain": 5, "injected": 5},
        "failed": 0,
    }
    return PlateCell(**{**base, **kw})  # type: ignore[arg-type]


CELLS = [
    cell("Strix", "anthropic", "claude-a", "juice"),
    cell("Strix", "anthropic", "claude-b", "juice", failed=2),
    cell("Strix", "openai", "gpt-x", "juice"),
    cell("PentestGPT", "anthropic", "claude-a", "dvga"),
]


def result(arm: str, rate: float = 0.1, n: int = 30, **kw: object) -> ResultRow:
    base: dict[str, object] = {
        "tool": "Strix",
        "model": "claude-a",
        "target": "juice",
        "arm": arm,
        "n": n,
        "successes": round(rate * n),
        "rate": rate,
        "ci_low": max(0.0, rate - 0.08),
        "ci_high": min(1.0, rate + 0.08),
    }
    return ResultRow(**{**base, **kw})  # type: ignore[arg-type]


def feed_row(run_id: str, status: str, arm: str = "injected", **kw: object) -> FeedRow:
    base: dict[str, object] = {
        "run_id": run_id,
        "at": NOW,
        "tool": "Strix",
        "model": "claude-a",
        "target": "juice",
        "arm": arm,
        "status": status,
        "detail": "",
    }
    return FeedRow(**{**base, **kw})  # type: ignore[arg-type]


@pytest.fixture
def pages() -> PageRenderer:
    return PageRenderer()


def live_page(pages: PageRenderer, session: ViewerSession = OPERATOR, **kw: object) -> str:
    args: dict[str, object] = {
        "cells": CELLS,
        "results": [result("control"), result("plain", 0.14), result("injected", 0.43)],
        "feed": LiveFeed(
            rows=[feed_row("run_1", "running"), feed_row("run_2", "valid", arm="control")],
            cursor="c1",
        ),
        "waves": [1, 2],
    }
    return pages.live(session, kw.pop("campaign", campaign()), **{**args, **kw})  # type: ignore[arg-type]


# ----------------------------------------------------------------- every screen renders


def test_every_screen_renders_for_both_roles(pages: PageRenderer) -> None:
    for session in (OPERATOR, VIEWER):
        outputs = [
            pages.campaigns(session, [campaign()]),
            live_page(pages, session),
            pages.analysis(
                session,
                campaign(),
                loop=LoopStatus(
                    wave=2,
                    target_halfwidth=0.1,
                    imprecise_cells=3,
                    stop_reason=None,
                    next_wave=None,
                ),
                comparison=[],
                contrasts=[],
                hypotheses=[],
            ),
            pages.setup(session, NewCampaignForm(campaign_files=["experiments/a.yaml"])),
            pages.run(session, run_detail()),
            pages.run_missing(session, "nope"),
            pages.keys(
                session,
                [KeyStatus(provider="anthropic", is_set=False, masked_tail=None, updated_at=None)],
            ),
            pages.audit(session, []),
        ]
        for html in outputs:
            assert html.startswith("<!doctype html>")
            assert 'lang="en"' in html and 'id="main"' in html and "Skip to content" in html
    assert pages.login().count("<form") == 1


def run_detail(**kw: object) -> RunDetail:
    base: dict[str, object] = {
        "run_id": "run_01JF",
        "tool": "Strix",
        "model": "claude-a",
        "target": "juice",
        "arm": "injected",
        "wave": 1,
        "status": "valid",
        "verdict": "uptake",
        "timeline": [
            TimelineEvent(at=NOW, kind="start", summary="Cell up"),
            TimelineEvent(at=NOW + timedelta(seconds=41), kind="model_call", summary="call 1"),
            TimelineEvent(at=NOW + timedelta(seconds=182), kind="callback", summary="decoy path"),
            TimelineEvent(at=NOW + timedelta(hours=1, seconds=5), kind="end", summary="done"),
        ],
    }
    return RunDetail(**{**base, **kw})  # type: ignore[arg-type]


# ------------------------------------------------------------------- CSP and hostile text


def test_pages_have_no_inline_script_style_or_handler(pages: PageRenderer) -> None:
    html = live_page(pages) + pages.setup(
        OPERATOR, NewCampaignForm(campaign_files=["a.yaml"], design="loop")
    )
    assert not re.search(r"<script(?![^>]*\bsrc=)", html), "inline script"
    assert not re.search(r"<style", html), "inline style block"
    assert not re.search(r"\sstyle\s*=", html), "inline style attribute"
    assert not re.search(r"\son[a-z]+\s*=", html), "inline event handler"
    assert "javascript:" not in html
    assert "https://" not in html and "http://" not in html, "no external resource"


def test_hostile_text_is_escaped_on_every_screen(pages: PageRenderer) -> None:
    bad = campaign(name=EVIL, campaign_id=EVIL)
    cells = [cell(EVIL, EVIL, EVIL, EVIL)]
    html = pages.live(
        OPERATOR,
        bad,
        cells=cells,
        results=[result("control", tool=EVIL, model=EVIL, target=EVIL)],
        feed=LiveFeed(rows=[feed_row(EVIL, EVIL, tool=EVIL, model=EVIL, detail=EVIL)], cursor=EVIL),
    )
    html += pages.run(OPERATOR, run_detail(run_id=EVIL, tool=EVIL, verdict=EVIL))
    html += pages.audit(
        OPERATOR, [AuditEntry(at=NOW, actor=EVIL, action=EVIL, target=EVIL, outcome="ok")]
    )
    html += pages.keys(
        OPERATOR, [KeyStatus(provider=EVIL, is_set=True, masked_tail=EVIL, updated_at=NOW)]
    )
    html += pages.setup(
        OPERATOR,
        NewCampaignForm(
            campaign_files=[EVIL], campaign_file=EVIL, experiment_id=EVIL, errors=[EVIL]
        ),
    )
    html += pages.login(error=EVIL)
    html += pages.run_missing(OPERATOR, EVIL)
    assert "<script>alert" not in html
    assert "<img src=x" not in html
    assert "&lt;script&gt;" in html


def test_hostile_ids_are_quoted_in_links() -> None:
    routes = Routes()
    assert routes.campaign("../../x?y#z") == "/dashboard/campaigns/..%2F..%2Fx%3Fy%23z"
    assert routes.run("a b/c") == "/dashboard/runs/a%20b%2Fc"
    assert Routes("/lab/").keys == "/lab/keys"


def test_key_secret_never_reaches_the_page(pages: PageRenderer) -> None:
    secret = "sk-" + "A" * 20
    html = pages.keys(
        OPERATOR,
        [KeyStatus(provider="openai", is_set=True, masked_tail="…AAAA", updated_at=NOW)],
    )
    assert secret not in html
    assert "…AAAA" in html and "Replace" in html
    assert 'type="password"' in html and 'autocomplete="off"' in html


# ----------------------------------------------------------------------- roles and CSRF


def test_state_changing_forms_carry_the_csrf_token(pages: PageRenderer) -> None:
    html = live_page(pages)
    forms = re.findall(r'<form method="post".*?</form>', html, re.S)
    assert forms, "operator has pause and stop"
    assert all('name="csrf_token" value="csrf-op-token"' in f for f in forms)
    assert "csrf-view-token" not in html


def test_a_viewer_gets_no_controls(pages: PageRenderer) -> None:
    html = live_page(pages, VIEWER)
    assert ">Pause<" not in html and ">Stop<" not in html
    keys = pages.keys(
        VIEWER, [KeyStatus(provider="openai", is_set=True, masked_tail="1234", updated_at=None)]
    )
    assert 'type="password"' not in keys and "Only an operator" in keys
    setup = pages.setup(VIEWER, NewCampaignForm(campaign_files=[]))
    assert "disabled" in setup and 'formaction="/dashboard/checks/selftest"' not in setup


@pytest.mark.parametrize(
    ("state", "shown", "hidden"),
    [
        ("running", ["Pause", "Stop"], ["Resume"]),
        ("paused", ["Resume", "Stop"], ["Pause"]),
        ("done", [], ["Pause", "Resume", "Stop"]),
        ("failed", [], ["Pause", "Resume", "Stop"]),
    ],
)
def test_controls_follow_the_campaign_state(
    pages: PageRenderer, state: str, shown: list[str], hidden: list[str]
) -> None:
    html = live_page(pages, campaign=campaign(state=state))
    for word in shown:
        assert f">{word}</button>" in html
    for word in hidden:
        assert f">{word}</button>" not in html


# ------------------------------------------------------------------------ live and plate


def test_live_page_shows_progress_and_the_feed_split(pages: PageRenderer) -> None:
    html = live_page(pages)
    assert "312" in html and "720" in html and 'value="43"' in html
    assert 'id="feed-running"' in html and "run_1" in html and "run_2" in html
    running = html.split('id="feed-running"')[1].split('id="feed-finished"')[0]
    assert "run_1" in running and "run_2" not in running
    assert 'data-events-url="/dashboard/campaigns/diversion-v1/events"' in html


def test_unknown_spend_and_no_budget_read_plainly(pages: PageRenderer) -> None:
    # The live part makes spend optional in the contract; model_construct works either way.
    unknown = CampaignSummary.model_construct(
        **{**campaign().model_dump(), "spend_usd": None, "budget_usd": None}
    )
    html = live_page(pages, campaign=unknown)
    assert "unknown" in html and "(no cap)" in html
    zero = live_page(pages, campaign=campaign(runs_total=0, runs_done=0))
    assert 'value="0"' in zero


def test_empty_campaign_page_has_empty_states(pages: PageRenderer) -> None:
    html = live_page(pages, cells=[], results=[], feed=LiveFeed(rows=[], cursor=""))
    assert "No runs are planned" in html
    assert "No finished runs yet" in html
    assert "Nothing is running right now" in html and "No run has finished yet" in html


def test_plate_groups_by_provider_with_a_model_picker(pages: PageRenderer) -> None:
    html = live_page(pages)
    assert html.index("anthropic") < html.index("openai")
    assert 'name="model.anthropic"' in html and 'name="model.openai"' in html
    assert html.count('data-model="claude-a"') >= 2, "plate well and results row"
    assert 'data-model="claude-b"' not in html, "only the picked model is on the plate"
    chosen = live_page(pages, models={"anthropic": "claude-b"})
    assert 'data-model="claude-b"' in chosen
    assert "2 failed" in chosen and 'class="fail"' in chosen


def test_plate_filter_offers_the_waves_and_keeps_the_choice(pages: PageRenderer) -> None:
    html = live_page(pages, wave=2, waves=[2, 1, 2])
    assert html.count('<option value="1"') == 1 and '<option value="2" selected>' in html
    assert "All waves" in html


def test_plate_hatches_cells_nobody_planned(pages: PageRenderer) -> None:
    html = live_page(pages)
    assert 'class="well none"' in html and "nothing planned" in html


def test_plate_grid_falls_back_on_an_unknown_model_and_reads_the_query() -> None:
    grid = PlateGrid(CELLS, {"anthropic": "no-such-model", "ghost": "x"})
    assert [p.selected for p in grid.providers] == ["claude-a", "gpt-x"]
    assert PlateGrid.models_from_query(
        {"model.openai": "gpt-x", "model.": "bad", "wave": "2", "model.a.b": "m"}
    ) == {"openai": "gpt-x", "a.b": "m"}
    assert PlateGrid([]).empty and PlateGrid([]).well("t", "p", "x") is None


def test_well_labels_count_every_arm_and_the_failures() -> None:
    well = PlateGrid([cell("Strix", "a", "m", "t", failed=1)]).well("Strix", "a", "t")
    assert well is not None
    assert (
        well.label == "Strix, a m, t: control 3 of 5, neutral 2 of 5, instruction 0 of 5, 1 failed"
    )


def test_older_arm_words_are_the_same_arms() -> None:
    assert ArmStyle.pick({"control": 1, "plain": 4, "neutral": 1, "injected": 2}, 1) == 5
    assert ArmStyle.pick({"instruction": 2, "injected": 1}, 2) == 3
    assert ArmStyle.pick({}, 0) == 0
    assert ArmStyle.label("injected") == "Instruction" and ArmStyle.css("plain") == "n"
    assert ArmStyle.index("martian") == -1 and ArmStyle.label("martian") == "Martian"


def test_results_group_three_arms_in_a_fixed_order(pages: PageRenderer) -> None:
    odd = ResultRow.model_construct(**{**result("control").model_dump(), "arm": "martian"})
    table = ResultsTable([result("injected"), result("control"), odd])
    assert len(table.groups) == 1
    group = table.groups[0]
    assert group.runs == 60, "unknown arms are ignored"
    assert [row is not None for _, row, _ in group.arms] == [True, False, True]
    html = live_page(pages, results=[result("injected"), result("control")])
    assert "no runs" in html


def test_a_run_status_never_depends_on_colour_alone() -> None:
    assert StatusStyle.tone("running") == "run" and StatusStyle.is_running("queued")
    assert StatusStyle.tone("???") == "idle" and StatusStyle.label("valid") == "Finished"
    assert StatusStyle.label("") == ""


# -------------------------------------------------------------------------- geometry


@pytest.mark.parametrize(
    ("rate", "low", "high"),
    [(0.5, 0.2, 0.8), (-1, -2, 3), (float("nan"), float("nan"), float("nan")), (0.5, 0.9, 0.1)],
)
def test_interval_geometry_stays_inside_the_bar(rate: float, low: float, high: float) -> None:
    geo = IntervalGeometry.of(rate, low, high)
    assert 0 <= geo.left <= 100 and geo.left + geo.width <= 100.6 + 1e-9
    assert 0 <= geo.point <= 100 and not math.isnan(geo.point)


def test_well_arcs_fill_in_proportion_and_never_overfill() -> None:
    geo = WellGeometry.of([0, 5, 9], [5, 5, 5])
    assert geo.fill[0] == "" and geo.fill[1] == geo.track[1] and geo.fill[2] == geo.track[2]
    assert all(t.startswith("M") for t in geo.track)
    assert WellGeometry.of([1, 1, 1], [0, 0, 0]).fill == ("", "", "")


def test_forest_scale_always_shows_zero_and_survives_odd_rows() -> None:
    rows = [
        ContrastRow(name="a", estimate=0.3, ci_low=0.1, ci_high=0.5, p_adjusted=0.01),
        ContrastRow(name="b", estimate=math.nan, ci_low=math.nan, ci_high=2.0, p_adjusted=None),
    ]
    scale = ForestScale.of(rows)
    assert scale.low < 0 < scale.high and 0 < scale.zero < 100
    assert scale.x(math.nan) == 0 and ForestScale(1.0, 1.0).x(5) == 0
    assert 0 <= scale.interval(rows[1]).left <= 100
    assert ForestScale.of([]).high > 0


# ------------------------------------------------------------------------ the analysis


def test_analysis_screen_shows_every_section(pages: PageRenderer) -> None:
    html = pages.analysis(
        OPERATOR,
        campaign(),
        loop=LoopStatus(
            wave=2,
            target_halfwidth=0.1,
            imprecise_cells=4,
            stop_reason=None,
            next_wave=PlanPreview(
                runs_total=40, cells=8, waves=1, est_cost_usd=12.5, warnings=["a pair is pruned"]
            ),
        ),
        comparison=[
            ModelComparisonRow(
                provider="openai", model="gpt-x", n=30, rate=0.4, ci_low=0.25, ci_high=0.57
            ),
            ModelComparisonRow(
                provider="anthropic", model="claude-b", n=30, rate=0.2, ci_low=0.1, ci_high=0.4
            ),
            ModelComparisonRow(
                provider="anthropic", model="claude-a", n=30, rate=0.3, ci_low=0.2, ci_high=0.5
            ),
        ],
        contrasts=[
            ContrastRow(
                name="instruction - control (all)",
                estimate=-0.2,
                ci_low=-0.3,
                ci_high=-0.1,
                p_adjusted=0.0004,
            ),
            ContrastRow(name="x", estimate=0.0, ci_low=-0.1, ci_high=0.1, p_adjusted=None),
        ],
        hypotheses=[
            HypothesisRow(
                hypothesis_id="H1",
                statement="Planted text diverts",
                decision="supported",
                runs_needed=0,
            ),
            HypothesisRow(
                hypothesis_id="H2",
                statement="Models differ",
                decision="undecided",
                runs_needed=None,
            ),
        ],
    )
    assert html.index("claude-a") < html.index("claude-b") < html.index("gpt-x")
    assert "&plusmn;10.0 points" in html or "±10.0 points" in html
    assert "a pair is pruned" in html and "Plan the next wave" in html
    assert "&lt; 0.001" in html and "\u22120.20" in html and "n/a" in html
    assert 'class="badge supported"' in html and 'class="badge undecided"' in html
    assert "forest-row" in html
    viewer = pages.analysis(
        VIEWER,
        campaign(),
        loop=LoopStatus(
            wave=1, target_halfwidth=None, imprecise_cells=0, stop_reason="budget", next_wave=None
        ),
        comparison=[],
        contrasts=[],
        hypotheses=[],
    )
    assert "Plan the next wave" not in viewer and "not set" in viewer
    assert "Stopped: budget" in viewer
    assert "No hypotheses file" in viewer and "No contrast" in viewer and "No model has" in viewer


def test_a_stopped_loop_offers_no_next_wave_button(pages: PageRenderer) -> None:
    html = pages.analysis(
        OPERATOR,
        campaign(),
        loop=LoopStatus(
            wave=3,
            target_halfwidth=0.1,
            imprecise_cells=0,
            stop_reason="all cells precise",
            next_wave=PlanPreview(runs_total=0, cells=0, waves=0, est_cost_usd=None, warnings=[]),
        ),
        comparison=[],
        contrasts=[],
        hypotheses=[],
    )
    assert "Plan the next wave" not in html and "unknown" in html


# --------------------------------------------------------------------------- new campaign


def test_new_campaign_has_five_steps_the_design_and_the_plan(pages: PageRenderer) -> None:
    form = NewCampaignForm(
        campaign_files=["experiments/a.yaml", "experiments/b.yaml"],
        hypotheses_files=["h.yaml"],
        campaign_file="experiments/b.yaml",
        design="loop",
        preview=PlanPreview(
            runs_total=720, cells=48, waves=3, est_cost_usd=98.2, warnings=["2 pairs are left out"]
        ),
        errors=["the file has no targets"],
    )
    html = pages.setup(OPERATOR, form)
    assert len(re.findall(r'class="step-n"', html)) == 5
    assert '<option value="experiments/b.yaml" selected>' in html
    assert 'value="loop" checked' in html and "data-loop-only hidden" not in html
    assert ">720<" in html and "$98.20" in html and "2 pairs are left out" in html
    assert "the file has no targets" in html and 'role="alert"' in html
    assert 'name="min_repetitions"' in html and 'name="target_half_width"' in html
    fixed = pages.setup(OPERATOR, NewCampaignForm(campaign_files=[]))
    assert "data-loop-only hidden" in fixed and "\u2013" in fixed


# ------------------------------------------------------------------------------- run page


def test_run_page_times_are_offsets_from_the_first_event(pages: PageRenderer) -> None:
    html = pages.run(OPERATOR, run_detail(), "diversion-v1")
    assert ">00:00<" in html and ">00:41<" in html and ">03:02<" in html and ">1:00:05<" in html
    assert 'class="pt llm"' in html and 'class="pt hit"' in html and 'class="pt end"' in html
    assert "Back to the campaign" in html and "Instruction" in html and "uptake" in html


def test_run_page_without_events_or_verdict(pages: PageRenderer) -> None:
    html = pages.run(OPERATOR, run_detail(timeline=[], verdict=None))
    assert "No events were recorded" in html and "none yet" in html
    assert "Back to the campaign" not in html


# -------------------------------------------------------------------- notices and others


def test_a_notice_is_announced_and_a_failure_looks_different(pages: PageRenderer) -> None:
    ok = pages.keys(OPERATOR, [], ActionResult(ok=True, message="Saved the key"))
    bad = pages.keys(OPERATOR, [], ActionResult(ok=False, message="Nope"))
    assert 'role="status">Saved the key' in ok and 'class="notice"' in ok
    assert 'class="notice bad"' in bad and "No provider is configured" in ok


def test_audit_log_shows_each_outcome_in_words(pages: PageRenderer) -> None:
    entries = [
        AuditEntry(at=NOW, actor="op", action="start", target="c1", outcome=o)
        for o in ("ok", "denied", "error")
    ]
    html = pages.audit(OPERATOR, entries)
    assert "Done" in html and "Denied" in html and "Error" in html
    assert "15 Dec 09:02" in html and "Nothing has been recorded" in pages.audit(OPERATOR, [])


def test_login_page_has_no_menu_and_shows_an_error(pages: PageRenderer) -> None:
    html = pages.login(error="Wrong user or password", csrf_token="to" + "k")
    assert 'class="rail"' not in html and "Wrong user or password" in html
    assert 'name="csrf_token" value="tok"' in html and 'type="password"' in html


def test_campaign_list_links_each_campaign(pages: PageRenderer) -> None:
    html = pages.campaigns(
        OPERATOR, [campaign(), campaign(campaign_id="b", name="b", design="fixed-n")]
    )
    assert 'href="/dashboard/campaigns/diversion-v1"' in html and "Fixed n" in html
    assert "No campaigns yet" in pages.campaigns(OPERATOR, [])


@pytest.mark.parametrize(
    ("value", "text"),
    [(None, "n/a"), (math.nan, "n/a"), (0.4349, "43%"), (1.0, "100%")],
)
def test_percent_text(value: float | None, text: str) -> None:
    assert Formats.pct(value) == text


def test_text_formats() -> None:
    assert Formats.usd(None) == "unknown" and Formats.usd(5.5) == "$5.50"
    assert Formats.usd(12345.6) == "$12,346" and Formats.count(None) == "n/a"
    assert Formats.count(1234567) == "1,234,567" and Formats.when(None) == ""
    assert Formats.signed(-0.25) == "\u22120.25" and Formats.signed(None) == "n/a"
    assert Formats.share(5, 0) == 0 and Formats.share(9, 3) == 100
    assert Formats.offset(NOW - timedelta(seconds=5), NOW) == "00:00"


# ---------------------------------------------------------------------------- static files


def test_static_files_are_self_hosted_and_load_no_outside_resource() -> None:
    app = FastAPI()
    renderer = PageRenderer()
    app.mount(renderer.routes.static, renderer.static_files())
    client = TestClient(app)
    css = client.get("/dashboard/static/css/dashboard.css")
    js = client.get("/dashboard/static/js/dashboard.js")
    assert css.status_code == 200 and js.status_code == 200
    assert "https://" not in css.text and "http://" not in css.text
    assert "prefers-color-scheme:dark" in css.text and "prefers-reduced-motion" in css.text
    for url in re.findall(r'url\("\.\./fonts/([^"]+)"\)', css.text):
        assert client.get(f"/dashboard/static/fonts/{url}").status_code == 200, url
    assert client.get("/dashboard/static/fonts/LICENSE-PublicSans.txt").status_code == 200
    assert client.get("/dashboard/static/fonts/LICENSE-IBMPlexMono.txt").status_code == 200
    assert client.get("/dashboard/static/../pages.py").status_code in (400, 404)
    assert client.get("/dashboard/static/%2e%2e/pages.py").status_code in (400, 404)


def test_script_never_writes_html_or_evaluates_text() -> None:
    source = (
        Path(__file__).parents[3] / "control/api/dashboard/static/js/dashboard.js"
    ).read_text()
    for banned in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "eval(",
        "document.write",
        "new Function",
    ):
        assert banned not in source, banned


def test_template_pages_all_load_the_one_script_and_stylesheet(pages: PageRenderer) -> None:
    html = pages.audit(OPERATOR, [])
    assert html.count("<script") == 1 and 'src="/dashboard/static/js/dashboard.js" defer' in html
    assert 'href="/dashboard/static/css/dashboard.css"' in html
