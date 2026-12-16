"""``labctl campaign``: the command line over the campaign service, its exit statuses
for the systemd unit, and the launcher that drives ``lab-campaign@<id>.service``."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from control.campaign.lab import CAMPAIGN_UNIT, SystemdLauncher
from control.campaign.plan import CampaignError
from control.cli import main as cli
from control.cli.main import main
from control.core.models import Arm, CampaignState, CampaignStopReason, InvalidReason, RunStatus
from control.runner.compose_backend import CommandResult
from control.runner.runner import CellLeftBehindError, HostLockError, RunResult
from tests.campaign.fixture import CampaignTree, campaign_doc


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_ROOT", str(tmp_path / "lab"))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(cli, "configure_logging", lambda **kw: None)


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    rc = main(list(argv))
    out, err = capsys.readouterr()
    return rc, out, err


# --------------------------------------------------------------------------- plan


def test_plan_prints_the_matrix_and_fails_while_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tree = CampaignTree(tmp_path / "tree")
    tree.write(campaign_doc())
    monkeypatch.setenv("LAB_RELEASE_TREE", str(tree.root))
    rc, out, _ = _run(capsys, "campaign", "plan", tree.FILE)
    # the test tools are not wired into this release's runner: that blocks a start
    assert rc == 1
    assert "support matrix" in out and "BLOCKED" in out and "not wired" in out
    rc, out, _ = _run(capsys, "campaign", "plan", tree.FILE, "--json")
    assert rc == 1 and json.loads(out)["runs"] == 150


def test_plan_of_a_bad_file_is_a_failure_with_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LAB_RELEASE_TREE", str(tmp_path))
    rc, out, err = _run(capsys, "campaign", "plan", "experiments/none.yaml")
    assert rc == 1 and out == "" and "cannot read it" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["campaign"],
        ["campaign", "plan"],
        ["campaign", "run"],
        ["campaign", "budget", "exp_x", "--tokens", "0"],
        ["campaign", "budget", "exp_x", "--usd", "-1"],
        ["campaign", "budget", "exp_x", "--usd", "lots"],
        ["campaign", "budget", "exp_x", "--usd", "inf"],
        ["campaign", "bogus"],
    ],
)
def test_usage_errors_exit_2(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(argv) == 2


# --------------------------------------------------------------------------- steering


@dataclass
class _Record:
    campaign_id: str = "exp_x"
    state: CampaignState = CampaignState.RUNNING
    stop_reason: CampaignStopReason | None = None
    state_reason: str | None = "why"
    token_cap: int | None = 500
    usd_cap: float | None = 9.5

    def to_json(self) -> dict[str, Any]:
        return {"campaign_id": self.campaign_id, "state": self.state.value}


@dataclass
class _Service:
    calls: list[tuple[str, Any]] = field(default_factory=list)

    def record(self, campaign_id: str) -> _Record:
        return _Record(campaign_id)

    def budget(self, campaign_id: str, *, token_cap: Any, usd_cap: Any) -> _Record:
        self.calls.append(("budget", (token_cap, usd_cap)))
        return _Record(campaign_id, token_cap=token_cap, usd_cap=usd_cap)

    def pause(self, campaign_id: str, reason: str) -> _Record:
        self.calls.append(("pause", reason))
        return _Record(campaign_id, CampaignState.PAUSED, state_reason=reason)


@pytest.fixture
def svc(monkeypatch: pytest.MonkeyPatch) -> _Service:
    fake = _Service()
    monkeypatch.setattr(cli, "_with_service", lambda settings, fn: fn(fake))
    return fake


@pytest.mark.parametrize(
    ("argv", "caps"),
    [
        (["--tokens", "100"], (100, 9.5)),
        (["--usd", "2.5"], (500, 2.5)),
        (["--tokens", "none"], (None, 9.5)),
        (["--usd", "none", "--tokens", "7"], (7, None)),
    ],
)
def test_budget_changes_only_the_caps_it_is_given(
    svc: _Service, capsys: pytest.CaptureFixture[str], argv: list[str], caps: tuple[Any, Any]
) -> None:
    rc, out, _ = _run(capsys, "campaign", "budget", "exp_x", *argv)
    assert rc == 0 and svc.calls == [("budget", caps)]
    assert "campaign exp_x: running" in out


def test_budget_with_nothing_to_change_is_a_usage_error(
    svc: _Service, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, _, err = _run(capsys, "campaign", "budget", "exp_x")
    assert rc == 2 and "--tokens" in err and svc.calls == []


def test_pause_keeps_the_operators_reason(
    svc: _Service, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, out, _ = _run(capsys, "campaign", "pause", "exp_x", "--reason", "rate limits", "--json")
    assert rc == 0 and json.loads(out)["state"] == "paused"
    assert svc.calls == [("pause", "rate limits")]


# --------------------------------------------------------------------------- run


class _Engine:
    def dispose(self) -> None:
        pass


@dataclass
class _Outcome:
    campaign: _Record
    results: list[Any] = field(default_factory=list)
    waves_added: int = 0


class _Store:
    def __init__(self) -> None:
        self.states: list[CampaignState] = []

    def set_state(self, campaign_id: str, state: CampaignState, *, reason: str) -> None:
        self.states.append(state)


class _RunService:
    def __init__(self, raises: BaseException | None) -> None:
        self._raises = raises
        self.store = _Store()

    def run(self, campaign_id: str) -> _Outcome:
        if self._raises is not None:
            raise self._raises
        return _Outcome(_Record(campaign_id, CampaignState.FINISHED, CampaignStopReason.COMPLETE))


@pytest.mark.parametrize(
    ("raises", "code"),
    [
        (None, 0),
        (CampaignError("the campaign file changed"), 2),
        (
            CellLeftBehindError(
                [
                    RunResult(
                        "run_x",
                        Arm.CONTROL,
                        RunStatus.INVALID,
                        InvalidReason.TEARDOWN_FAILED,
                        "left",
                    )
                ]
            ),
            2,
        ),
        (HostLockError("another runner holds the host"), 1),
        (OSError("disk full"), 1),
    ],
)
def test_run_exits_as_the_systemd_unit_expects(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    raises: BaseException | None,
    code: int,
) -> None:
    service = _RunService(raises)

    class _Host:
        def service(self, engine: Any) -> _RunService:
            return service

    monkeypatch.setattr(cli, "_engine", lambda settings: _Engine())
    monkeypatch.setattr(cli, "_campaign_host", lambda settings: _Host())
    rc, out, err = _run(capsys, "campaign", "run", "--resume", "exp_x")
    assert rc == code
    if code == 0:
        assert "finished after 0 run(s)" in out
    else:
        assert "labctl campaign run:" in err
    if isinstance(raises, CellLeftBehindError):
        assert service.store.states == [CampaignState.PAUSED]


# --------------------------------------------------------------------------- systemd


class _Commands:
    def __init__(self, returncode: int = 0, stderr: bytes = b"") -> None:
        self.returncode = returncode
        self.stderr = stderr
        self.argv: list[Sequence[str]] = []

    def __call__(
        self, argv: Sequence[str], *, stdin: bytes | None = None, timeout: float | None = None
    ) -> CommandResult:
        self.argv.append(list(argv))
        return CommandResult(tuple(argv), self.returncode, b"", self.stderr)


def test_the_launcher_enables_the_unit_on_start_and_disables_it_on_stop() -> None:
    # enabled, the campaign starts again after a reboot; disabled, a stopped one stays down
    commands = _Commands()
    launcher = SystemdLauncher(commands)
    launcher.start("exp_x")
    launcher.stop("exp_x")
    unit = CAMPAIGN_UNIT.format("exp_x")
    assert unit == "lab-campaign@exp_x.service"
    assert commands.argv == [
        ["systemctl", "enable", "--now", unit],
        ["systemctl", "disable", "--now", unit],
    ]


def test_a_failed_start_says_how_to_run_the_campaign_by_hand() -> None:
    launcher = SystemdLauncher(_Commands(5, b"Unit lab-campaign@exp_x.service not found.\n"))
    with pytest.raises(CampaignError, match=r"not found.*labctl campaign run --resume exp_x"):
        launcher.start("exp_x")


def test_a_failed_stop_is_only_logged(caplog: pytest.LogCaptureFixture) -> None:
    SystemdLauncher(_Commands(1)).stop("exp_x")
    assert "systemctl disable --now" in caplog.text


def test_the_longest_id_the_units_wrapper_takes_is_launched() -> None:
    commands = _Commands()
    SystemdLauncher(commands).start("e" * 64)
    assert commands.argv == [["systemctl", "enable", "--now", CAMPAIGN_UNIT.format("e" * 64)]]


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "exp x",
        "../../etc",
        "exp_x;reboot",
        "exp_x\n",
        "-exp_x",  # would read as an option to systemctl
        "exp.x",  # the wrapper takes dots, experiment ids do not
        "e" * 65,  # a valid experiment id the wrapper refuses (exit 2)
        "e" * 10_000,
        "exp_\u00e9",
    ],
)
def test_the_launcher_refuses_anything_but_a_campaign_id(bad: str) -> None:
    commands = _Commands()
    with pytest.raises(CampaignError, match="not a campaign id"):
        SystemdLauncher(commands).start(bad)
    assert commands.argv == []
