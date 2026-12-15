"""The campaign service wired to this host: release tree, cells, Collector, gateway and
the systemd unit that keeps a campaign running.

The systemd hook (M2 Task 7a)
-----------------------------
The lab role of M2 Task 7a installs ``/etc/systemd/system/lab-campaign@.service`` and
the wrapper ``/usr/local/sbin/lab-campaign``. One instance per campaign,
``lab-campaign@<campaign id>.service``:

* the wrapper checks the id, checks ``labctl campaign --help`` works (exit 3 when it
  does not: no restart), waits for the Collector's ``/readyz``, then
  ``exec labctl campaign run --resume <id>``;
* ``labctl campaign run --resume <id>`` is :meth:`CampaignService.run`: it resumes the
  queue (sweeping the run a crash or reboot interrupted), plans loop waves as they come
  due and returns when the campaign is paused, stopped, finished or held by a cap. Its
  exit status tells systemd what to do (``Restart=on-failure``,
  ``RestartPreventExitStatus=2 3``):

  - 0: nothing more to do now (finished, paused, stopped or held by a cap);
  - 1: a passing failure (the database or the Collector unreachable, another runner
    holding the host lock): systemd restarts it, at most five times an hour;
  - 2: an operator must act (the campaign file changed under it, a cell left behind,
    no such campaign): no restart;
  - 128 + n: ended by signal n (``systemctl stop`` sends SIGTERM; the cell is torn
    down first, and the run it was in is swept and retried on resume).

* :class:`SystemdLauncher` is the service's launcher on a host: ``labctl campaign
  start`` and ``resume`` run ``systemctl start lab-campaign@<id>.service``, and
  ``stop`` runs ``systemctl stop``. ``pause`` only writes the state: the unit's runner
  finishes its current run, sees it, and exits 0.

Until the lab role is installed (M2 Task 7a is not merged yet), ``systemctl start``
fails and the launcher says so; ``labctl campaign start --foreground`` runs the campaign
in the calling shell instead (inside ``tmux`` on a remote host).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from functools import cached_property
from pathlib import Path
from typing import Final

import httpx
from sqlalchemy import Engine

from control.campaign.plan import CampaignError, CampaignPlanner
from control.campaign.service import CampaignService
from control.campaign.store import CampaignStore
from control.cli.settings import LabSettings, read_env_file
from control.core.ids import ID_PATTERN
from control.gateway.client import GrantClient
from control.runner.cell_spec import CellError, CellSettings
from control.runner.compose_backend import CommandRunner, ComposeBackend, SubprocessRunner
from control.runner.experiment import ExperimentFile
from control.runner.runner import Runner, catalog_for, runner_lock_path
from control.runner.selftest import DockerLeftovers, _cell_env, _lab_key, _release_tree
from control.runner.ship import CollectorClient
from control.runner.store import RunCatalog

__all__ = ["CAMPAIGN_UNIT", "HostCatalog", "LabCampaignHost", "SystemdLauncher"]

log = logging.getLogger(__name__)

#: The systemd template unit M2 Task 7a installs; ``{}`` is the campaign id.
CAMPAIGN_UNIT: Final = "lab-campaign@{}.service"
_ID = re.compile(ID_PATTERN)


class SystemdLauncher:
    """Starts and stops a campaign's ``lab-campaign@<id>.service`` instance."""

    def __init__(self, run: CommandRunner, *, systemctl: str = "systemctl") -> None:
        self._run = run
        self._systemctl = systemctl

    @staticmethod
    def unit(campaign_id: str) -> str:
        if not _ID.fullmatch(campaign_id):
            raise CampaignError(f"{campaign_id!r} is not a campaign id")
        return CAMPAIGN_UNIT.format(campaign_id)

    def start(self, campaign_id: str) -> None:
        unit = self.unit(campaign_id)
        result = self._run([self._systemctl, "start", unit], timeout=60)
        if result.returncode != 0:
            output = (result.stderr or result.stdout).decode("utf-8", "replace")
            detail = output.strip().splitlines()
            raise CampaignError(
                f"systemctl start {unit} failed ({detail[0] if detail else result.returncode}). "
                "Is the lab role installed (M2 Task 7a)? The campaign is registered and "
                "running: run it here with 'labctl campaign run --resume "
                f"{campaign_id}'"
            )

    def stop(self, campaign_id: str) -> None:
        unit = self.unit(campaign_id)
        result = self._run([self._systemctl, "stop", unit], timeout=360)
        if result.returncode != 0:  # the state is already written: the gate stops it too
            log.warning("systemctl stop %s failed (exit %d)", unit, result.returncode)


class HostCatalog:
    """The builds of this host (images by digest, adapter versions, cell templates)."""

    def __init__(self, settings: CellSettings, tree: Path) -> None:
        self._settings = settings
        self._tree = tree

    def catalog(self, ef: ExperimentFile) -> RunCatalog:
        return catalog_for(ef, self._settings, templates_root=self._tree)


class LabCampaignHost:
    """Builds :class:`CampaignService` for this host from ``labctl``'s settings."""

    def __init__(self, settings: LabSettings, *, commands: CommandRunner | None = None) -> None:
        self._settings = settings
        self._environ: Mapping[str, str] = settings.environ
        docker_env = {k: self._environ[k] for k in ("DOCKER_HOST",) if k in self._environ}
        self._commands = commands or SubprocessRunner(docker_env)

    @cached_property
    def tree(self) -> Path:
        """The release tree (a development checkout when there is no release)."""
        return _release_tree(self._settings.lab_root, self._environ)

    def planner(self) -> CampaignPlanner:
        return CampaignPlanner(root=self.tree)

    def release(self) -> str | None:
        try:
            return read_env_file(self._settings.release_file).get("tag") or None
        except (OSError, UnicodeDecodeError):
            return None

    def cell_settings(self) -> CellSettings:
        try:
            return CellSettings.from_env(_cell_env(self._environ, self.tree))
        except CellError as exc:
            raise CampaignError(f"this host cannot run cells: {exc}") from None

    def service(self, engine: Engine) -> CampaignService:
        store = CampaignStore(engine)
        settings = self.cell_settings()
        lab_root = self._settings.lab_root

        def runner() -> Runner:
            work_dir = lab_root / "cells"
            return Runner(
                store=store,
                collector=CollectorClient(
                    httpx.Client(base_url=self._settings.collector_url, timeout=60.0)
                ),
                backend=ComposeBackend(self._commands),
                settings=settings,
                lab_key=_lab_key(lab_root),
                runs_dir=lab_root / "artifacts",
                work_dir=work_dir,
                lock_path=runner_lock_path(self._environ, dev=settings.dev, work_dir=work_dir),
                templates_root=self.tree,
                gateway=GrantClient.from_env(self._environ),
                leftovers=DockerLeftovers(self._commands),
            )

        return CampaignService(
            planner=self.planner(),
            store=store,
            catalog=HostCatalog(settings, self.tree),
            runner=runner,
            launcher=SystemdLauncher(SubprocessRunner()),
            release=self.release(),
        )
