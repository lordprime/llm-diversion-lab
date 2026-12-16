"""The runner finds the gateway's admin URL (host.env) and secret (lab.env) by itself."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from control.campaign.lab import LabCampaignHost
from control.campaign.plan import CampaignError
from control.cli.settings import ConfigError, LabSettings
from control.gateway.client import ADMIN_SECRET_ENV, ADMIN_URL_ENV, GrantClient
from control.runner.cell_spec import CellSettings

URL = "http://172.31.231.20:4001"


def _secret() -> str:
    return "s" * 40  # built at run time, so no scanner sees a key-shaped literal


class _Cells:
    """Stands in for CellSettings: only the gateway address matters here."""

    def __init__(self, gateway: str | None) -> None:
        self.llm_gateway = gateway


def _host(root: Path, **env: str) -> LabCampaignHost:
    return LabCampaignHost(LabSettings.from_environ({"LAB_ROOT": str(root), **env}))


def _grants(host: LabCampaignHost, gateway: str | None = "http://10.0.0.2:4000") -> Any:
    return host.grants(cast(CellSettings, _Cells(gateway)))


def _files(root: Path, host_env: str | None, lab_env: str | None) -> None:
    (root / "secrets").mkdir(parents=True)
    if host_env is not None:
        (root / "host.env").write_text(host_env, encoding="utf-8")
    if lab_env is not None:
        (root / "secrets" / "lab.env").write_text(lab_env, encoding="utf-8")


def test_the_url_comes_from_host_env_and_the_secret_from_lab_env(tmp_path: Path) -> None:
    _files(tmp_path, f"LAB_HOST=x\n{ADMIN_URL_ENV}={URL}\n", f"{ADMIN_SECRET_ENV}={_secret()}\n")
    client = _grants(_host(tmp_path))
    assert isinstance(client, GrantClient)
    assert URL in repr(client) and _secret() not in repr(client)


def test_the_environment_wins_over_the_files(tmp_path: Path) -> None:
    _files(tmp_path, f"{ADMIN_URL_ENV}={URL}\n", f"{ADMIN_SECRET_ENV}={_secret()}\n")
    env = _host(tmp_path, **{ADMIN_URL_ENV: "http://127.0.0.1:9"}).grants
    assert "127.0.0.1:9" in repr(env(cast(CellSettings, _Cells(None))))


@pytest.mark.parametrize(
    ("host_env", "lab_env"),
    [
        ("LAB_HOST=x\n", f"{ADMIN_SECRET_ENV}={'s' * 40}\n"),  # no URL
        (f"{ADMIN_URL_ENV}={URL}\n", "LAB_DB_PASSWORD=p\n"),  # no secret
        (f"{ADMIN_URL_ENV}={URL}\n", f"{ADMIN_SECRET_ENV}=\n"),  # empty secret
        (None, None),  # no files at all
    ],
)
def test_gateway_mode_fails_closed_when_either_value_is_missing(
    tmp_path: Path, host_env: str | None, lab_env: str | None
) -> None:
    _files(tmp_path, host_env, lab_env)
    with pytest.raises(CampaignError):
        _grants(_host(tmp_path))


def test_without_gateway_mode_nothing_is_required(tmp_path: Path) -> None:
    _files(tmp_path, "LAB_HOST=x\n", "LAB_DB_PASSWORD=p\n")
    assert _grants(_host(tmp_path), None) is None


def test_an_unreadable_lab_env_is_a_plain_error(tmp_path: Path) -> None:
    _files(tmp_path, f"{ADMIN_URL_ENV}={URL}\n", None)
    (tmp_path / "secrets" / "lab.env").mkdir()  # a directory: reading it fails
    with pytest.raises(CampaignError, match="cannot read"):
        _grants(_host(tmp_path))
    with pytest.raises(ConfigError):
        _host(tmp_path)._settings.gateway_admin_environ()


def test_a_hostile_lab_env_line_never_leaks_the_secret(tmp_path: Path) -> None:
    _files(tmp_path, f"{ADMIN_URL_ENV}={URL}\n", f"{ADMIN_SECRET_ENV}={_secret()}\n\x00junk\n")
    try:
        _grants(_host(tmp_path))
    except CampaignError as exc:
        assert _secret() not in str(exc)


def test_the_deploy_files_publish_the_admin_url() -> None:
    root = Path(__file__).resolve().parents[2]
    tpl = (root / "deploy/ansible/templates/host.env.j2").read_text(encoding="utf-8")
    assert f"{ADMIN_URL_ENV}={{{{ lab_gateway_admin_url }}}}" in tpl
    group = (root / "deploy/ansible/group_vars/all.yml").read_text(encoding="utf-8")
    assert f"lab_gateway_admin_url: {URL}" in group
    unit = (root / "deploy/ansible/roles/lab/templates/lab-campaign@.service.j2").read_text(
        encoding="utf-8"
    )
    assert ADMIN_SECRET_ENV not in unit  # the secret is read by labctl, never put in a unit
