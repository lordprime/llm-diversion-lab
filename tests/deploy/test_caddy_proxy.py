"""The Caddy role: who the dashboard is told the user is, and which port it talks to."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from control.cli.settings import COLLECTOR_PORT

ROLE = Path(__file__).resolve().parents[2] / "deploy" / "ansible" / "roles" / "caddy"
TEMPLATE = ROLE / "templates" / "Caddyfile.j2"
DEFAULTS = ROLE / "defaults" / "main.yml"


def _block(text: str, header: str) -> str:
    """The body of the ``handle`` block that starts with ``header``."""
    match = re.search(re.escape(header) + r" \{\n(.*?)\n\t\}", text, re.S)
    assert match, f"no {header} block"
    return match.group(1)


def test_dashboard_route_forwards_the_basic_auth_user() -> None:
    body = _block(TEMPLATE.read_text(encoding="utf-8"), "handle /dashboard*")
    assert "reverse_proxy {{ caddy_upstream_api }}" in body
    # header_up overwrites whatever the client sent.
    assert "header_up X-Auth-User {http.auth.user.id}" in body


def test_client_supplied_auth_user_is_stripped_before_any_route() -> None:
    text = TEMPLATE.read_text(encoding="utf-8")
    assert "request_header -X-Auth-User" in text
    assert text.index("request_header -X-Auth-User") < text.index("handle /dashboard*")


def test_only_the_dashboard_route_sets_the_auth_user() -> None:
    text = TEMPLATE.read_text(encoding="utf-8")
    assert text.count("header_up X-Auth-User") == 1


def test_api_upstream_is_the_published_collector_port() -> None:
    defaults = yaml.safe_load(DEFAULTS.read_text(encoding="utf-8"))
    assert defaults["caddy_upstream_api"] == f"127.0.0.1:{COLLECTOR_PORT}"
