"""The control dashboard: one router, mounted on the control API app.

Server-rendered pages with a little vanilla JS, self-hosted fonts and a strict CSP.
Ownership of each file is written at the top of :mod:`control.api.dashboard.contracts`.
"""

from __future__ import annotations

import os

from fastapi import FastAPI

from control.api.dashboard.auth import auth_router
from control.api.dashboard.keys import keys_router
from control.api.dashboard.routes import DashboardRoutes
from control.api.dashboard.security import SecuritySuite

__all__ = ["include_dashboard", "router"]

# Every dashboard page and action hangs off this one router.
_routes = DashboardRoutes()
router = _routes.router


def include_dashboard(app: FastAPI) -> None:
    """Register the dashboard router on the control API app."""
    SecuritySuite.from_env(os.environ).install(app)
    app.include_router(auth_router)
    # the pages first: /dashboard/keys answers browsers with HTML and scripts with JSON
    _routes.install(app)
    app.include_router(keys_router)
