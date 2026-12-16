"""The control dashboard: one router, mounted on the control API app.

Server-rendered pages with a little vanilla JS, self-hosted fonts and a strict CSP.
Ownership of each file is written at the top of :mod:`control.api.dashboard.contracts`.
"""

from __future__ import annotations

from fastapi import APIRouter, FastAPI

__all__ = ["include_dashboard", "router"]

# Every dashboard page and action hangs off this one router.
router = APIRouter(prefix="/dashboard", tags=["dashboard"])


def include_dashboard(app: FastAPI) -> None:
    """Register the dashboard router on the control API app."""
    app.include_router(router)
