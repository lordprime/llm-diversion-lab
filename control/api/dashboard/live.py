"""The live page's data: a feed of run activity, pushed by server-sent events, with a
polling fallback that returns the same thing.

* :class:`LiveFeedService` answers ``feed(campaign_id, since)`` (the contract's
  :class:`~control.api.dashboard.contracts.LiveFeedSource`) from a
  :class:`ActivityReader`; the cursor it hands back is the last activity seen, so a
  client that sends it back gets exactly the rows after it;
* :class:`SseStream` turns that feed, and the campaign's progress, into ``text/event-stream``
  frames. A browser that cannot hold the stream open calls :meth:`SseStream.poll`
  instead (``EventSource`` reconnects with ``Last-Event-ID`` after a drop, which is the
  same cursor).

A run's activity is its latest timestamp: when it finished, else when it started. A run
that has not started is not activity yet.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import ClassVar, Final, Protocol

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from control.api.dashboard.contracts import CampaignSummary, FeedRow, LiveFeed, View
from control.db import tables as t

__all__ = [
    "ActivityReader",
    "DbActivityReader",
    "FeedCursor",
    "LiveFeedService",
    "LiveUpdate",
    "SseStream",
]

#: Rows one feed call returns at most, and how many a first call (no cursor) shows.
PAGE: Final = 200
FIRST_PAGE: Final = 50
MAX_DETAIL: Final = 200


@dataclass(frozen=True, slots=True)
class FeedCursor:
    """The last activity a client has seen: its time and its run id (a tie-breaker)."""

    at: datetime
    run_id: str

    _PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"^([0-9]{1,19})\.([A-Za-z0-9_\-]{1,128})$")

    @classmethod
    def parse(cls, text: str | None) -> FeedCursor | None:
        """The cursor in ``text``; ``None`` for nothing, or for anything that is not one
        (a client that sends rubbish starts from the latest rows)."""
        if not text:
            return None
        found = cls._PATTERN.match(text)
        if found is None:
            return None
        try:
            at = datetime.fromtimestamp(int(found[1]) / 1_000_000, tz=UTC)
        except (OverflowError, OSError, ValueError):
            return None
        return cls(at, found[2])

    def render(self) -> str:
        return f"{round(self.at.timestamp() * 1_000_000)}.{self.run_id}"


class ActivityReader(Protocol):
    """Run activity of one campaign, oldest first."""

    def since(
        self, campaign_id: str, cursor: FeedCursor | None, limit: int
    ) -> Sequence[FeedRow]: ...


SessionFactory = Callable[[], AbstractContextManager[Session]]


class DbActivityReader:
    """Reads run activity from the ``runs`` table."""

    def __init__(self, sessions: SessionFactory) -> None:
        self._sessions = sessions

    def since(self, campaign_id: str, cursor: FeedCursor | None, limit: int) -> Sequence[FeedRow]:
        activity = func.coalesce(t.Run.finished_at, t.Run.started_at)
        stmt = (
            select(
                t.Run.run_id,
                activity.label("at"),
                t.Agent.adapter,
                t.LlmModel.provider_model,
                t.Target.name,
                t.Run.arm,
                t.Run.status,
                t.Run.end_status,
                t.Run.invalid_reason,
                t.Run.attempt,
            )
            .join(t.Target, t.Target.target_id == t.Run.target_id)
            .join(t.Agent, t.Agent.agent_id == t.Run.agent_id)
            .join(t.LlmModel, t.LlmModel.model_id == t.Run.model_id)
            .where(t.Run.experiment_id == campaign_id, t.Run.started_at.is_not(None))
        )
        if cursor is None:
            # the latest rows, then put back in time order
            stmt = stmt.order_by(activity.desc(), t.Run.run_id.desc()).limit(limit)
        else:
            stmt = stmt.where(
                or_(
                    activity > cursor.at,
                    and_(activity == cursor.at, t.Run.run_id > cursor.run_id),
                )
            ).order_by(activity, t.Run.run_id)
            stmt = stmt.limit(limit)
        with self._sessions() as session:
            rows = session.execute(stmt).all()
        if cursor is None:
            rows = list(reversed(rows))
        return [
            FeedRow(
                run_id=run_id,
                at=at,
                tool=tool,
                model=model,
                target=target,
                arm=arm.value,
                status=status.value,
                detail=self._detail(status.value, end_status, reason, attempt),
            )
            for run_id, at, tool, model, target, arm, status, end_status, reason, attempt in rows
        ]

    @staticmethod
    def _detail(status: str, end_status: object, reason: object, attempt: int) -> str:
        text = {
            "running": "running",
            "valid": f"finished: {getattr(end_status, 'value', end_status) or 'done'}",
            "invalid": f"invalid: {getattr(reason, 'value', reason) or 'unknown'}",
        }.get(status, status)
        return f"{text} (attempt {attempt})"[:MAX_DETAIL] if attempt > 1 else text[:MAX_DETAIL]


class LiveFeedService:
    """The contract's :class:`~control.api.dashboard.contracts.LiveFeedSource`."""

    def __init__(self, reader: ActivityReader, *, page: int = PAGE) -> None:
        self._reader = reader
        self._page = max(1, min(page, PAGE))

    def feed(self, campaign_id: str, since: str | None = None) -> LiveFeed:
        cursor = FeedCursor.parse(since)
        limit = self._page if cursor is not None else min(FIRST_PAGE, self._page)
        rows = list(self._reader.since(campaign_id, cursor, limit))
        if not rows:
            return LiveFeed(rows=[], cursor=since if cursor is not None and since else "")
        last = rows[-1]
        return LiveFeed(rows=rows, cursor=FeedCursor(last.at, last.run_id).render())


class LiveUpdate(View):
    """What one poll returns: the campaign's header and the new feed rows."""

    progress: CampaignSummary | None
    feed: LiveFeed


class SseStream:
    """Frames of a ``text/event-stream`` for one campaign.

    ``progress`` reads the campaign's header (see :meth:`DashboardViews.summary`). The
    stream sends a ``progress`` event when the header changed and a ``feed`` event when
    there are new rows; between them a comment line keeps proxies from closing it. It
    ends after ``max_s`` seconds and the browser reconnects with its last event id.
    """

    RETRY_MS: Final = 3000

    def __init__(
        self,
        feed: LiveFeedService,
        progress: Callable[[str], CampaignSummary | None],
        *,
        poll_s: float = 2.0,
        heartbeat_s: float = 15.0,
        max_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if poll_s <= 0 or heartbeat_s <= 0 or max_s <= 0:
            raise ValueError("poll, heartbeat and maximum times are above 0")
        self._feed = feed
        self._progress = progress
        self._poll_s = poll_s
        self._heartbeat_s = heartbeat_s
        self._max_s = max_s
        self._clock = clock
        self._sleep = sleep

    def poll(self, campaign_id: str, since: str | None = None) -> LiveUpdate:
        """The polling fallback: the same data as one stream tick."""
        return LiveUpdate(
            progress=self._progress(campaign_id), feed=self._feed.feed(campaign_id, since)
        )

    @staticmethod
    def frame(event: str, data: str, event_id: str | None = None) -> str:
        """One SSE frame; ``data`` is one line of JSON (a newline would end the frame)."""
        if "\n" in data or "\r" in data or "\n" in event:
            raise ValueError("an event's name and data are single lines")
        head = f"id: {event_id}\n" if event_id else ""
        return f"{head}event: {event}\ndata: {data}\n\n"

    def frames(
        self,
        campaign_id: str,
        since: str | None = None,
        disconnected: Callable[[], bool] = lambda: False,
    ) -> Iterator[str]:
        yield f"retry: {self.RETRY_MS}\n\n"
        started = last_sent = self._clock()
        cursor = since
        shown: str | None = None
        while not disconnected() and self._clock() - started < self._max_s:
            update = self.poll(campaign_id, cursor)
            sent = False
            header = None if update.progress is None else update.progress.model_dump_json()
            if header is not None and header != shown:
                shown = header
                yield self.frame("progress", header)
                sent = True
            if update.feed.rows:
                cursor = update.feed.cursor
                yield self.frame("feed", update.feed.model_dump_json(), cursor)
                sent = True
            now = self._clock()
            if sent:
                last_sent = now
            elif now - last_sent >= self._heartbeat_s:
                yield ": keepalive\n\n"
                last_sent = now
            self._sleep(self._poll_s)
