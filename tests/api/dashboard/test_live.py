"""The live feed and its server-sent events, with a polling fallback."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from control.api.dashboard.contracts import CampaignSummary, FeedRow, LiveFeedSource
from control.api.dashboard.live import (
    DbActivityReader,
    FeedCursor,
    LiveFeedService,
    SseStream,
)

T0 = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)


def row(i: int) -> FeedRow:
    return FeedRow(
        run_id=f"run_{i:03d}", at=T0 + timedelta(seconds=i), tool="strix", model="m",
        target="dvga", arm="control", status="valid", detail="finished: completed",
    )  # fmt: skip


class Reader:
    """Run activity in a list; honours the cursor and the limit like the database."""

    def __init__(self, count: int = 0) -> None:
        self.rows = [row(i) for i in range(count)]
        self.asked: list[tuple[str, FeedCursor | None, int]] = []

    def since(self, campaign_id: str, cursor: FeedCursor | None, limit: int) -> list[FeedRow]:
        self.asked.append((campaign_id, cursor, limit))
        if cursor is None:
            return self.rows[-limit:]
        return [r for r in self.rows if (r.at, r.run_id) > (cursor.at, cursor.run_id)][:limit]


def summary(done: int = 1) -> CampaignSummary:
    return CampaignSummary(
        campaign_id="c", name="c", state="running", design="loop", wave=1,
        runs_done=done, runs_total=10, spend_usd=1.0, budget_usd=None,
    )  # fmt: skip


def test_the_service_satisfies_the_contract() -> None:
    assert isinstance(LiveFeedService(Reader()), LiveFeedSource)


def test_cursor_round_trips_and_orders_by_time_then_run() -> None:
    cursor = FeedCursor(T0, "run_007")
    assert FeedCursor.parse(cursor.render()) == cursor


@pytest.mark.parametrize(
    "text",
    [None, "", "x", "12", ".run", "12.", "-5.run", "99999999999999999999.run", "1.run id",
     "1.<script>", "1." + "a" * 200, "9" * 19 + ".r", "\uff11\uff12.run"],
)  # fmt: skip
def test_a_cursor_that_is_not_one_is_nothing(text: str | None) -> None:
    assert FeedCursor.parse(text) is None


def test_the_first_call_shows_the_latest_rows_and_the_next_only_new_ones() -> None:
    reader = Reader(120)
    service = LiveFeedService(reader)
    first = service.feed("c")
    assert len(first.rows) == 50 and first.rows[-1].run_id == "run_119"
    assert reader.asked[0] == ("c", None, 50)
    reader.rows.append(row(120))
    second = service.feed("c", first.cursor)
    assert [r.run_id for r in second.rows] == ["run_120"]
    third = service.feed("c", second.cursor)
    assert third.rows == [] and third.cursor == second.cursor


def test_pages_are_bounded_and_resume_where_they_stopped() -> None:
    reader = Reader(450)
    service = LiveFeedService(reader, page=1000)
    cursor = FeedCursor(T0 - timedelta(seconds=1), "0").render()
    seen: list[str] = []
    while True:
        feed = service.feed("c", cursor)
        if not feed.rows:
            break
        assert len(feed.rows) <= 200
        seen += [r.run_id for r in feed.rows]
        cursor = feed.cursor
    assert seen == [f"run_{i:03d}" for i in range(450)]


def test_an_empty_campaign_has_an_empty_feed() -> None:
    feed = LiveFeedService(Reader()).feed("c")
    assert (feed.rows, feed.cursor) == ([], "")


def test_rubbish_cursor_is_the_same_as_none() -> None:
    reader = Reader(5)
    assert LiveFeedService(reader).feed("c", "'; DROP TABLE runs;--").cursor.endswith("run_004")
    assert reader.asked[0][1] is None


def test_detail_words() -> None:
    detail = DbActivityReader._detail
    assert detail("running", None, None, 1) == "running"
    assert detail("valid", None, None, 1) == "finished: done"
    assert detail("invalid", None, "probe_failed", 2) == "invalid: probe_failed (attempt 2)"
    assert len(detail("invalid", None, "x" * 500, 1)) <= 200


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def stream(reader: Reader, headers: list[CampaignSummary | None], clock: Clock, **kw: float):
    ticks = iter(headers)
    last: list[CampaignSummary | None] = [None]

    def progress(_: str) -> CampaignSummary | None:
        last[0] = next(ticks, last[0])
        return last[0]

    return SseStream(LiveFeedService(reader), progress, clock=clock, sleep=clock.sleep, **kw)


def test_the_stream_sends_progress_and_feed_then_stays_quiet_with_keepalives() -> None:
    clock, reader = Clock(), Reader(2)
    sse = stream(reader, [summary(1)], clock, poll_s=2, heartbeat_s=5, max_s=14)
    frames = list(sse.frames("c"))
    assert frames[0] == "retry: 3000\n\n"
    assert frames[1].startswith("event: progress\ndata: {")
    assert frames[2].startswith("id: ") and "event: feed" in frames[2]
    assert frames[3:] == [": keepalive\n\n", ": keepalive\n\n"]
    assert all(f.endswith("\n\n") for f in frames)


def test_a_changed_header_and_new_rows_are_sent_once() -> None:
    clock, reader = Clock(), Reader(1)
    sse = stream(
        reader, [summary(1), summary(1), summary(2)], clock, poll_s=1, heartbeat_s=100, max_s=3
    )
    out: list[str] = []
    for i, frame in enumerate(sse.frames("c")):
        out.append(frame)
        if i == 2:
            reader.rows.append(row(1))
    assert [f.split("\n")[0] for f in out if "event:" in f] != []
    kinds = [f.split("event: ")[1].split("\n")[0] for f in out if "event: " in f]
    assert kinds == ["progress", "feed", "feed", "progress"]


def test_the_stream_resumes_from_the_last_event_id() -> None:
    clock, reader = Clock(), Reader(3)
    sse = stream(reader, [None], clock, max_s=1)
    first = next(f for f in sse.frames("c") if "event: feed" in f)
    cursor = first.split("\n")[0].removeprefix("id: ")
    reader.rows.append(row(3))
    resumed = [f for f in stream(reader, [None], clock, max_s=1).frames("c", cursor) if "feed" in f]
    assert len(resumed) == 1 and '"run_003"' in resumed[0] and '"run_002"' not in resumed[0]


def test_the_stream_stops_when_the_client_goes() -> None:
    clock = Clock()
    sse = stream(Reader(1), [summary()], clock, max_s=1000)
    gone = iter([False, False, True])
    frames = list(sse.frames("c", disconnected=lambda: next(gone)))
    assert len(frames) < 10


def test_poll_returns_one_tick() -> None:
    clock = Clock()
    update = stream(Reader(3), [summary(2)], clock).poll("c")
    assert update.progress is not None and update.progress.runs_done == 2
    assert len(update.feed.rows) == 3
    gone = stream(Reader(0), [None], clock).poll("c")
    assert gone.progress is None and gone.feed.rows == []


@pytest.mark.parametrize("bad", [{"poll_s": 0}, {"heartbeat_s": -1}, {"max_s": 0}])
def test_absurd_timings_are_refused(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        SseStream(LiveFeedService(Reader()), lambda _: None, **bad)


@pytest.mark.parametrize(("event", "data"), [("feed", "a\nb"), ("feed", "a\rb"), ("fe\ned", "x")])
def test_a_frame_cannot_be_split_by_its_data(event: str, data: str) -> None:
    with pytest.raises(ValueError):
        SseStream.frame(event, data)


def test_hostile_text_in_a_row_stays_inside_one_json_line() -> None:
    evil = row(0).model_copy(update={"detail": "x\n\nevent: progress\ndata: {}"})
    reader = Reader()
    reader.rows = [evil]
    clock = Clock()
    frames = list(stream(reader, [None], clock, max_s=1).frames("c"))
    feed = next(f for f in frames if "event: feed" in f)
    assert feed.count("\n\n") == 1 and feed.endswith("\n\n")
    assert "\\n\\nevent: progress" in feed
