"""What the modes runner shares with the first engine: the stream search, the site breaker,
the lease and the notice claim.

These cases were tested through the rules loop (``watch_step``) until it was removed
(Tasks#1941). They now run through ``run_modes_watch`` with the scripted ``Harness`` of
``test_runner.py``, so the shared code (``attempts.acquire``, ``attempts.take_lease``,
``notify``) stays covered. No model call, no network call.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from launch_liftoff.attempts import take_lease
from launch_liftoff.engine import hook
from launch_liftoff.errors import StreamRefused
from launch_liftoff.models import LiftoffAdminSettings, LiftoffDetection, LiftoffSiteBreaker
from launch_liftoff.notify import finish_and_notify, svc_of
from launch_liftoff.services import disable_launch, enable_launch, retry_notification
from launch_liftoff.sources.ytdlp import classify_error
from launch_liftoff.testing import FakeFrameSource, FakeStream
from launch_liftoff.types import Deps, LiveCheck, StreamRef
from tests.engine.test_runner import LIVE, REF, Harness, looks, sec
from tests.helpers import NET

pytestmark = pytest.mark.django_db

X_REF = StreamRef(kind="x", url="https://example.invalid/x")
LIFTOFF_ROWS = looks((-5, False), (1, True), (2, True))


@pytest.fixture(autouse=True)
def clean_registry():
    hook.unregister_engine("modes")
    yield
    hook.unregister_engine("modes")


@pytest.fixture
def live(liftoff_settings):
    return liftoff_settings


def good(**over) -> LiveCheck:
    fields = {
        "live": True,
        "status": "live",
        "started_at": NET - timedelta(hours=1),
        "newest_frame_age_s": 1.0,
    }
    fields.update(over)
    return LiveCheck(**fields)


def with_sources(harness: Harness, *sources, streams=(REF,)) -> Harness:
    """Replace the harness stream with the given frame sources, and the spec streams."""
    harness.deps = Deps(
        frame_sources=list(sources),
        vision=object(),
        clock=harness.clock,
        notifier=harness.sent.append,
    )
    base = harness.spec_over
    harness.spec_over = lambda spec, now: base(replace(spec, streams=tuple(streams)), now)
    return harness


def refused_source(kind="youtube") -> FakeFrameSource:
    return FakeFrameSource([StreamRefused("blocked", site=kind, reason="HTTP 403")], kind=kind)


# --- A stream that is not live ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("check", "outcome", "kinds"),
    [
        (LiveCheck(live=False, status="replay", reason="a recording"), "not_live", []),
        (good(started_at=NET - timedelta(hours=30)), "not_live", []),  # premiere of an old launch
        (good(started_at=NET + timedelta(hours=3)), "not_live", []),
        (good(newest_frame_age_s=200.0), "not_live", []),  # stalled
        (LiveCheck(live=False, status="stalled"), "not_live", []),
        (good(started_at=None), "not_live", []),  # no start time: cannot tell a replay
        (LiveCheck(live=False, status="ended"), "stream_ended", ["no_result"]),
    ],
)
def test_a_stream_that_is_not_live_ends_the_watch_and_reads_no_frame(live, check, outcome, kinds):
    harness = Harness(-60, live_checks=[check])

    result = harness.run()

    assert result.outcome == outcome
    assert harness.row().outcome == outcome
    assert [n.kind for n in harness.sent] == kinds


def test_not_live_tries_the_next_stream_in_the_list(live):
    replay = FakeFrameSource([FakeStream(live_checks=[LiveCheck(live=False, status="replay")])])
    on_x = FakeStream(live_checks=[good()])
    x_source = FakeFrameSource([on_x], kind="x")
    harness = with_sources(Harness(-60, stop_after=3), replay, x_source, streams=(REF, X_REF))

    harness.run()

    row = harness.row()
    assert (row.stream_kind, row.state) == ("x", "watching")
    assert len(x_source.opened) == 1


def short_window(spec, now):
    """A window that ends 3 minutes after the NET (the grace is set to 2 minutes)."""
    return replace(spec, window_end=NET + timedelta(minutes=3))


def test_an_upcoming_stream_is_probed_each_60_seconds_until_the_window_closes(live):
    # Tasks#2022: upcoming at or after the NET is no failure. The watch waits and probes once a
    # minute, before and after the NET, and ends by the window rule: window end plus grace.
    live(GRACE=timedelta(minutes=2))
    upcoming = LiveCheck(live=False, status="upcoming", started_at=NET)
    probed: list[float] = []  # seconds from NET at each new probe of the stream
    states: set[str] = set()

    def watch_the_probes(h):
        if h.stream.live_check_calls > len(probed):
            probed.append((h.now - NET).total_seconds())
        states.add(h.row().state)

    harness = Harness(
        -200, live_checks=[upcoming], on_sleep=watch_the_probes, spec_over=short_window
    )

    result = harness.run()

    assert probed[0] < 0 < probed[-1]  # probed before and after the NET
    assert [b - a for a, b in zip(probed, probed[1:], strict=False)] == [60.0] * (len(probed) - 1)
    assert len(probed) == 9  # -199 to +281: each 60 s, no faster after the NET
    assert states == {"watching"}  # the row waits through the NET
    row = harness.row()
    assert result.outcome == "window_closed"
    assert row.ended_at > NET + timedelta(minutes=5)  # window end + grace
    assert (row.calls, row.stream_kind) == (0, "")  # no frame read, no model call
    assert row.progress["extra"]["svc"].get("dead", []) == []  # never on the dead list
    assert [n.kind for n in harness.sent] == ["no_result"]  # a notice, not silence


def test_a_stream_upcoming_at_net_that_goes_live_3_minutes_later_is_bound_by_the_same_watch(live):
    upcoming = LiveCheck(live=False, status="upcoming", started_at=NET)
    late_live = replace(LIVE, started_at=NET + timedelta(minutes=3))
    # Probes at -60, 0, +60, +120 say upcoming; the probe at +180 says live.
    harness = Harness(-60, live_checks=[upcoming] * 4 + [late_live])
    harness.on_sleep = lambda h: h.stop.set() if h.now >= sec(240) else None

    harness.run()

    assert LiftoffDetection.objects.filter(launch_key="launch-1").count() == 1  # one watch
    row = harness.row()
    assert (row.attempt, row.state, row.stream_kind) == (1, "watching", "youtube")
    assert harness.stream.live_check_calls == 5
    assert row.progress["extra"]["svc"]["last_live_check"].startswith("2026-12-20T14:03:00")


class ByUrl:
    """A frame source that opens the stream of each URL (both links are YouTube)."""

    kind = "youtube"

    def __init__(self, streams):
        self.streams = streams
        self.opened: list[str] = []

    def open(self, ref):
        self.opened.append(ref.url)
        return self.streams[ref.url]


ALWAYS_ON = StreamRef(kind="youtube", url="https://example.invalid/always-on")
LAUNCH = StreamRef(kind="youtube", url="https://example.invalid/launch")


def test_a_24_7_link_does_not_stop_the_watch_from_waiting_for_an_upcoming_link(live):
    # The first link is a channel stream that has run for days; the second is the launch webcast,
    # still upcoming at the NET. The first fails the 12 h limit and goes on the dead list; the
    # watch waits for the second, past the NET, and binds it when it goes live.
    always_on = FakeStream(live_checks=[good(started_at=NET - timedelta(days=3))])
    launch = FakeStream(
        live_checks=[LiveCheck(live=False, status="upcoming")] * 3
        + [good(started_at=NET + timedelta(minutes=1))]
    )
    source = ByUrl({ALWAYS_ON.url: always_on, LAUNCH.url: launch})
    harness = with_sources(Harness(-30), source, streams=(ALWAYS_ON, LAUNCH))
    harness.on_sleep = lambda h: h.stop.set() if h.now >= sec(200) else None

    harness.run()

    row = harness.row()
    assert (row.state, row.stream_url) == ("watching", LAUNCH.url)
    assert row.progress["extra"]["svc"]["dead"] == [ALWAYS_ON.url]
    assert always_on.live_check_calls == 1  # a dead link is not asked again
    assert launch.live_check_calls == 4  # -30, +30, +90 upcoming; +150 live


LINK_A = StreamRef(kind="youtube", url="https://example.invalid/link-a")
LINK_B = StreamRef(kind="youtube", url="https://example.invalid/link-b")


def test_a_link_added_after_the_net_is_found_by_the_same_watch(live):
    # Link A stays upcoming. Launch Library adds link B at NET + 60 s, and B is live: the stream
    # search reads the links of each step, not those of the watch start.
    link_a = FakeStream(live_checks=[LiveCheck(live=False, status="upcoming")])
    link_b = FakeStream(live_checks=[good(started_at=NET + timedelta(seconds=30))])
    source = ByUrl({LINK_A.url: link_a, LINK_B.url: link_b})
    harness = with_sources(Harness(-30), source, streams=(LINK_A,))
    base = harness.spec_over

    def add_b(spec, now):
        spec = base(spec, now)
        return replace(spec, streams=(LINK_A, LINK_B)) if now >= sec(60) else spec

    harness.spec_over = add_b
    harness.on_sleep = lambda h: h.stop.set() if h.now >= sec(200) else None

    harness.run()

    row = harness.row()
    assert (row.state, row.stream_url) == ("watching", LINK_B.url)
    assert row.progress["extra"]["svc"].get("dead", []) == []  # A is upcoming, not dead
    assert source.opened[0] == LINK_A.url and LINK_B.url in source.opened
    assert link_a.live_check_calls >= 2  # A was asked again after the NET: no dead list


def test_a_link_list_that_becomes_empty_is_a_wait_and_a_new_link_is_found(live):
    # Link A is upcoming after the NET. At NET + 60 s Launch Library empties the link list; at
    # NET + 150 s it adds link B, which is live. The empty list is a wait, not ``not_live``, and
    # the same watch opens B.
    link_a = FakeStream(live_checks=[LiveCheck(live=False, status="upcoming")])
    link_b = FakeStream(live_checks=[good(started_at=NET + timedelta(seconds=120))])
    source = ByUrl({LINK_A.url: link_a, LINK_B.url: link_b})
    harness = with_sources(Harness(30), source, streams=(LINK_A,))
    base = harness.spec_over

    def links(spec, now):
        spec = base(spec, now)
        if now >= sec(150):
            return replace(spec, streams=(LINK_B,))
        return replace(spec, streams=()) if now >= sec(60) else spec

    harness.spec_over = links
    harness.on_sleep = lambda h: h.stop.set() if h.now >= sec(300) else None

    result = harness.run()

    row = harness.row()
    assert result.outcome != "not_live"
    assert (row.state, row.stream_url) == ("watching", LINK_B.url)
    assert row.progress["extra"]["svc"].get("dead", []) == []


def test_links_that_are_all_dead_still_end_the_watch_not_live(live):
    replay = FakeStream(live_checks=[good(started_at=NET - timedelta(days=3))])
    harness = with_sources(Harness(30), ByUrl({LINK_A.url: replay}), streams=(LINK_A,))

    result = harness.run()

    assert result.outcome == "not_live"
    assert harness.row().progress["extra"]["svc"]["dead"] == [LINK_A.url]


@pytest.mark.parametrize(
    ("moved", "started"),
    [
        # The NET moves 4 minutes earlier: the lower limit (NET - 12 h) moves with it.
        ({"net": NET - timedelta(minutes=4)}, NET - timedelta(hours=12, minutes=2)),
        # The window end moves to NET + 3 h: the latest start (window end plus grace) moves too.
        ({"window_end": NET + timedelta(hours=3)}, NET + timedelta(hours=2)),
    ],
    ids=["net", "window_end"],
)
def test_the_stream_search_uses_the_moved_net_and_window_end(live, moved, started):
    # The link is upcoming at the first probe (NET - 60 s). At NET - 20 s Launch Library moves
    # the record. At the next probe (NET) the source gives a start time that fails the start-time
    # test with the record of the watch start and passes it with the moved one.
    stream = FakeStream(
        live_checks=[LiveCheck(live=False, status="upcoming"), good(started_at=started)]
    )
    harness = with_sources(Harness(-60), ByUrl({REF.url: stream}))
    base = harness.spec_over

    def move(spec, now):
        spec = base(spec, now)
        return replace(spec, **moved) if now >= sec(-20) else spec

    harness.spec_over = move
    harness.on_sleep = lambda h: h.stop.set() if h.now >= sec(10) else None

    harness.run()

    row = harness.row()
    assert stream.live_check_calls == 2
    assert (row.state, row.stream_url) == ("watching", REF.url)
    assert row.progress["extra"]["svc"].get("dead", []) == []


def test_a_link_still_upcoming_after_net_does_not_block_a_second_link_that_is_live(live):
    upcoming = FakeStream(live_checks=[LiveCheck(live=False, status="upcoming")])
    on_x = FakeStream(live_checks=[good()])
    harness = with_sources(
        Harness(30, stop_after=3),
        FakeFrameSource([upcoming]),
        FakeFrameSource([on_x], kind="x"),
        streams=(REF, X_REF),
    )

    harness.run()

    row = harness.row()
    assert (row.stream_kind, row.state) == ("x", "watching")
    assert REF.url not in row.progress["extra"]["svc"].get("dead", [])
    assert upcoming.closed is True  # the upcoming link was probed and let go


# --- Refusal and the site breaker -------------------------------------------------------------


def test_a_refusal_ends_stream_refused_with_one_notice_and_no_retry(live):
    source = refused_source()
    harness = with_sources(Harness(-60), source)

    result = harness.run()

    assert result.outcome == "stream_refused"
    assert [n.kind for n in harness.sent] == ["no_result"]
    assert "youtube" in harness.sent[0].detail and "HTTP 403" in harness.sent[0].detail
    breaker = LiftoffSiteBreaker.objects.get(site="youtube")
    assert breaker.until == harness.now + timedelta(hours=6)
    assert len(source.opened) == 1  # no retry in this watch
    row = harness.row()
    assert row.notified_at is None  # the breaker notice covers this row
    assert row.notify_error == "covered by the site breaker notice"


def test_the_row_of_a_refused_watch_keeps_the_full_refusal_line(live):
    stderr = "ERROR: [youtube] abc123XYZ_0: Sign in to confirm you're not a bot. Use --cookies"
    source = FakeFrameSource([classify_error(stderr, "youtube")], kind="youtube")
    harness = with_sources(Harness(-60), source)

    assert harness.run().outcome == "stream_refused"

    line = "ERROR: [youtube] <id>: Sign in to confirm you're not a bot. Use --cookies"
    row = harness.row()
    assert svc_of(row)["refused"] == {"site": "youtube", "reason": line}
    assert LiftoffSiteBreaker.objects.get(site="youtube").reason == line
    assert line in harness.sent[0].detail


def test_one_no_result_per_site_per_breaker_period(live):
    source = refused_source()
    first = with_sources(Harness(-60), source)
    first.run()
    second = with_sources(Harness(-59), source)
    second.spec_over = lambda spec, now: replace(spec, key="launch-2")

    assert second.run().outcome == "stream_refused"
    assert len(source.opened) == 1  # the second launch never touched the site
    assert [n.kind for n in first.sent + second.sent] == ["no_result"]

    # After the period the module may read the site again, and a new refusal notifies again.
    third = with_sources(Harness(-60), source)
    third.now = third.now + timedelta(hours=7)
    third.spec_over = lambda spec, now: replace(
        spec,
        key="launch-3",
        net=now + timedelta(minutes=1),
        window_start=now,
        window_end=now + timedelta(hours=1),
    )
    assert third.run().outcome == "stream_refused"
    assert len(source.opened) == 2
    assert [n.kind for n in third.sent] == ["no_result"]


def test_after_a_refusal_the_watch_goes_to_a_stream_on_another_site(live):
    youtube = refused_source()
    on_x = FakeStream(live_checks=[good()])
    harness = with_sources(
        Harness(-60, stop_after=3),
        youtube,
        FakeFrameSource([on_x], kind="x"),
        streams=(REF, X_REF),
    )

    harness.run()

    assert harness.row().stream_kind == "x"
    assert [n.kind for n in harness.sent] == ["no_result"]  # staff hear about the refusal at once
    assert len(youtube.opened) == 1


# --- The lease ----------------------------------------------------------------------------------


def test_two_processes_cannot_both_take_an_expired_lease(live):
    first_run = Harness(-60, stop_after=3)
    first_run.run()
    later = first_run.now + timedelta(minutes=10)  # the lease has run out
    first = LiftoffDetection.objects.get()
    second = LiftoffDetection.objects.get()  # both read the same expired lease
    assert first.lease_until < later
    assert take_lease(first, later) is True
    assert take_lease(second, later) is False
    assert LiftoffDetection.objects.get().lease_until == first.lease_until


def test_a_crashed_watch_leaves_a_lease_that_runs_out_and_the_next_watch_resumes_the_row(live):
    Harness(-60, stop_after=3).run()
    assert LiftoffDetection.objects.get().state == "watching"

    resumed = Harness(600, rows=looks((601, True), (602, True)))  # 10 minutes later
    resumed.run()

    assert LiftoffDetection.objects.get().attempt == 1


# --- The notice claim ---------------------------------------------------------------------------


def test_a_notifier_failure_sets_notify_error_and_keeps_the_claim(live):
    harness = Harness(-60, rows=LIFTOFF_ROWS)

    def fail(_):
        raise RuntimeError("webhook down")

    harness.deps.notifier = fail
    assert harness.run().outcome == "liftoff"
    row = harness.row()
    assert "webhook down" in row.notify_error
    assert row.notify_claimed_at is not None and row.notified_at is None

    # A second pass sends nothing; a person runs retry_notification.
    again = Harness(-60, rows=LIFTOFF_ROWS)
    assert again.run().outcome == "liftoff"
    assert again.sent == [] and LiftoffDetection.objects.count() == 1
    harness.deps.notifier = harness.sent.append
    assert retry_notification(row.pk, harness.deps) is True
    assert [n.kind for n in harness.sent] == ["liftoff"]
    assert harness.row().notified_at is not None


def test_a_launch_whose_window_closed_gets_a_new_attempt_with_its_own_notice(live):
    LiftoffDetection.objects.create(
        launch_key="launch-1",
        attempt=1,
        state="done",
        outcome="window_closed",
        started_at=NET - timedelta(days=1),
        ended_at=NET - timedelta(days=1),
    )
    harness = Harness(-60, rows=LIFTOFF_ROWS)

    assert harness.run().outcome == "liftoff"

    rows = list(LiftoffDetection.objects.order_by("attempt"))
    assert [(r.attempt, r.outcome) for r in rows] == [(1, "window_closed"), (2, "liftoff")]
    assert [n.kind for n in harness.sent] == ["liftoff"]


# --- NOTIFY off: the live check only -----------------------------------------------------------


def test_notify_off_runs_the_live_check_and_writes_no_row_and_reads_no_frame(live):
    live(NOTIFY="off")
    harness = Harness(-60, rows=LIFTOFF_ROWS, live_checks=[LIVE])

    result = harness.run()

    assert harness.stream.live_check_calls >= 1  # the check ran: it is not a plain refusal
    assert result.outcome is None  # a live stream is no result; the watch does not go on
    assert harness.instances == []  # no witness started
    assert LiftoffDetection.objects.count() == 0
    assert harness.sent == []


def test_notify_off_still_ends_a_stream_that_is_not_live_with_not_live_and_no_row(live):
    live(NOTIFY="off")
    harness = Harness(-60, live_checks=[LiveCheck(live=False, status="replay")])

    result = harness.run()

    assert harness.stream.live_check_calls >= 1
    assert result.outcome == "not_live"
    assert LiftoffDetection.objects.count() == 0
    assert harness.sent == []


# --- The switches in the middle of a watch ------------------------------------------------------


def run_until(harness: Harness, after_sleeps: int, change) -> None:
    """Call ``change`` once, after the given number of sleeps (the watch is then running)."""
    done = []

    def on_sleep(h):
        if h.sleeps >= after_sleeps and not done:
            done.append(True)
            change()

    harness.on_sleep = on_sleep


def test_the_global_switch_going_off_in_the_middle_of_a_watch_ends_it_disabled(live):
    harness = Harness(-60)
    run_until(harness, 3, lambda: LiftoffAdminSettings.objects.filter(pk=1).update(enabled=False))

    assert harness.run().outcome == "disabled"
    assert harness.row().outcome == "disabled"
    assert harness.sent == []


def test_the_spec_flag_going_off_in_the_middle_of_a_watch_ends_it_disabled(live):
    harness = Harness(-60)
    harness.spec_over = lambda spec, now: replace(spec, enabled=now < sec(-50))

    assert harness.run().outcome == "disabled"
    assert harness.row().outcome == "disabled"


def test_a_launch_switch_in_the_middle_of_a_watch_ends_it_and_switching_on_allows_a_new_attempt(
    live,
):
    first = Harness(-60)
    run_until(first, 3, lambda: disable_launch("launch-1", "test", "me"))
    assert first.run().outcome == "disabled"

    enable_launch("launch-1")
    second = Harness(-60, rows=LIFTOFF_ROWS)  # a new attempt starts at once: no 15-minute gap
    assert second.run().outcome == "liftoff"

    rows = list(LiftoffDetection.objects.order_by("attempt"))
    assert [(r.attempt, r.outcome) for r in rows] == [(1, "disabled"), (2, "liftoff")]
    assert [n.kind for n in second.sent] == ["liftoff"]


# --- A restart and a repeat call send nothing again ------------------------------------------


def test_a_second_watch_of_a_finished_liftoff_and_a_repeat_call_send_nothing_more(live):
    first = Harness(-60, rows=LIFTOFF_ROWS)
    assert first.run().outcome == "liftoff"
    row = first.row()
    assert [n.kind for n in first.sent] == ["liftoff"]

    assert finish_and_notify(row, first.deps) is False  # a repeat call
    second = Harness(-60, rows=LIFTOFF_ROWS)
    result = second.run()  # a restart of the same launch

    assert result.outcome == "liftoff" and result.steps == 0
    assert second.sent == [] and second.instances == []
    assert [n.kind for n in first.sent] == ["liftoff"]
    assert LiftoffDetection.objects.count() == 1


def test_a_crash_between_claim_and_send_leaves_the_claim_and_sends_nothing(live):
    first = Harness(-60, rows=LIFTOFF_ROWS)
    first.run()
    row = first.row()
    # Simulate the crash: the claim exists, the send never happened.
    LiftoffDetection.objects.filter(pk=row.pk).update(notified_at=None, notify_error="")
    first.sent.clear()

    assert finish_and_notify(row, first.deps) is False
    second = Harness(-60, rows=LIFTOFF_ROWS)
    assert second.run().outcome == "liftoff"

    assert first.sent == [] and second.sent == []
    stuck = LiftoffDetection.objects.get()
    assert stuck.notify_claimed_at is not None and stuck.notified_at is None


def test_a_restart_sends_the_notice_that_the_first_run_died_before_claiming(live):
    first = Harness(-60, rows=LIFTOFF_ROWS)
    first.run()
    row = first.row()
    # Simulate a death between the row and the notice: no claim, nothing sent.
    LiftoffDetection.objects.filter(pk=row.pk).update(
        notify_claimed_at=None, notified_at=None, notify_error=""
    )

    second = Harness(-60, rows=LIFTOFF_ROWS)
    result = second.run()

    assert result.outcome == "liftoff" and result.steps == 0
    assert [n.kind for n in second.sent] == ["liftoff"]  # sent once, by the restart
    assert LiftoffDetection.objects.count() == 1
    assert finish_and_notify(row, second.deps) is False


def test_a_row_that_ended_inside_the_new_attempt_gap_is_not_started_again(live):
    LiftoffDetection.objects.create(
        launch_key="launch-1",
        attempt=1,
        state="done",
        outcome="window_closed",
        started_at=NET - timedelta(hours=1),
        ended_at=NET - timedelta(minutes=5),  # NET is 5 minutes later: inside the 15-minute gap
    )
    harness = Harness(-60, rows=LIFTOFF_ROWS)

    result = harness.run()

    assert (result.outcome, result.steps) == ("window_closed", 0)
    assert LiftoffDetection.objects.count() == 1
    assert harness.instances == [] and harness.sent == []
