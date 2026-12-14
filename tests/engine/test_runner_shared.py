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
from launch_liftoff.models import LiftoffDetection, LiftoffSiteBreaker
from launch_liftoff.services import retry_notification
from launch_liftoff.testing import FakeFrameSource, FakeStream, stub_frame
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
    assert harness.stream.frames_calls == []


def test_not_live_tries_the_next_stream_in_the_list(live):
    replay = FakeFrameSource([FakeStream(live_checks=[LiveCheck(live=False, status="replay")])])
    on_x = FakeStream(live_checks=[good()], frames_script=[[stub_frame(sec(-60), "pad")]])
    x_source = FakeFrameSource([on_x], kind="x")
    harness = with_sources(Harness(-60, stop_after=3), replay, x_source, streams=(REF, X_REF))

    harness.run()

    row = harness.row()
    assert (row.stream_kind, row.state) == ("x", "watching")
    assert len(x_source.opened) == 1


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
    on_x = FakeStream(live_checks=[good()], frames_script=[[stub_frame(sec(-60), "pad")]])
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

    # A person runs retry_notification; the claim then sends the one notice.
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


def test_a_live_check_that_finds_the_stream_live_costs_no_row_in_notify_off(live):
    live(NOTIFY="off")
    harness = Harness(-60, live_checks=[LIVE], stop_after=2)

    harness.run()

    assert LiftoffDetection.objects.count() == 0
    assert harness.sent == []
