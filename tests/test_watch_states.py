"""Watch steps that end or wait for a reason other than a rocket: live check, refusals,
switches, limits, leases and the NOTIFY modes."""

from datetime import timedelta

import pytest

from launch_liftoff import conf
from launch_liftoff.errors import StreamRefused, VisionError
from launch_liftoff.models import LiftoffDetection, LiftoffSiteBreaker
from launch_liftoff.services import (
    disable_launch,
    due_watches,
    enable_launch,
    retry_notification,
    watch_launch,
    watch_step,
)
from launch_liftoff.testing import (
    FakeFrameSource,
    FakeStream,
    RecordedVision,
    stub_frame,
    tiles_reply,
)
from launch_liftoff.types import Deps, LiveCheck, StreamRef, TileReading
from tests.scenario import NET, Rig, timeline

pytestmark = pytest.mark.django_db

YT = StreamRef(kind="youtube", url="https://example.invalid/yt")
X = StreamRef(kind="x", url="https://example.invalid/x")
EARLY = NET - timedelta(minutes=20)  # far mode: one frame a step


def good(**over) -> LiveCheck:
    fields = {
        "live": True,
        "status": "live",
        "started_at": NET - timedelta(hours=1),
        "newest_frame_age_s": 1.0,
    }
    fields.update(over)
    return LiveCheck(**fields)


def deps_for(*sources, replies=(), notifier=None, now=EARLY):
    sent = []
    clock = {"now": now}
    deps = Deps(
        frame_sources=list(sources),
        vision=RecordedVision(list(replies)),
        clock=lambda: clock["now"],
        notifier=notifier or sent.append,
    )
    return deps, sent, clock


def step(spec, deps, now):
    return watch_step(spec, deps, now, sleep=deps.state.get("test_sleep", lambda s: None))


def one_pad_frame(now):
    return [stub_frame(now, "pad")]


def pad_reply(now):
    return tiles_reply([TileReading(taken_at=now, state="pad")])


# --- Not live -------------------------------------------------------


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
def test_a_stream_that_is_not_live_is_refused(liftoff_settings, check, outcome, kinds):
    source = FakeFrameSource([FakeStream(live_checks=[check])])
    deps, sent, _ = deps_for(source)
    result = step(Rig(timeline()).spec(streams=(YT,)), deps, EARLY)

    assert (result.done, result.outcome) == (True, outcome)
    assert LiftoffDetection.objects.get().outcome == outcome
    assert [n.kind for n in sent] == kinds
    assert deps.vision.calls == []  # no model call on a stream that is not live
    assert source._streams[0].frames_calls == []


def test_an_upcoming_stream_waits_and_rechecks_every_60_seconds_until_net(liftoff_settings):
    upcoming = LiveCheck(live=False, status="upcoming", started_at=NET)
    stream = FakeStream(live_checks=[upcoming])
    deps, sent, _ = deps_for(FakeFrameSource([stream]))
    spec = Rig(timeline()).spec(streams=(YT,))

    first = step(spec, deps, EARLY)
    assert (first.done, first.outcome, first.next_in_s) == (False, None, 60.0)
    row = LiftoffDetection.objects.get()
    assert row.state == "watching" and row.lease_until > EARLY
    assert step(spec, deps, EARLY + timedelta(seconds=60)).done is False
    # At NET the stream is still not live: that is not a webcast of this launch.
    late = step(spec, deps, NET)
    assert (late.done, late.outcome) == (True, "not_live")
    assert sent == []


def test_not_live_tries_the_next_stream_in_the_list(liftoff_settings):
    replay = FakeFrameSource([FakeStream(live_checks=[LiveCheck(live=False, status="replay")])])
    live_stream = FakeStream(live_checks=[good()], frames_script=[one_pad_frame(EARLY)])
    x_source = FakeFrameSource([live_stream], kind="x")
    deps, _, _ = deps_for(replay, x_source, replies=[pad_reply(EARLY)])
    result = step(Rig(timeline()).spec(streams=(YT, X)), deps, EARLY)

    assert result.done is False
    row = LiftoffDetection.objects.get()
    assert (row.stream_kind, row.state) == ("x", "watching")
    assert len(x_source.opened) == 1


def test_a_file_source_is_not_live_unless_it_simulates_it(liftoff_settings):
    rig = Rig(timeline(), simulate_live=False)
    result = step(rig.spec(), rig.deps, rig.now)
    assert (result.done, result.outcome) == (True, "not_live")
    assert rig.vision.calls == []


# --- Refusal and the site breaker -----------------------------------


def refused_source(kind="youtube"):
    return FakeFrameSource([StreamRefused("blocked", site=kind, reason="HTTP 403")], kind=kind)


def test_a_refusal_ends_stream_refused_with_one_notice_and_no_retry(liftoff_settings):
    source = refused_source()
    deps, sent, _ = deps_for(source)
    spec = Rig(timeline()).spec(streams=(YT,))

    result = step(spec, deps, EARLY)
    assert (result.done, result.outcome) == (True, "stream_refused")
    assert [n.kind for n in sent] == ["no_result"]
    assert "youtube" in sent[0].detail and "HTTP 403" in sent[0].detail
    breaker = LiftoffSiteBreaker.objects.get(site="youtube")
    assert breaker.until == EARLY + timedelta(hours=6)
    assert len(source.opened) == 1  # no retry in this watch
    row = LiftoffDetection.objects.get()
    assert row.notified_at is None  # the breaker notice covers this row
    assert row.notify_error == "covered by the site breaker notice"


def test_one_no_result_per_site_per_breaker_period(liftoff_settings):
    source = refused_source()
    deps, sent, _ = deps_for(source)
    rig = Rig(timeline())
    step(rig.spec(key="a", streams=(YT,)), deps, EARLY)
    second = step(rig.spec(key="b", streams=(YT,)), deps, EARLY + timedelta(minutes=1))

    assert second.outcome == "stream_refused"
    assert len(source.opened) == 1  # the second launch never touched the site
    assert [n.kind for n in sent] == ["no_result"]
    # After the period the module may read the site again, and a new refusal notifies again.
    again = step(rig.spec(key="c", streams=(YT,)), deps, EARLY + timedelta(hours=7))
    assert again.outcome == "stream_refused"
    assert len(source.opened) == 2
    assert [n.kind for n in sent] == ["no_result", "no_result"]


def test_after_a_refusal_the_watch_goes_to_a_stream_on_another_site(liftoff_settings):
    yt = refused_source()
    x_stream = FakeStream(live_checks=[good()], frames_script=[one_pad_frame(EARLY)])
    x_source = FakeFrameSource([x_stream], kind="x")
    deps, sent, _ = deps_for(yt, x_source, replies=[pad_reply(EARLY)])

    result = step(Rig(timeline()).spec(streams=(YT, X)), deps, EARLY)
    assert result.done is False
    assert LiftoffDetection.objects.get().stream_kind == "x"
    assert [n.kind for n in sent] == ["no_result"]  # staff hear about the refusal at once
    assert len(yt.opened) == 1


def test_there_is_no_setting_for_a_way_around_a_refusal():
    banned = ("cookie", "proxy", "login", "password", "header", "agent", "captcha", "account")
    assert not [k for k in conf.DEFAULTS if any(b in k.lower() for b in banned)]


# --- Switches -------------------------------------------------------


def test_the_global_switch_ends_a_watch_in_progress_with_disabled(liftoff_settings):
    rig = Rig(timeline())
    assert step(rig.spec(), rig.deps, rig.now).done is False
    liftoff_settings(ENABLED=False)
    result = step(rig.spec(), rig.deps, rig.now + timedelta(seconds=15))
    assert (result.done, result.outcome) == (True, "disabled")
    assert LiftoffDetection.objects.get().outcome == "disabled"
    assert rig.sent == []


def test_a_launch_switch_and_the_spec_flag_both_end_a_watch(liftoff_settings):
    rig = Rig(timeline())
    assert step(rig.spec(), rig.deps, rig.now).done is False
    disable_launch("launch-1", "test", "me")
    assert step(rig.spec(), rig.deps, rig.now + timedelta(seconds=15)).outcome == "disabled"
    # Re-enabled: a new attempt may start at once (the first never ran to a result).
    enable_launch("launch-1")
    again = step(rig.spec(), rig.deps, rig.now + timedelta(seconds=30))
    assert again.done is False
    assert LiftoffDetection.objects.order_by("attempt").last().attempt == 2
    # The host's own flag.
    assert (
        step(rig.spec(enabled=False), rig.deps, rig.now + timedelta(seconds=45)).outcome
        == "disabled"
    )


def test_nothing_is_created_for_a_launch_that_is_switched_off(liftoff_settings):
    disable_launch("launch-1")
    rig = Rig(timeline())
    result = step(rig.spec(), rig.deps, rig.now)
    assert (result.done, result.outcome) == (True, "disabled")
    assert LiftoffDetection.objects.count() == 0


def test_host_closed_and_a_vanished_launch(liftoff_settings):
    rig = Rig(timeline())
    assert step(rig.spec(), rig.deps, rig.now).done is False
    closed = step(rig.spec(open=False), rig.deps, rig.now + timedelta(seconds=15))
    assert (closed.outcome, rig.sent) == ("host_closed", [])

    rig2 = Rig(timeline())
    calls = iter([rig2.spec(key="gone"), None])
    result = watch_launch(lambda: next(calls), rig2.deps, clock=rig2.clock, sleep=rig2.sleep)
    assert result.outcome == "host_closed"
    assert LiftoffDetection.objects.get(launch_key="gone").outcome == "host_closed"


# --- Limits ---------------------------------------------------------


def test_the_cost_cap_ends_the_row_with_budget_and_one_notice(liftoff_settings):
    from decimal import Decimal

    liftoff_settings(MAX_COST_USD=Decimal("0.0005"))  # about three fast sheet calls
    rig = Rig(timeline())
    result = rig.watch()
    assert result.outcome == "budget"
    row = LiftoffDetection.objects.get()
    assert row.cost_usd >= Decimal("0.0005")
    assert rig.kinds == ["no_result"]
    assert "MAX_COST_USD" in rig.sent[0].detail


def test_max_watch_hours_ends_the_row_with_timeout(liftoff_settings):
    liftoff_settings(MAX_WATCH_H=2)
    rig = Rig(timeline())
    assert step(rig.spec(), rig.deps, rig.now).done is False
    result = step(rig.spec(), rig.deps, rig.now + timedelta(hours=2, seconds=1))
    assert (result.done, result.outcome) == (True, "timeout")
    assert rig.kinds == ["no_result"]


def test_ten_vision_errors_in_a_row_end_vision_failed(liftoff_settings):
    clock = {"now": EARLY}
    frames = [[stub_frame(EARLY + timedelta(seconds=60 * i), "pad")] for i in range(12)]
    stream = FakeStream(live_checks=[good()], frames_script=frames)
    deps = Deps(
        frame_sources=[FakeFrameSource([stream])],
        vision=RecordedVision([VisionError("overloaded")] * 12),
        clock=lambda: clock["now"],
        notifier=(sent := []).append,
    )
    spec = Rig(timeline()).spec(streams=(YT,))
    outcomes = []
    for i in range(10):
        clock["now"] = EARLY + timedelta(seconds=60 * i)
        outcomes.append(step(spec, deps, clock["now"]))
    assert [r.done for r in outcomes] == [False] * 9 + [True]
    assert outcomes[-1].outcome == "vision_failed"
    assert [n.kind for n in sent] == ["no_result"]


def test_net_moved_later_by_more_than_the_long_delay_ends_net_moved(liftoff_settings):
    rig = Rig(timeline())
    assert step(rig.spec(), rig.deps, rig.now).done is False
    moved = rig.spec(net=NET + timedelta(hours=4), window_end=NET + timedelta(hours=5))
    result = step(moved, rig.deps, rig.now + timedelta(seconds=15))
    assert (result.done, result.outcome) == (True, "net_moved")
    assert rig.sent == []
    # A small slip within the same day: the watch goes on.
    rig2 = Rig(timeline())
    assert step(rig2.spec(key="other"), rig2.deps, rig2.now).done is False
    slipped = rig2.spec(
        key="other", net=NET + timedelta(hours=1), window_end=NET + timedelta(hours=2)
    )
    assert step(slipped, rig2.deps, rig2.now + timedelta(seconds=15)).done is False


# --- Leases ---------------------------------------------------------


def test_a_live_lease_blocks_a_second_watch(liftoff_settings):
    rig = Rig(timeline())
    assert step(rig.spec(), rig.deps, rig.now).done is False
    other = Deps(
        frame_sources=rig.deps.frame_sources, vision=rig.vision, clock=rig.clock, notifier=None
    )
    other.state["test_sleep"] = rig.sleep
    blocked = step(rig.spec(), other, rig.now + timedelta(seconds=15))
    assert (blocked.done, blocked.outcome, blocked.detail) == (False, None, "leased")
    ended = watch_launch(lambda: rig.spec(), other, clock=rig.clock, sleep=rig.sleep)
    assert (ended.outcome, ended.steps) == (None, 1)
    assert LiftoffDetection.objects.count() == 1
    # A crashed watch leaves a lease that runs out; the next watch resumes the same row.
    later = step(rig.spec(), other, rig.now + timedelta(minutes=10))
    assert later.detail != "leased"
    assert LiftoffDetection.objects.get().attempt == 1


def test_two_processes_cannot_both_take_an_expired_lease(liftoff_settings):
    from launch_liftoff.services import _take_lease

    rig = Rig(timeline())
    assert step(rig.spec(), rig.deps, rig.now).done is False
    later = rig.now + timedelta(minutes=10)  # the lease has run out
    first = LiftoffDetection.objects.get()
    second = LiftoffDetection.objects.get()  # both read the same expired lease
    assert first.lease_until < later
    assert _take_lease(first, later) is True
    assert _take_lease(second, later) is False
    assert LiftoffDetection.objects.get().lease_until == first.lease_until


def test_a_stopped_watch_leaves_the_row_watching(liftoff_settings):
    import threading

    rig = Rig(timeline())
    stop = threading.Event()
    stop.set()
    result = rig.watch(stop=stop)
    assert result.stopped is True and result.outcome is None
    stop.clear()
    first = step(rig.spec(), rig.deps, rig.now)
    stop.set()
    assert rig.watch(stop=stop).stopped is True
    assert first.done is False
    assert LiftoffDetection.objects.get().state == "watching"


# --- NOTIFY modes ---------------------------------------------------


def test_notify_log_writes_rows_and_never_calls_the_notifier(liftoff_settings):
    liftoff_settings(NOTIFY="log")
    rig = Rig(timeline())

    def boom(_):
        raise AssertionError("the notifier must not run in log mode")

    rig.deps.notifier = boom
    assert rig.watch().outcome == "liftoff"
    row = LiftoffDetection.objects.get()
    assert row.notify_error == "log_only"
    assert row.notify_claimed_at is not None and row.notified_at is None


def test_notify_off_does_the_live_check_and_writes_nothing(liftoff_settings):
    liftoff_settings(NOTIFY="off")
    rig = Rig(timeline())
    result = rig.watch()
    assert result.outcome is None and result.steps == 1
    assert LiftoffDetection.objects.count() == 0
    assert rig.vision.calls == [] and rig.sent == []


def test_notify_off_still_reports_a_stream_that_is_not_live(liftoff_settings):
    liftoff_settings(NOTIFY="off")
    rig = Rig(timeline(), simulate_live=False)
    result = step(rig.spec(), rig.deps, rig.now)
    assert (result.done, result.outcome) == (True, "not_live")
    assert LiftoffDetection.objects.count() == 0


def test_a_notifier_failure_sets_notify_error_and_keeps_the_claim(liftoff_settings):
    rig = Rig(timeline())

    def fail(_):
        raise RuntimeError("webhook down")

    rig.deps.notifier = fail
    assert rig.watch().outcome == "liftoff"
    row = LiftoffDetection.objects.get()
    assert "webhook down" in row.notify_error
    assert row.notify_claimed_at is not None and row.notified_at is None
    # A second pass sends nothing; a person runs retry_notification.
    assert rig.watch().outcome == "liftoff"
    rig.deps.notifier = rig.sent.append
    assert rig.sent == []
    assert retry_notification(row.pk, rig.deps) is True
    assert rig.kinds == ["liftoff"]
    assert LiftoffDetection.objects.get().notified_at is not None


# --- New attempts ---------------------------------------------------


def test_a_scrubbed_launch_gets_a_new_attempt_with_its_own_notice(liftoff_settings):
    LiftoffDetection.objects.create(
        launch_key="launch-1",
        attempt=1,
        state="done",
        outcome="scrub",
        started_at=NET - timedelta(days=1),
        ended_at=NET - timedelta(days=1),
    )
    rig = Rig(timeline())
    assert rig.watch().outcome == "liftoff"
    rows = list(LiftoffDetection.objects.order_by("attempt"))
    assert [(r.attempt, r.outcome) for r in rows] == [(1, "scrub"), (2, "liftoff")]
    assert rig.kinds == ["liftoff"]


def test_a_new_attempt_needs_net_15_minutes_after_the_last_row_ended(liftoff_settings):
    LiftoffDetection.objects.create(
        launch_key="launch-1",
        attempt=1,
        state="done",
        outcome="scrub",
        started_at=NET - timedelta(hours=1),
        ended_at=NET - timedelta(minutes=5),
    )
    rig = Rig(timeline())
    result = step(rig.spec(), rig.deps, rig.now)
    assert (result.done, result.outcome, result.detail) == (True, "scrub", "already done")
    assert LiftoffDetection.objects.count() == 1


def test_due_watches_returns_the_new_attempt_only_when_the_rule_allows_it(liftoff_settings):
    row = LiftoffDetection.objects.create(
        launch_key="launch-1",
        attempt=1,
        state="done",
        outcome="window_closed",
        started_at=NET,
        ended_at=NET + timedelta(hours=1),
    )
    spec = Rig(timeline()).spec(
        net=NET + timedelta(days=1),
        window_start=NET + timedelta(days=1),
        window_end=NET + timedelta(days=1, hours=1),
        streams=(YT,),
    )
    now = spec.net - timedelta(minutes=5)
    assert due_watches([spec], now) == [spec]
    sooner = Rig(timeline()).spec(net=row.ended_at + timedelta(minutes=10), streams=(YT,))
    assert due_watches([sooner], sooner.net) == []
