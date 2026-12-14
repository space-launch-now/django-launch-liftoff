"""The watch start rule of the modes engine in ``due_watches`` (build plan U24, D22, D23).

No model call and no network call.
"""

import logging
from datetime import timedelta

import pytest

from launch_liftoff import services
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.models import LiftoffDetection
from launch_liftoff.services import disable_launch, due_watches
from launch_liftoff.types import StreamRef
from tests.scenario import NET, Rig, timeline

pytestmark = pytest.mark.django_db

YT = StreamRef(kind="youtube", url="https://example.invalid/yt")
GO = "Go for Launch"


def spec(**over):
    return Rig(timeline()).spec(**{"streams": (YT,), **over})


def before_net(seconds):
    return NET - timedelta(seconds=seconds)


def row(attempt=1, **over):
    fields = {
        "launch_key": "launch-1",
        "attempt": attempt,
        "state": "done",
        "started_at": NET - timedelta(hours=2),
        "ended_at": NET - timedelta(hours=1),
    }
    fields.update(over)
    return LiftoffDetection.objects.create(**fields)


@pytest.fixture(autouse=True)
def clean_log_memory():
    services._NO_STATUS_LOGGED.clear()
    yield
    services._NO_STATUS_LOGGED.clear()


@pytest.mark.parametrize(
    ("status", "seconds_before", "due"),
    [
        (GO, 299, True),  # 4:59
        (GO, 301, False),  # 5:01
        (GO, 300, False),  # "less than 5 minutes"
        (GO, 1800, False),  # the old 30-minute lead no longer starts a watch
        (GO, 0, True),
        (GO, -120, True),  # after the NET, inside the window
        ("Go", 299, True),  # the abbreviation Launch Library also uses
        ("Hold", 60, False),
        ("On Hold", 60, False),
        ("TBD", 60, False),
        ("TBC", 60, False),
        ("In Flight", 60, False),
        ("Something else", 60, False),
        (None, 60, False),
    ],
)
def test_the_start_rule_over_status_and_net_distance(liftoff_settings, status, seconds_before, due):
    s = spec(status=status)
    assert due_watches([s], before_net(seconds_before)) == ([s] if due else [])


def test_the_limit_after_the_window_stays(liftoff_settings):
    s = spec(status=GO)
    assert due_watches([s], s.window_end + timedelta(minutes=30)) == [s]
    assert due_watches([s], s.window_end + timedelta(minutes=31)) == []


def test_the_lead_comes_from_the_engine_params(liftoff_settings):
    s = spec(status=GO)
    params = EngineParams(watch_start_before_s=120.0)
    assert due_watches([s], before_net(119), params=params) == [s]
    assert due_watches([s], before_net(121), params=params) == []


def test_an_engine_argument_is_gone(liftoff_settings):
    with pytest.raises(TypeError):
        due_watches([spec(status=GO)], NET, engine="modes")


def test_a_net_moved_row_allows_a_new_watch_for_a_net_3_minutes_later(liftoff_settings):
    row(outcome="net_moved", ended_at=NET - timedelta(minutes=1))
    moved = spec(status=GO, net=NET + timedelta(minutes=3))
    now = moved.net - timedelta(minutes=2)
    assert due_watches([moved], now) == [moved]


def test_a_net_moved_row_still_needs_go_and_the_5_minute_lead(liftoff_settings):
    row(outcome="net_moved", ended_at=NET - timedelta(minutes=1))
    later = NET + timedelta(minutes=3)
    assert due_watches([spec(status="Hold", net=later)], later) == []
    assert due_watches([spec(status=GO, net=later)], later - timedelta(minutes=6)) == []


@pytest.mark.parametrize(
    "outcome",
    [
        "scrub",
        "window_closed",
        "stream_refused",
        "not_live",
        "vision_failed",
        "budget",
        "timeout",
    ],
)
# ``stream_ended`` has its own rule: tests/test_attempts_lost_stream.py.
def test_other_outcomes_keep_the_15_minute_gap(liftoff_settings, outcome):
    s = spec(status=GO)
    row(outcome=outcome, ended_at=NET - timedelta(minutes=14))
    now = before_net(60)
    assert due_watches([s], now) == []
    LiftoffDetection.objects.update(ended_at=NET - timedelta(minutes=15))
    assert due_watches([s], now) == [s]


def test_liftoff_and_a_live_lease_still_block(liftoff_settings):
    s = spec(status=GO)
    row(outcome="liftoff")
    assert due_watches([s], before_net(60)) == []
    LiftoffDetection.objects.all().delete()
    now = before_net(60)
    row(state="watching", ended_at=None, lease_until=now + timedelta(minutes=2))
    assert due_watches([s], now) == []


def test_a_row_that_ended_disabled_or_host_closed_allows_a_new_watch(liftoff_settings):
    s = spec(status=GO)
    row(outcome="disabled", ended_at=NET - timedelta(minutes=1))
    assert due_watches([s], before_net(60)) == [s]


def test_a_spec_with_no_status_is_logged_once_an_hour(liftoff_settings, caplog):
    s = spec(status=None, window_end=NET + timedelta(hours=3))
    now = before_net(600)
    with caplog.at_level(logging.WARNING, logger="launch_liftoff.services"):
        due_watches([s], now)
        due_watches([s], now + timedelta(minutes=1))
        due_watches([s], now + timedelta(minutes=59))
        assert len(caplog.records) == 1
        assert "launch-1" in caplog.records[0].getMessage()
        due_watches([s], now + timedelta(minutes=61))
        assert len(caplog.records) == 2


def test_no_log_for_a_status_or_for_a_spec_that_is_not_open(liftoff_settings, caplog):
    with caplog.at_level(logging.DEBUG, logger="launch_liftoff.services"):
        due_watches([spec(status=GO)], before_net(60))
        due_watches([spec(status=None, open=False)], before_net(60))
    assert caplog.records == []


def test_due_watches_writes_no_row(liftoff_settings):
    due_watches([spec(status=GO)], before_net(60))
    assert LiftoffDetection.objects.count() == 0


# --- The rules of ``due_watches`` that do not depend on the status (moved from the first engine) --


def test_not_due_when_the_module_is_off(liftoff_settings):
    liftoff_settings(ENABLED=False)
    assert due_watches([spec(status=GO)], before_net(60)) == []


@pytest.mark.parametrize(
    "over",
    [{"open": False}, {"enabled": False}, {"streams": ()}, {"streams": (StreamRef("x", "u"),)}],
)
def test_not_due_for_a_closed_disabled_or_streamless_spec(liftoff_settings, over):
    if over.get("streams") and over["streams"][0].kind == "x":
        liftoff_settings(SITES=["youtube"])  # a site not in SITES is never read
    assert due_watches([spec(status=GO, **over)], before_net(60)) == []


def test_not_due_for_a_launch_switched_off(liftoff_settings):
    disable_launch("launch-1", "no", "me")
    assert due_watches([spec(status=GO)], before_net(60)) == []


def test_an_old_lease_does_not_block(liftoff_settings):
    s = spec(status=GO)
    now = before_net(60)
    row(state="watching", ended_at=None, lease_until=now + timedelta(minutes=2))
    assert due_watches([s], now) == []
    assert due_watches([s], now + timedelta(minutes=3)) == [s]  # the watch resumes


def test_a_liftoff_row_blocks_every_later_attempt(liftoff_settings):
    row(outcome="liftoff")
    row(attempt=2, outcome="scrub", ended_at=NET - timedelta(days=2))
    assert due_watches([spec(status=GO)], before_net(60)) == []


def test_a_launch_that_is_due_stays_due_for_a_scrubbed_day_later_attempt(liftoff_settings):
    row(outcome="window_closed", started_at=NET, ended_at=NET + timedelta(hours=1))
    later = spec(
        status=GO,
        net=NET + timedelta(days=1),
        window_start=NET + timedelta(days=1),
        window_end=NET + timedelta(days=1, hours=1),
    )
    assert due_watches([later], later.net - timedelta(minutes=4)) == [later]


def test_a_tick_ends_a_stale_row_of_a_launch_not_offered_and_keeps_a_fresh_row(liftoff_settings):
    now = NET
    stale = row(
        launch_key="gone",
        state="watching",
        started_at=now - timedelta(hours=9),
        lease_until=None,
        ended_at=None,
    )
    fresh = row(
        launch_key="gone-too",
        state="watching",
        started_at=now - timedelta(hours=1),
        lease_until=None,
        ended_at=None,
    )

    due_watches([spec()], now)

    stale.refresh_from_db()
    fresh.refresh_from_db()
    assert (stale.state, stale.outcome) == ("done", "host_closed")
    assert fresh.state == "watching"
