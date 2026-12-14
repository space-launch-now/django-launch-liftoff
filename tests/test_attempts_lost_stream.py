"""The attempt rule for a lost stream: a new attempt after a short wait, up to a cap.

No model call and no network call. Each test passes ``now`` to ``may_start_attempt``, so no test
reads the real clock.
"""

import logging
from datetime import timedelta

import pytest

from launch_liftoff import attempts, conf, services
from launch_liftoff.attempts import may_start_attempt
from launch_liftoff.models import LiftoffDetection
from launch_liftoff.services import due_watches
from launch_liftoff.timeutil import iso
from launch_liftoff.types import StreamRef
from tests.scenario import NET, Rig, timeline

pytestmark = pytest.mark.django_db

YT = StreamRef(kind="youtube", url="https://example.invalid/yt")
GO = "Go for Launch"
WAIT = timedelta(minutes=2)


def spec(**over):
    return Rig(timeline()).spec(**{"streams": (YT,), **over})


def row(attempt=1, outcome="stream_ended", ended_at=None, replay=False, net0=NET, **over):
    extra = {"svc": {"net0": iso(net0)}} if net0 is not None else {}
    if replay:
        extra["replay"] = True
    fields = {
        "launch_key": "launch-1",
        "attempt": attempt,
        "state": "done",
        "outcome": outcome,
        "started_at": NET - timedelta(hours=2),
        "ended_at": ended_at or NET - timedelta(hours=1),
        "progress": {"extra": extra},
    }
    fields.update(over)
    return LiftoffDetection.objects.create(**fields)


def latest():
    return LiftoffDetection.objects.order_by("-attempt").first()


@pytest.fixture(autouse=True)
def clean_state():
    attempts._CAP_LOGGED.clear()
    services._NO_STATUS_LOGGED.clear()
    yield
    attempts._CAP_LOGGED.clear()


def test_the_defaults():
    assert conf.host_only("STREAM_LOST_RETRY_AFTER") == WAIT
    assert conf.host_only("STREAM_LOST_MAX_ATTEMPTS") == 3
    assert "STREAM_LOST_RETRY_AFTER" not in conf.DEFAULTS  # no admin column


def test_a_host_dict_changes_the_two_numbers(settings):
    settings.LAUNCH_LIFTOFF = {"STREAM_LOST_RETRY_AFTER": timedelta(minutes=5)}
    assert conf.host_only("STREAM_LOST_RETRY_AFTER") == timedelta(minutes=5)
    assert conf.host_only("STREAM_LOST_MAX_ATTEMPTS") == 3
    with pytest.raises(KeyError):
        conf.host_only("NEW_ATTEMPT_GAP")


def test_lost_at_t_minus_5_gives_a_new_attempt_after_2_minutes_and_not_before():
    ended = NET - timedelta(minutes=5)
    row(ended_at=ended)
    s = spec()
    assert not may_start_attempt(s, latest(), ended + WAIT - timedelta(seconds=1))
    assert may_start_attempt(s, latest(), ended + WAIT)


def test_lost_after_net_gives_a_new_attempt_after_2_minutes():
    ended = NET + timedelta(minutes=10)
    row(ended_at=ended)
    s = spec()
    assert not may_start_attempt(s, latest(), ended + timedelta(seconds=119))
    assert may_start_attempt(s, latest(), ended + WAIT)


def test_a_far_net_keeps_the_old_gap_path():
    row(ended_at=NET - timedelta(minutes=20))
    assert may_start_attempt(spec(), latest(), NET - timedelta(minutes=19))  # 1 minute: gap path


def test_no_new_attempt_after_the_window_closes():
    s = spec()
    ended = s.window_end + conf.get("GRACE") - timedelta(minutes=5)
    row(ended_at=ended)
    assert not may_start_attempt(
        s, latest(), s.window_end + conf.get("GRACE") + timedelta(seconds=1)
    )
    assert may_start_attempt(s, latest(), s.window_end + conf.get("GRACE"))


def test_the_cap_of_3_refuses_the_4th_new_attempt():
    s = spec()
    ended = NET + timedelta(minutes=1)
    for n in (1, 2, 3):  # attempt 1 is the first watch; the next 3 are the new attempts
        row(attempt=n, ended_at=ended)
        assert may_start_attempt(s, latest(), ended + WAIT), n
    row(attempt=4, ended_at=ended)  # the 3rd new attempt ended: the 4th is refused
    assert not may_start_attempt(s, latest(), ended + WAIT)
    assert not may_start_attempt(s, latest(), ended + timedelta(minutes=30))


def test_the_cap_follows_the_setting(settings):
    settings.LAUNCH_LIFTOFF = {"STREAM_LOST_MAX_ATTEMPTS": 1}
    ended = NET + timedelta(minutes=1)
    row(attempt=1, ended_at=ended)
    assert may_start_attempt(spec(), latest(), ended + WAIT)
    row(attempt=2, ended_at=ended)
    assert not may_start_attempt(spec(), latest(), ended + WAIT)


def test_the_cap_logs_once_at_info(caplog):
    ended = NET + timedelta(minutes=1)
    for n in (1, 2, 3, 4):
        row(attempt=n, ended_at=ended)
    with caplog.at_level(logging.INFO, logger="launch_liftoff.attempts"):
        for _ in range(3):  # due_watches asks on each tick
            assert not may_start_attempt(spec(), latest(), ended + WAIT)
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(messages) == 1
    assert "launch-1" in messages[0]


def test_no_log_when_the_cap_is_not_the_reason(caplog):
    ended = NET + timedelta(minutes=1)
    for n in (1, 2, 3, 4):
        row(attempt=n, ended_at=ended)
    with caplog.at_level(logging.INFO, logger="launch_liftoff.attempts"):
        assert not may_start_attempt(spec(), latest(), ended + timedelta(seconds=30))  # too early
    assert not caplog.records


def test_another_outcome_breaks_the_run_and_resets_the_count():
    ended = NET + timedelta(minutes=1)
    row(attempt=1, ended_at=ended)
    row(attempt=2, ended_at=ended)
    row(attempt=3, outcome="net_moved", ended_at=ended)
    row(attempt=4, ended_at=ended)
    row(attempt=5, ended_at=ended)
    row(attempt=6, ended_at=ended)  # a run of 3 since the break: still under the cap
    assert may_start_attempt(spec(), latest(), ended + WAIT)
    row(attempt=7, ended_at=ended)  # a run of 4: refused
    assert not may_start_attempt(spec(), latest(), ended + WAIT)


def test_a_kept_replay_row_is_not_counted():
    ended = NET + timedelta(minutes=1)
    for n in (1, 2, 3):
        row(attempt=n, ended_at=ended)
    row(attempt=4, ended_at=ended, replay=True)  # would be the 4th: it is not counted
    assert may_start_attempt(spec(), LiftoffDetection.objects.get(attempt=3), ended + WAIT)


def test_a_kept_replay_row_does_not_break_the_run():
    # ``latest`` is passed by hand: ``latest_rows`` already drops replay rows, so a caller never
    # hands this rule a replay row; the count still has to skip it.
    ended = NET + timedelta(minutes=1)
    for n in (1, 2, 3, 4):
        row(attempt=n, ended_at=ended)  # a run of 4: over the cap
    row(attempt=5, outcome="net_moved", ended_at=ended, replay=True)  # newest, but a replay
    assert not may_start_attempt(spec(), LiftoffDetection.objects.get(attempt=4), ended + WAIT)


@pytest.mark.parametrize("outcome", ["stream_refused"])
def test_a_refusal_gets_no_new_attempt_from_this_rule(outcome):
    ended = NET - timedelta(minutes=5)
    row(outcome=outcome, ended_at=ended)
    assert not may_start_attempt(spec(), latest(), ended + WAIT)
    assert not may_start_attempt(spec(), latest(), ended + timedelta(minutes=10))


@pytest.mark.parametrize(
    "outcome",
    ["not_live", "timeout", "scrub", "window_closed", "vision_failed", "budget"],
)
def test_other_outcomes_keep_the_15_minute_gap(outcome):
    ended = NET - timedelta(minutes=14)
    row(outcome=outcome, ended_at=ended)
    assert not may_start_attempt(spec(), latest(), ended + WAIT)  # 2 minutes is not enough
    assert not may_start_attempt(spec(), latest(), NET + timedelta(minutes=5))
    LiftoffDetection.objects.update(ended_at=NET - timedelta(minutes=15))
    assert may_start_attempt(spec(), latest(), NET - timedelta(minutes=15))


def test_net_moved_disabled_host_closed_and_liftoff_are_unchanged():
    now = NET
    row(attempt=1, outcome="net_moved", ended_at=NET)
    assert may_start_attempt(spec(), latest(), now)
    row(attempt=2, outcome="disabled", ended_at=NET)
    assert may_start_attempt(spec(), latest(), now)
    row(attempt=3, outcome="host_closed", ended_at=NET)
    assert may_start_attempt(spec(), latest(), now)
    row(attempt=4, outcome="liftoff", ended_at=NET - timedelta(hours=3))
    assert not may_start_attempt(spec(), latest(), now)


def test_due_watches_starts_a_lost_stream_again_after_2_minutes(liftoff_settings):
    s = spec(status=GO)
    ended = NET - timedelta(minutes=5)
    row(ended_at=ended)
    for now, due in ((ended + timedelta(seconds=60), []), (ended + timedelta(seconds=150), [s])):
        assert due_watches([s], now) == due


def test_a_host_closed_row_breaks_the_run():
    ended = NET + timedelta(minutes=1)
    for n in (1, 2, 3):
        row(attempt=n, ended_at=ended)
    row(attempt=4, outcome="host_closed", ended_at=ended)
    row(attempt=5, ended_at=ended)
    assert may_start_attempt(spec(), latest(), ended + WAIT)  # a run of 1, not 4


def test_a_net_far_after_the_end_starts_at_once_through_the_old_gap_path():
    ended = NET - timedelta(hours=1)
    row(ended_at=ended)
    assert may_start_attempt(spec(), latest(), ended + timedelta(seconds=1))  # NET is 60 min away
    row(attempt=2, ended_at=ended)
    row(attempt=3, ended_at=ended)
    row(attempt=4, ended_at=ended)  # over the cap, yet the old path still starts it
    assert may_start_attempt(spec(), latest(), ended + timedelta(seconds=1))


def test_a_net_between_the_wait_and_the_gap_waits_2_minutes():
    ended = NET - timedelta(minutes=10)  # NET is 10 minutes after the end: under the 15 minutes
    row(ended_at=ended)
    assert not may_start_attempt(spec(), latest(), ended + timedelta(seconds=119))
    assert may_start_attempt(spec(), latest(), ended + WAIT)


def test_the_count_is_for_this_net_only():
    # Two lost rows on the old NET, then the NET moves a day with no ``net_moved`` row.
    old = NET - timedelta(days=1)
    ended = NET + timedelta(minutes=1)
    row(attempt=1, ended_at=ended, net0=old)
    row(attempt=2, ended_at=ended, net0=old)
    row(attempt=3, ended_at=ended)
    row(attempt=4, ended_at=ended)
    assert may_start_attempt(spec(), latest(), ended + WAIT)  # a run of 2 on this NET
    row(attempt=5, ended_at=ended)
    row(attempt=6, ended_at=ended)  # a run of 4 on this NET
    assert not may_start_attempt(spec(), latest(), ended + WAIT)


def test_a_small_net_move_still_counts():
    ended = NET + timedelta(minutes=1)
    for n in (1, 2, 3, 4):
        row(attempt=n, ended_at=ended, net0=NET - timedelta(minutes=30))
    assert not may_start_attempt(spec(), latest(), ended + WAIT)


def test_a_row_with_no_stored_net_ends_the_run():
    ended = NET + timedelta(minutes=1)
    row(attempt=1, ended_at=ended, net0=None)
    for n in (2, 3, 4):
        row(attempt=n, ended_at=ended)
    assert may_start_attempt(spec(), latest(), ended + WAIT)  # a run of 3
    row(attempt=5, ended_at=ended)
    assert not may_start_attempt(spec(), latest(), ended + WAIT)  # a run of 4 stops at attempt 1


def test_a_cap_of_0_turns_the_rule_off(settings):
    settings.LAUNCH_LIFTOFF = {"STREAM_LOST_MAX_ATTEMPTS": 0}
    ended = NET + timedelta(minutes=1)
    row(ended_at=ended, net0=None)  # a run of 0, so only the cap itself refuses
    assert not may_start_attempt(spec(), latest(), ended + WAIT)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("STREAM_LOST_RETRY_AFTER", "2m"),
        ("STREAM_LOST_RETRY_AFTER", timedelta(seconds=-1)),
        ("STREAM_LOST_RETRY_AFTER", 120),
        ("STREAM_LOST_MAX_ATTEMPTS", "3"),
        ("STREAM_LOST_MAX_ATTEMPTS", -1),
        ("STREAM_LOST_MAX_ATTEMPTS", True),
        ("STREAM_LOST_MAX_ATTEMPTS", 2.5),
    ],
)
def test_a_wrong_host_value_uses_the_default_and_warns_once(settings, caplog, name, bad):
    settings.LAUNCH_LIFTOFF = {name: bad}
    conf._host_only_warned.clear()
    with caplog.at_level(logging.WARNING, logger="launch_liftoff.conf"):
        assert conf.host_only(name) == conf.HOST_ONLY_DEFAULTS[name]
        assert conf.host_only(name) == conf.HOST_ONLY_DEFAULTS[name]
    warnings = [r.getMessage() for r in caplog.records]
    assert len(warnings) == 1
    assert name in warnings[0]
    conf._host_only_warned.clear()
