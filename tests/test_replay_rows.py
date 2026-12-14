"""A replay row never touches a live watch (Tasks#1957, fix round).

A kept replay row (``liftoff_replay --keep``) carries ``progress.extra["replay"]``. The live
paths (``due_watches``, ``latest_rows``, ``WatchRow.begin``) ignore it; a replay always gets a new
attempt row of its own for its key and is refused only by a watch that is running for that key.
"""

from __future__ import annotations

import pytest
from django.contrib import admin
from django.test import RequestFactory

from launch_liftoff.admin import LiftoffDetectionAdmin
from launch_liftoff.attempts import latest_rows, next_attempt
from launch_liftoff.models import LiftoffCall, LiftoffDetection, LiftoffScore, LiftoffTruth
from launch_liftoff.notify import is_replay
from launch_liftoff.services import due_watches
from tests.engine.test_end_to_end import Launch, look, sec

pytestmark = pytest.mark.django_db

LIFTOFF = {"look": [look(1, True), look(2, True)]}


@pytest.fixture
def live(liftoff_settings):
    return liftoff_settings


def replay_launch(**kwargs):
    launch = Launch(-60, LIFTOFF, **kwargs)
    launch.replay = True
    return launch


def run_replay(launch):
    from launch_liftoff.engine.runner import run_modes_watch

    return run_modes_watch(
        launch.spec,
        launch.deps,
        clock=lambda: launch.now,
        sleep=launch.sleep,
        stop=launch.stop,
        witnesses=launch.witnesses,
        replay=True,
    )


def rows():
    return list(LiftoffDetection.objects.order_by("attempt"))


def test_a_kept_replay_with_a_liftoff_does_not_stop_a_live_watch_of_the_key(live):
    replay = Launch(-60, LIFTOFF)
    assert run_replay(replay).outcome == "liftoff"
    (kept,) = rows()
    assert is_replay(kept) and kept.outcome == "liftoff"

    spec = replay.spec()
    assert due_watches([spec], sec(-60)) == [spec]  # the key is still due

    live_run = Launch(-60, LIFTOFF)
    result = live_run.run()

    assert result.outcome == "liftoff"
    assert [n.kind for n in live_run.sent] == ["liftoff"]
    assert [n.replay for n in live_run.sent] == [False]
    first, second = rows()
    assert (first.attempt, is_replay(first)) == (1, True)
    assert (second.attempt, second.outcome, is_replay(second)) == (2, "liftoff", False)
    assert second.notified_at is not None
    assert due_watches([live_run.spec()], sec(-60)) == []  # the live liftoff does stop it


def test_a_live_liftoff_does_not_refuse_a_replay_of_the_key(live):
    live_run = Launch(-60, LIFTOFF)
    live_run.run()

    replay = Launch(-60, LIFTOFF)
    result = run_replay(replay)

    assert result.outcome == "liftoff"
    assert [(n.kind, n.replay) for n in replay.sent] == [("liftoff", True)]
    live_row, replay_row = rows()
    assert (live_row.attempt, is_replay(live_row)) == (1, False)
    assert (replay_row.attempt, is_replay(replay_row)) == (2, True)
    assert live_row.notified_at is not None  # the replay did not send the live row again
    assert len(live_run.sent) == 1


def test_two_kept_replays_of_one_key_in_a_row_both_run(live):
    first, second = Launch(-60, LIFTOFF), Launch(-60, LIFTOFF)

    assert run_replay(first).outcome == "liftoff"
    assert run_replay(second).outcome == "liftoff"

    assert [(r.attempt, r.outcome, is_replay(r)) for r in rows()] == [
        (1, "liftoff", True),
        (2, "liftoff", True),
    ]
    assert [n.replay for n in first.sent + second.sent] == [True, True]


def test_latest_rows_leaves_out_replay_rows_and_the_film_strip(live):
    run_replay(Launch(-60, LIFTOFF))
    live_run = Launch(-60, {"look": [look(1, False)]}, stop_after=70)
    live_run.run()

    found = latest_rows(["launch-1"])["launch-1"]

    assert not is_replay(found) and found.attempt == 2
    assert "evidence_sheet" in found.get_deferred_fields()
    LiftoffDetection.objects.filter(attempt=2).delete()
    assert latest_rows(["launch-1"]) == {}  # only the replay row is left: no live row


def test_a_live_watch_after_a_replay_takes_the_next_free_attempt_number(live):
    run_replay(Launch(-60, LIFTOFF))
    run_replay(Launch(-60, LIFTOFF))

    assert next_attempt("launch-1") == 3
    assert next_attempt("another") == 1


def test_a_replay_is_refused_while_a_live_watch_of_the_key_is_running(live):
    running = Launch(-60, {}, stop_after=40)
    running.run()  # stopped: the row is still watching
    (watching,) = rows()
    LiftoffDetection.objects.update(lease_until=None)

    replay = Launch(-60, LIFTOFF)
    result = run_replay(replay)

    assert result.outcome is None and replay.sent == []
    assert [(r.pk, r.state) for r in rows()] == [(watching.pk, "watching")]
    assert not is_replay(rows()[0])


def test_a_replay_that_never_ended_does_not_hold_the_key_against_a_live_watch(live):
    run_replay(Launch(-60, {}, stop_after=40))  # stopped: a replay row left watching
    (stale,) = rows()
    assert stale.state == "watching" and is_replay(stale)
    LiftoffDetection.objects.update(lease_until=None)

    live_run = Launch(-60, LIFTOFF)
    result = live_run.run()

    assert result.outcome == "liftoff" and [n.replay for n in live_run.sent] == [False]
    old, new = rows()
    assert (old.state, old.outcome, is_replay(old)) == ("done", "host_closed", True)
    assert (new.attempt, is_replay(new)) == (2, False)


def test_the_detection_admin_list_shows_the_replay_mark_and_skips_the_strip(live):
    run_replay(Launch(-60, LIFTOFF))
    Launch(-60, {"look": [look(1, False)]}, stop_after=40).run()
    model_admin = LiftoffDetectionAdmin(LiftoffDetection, admin.site)
    replay_row, live_row = rows()

    assert "replay" in model_admin.list_display
    assert model_admin.replay(replay_row) is True and model_admin.replay(live_row) is False

    request = RequestFactory().get("/")
    from django.urls import ResolverMatch

    request.resolver_match = ResolverMatch(lambda r: None, (), {}, url_name="x_changelist")
    listed = model_admin.get_queryset(request).first()
    assert "evidence_sheet" in listed.get_deferred_fields()
    request.resolver_match = ResolverMatch(lambda r: None, (), {}, url_name="x_change")
    assert "evidence_sheet" not in model_admin.get_queryset(request).first().get_deferred_fields()


def test_a_kept_replay_writes_no_truth_or_score_row_and_its_calls_stay_on_its_own_row(live):
    # A replay keeps the rows of its calls (``replay_calls`` reads them) but only on its own
    # detection row; scoring runs per detection, so no live row gets a call or a score from it.
    live_run = Launch(-60, LIFTOFF)
    live_run.run()
    live_row = rows()[0]
    live_calls = LiftoffCall.objects.filter(detection=live_row).count()
    live_scores = LiftoffScore.objects.filter(detection=live_row).count()

    run_replay(Launch(-60, LIFTOFF))
    replay_row = rows()[1]

    assert LiftoffCall.objects.filter(detection=live_row).count() == live_calls
    assert LiftoffCall.objects.filter(detection=replay_row).count() == 1
    assert LiftoffTruth.objects.count() == 0
    assert LiftoffScore.objects.filter(detection=live_row).count() == live_scores


def test_a_live_begin_that_loses_the_race_is_refused_and_tries_again_at_its_tick(live, monkeypatch):
    """The insert fails on the unique key, but no ``watching`` row is visible (the other row has
    not committed). The watch does not crash: it returns a refusal with outcome None, and the next
    tick starts normally."""
    from django.db import IntegrityError

    from launch_liftoff.engine import persist

    def lost(spec_key_now, *args, **kwargs):
        raise IntegrityError("UNIQUE constraint failed")

    monkeypatch.setattr(persist, "new_row", lost)
    race = Launch(-60, LIFTOFF)
    result = race.run()

    assert result.outcome is None and result.steps == 0
    assert race.sent == [] and rows() == []

    monkeypatch.undo()
    tick = Launch(-60, LIFTOFF)
    assert tick.run().outcome == "liftoff"
