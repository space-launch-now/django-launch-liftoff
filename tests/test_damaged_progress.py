"""A detection row whose ``progress`` is not a JSON object gives the empty shape and raises
nowhere on the read path (Tasks#1968). Same rule as ``notify.progress_of``."""

from __future__ import annotations

from datetime import timedelta

import pytest

from launch_liftoff.attempts import end_abandoned_rows, latest_rows
from launch_liftoff.models import LiftoffDetection
from launch_liftoff.notify import (
    _keep_lost_stream_count,
    detection_notification,
    extra_of,
    is_replay,
    svc_of,
)
from launch_liftoff.timeutil import iso
from tests.scenario import NET

pytestmark = pytest.mark.django_db

DAMAGED = [[], "text", 7, {"extra": []}, {"extra": "x"}, {"extra": None}, {"signals": 5}]
DAMAGED_SVC = [{"extra": {"svc": "x"}}, {"extra": {"svc": 7}}]


def make(progress, **over):
    fields = {
        "launch_key": "launch-1",
        "attempt": 1,
        "state": "done",
        "outcome": "liftoff",
        "started_at": NET - timedelta(hours=2),
        "ended_at": NET - timedelta(hours=1),
        "progress": progress,
    }
    fields.update(over)
    return LiftoffDetection.objects.create(**fields)


@pytest.mark.parametrize("progress", DAMAGED)
def test_latest_rows_keeps_a_damaged_row_and_does_not_raise(progress):
    row = make(progress)

    assert latest_rows(["launch-1"]) == {"launch-1": row}


@pytest.mark.parametrize("progress", DAMAGED)
def test_the_readers_give_the_empty_shape(progress):
    row = make(progress)

    assert extra_of(row) == {}
    assert svc_of(row) == {}
    assert is_replay(row) is False
    notice = detection_notification(row, "liftoff")
    assert notice.signals == () and notice.replay is False and notice.reasons == ()


@pytest.mark.parametrize("progress", DAMAGED_SVC)
def test_a_damaged_svc_gives_the_empty_shape(progress):
    row = make(progress)

    assert svc_of(row) == {}
    assert detection_notification(row, "liftoff").detail == ""


def test_a_replay_mark_still_hides_the_row_from_latest_rows():
    make({"extra": {"replay": True}})

    assert latest_rows(["launch-1"]) == {}


@pytest.mark.parametrize("progress", DAMAGED + DAMAGED_SVC)
def test_an_abandoned_row_with_a_damaged_progress_is_ended(progress):
    row = make(progress, state="watching", outcome=None, ended_at=None, lease_until=None)

    assert end_abandoned_rows(NET + timedelta(days=2)) == 1

    row.refresh_from_db()
    assert row.outcome == "host_closed"
    assert row.progress["extra"]["svc"]["detail"] == "no watch resumed this row"


@pytest.mark.parametrize("signals", [5, "text", None, {"a": 1}])
def test_the_lost_stream_count_is_kept_on_a_row_with_damaged_signals(signals):
    row = make(
        {"signals": signals, "extra": {"svc": {"net0": iso(NET)}}},
        outcome="stream_ended",
    )

    _keep_lost_stream_count(row)

    row.refresh_from_db()
    assert row.progress["extra"]["svc"]["lost_streams"] == 1
    assert row.progress["signals"] == []
