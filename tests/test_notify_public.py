"""The two public notification builders a host uses to log the notices of ``log`` mode."""

from datetime import UTC, datetime

import pytest

from launch_liftoff import notify
from launch_liftoff.models import LiftoffDetection, LiftoffEvent
from launch_liftoff.notify import detection_notification, event_notification
from launch_liftoff.types import Notification

T0 = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)

pytestmark = pytest.mark.django_db


def _row(**kw) -> LiftoffDetection:
    return LiftoffDetection.objects.create(
        launch_key="k1",
        attempt=2,
        state="done",
        started_at=T0,
        progress={"extra": {"svc": {"name": "Test Rocket"}}, "signals": ["clock at zero"]},
        **kw,
    )


def test_public_detection_builder_makes_a_notification_from_a_row():
    row = _row(outcome="liftoff", stream_kind="youtube", event_seen_at=T0)
    note = detection_notification(row, "liftoff")
    assert isinstance(note, Notification)
    assert (note.kind, note.launch_key, note.launch_name, note.attempt) == (
        "liftoff",
        "k1",
        "Test Rocket",
        2,
    )
    assert note.signals == ("clock at zero",)
    assert note.stream_kind == "youtube"
    assert "behind real time" in note.lag_note


def test_public_event_builder_makes_a_hold_notification_from_an_event_row():
    event = LiftoffEvent.objects.create(
        detection=_row(), kind="hold", clock_value="T-00:03:12", first_seen_at=T0
    )
    note = event_notification(event)
    assert isinstance(note, Notification)
    assert (note.kind, note.launch_key, note.launch_name, note.attempt) == (
        "hold",
        "k1",
        "Test Rocket",
        2,
    )
    assert note.detail == "T-00:03:12"
    assert note.event_seen_at == T0


def test_both_builders_are_listed_in_all():
    assert {"detection_notification", "event_notification"} <= set(notify.__all__)
