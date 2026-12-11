from datetime import UTC, datetime

import pytest
from django.db import IntegrityError, transaction

from launch_liftoff import types
from launch_liftoff.models import LiftoffDetection, LiftoffEvent, LiftoffSwitch

T0 = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)

pytestmark = pytest.mark.django_db


def make(key="k1", attempt=1, state="watching", **kw):
    return LiftoffDetection.objects.create(
        launch_key=key, attempt=attempt, state=state, started_at=T0, **kw
    )


def test_outcome_choices_match_the_pure_constants():
    assert {c.value for c in LiftoffDetection.Outcome} == set(types.OUTCOMES)


def test_defaults():
    row = make()
    assert row.progress == {}
    assert row.evidence == []
    assert row.calls == 0
    assert row.cost_usd == 0
    assert row.outcome is None
    assert row.notify_claimed_at is None


def test_unique_launch_attempt():
    make(attempt=1, state="done")
    with pytest.raises(IntegrityError), transaction.atomic():
        make(attempt=1, state="done")


def test_second_watching_row_for_a_launch_is_refused():
    make(attempt=1, state="watching")
    with pytest.raises(IntegrityError), transaction.atomic():
        make(attempt=2, state="watching")


def test_done_rows_stack_beside_one_watching_row():
    make(attempt=1, state="done", outcome="scrub")
    make(attempt=2, state="done", outcome="net_moved")
    make(attempt=3, state="watching")
    assert LiftoffDetection.objects.filter(launch_key="k1").count() == 3


def test_other_launches_can_watch_at_once():
    make(key="a")
    make(key="b")
    assert LiftoffDetection.objects.filter(state="watching").count() == 2


def test_attempt_claim_is_atomic_once():
    row = make(state="done", outcome="liftoff")
    first = LiftoffDetection.objects.filter(pk=row.pk, notify_claimed_at__isnull=True).update(
        notify_claimed_at=T0
    )
    second = LiftoffDetection.objects.filter(pk=row.pk, notify_claimed_at__isnull=True).update(
        notify_claimed_at=T0
    )
    assert (first, second) == (1, 0)


def test_event_belongs_to_a_detection_and_cascades():
    row = make()
    event = LiftoffEvent.objects.create(
        detection=row, kind="hold", clock_value="T-00:03:12", first_seen_at=T0
    )
    assert list(row.events.all()) == [event]
    assert event.resolved_at is None
    assert event.notify_claimed_at is None
    assert event.created_at is not None
    row.delete()
    assert LiftoffEvent.objects.count() == 0


def test_event_claim_is_independent_of_the_detection_claim():
    row = make(state="done", outcome="liftoff")
    event = LiftoffEvent.objects.create(detection=row, kind="hold", first_seen_at=T0)
    claimed = LiftoffEvent.objects.filter(pk=event.pk, notify_claimed_at__isnull=True).update(
        notify_claimed_at=T0
    )
    again = LiftoffEvent.objects.filter(pk=event.pk, notify_claimed_at__isnull=True).update(
        notify_claimed_at=T0
    )
    row.refresh_from_db()
    assert (claimed, again) == (1, 0)
    assert row.notify_claimed_at is None


def test_a_launch_can_have_several_hold_events():
    row = make()
    LiftoffEvent.objects.create(detection=row, kind="hold", first_seen_at=T0, resolved_at=T0)
    LiftoffEvent.objects.create(detection=row, kind="hold", first_seen_at=T0)
    assert row.events.count() == 2


def test_switch_is_unique_per_launch():
    LiftoffSwitch.objects.create(launch_key="k1", enabled=False, reason="test", set_by="me")
    with pytest.raises(IntegrityError), transaction.atomic():
        LiftoffSwitch.objects.create(launch_key="k1", enabled=True)


def test_str_forms():
    row = make()
    assert "k1" in str(row)
    assert "hold" in str(LiftoffEvent.objects.create(detection=row, kind="hold", first_seen_at=T0))


def test_no_missing_migrations():
    from django.core.management import call_command

    call_command("makemigrations", "launch_liftoff", check=True, dry_run=True)
