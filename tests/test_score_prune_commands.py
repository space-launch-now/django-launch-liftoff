"""The two scheduled commands: ``liftoff_score`` and ``liftoff_prune_events``."""

from datetime import UTC, datetime, timedelta
from io import StringIO

import pytest
from django.core.management import CommandError, call_command
from django.utils import timezone

from launch_liftoff.models import (
    LiftoffCall,
    LiftoffDetection,
    LiftoffScore,
    LiftoffTruth,
    LiftoffWitnessEvent,
)

T0 = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)

pytestmark = pytest.mark.django_db


def make_detection(key="k1"):
    det = LiftoffDetection.objects.create(launch_key=key, started_at=T0 - timedelta(minutes=5))
    LiftoffCall.objects.create(
        detection=det,
        decider="modes",
        kind="liftoff",
        called_at=T0,
        decided_at=T0 + timedelta(seconds=1),
        decided_seq=1,
        live=True,
    )
    LiftoffTruth.objects.create(
        launch_key=key,
        detection=det,
        kind="status",
        status_id=6,
        status_name="In Flight",
        ll_updated_at=T0 + timedelta(seconds=5),
        seen_at=T0 + timedelta(seconds=6),
        source="host_model",
    )
    return det


def run(*args):
    out = StringIO()
    call_command("liftoff_score", *args, stdout=out)
    return out.getvalue()


def test_score_by_id_writes_scores_for_the_live_rule():
    det = make_detection()
    other = make_detection("k2")
    run(str(det.pk))
    assert LiftoffScore.objects.filter(detection=det).exists()
    assert not LiftoffScore.objects.filter(detection=other).exists()
    assert set(LiftoffScore.objects.values_list("rule", flat=True)) == {"d37-v1"}


def test_score_with_a_new_rule_adds_rows_and_keeps_the_old_ones():
    det = make_detection()
    run(str(det.pk))
    before = LiftoffScore.objects.filter(rule="d37-v1").count()
    run(str(det.pk), "--rule", "v2")
    assert LiftoffScore.objects.filter(rule="d37-v1").count() == before
    assert LiftoffScore.objects.filter(rule="v2").count() == before


def test_score_by_launch_key_and_all():
    a, b = make_detection("k1"), make_detection("k2")
    run("--launch-key", "k1")
    assert LiftoffScore.objects.filter(detection=a).exists()
    assert not LiftoffScore.objects.filter(detection=b).exists()
    run("--all")
    assert LiftoffScore.objects.filter(detection=b).exists()


def test_score_names_nothing_is_an_error():
    make_detection()
    with pytest.raises(CommandError, match="--all"):
        run()


def test_score_unknown_id_is_an_error():
    with pytest.raises(CommandError, match="No detection with id 999"):
        run("999")


def test_prune_deletes_only_events_older_than_the_setting():
    det = make_detection()
    now = timezone.now()

    def event(seq, age_days):
        return LiftoffWitnessEvent.objects.create(
            detection=det,
            seq=seq,
            witness="look",
            kind="state",
            value={},
            frame_at=now - timedelta(days=age_days),
            arrived_at=now,
        )

    event(1, 200)
    event(2, 1)
    out = StringIO()
    call_command("liftoff_prune_events", stdout=out)
    assert list(LiftoffWitnessEvent.objects.values_list("seq", flat=True)) == [2]
    assert out.getvalue().strip() == "1 events deleted"
    assert LiftoffCall.objects.count() == 1  # calls stay
