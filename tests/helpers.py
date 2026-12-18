"""Builders for the tests: the NET, a time at an offset from it, a launch spec, a live watch row
and a fake replay poster."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from launch_liftoff.models import LiftoffCall, LiftoffDetection
from launch_liftoff.types import LaunchSpec

NET = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)


def at(seconds: float) -> datetime:
    return NET + timedelta(seconds=seconds)


def spec(**over) -> LaunchSpec:
    fields = {
        "key": "k",
        "name": "Test",
        "net": NET,
        "window_start": NET,
        "window_end": NET + timedelta(hours=1),
        "open": True,
    }
    fields.update(over)
    return LaunchSpec(**fields)


def detection(key="test-rocket", attempt=1, calls=(), **fields) -> LiftoffDetection:
    """A finished live watch row with its ``LiftoffCall`` rows: ``(kind, second[, level])``.
    ``fields`` are other columns of the row."""
    row = LiftoffDetection.objects.create(
        launch_key=key,
        attempt=attempt,
        **{"state": "done", "started_at": at(-60), **fields},
    )
    for seq, (kind, second, *level) in enumerate(calls, start=1):
        LiftoffCall.objects.create(
            detection=row,
            decider="modes",
            kind=kind,
            called_at=at(second),
            decided_at=at(second),
            decided_seq=seq,
            live=True,
            level=level[0] if level else "",
            signals=["speech"],
        )
    return row


POSTER = "tests.helpers.fake_poster"  # the value of ``REPLAY_POSTER`` in the tests
posted: list = []  # the reports that ``fake_poster`` got


def fake_poster(report) -> None:
    posted.append(report)


__all__ = ["NET", "POSTER", "at", "detection", "fake_poster", "posted", "spec"]
