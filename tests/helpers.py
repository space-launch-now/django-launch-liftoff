"""Builders for the tests: the NET, a time at an offset from it, and a launch spec."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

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


__all__ = ["NET", "at", "spec"]
