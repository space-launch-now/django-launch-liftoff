"""Operator switches and the evidence purge (plan sections 5 and 12)."""

from __future__ import annotations

from datetime import datetime, timedelta

from launch_liftoff.models import LiftoffDetection, LiftoffSwitch

__all__ = ["disable_launch", "enable_launch", "purge_evidence"]


def disable_launch(key: str, reason: str = "", by: str = "") -> LiftoffSwitch:
    """Turn the launch off. A watch in progress ends at its next step with ``disabled``."""
    switch, _ = LiftoffSwitch.objects.update_or_create(
        launch_key=key, defaults={"enabled": False, "reason": reason, "set_by": by}
    )
    return switch


def enable_launch(key: str, by: str = "") -> LiftoffSwitch:
    switch, _ = LiftoffSwitch.objects.update_or_create(
        launch_key=key, defaults={"enabled": True, "reason": "", "set_by": by}
    )
    return switch


def purge_evidence(older_than: datetime | timedelta, *, now: datetime | None = None) -> int:
    """Clear ``evidence_sheet`` on rows that ended before the cutoff. Returns the row count.

    ``older_than`` is a cutoff time, or a ``timedelta`` back from ``now``.
    """
    if isinstance(older_than, timedelta):
        if now is None:
            raise ValueError("purge_evidence needs now when older_than is a timedelta")
        older_than = now - older_than
    return LiftoffDetection.objects.filter(
        ended_at__lt=older_than, evidence_sheet__isnull=False
    ).update(evidence_sheet=None)
