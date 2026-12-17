"""Time helpers shared by the services and the engine. No Django import."""

from __future__ import annotations

from datetime import UTC, datetime

__all__ = ["iso", "parse_iso", "to_utc", "utc_or_none"]


def iso(value: datetime) -> str:
    return value.isoformat()


def parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value)


def to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


def utc_or_none(value: object) -> datetime | None:
    """The UTC time of an ISO text, or None when ``value`` is not a str or not a time."""
    try:
        return to_utc(parse_iso(value)) if isinstance(value, str) else None
    except ValueError:
        return None
