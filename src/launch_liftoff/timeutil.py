"""Time helpers shared by the services and the engine. No Django import."""

from __future__ import annotations

from datetime import UTC, datetime

__all__ = ["iso", "parse_iso", "to_utc"]


def iso(value: datetime) -> str:
    return value.isoformat()


def parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value)


def to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)
