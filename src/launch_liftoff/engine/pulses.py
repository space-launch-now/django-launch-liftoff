"""Pulses and events of the new engine (build plan U1). No Django import.

A witness puts out ``Pulse`` objects. The intake gives each one the next number from a
``Sequencer`` and so makes an ``Event``. An event is JSON-safe, so a live run and an offline
replay read the same lines.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

__all__ = ["Event", "Pulse", "Sequencer", "from_json", "to_json"]


def _aware_utc(name: str, value: datetime) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware time, got a naive one")
    return value.astimezone(UTC)


@dataclass(frozen=True)
class Pulse:
    """One fact from one witness.

    ``value`` holds only JSON types (dict, list, str, int, float, bool, None). The pulse keeps
    its own copy, so the caller cannot change it later. A pulse is not hashable (it holds a dict).
    ``frame_at`` is when the thing happened in the stream; ``arrived_at`` is when the pulse
    reached the engine. Both are aware times and are kept in UTC.
    """

    witness: str
    kind: str
    value: dict[str, Any]
    frame_at: datetime
    arrived_at: datetime

    def __post_init__(self) -> None:
        if not self.witness or not self.kind:
            raise ValueError("witness and kind must not be empty")
        if not isinstance(self.value, dict):
            raise TypeError("value must be a dict")
        try:
            copy = json.loads(json.dumps(self.value, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"value is not JSON-safe: {exc}") from exc
        object.__setattr__(self, "value", copy)
        object.__setattr__(self, "frame_at", _aware_utc("frame_at", self.frame_at))
        object.__setattr__(self, "arrived_at", _aware_utc("arrived_at", self.arrived_at))

    __hash__ = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Event:
    """A pulse and its sequence number (first number is 1)."""

    pulse: Pulse
    seq: int

    def __post_init__(self) -> None:
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 1:
            raise ValueError(f"seq must be an integer of 1 or more, got {self.seq!r}")

    __hash__ = None  # type: ignore[assignment]


class Sequencer:
    """A thread-safe counter. The numbers run 1, 2, 3 with no gap and no repeat."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last = 0

    def next(self) -> int:
        with self._lock:
            self._last += 1
            return self._last

    def stamp(self, pulse: Pulse) -> Event:
        """Make an event of a pulse with the next number."""
        return Event(pulse=pulse, seq=self.next())

    @property
    def last(self) -> int:
        """The newest number given out, or 0 when none."""
        with self._lock:
            return self._last


def to_json(event: Event) -> str:
    """One event as one JSON line (no newline inside, keys sorted)."""
    pulse = event.pulse
    return json.dumps(
        {
            "seq": event.seq,
            "witness": pulse.witness,
            "kind": pulse.kind,
            "value": pulse.value,
            "frame_at": pulse.frame_at.isoformat(),
            "arrived_at": pulse.arrived_at.isoformat(),
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def from_json(text: str) -> Event:
    """The event that ``to_json`` wrote. Raises ValueError for a bad line or a naive time."""
    try:
        data = json.loads(text)
        pulse = Pulse(
            witness=data["witness"],
            kind=data["kind"],
            value=data["value"],
            frame_at=datetime.fromisoformat(data["frame_at"]),
            arrived_at=datetime.fromisoformat(data["arrived_at"]),
        )
        return Event(pulse=pulse, seq=data["seq"])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"not an event line: {exc!r}") from exc
