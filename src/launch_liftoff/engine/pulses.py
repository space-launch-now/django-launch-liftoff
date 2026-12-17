"""Pulses and events of the new engine (build plan U1). No Django import.

A witness puts out ``Pulse`` objects. The intake gives each one the next number from a
``Sequencer`` and so makes an ``Event``. An event is JSON-safe, so a live run and an offline
replay read the same lines.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from launch_liftoff.timeutil import iso, parse_iso, to_utc

__all__ = [
    "QUOTE_END_KEY",
    "QUOTE_START_KEY",
    "RESTARTED_AT_KEY",
    "Event",
    "Pulse",
    "Sequencer",
    "from_json",
    "said_at",
    "to_json",
]

# In a speech ``read`` pulse: when the quoted words started (ISO text). The pulse itself is stamped
# when the model's reply is handled, so ``frame_at`` is later than the words.
QUOTE_START_KEY = "quote_start"
# The end of the quoted words (ISO text): in a speech ``read`` pulse, and then in the detail and
# the saved state of a ``scrub_pending`` call.
QUOTE_END_KEY = "quote_end"
# In a clock ``moving`` pulse: when the clock last started to move again after it stood still (ISO
# text). A time only, never the value on the clock.
RESTARTED_AT_KEY = "restarted_at"


def _aware_utc(name: str, value: datetime) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware time, got a naive one")
    return to_utc(value)


@dataclass(frozen=True)
class Pulse:
    """One fact from one witness.

    ``value`` holds only JSON types (dict, list, str, int, float, bool, None). The pulse keeps
    its own JSON copy, so the caller cannot change it later, and the stored value is what a
    round trip gives: a key such as ``1`` becomes ``"1"`` and a tuple becomes a list. A pulse
    is not hashable, because the dataclass hashes its fields and a dict has no hash.
    ``frame_at`` is when the thing happened in the stream; ``arrived_at`` is when the pulse
    reached the engine. Both are aware times and are kept in UTC.
    """

    witness: str
    kind: str
    value: dict[str, Any]
    frame_at: datetime
    arrived_at: datetime

    def __post_init__(self) -> None:
        for name in ("witness", "kind"):
            field_value = getattr(self, name)
            if not isinstance(field_value, str) or not field_value:
                raise ValueError(f"{name} must be a non-empty str, got {field_value!r}")
        if not isinstance(self.value, dict):
            raise TypeError("value must be a dict")
        try:
            copy = json.loads(json.dumps(self.value, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"value is not JSON-safe: {exc}") from exc
        object.__setattr__(self, "value", copy)
        object.__setattr__(self, "frame_at", _aware_utc("frame_at", self.frame_at))
        object.__setattr__(self, "arrived_at", _aware_utc("arrived_at", self.arrived_at))


def said_at(pulse: Pulse) -> datetime:
    """When the thing that ``pulse`` reports was said or seen. A speech read is stamped when its
    reply is handled (Tasks#1862: an older stamp would be dropped as late), and the start of its
    words is in the value: use this for every comparison that means "when the words were spoken".
    Any other pulse, and a value with no readable time, gives ``frame_at``."""
    raw = pulse.value.get(QUOTE_START_KEY)
    if isinstance(raw, str):
        try:
            return to_utc(parse_iso(raw))
        except ValueError:
            pass
    return pulse.frame_at


@dataclass(frozen=True)
class Event:
    """A pulse and its sequence number (first number is 1)."""

    pulse: Pulse
    seq: int

    def __post_init__(self) -> None:
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 1:
            raise ValueError(f"seq must be an integer of 1 or more, got {self.seq!r}")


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
            "frame_at": iso(pulse.frame_at),
            "arrived_at": iso(pulse.arrived_at),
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
            frame_at=parse_iso(data["frame_at"]),
            arrived_at=parse_iso(data["arrived_at"]),
        )
        return Event(pulse=pulse, seq=data["seq"])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"not an event line: {exc!r}") from exc
