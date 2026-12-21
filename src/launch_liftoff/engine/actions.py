"""The actions a decision tree can return (build plan U7). No Django import.

A tree reads the pulses of its mode and returns zero or more actions. The decider (unit U10)
passes each one on: ``EnterMode`` and ``EndWatch`` go to the mode switcher, ``Call`` goes to the
record. This file holds the three shapes and no rule of the design.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from launch_liftoff.timeutil import to_utc

__all__ = ["Action", "Call", "EndWatch", "EnterMode", "require_text"]


def require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty str, got {value!r}")
    return value


@dataclass(frozen=True)
class EnterMode:
    """Move the watch to another mode (the mode table says which moves are allowed).

    ``at`` is the time from which the new mode counts signals, when it is not the time of the
    event that decided the move (the count on again, Tasks#1862). ``by`` names the signal that
    decided the move, when a tree says it (the hold tree does for the count on again, so the
    runner knows a move that a slow look alone made). Two moves to one mode are equal whatever
    their ``at`` and ``by``."""

    mode: str
    at: datetime | None = field(default=None, compare=False)
    by: str | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        require_text("mode", self.mode)


@dataclass(frozen=True)
class EndWatch:
    """End this watch with no call (P30: the mode ``ENDED``). ``reason`` is free text."""

    reason: str

    def __post_init__(self) -> None:
        require_text("reason", self.reason)


@dataclass(frozen=True)
class Call:
    """A call of the decider, for example a liftoff, a hold or a scrub.

    ``kind`` names the call. ``at`` is the frame time of the event that decided it, an aware
    time kept in UTC. ``signals`` names the signals that led to it. ``detail`` holds only JSON
    types and is copied, so the caller cannot change it later. ``from_record`` marks a call that
    came from the Launch Library status and not from a witness (P28).
    """

    kind: str
    at: datetime
    signals: tuple[str, ...]
    detail: dict[str, Any] = field(default_factory=dict)
    from_record: bool = False

    def __post_init__(self) -> None:
        require_text("kind", self.kind)
        if not isinstance(self.at, datetime):
            raise TypeError(f"at must be a datetime, got {type(self.at).__name__}")
        if self.at.tzinfo is None or self.at.utcoffset() is None:
            raise ValueError("at must be a timezone-aware time, got a naive one")
        object.__setattr__(self, "at", to_utc(self.at))
        signals = tuple(self.signals)
        for signal in signals:
            require_text("signal", signal)
        object.__setattr__(self, "signals", signals)
        if not isinstance(self.detail, dict):
            raise TypeError("detail must be a dict")
        try:
            copy = json.loads(json.dumps(self.detail, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"detail is not JSON-safe: {exc}") from exc
        object.__setattr__(self, "detail", copy)
        if not isinstance(self.from_record, bool):
            raise TypeError("from_record must be a bool")


Action = EnterMode | Call | EndWatch
