"""Hand-written builders for engine tests. Fixtures made here are shape only."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from launch_liftoff.engine.pulses import Event, Pulse, Sequencer
from tests.helpers import NET, at

BASE = NET


def pulse(
    witness: str = "look",
    kind: str = "look",
    value: dict[str, Any] | None = None,
    frame_at: datetime = BASE,
    arrived_at: datetime | None = None,
) -> Pulse:
    """A pulse. ``arrived_at`` defaults to ``frame_at``."""
    return Pulse(
        witness=witness,
        kind=kind,
        value={} if value is None else value,
        frame_at=frame_at,
        arrived_at=frame_at if arrived_at is None else arrived_at,
    )


def look(sec: float, yes: bool) -> Pulse:
    """A strong-look answer for the frame at BASE + sec."""
    return pulse("look", "look", {"yes": yes}, at(sec))


def script(*rows: Pulse | tuple[float, bool], first_seq: int = 1) -> list[Event]:
    """Events in the given order, numbered from ``first_seq``.

    A row is a ``Pulse`` or a ``(sec, yes)`` pair that stands for ``look(sec, yes)``.
    """
    if first_seq < 1:
        raise ValueError(f"first_seq must be 1 or more, got {first_seq}")
    sequencer = Sequencer()
    for _ in range(first_seq - 1):
        sequencer.next()
    return [sequencer.stamp(row if isinstance(row, Pulse) else look(*row)) for row in rows]
