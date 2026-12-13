"""The clock tick as pulses (build unit U8). No Django import, no thread, no clock read.

The decider reads no wall clock. Its time is the frame time of the events, and one ``tick``
event each second keeps that time moving when no other pulse comes. The runner's loop thread
passes its own clock here, so a replay of the same events gives the same times.
"""

from __future__ import annotations

import math
from datetime import datetime

from launch_liftoff.engine.pulses import Pulse

__all__ = ["Ticker"]


class Ticker:
    """Not thread-safe: the loop thread is the only caller."""

    def __init__(self) -> None:
        self._second: int | None = None

    def tick(self, now: datetime) -> Pulse | None:
        """A ``tick`` pulse when ``now`` is in a later whole second than the last tick, else None.

        ``value`` is ``{"second": <whole seconds since the epoch>}``; ``frame_at`` and
        ``arrived_at`` are ``now``. A late call gives one tick for the second it is in and does
        not fill the seconds missed. A clock that goes back gives none. Raises ValueError for a
        naive ``now``.
        """
        second = math.floor(now.timestamp())
        pulse = Pulse(
            witness="tick",
            kind="tick",
            value={"second": second},
            frame_at=now,
            arrived_at=now,
        )
        if self._second is not None and second <= self._second:
            return None
        self._second = second
        return pulse
