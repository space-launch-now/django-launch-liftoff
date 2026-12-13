"""The intake: the one place where a pulse gets its sequence number (build plan U6).

Witness threads call ``put``. The number and the queue slot are taken together under one lock,
so the order of the queue is the order of ``seq``. The runner's loop thread reads with ``get``
or ``drain``. No Django import.
"""

from __future__ import annotations

import queue
import threading

from launch_liftoff.engine.pulses import Event, Pulse, Sequencer

__all__ = ["Intake"]


class Intake:
    def __init__(self, sequencer: Sequencer | None = None) -> None:
        self._sequencer = sequencer or Sequencer()
        self._lock = threading.Lock()
        self._queue: queue.SimpleQueue[Event] = queue.SimpleQueue()

    def put(self, pulse: Pulse) -> Event:
        """Number the pulse, queue its event and return it. Safe from any thread."""
        if not isinstance(pulse, Pulse):
            raise TypeError(f"a witness must emit a Pulse, got {type(pulse).__name__}")
        with self._lock:
            event = self._sequencer.stamp(pulse)
            self._queue.put(event)
        return event

    def get(self, timeout: float | None = None) -> Event | None:
        """The oldest queued event. None when none arrives within ``timeout`` seconds."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self) -> list[Event]:
        """Every queued event now, oldest first. Does not wait."""
        events = []
        while True:
            try:
                events.append(self._queue.get_nowait())
            except queue.Empty:
                return events

    @property
    def last_seq(self) -> int:
        """The newest number given out, or 0 when none."""
        return self._sequencer.last
