"""The stream-live witness (build unit U21; design D31). No Django import.

Each ``prelaunch_live_check_every_s`` (30 s, D31) it asks the stream whether it is still live and
pulses the answer. The check is cheap: ``LiveStream.live_check`` reads the source's own state and
sends no frame to a model.

* ``stream_live``: the stream is live. Pulsed at each check.
* ``stream_lost``: the stream is not live (``value["status"]`` names why: ``upcoming``, ``ended``,
  ``replay`` or ``stalled``). Pulsed at each check while it stays so; the witness keeps checking.
* ``stream_live_error``: the check itself failed (a network error, say). The state is unknown, so
  it is not a loss. The witness goes on.

It decides nothing: ending a watch on ``stream_lost`` is the runner's job. A witness thread never
touches the Django database and waits with ``stop.wait``.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime

from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.engine.registry import WitnessFactory
from launch_liftoff.engine.witness import Emit, Witness
from launch_liftoff.errors import StreamEnded
from launch_liftoff.types import LiveCheck

__all__ = [
    "CHECK_ERROR_KIND",
    "LIVE_KIND",
    "LOST_KIND",
    "NAME",
    "StreamLiveWitness",
    "stream_live_factory",
]

logger = logging.getLogger(__name__)

NAME = "stream_live"
LIVE_KIND = "stream_live"
LOST_KIND = "stream_lost"
CHECK_ERROR_KIND = "stream_live_error"


class StreamLiveWitness(Witness):
    """Calls ``check()`` each ``every_s`` and pulses the state.

    ``check`` is ``LiveStream.live_check`` or any function with its shape; it may raise
    ``StreamEnded`` (a loss) or another error (a ``stream_live_error``). ``now`` gives the pulse
    times; inject it in tests so nothing sleeps.
    """

    name = NAME

    def __init__(
        self,
        check: Callable[[], LiveCheck],
        *,
        every_s: float = EngineParams.prelaunch_live_check_every_s,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        if not every_s > 0:
            raise ValueError(f"every_s must be positive, got {every_s!r}")
        self.every_s = every_s
        self._check = check
        self._now = now or (lambda: datetime.now(UTC))

    def step(self) -> Pulse:
        """One check and its pulse."""
        try:
            result = self._check()
        except StreamEnded:
            return self._pulse(LOST_KIND, {"status": "ended"})
        except Exception as exc:
            logger.warning("live check failed: %s", type(exc).__name__)
            return self._pulse(CHECK_ERROR_KIND, {"error": type(exc).__name__})
        if result.live:
            return self._pulse(LIVE_KIND, {"status": result.status})
        return self._pulse(LOST_KIND, {"status": result.status})

    def run(self, emit: Emit, stop: threading.Event) -> None:
        while not stop.is_set():
            emit(self.step())
            stop.wait(self.every_s)

    def _pulse(self, kind: str, value: dict) -> Pulse:
        at = self._now()
        return Pulse(witness=NAME, kind=kind, value=value, frame_at=at, arrived_at=at)


def stream_live_factory(
    check: Callable[[], LiveCheck],
    params: EngineParams | None = None,
    *,
    now: Callable[[], datetime] | None = None,
) -> WitnessFactory:
    """A zero-argument factory for ``WitnessRegistry.register(NAME, ...)``; the runner builds it."""
    numbers = params or EngineParams()
    return lambda: StreamLiveWitness(check, every_s=numbers.prelaunch_live_check_every_s, now=now)
