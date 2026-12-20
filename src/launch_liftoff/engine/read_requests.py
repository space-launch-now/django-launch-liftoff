"""When the watch loop asks the speech witness for a read at once (Tasks#1862). No Django import,
no thread, no clock.

Another witness sees something strange: the clock stops or goes away, a card shows, the Launch
Library record changes, or T-0 passes with no liftoff (once for each NET,
``no_liftoff_read_after_s`` after it). From T-0 to the end of the climb span it also asks each
``speech_hold_read_s``, so speech is read at the ``HOLD`` rate where an abort can happen
(Tasks#2150); a liftoff call stops the witnesses and so the reads. A request is a hint; the
witness reads when new words and the gap allow it. The reason is a fixed code: no pulse value and
no quote.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Event, Pulse
from launch_liftoff.engine.trees import prelaunch, scrub, signals
from launch_liftoff.engine.witnesses import clock as clock_witness
from launch_liftoff.engine.witnesses import text as text_witness

__all__ = [
    "READ_AFTER_T0",
    "READ_CLOCK_MISSING",
    "READ_CLOCK_STOPPED",
    "READ_NO_LIFTOFF",
    "READ_RECORD_CHANGED",
    "READ_TEXT_CARD",
    "ReadRequester",
]

READ_CLOCK_STOPPED = "clock_stopped"
READ_CLOCK_MISSING = "clock_missing"
READ_TEXT_CARD = "text_card"
READ_RECORD_CHANGED = "record_changed"
READ_NO_LIFTOFF = "no_liftoff"
READ_AFTER_T0 = "after_t0"
_RECORD_CHANGE_KINDS = (scrub.RECORD_NET_KIND, signals.RECORD_STATUS_KIND)


class ReadRequester:
    """One for each watch. Not thread-safe: the loop thread is the only caller."""

    def __init__(self, params: EngineParams) -> None:
        self._after = timedelta(seconds=params.no_liftoff_read_after_s)
        self._climb_span = timedelta(seconds=params.climb_after_s)
        self._hold_every = timedelta(seconds=params.speech_hold_read_s)
        self._asked_after_t0: datetime | None = None  # the newest request at the HOLD rate
        self._clock_kind: str | None = None  # the newest state of the clock witness
        self._card_up = False  # the newest text read showed a card
        self._no_liftoff_asked: set[datetime] = set()  # the NETs that got their read after T-0

    def reason(self, pulse: Pulse, window: Sequence[Event]) -> str | None:
        """Why ``pulse`` asks for a read, or None. ``window`` is the decider's window: it holds
        the newest record pulses, so it gives the NET."""
        witness, kind = pulse.witness, pulse.kind
        if witness == clock_witness.NAME and kind in (
            clock_witness.MOVING,
            clock_witness.STOPPED,
            clock_witness.NO_CLOCK,
        ):
            changed = kind != self._clock_kind
            self._clock_kind = kind
            if changed and kind == clock_witness.STOPPED:
                return READ_CLOCK_STOPPED
            if changed and kind == clock_witness.NO_CLOCK:
                return READ_CLOCK_MISSING
        elif witness == text_witness.NAME and kind == text_witness.KIND:
            card = (
                pulse.value.get(scrub.TEXT_SCRUB_CARD_KEY) is True
                or pulse.value.get(signals.TEXT_HOLD_CARD_KEY) is True
            )
            appeared = card and not self._card_up
            self._card_up = card
            if appeared:
                return READ_TEXT_CARD
        elif witness == signals.RECORD_WITNESS and kind in _RECORD_CHANGE_KINDS:
            return READ_RECORD_CHANGED
        elif kind == "tick":
            net = prelaunch.latest_net(window)
            if net is None:
                return None
            if pulse.frame_at >= net + self._after and net not in self._no_liftoff_asked:
                self._no_liftoff_asked.add(net)
                self._asked_after_t0 = pulse.frame_at  # it is a read after T-0 too
                return READ_NO_LIFTOFF
            if net <= pulse.frame_at < net + self._climb_span and (
                self._asked_after_t0 is None
                or pulse.frame_at - self._asked_after_t0 >= self._hold_every
            ):
                self._asked_after_t0 = pulse.frame_at
                return READ_AFTER_T0
        return None
