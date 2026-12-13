"""Hold signals into ``HOLD`` (build unit U17; design D20, D26, P19, P21, P22, P28, P33).

A pure function for the ``PRE_LAUNCH`` tree and the ``COUNTDOWN`` tree. Both call
``hold_exit(window, mode)`` and return what it gives. No Django import, no clock, no state,
no thread. It never logs a pulse value or a quote, and it puts none in the call.

One signal is enough (P19). There are four:

* the clock witness says ``stopped`` (D20). ``moving`` and ``no_clock`` are no signal (P21);
* the speech witness gives a ``read`` pulse with ``hold`` true (P22);
* the text witness gives a ``text`` pulse with ``hold_card`` true (P33);
* the launch record turns to a Hold status (D26). This signal is marked ``from_record`` (P28).

The names below are what this module reads from the witnesses. The witnesses are other units;
the coordinator checks each name against them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from launch_liftoff.engine.actions import Action, Call, EnterMode
from launch_liftoff.engine.decider import ModeState
from launch_liftoff.engine.modes import HOLD
from launch_liftoff.engine.pulses import Event
from launch_liftoff.engine.statuses import HOLD as HOLD_STATUS
from launch_liftoff.engine.statuses import launch_status_name

__all__ = [
    "CALL_HOLD",
    "SAME_SECOND_S",
    "SIGNAL_CLOCK",
    "SIGNAL_RECORD",
    "SIGNAL_SPEECH",
    "SIGNAL_TEXT",
    "HoldSignal",
    "find_hold_signals",
    "hold_exit",
]

# What a hold call is named, and the names of its signals (the witness names).
CALL_HOLD = "hold"
SIGNAL_CLOCK = "clock"
SIGNAL_SPEECH = "speech"
SIGNAL_TEXT = "text"
SIGNAL_RECORD = "record"

# Clock witness (U12, half-done code in Tasks#1878): witness "clock", the state is the kind.
CLOCK_WITNESS = "clock"
CLOCK_STOPPED_KIND = "stopped"
# Speech witness (U13, half-done code in Tasks#1879): witness "speech", kind "read".
SPEECH_WITNESS = "speech"
SPEECH_READ_KIND = "read"
SPEECH_HOLD_KEY = "hold"
# Text witness (U14, hand-back of Tasks#1880): witness "text", kind "text".
TEXT_WITNESS = "text"
TEXT_KIND = "text"
TEXT_HOLD_CARD_KEY = "hold_card"
# Record sampler (U8, merged ``witnesses/record.py``).
RECORD_WITNESS = "record"
RECORD_STATUS_KIND = "record.status"
RECORD_STATUS_KEY = "new"
RECORD_BASELINE_KIND = "record.baseline"
RECORD_BASELINE_STATUS_KEY = "status"

# Signals this close in time are one hold and give one call. A guess: the issue says "within one
# second" and the design fixes no number.
SAME_SECOND_S = 1.0


@dataclass(frozen=True)
class HoldSignal:
    """One hold signal: who gave it (a ``SIGNAL_*`` name) and its frame time."""

    name: str
    at: datetime


def _is_hold_status(raw: object) -> bool:
    return isinstance(raw, str) and launch_status_name(raw) == HOLD_STATUS


def _signal_name(event: Event) -> str | None:
    """The signal that an event is, or None when it is not a hold signal."""
    pulse = event.pulse
    value = pulse.value
    if pulse.witness == CLOCK_WITNESS:
        return SIGNAL_CLOCK if pulse.kind == CLOCK_STOPPED_KIND else None
    if pulse.witness == SPEECH_WITNESS:
        is_hold = pulse.kind == SPEECH_READ_KIND and value.get(SPEECH_HOLD_KEY) is True
        return SIGNAL_SPEECH if is_hold else None
    if pulse.witness == TEXT_WITNESS:
        is_hold = pulse.kind == TEXT_KIND and value.get(TEXT_HOLD_CARD_KEY) is True
        return SIGNAL_TEXT if is_hold else None
    if pulse.witness == RECORD_WITNESS:
        if pulse.kind == RECORD_STATUS_KIND:
            return SIGNAL_RECORD if _is_hold_status(value.get(RECORD_STATUS_KEY)) else None
        if pulse.kind == RECORD_BASELINE_KIND:
            is_hold = _is_hold_status(value.get(RECORD_BASELINE_STATUS_KEY))
            return SIGNAL_RECORD if is_hold else None
    return None


def find_hold_signals(window: Iterable[Event], since: datetime | None = None) -> list[HoldSignal]:
    """The hold signals in ``window``, oldest first (ties by sequence number).

    ``since`` drops the signals whose frame time is before it: a signal from before the watch
    entered its mode was answered then (or by the mode before), and must not move it again.
    """
    found = []
    for event in window:
        name = _signal_name(event)
        if name is None or (since is not None and event.pulse.frame_at < since):
            continue
        found.append((event.pulse.frame_at, event.seq, name))
    found.sort()
    return [HoldSignal(name, frame_at) for frame_at, _, name in found]


def hold_exit(window: Iterable[Event], mode: ModeState) -> list[Action]:
    """The exit to ``HOLD``: ``[Call(hold), EnterMode(HOLD)]``, or ``[]`` with no hold signal.

    The call is made at the frame time of the oldest signal that is newer than ``mode`` (the
    frame time at which the watch entered its mode; every signal counts in the start mode).
    Signals within ``SAME_SECOND_S`` of that one are in the same call: ``signals`` names each
    one once, in order of time. The call has ``from_record`` set only when every one of them
    is the record: a hold that a witness also saw is a detector call (P28).

    The caller returns this list as it is (the call and the move go together, so a late event
    that moves the call time finds the mode already left). Which exit wins when another exit
    is true in the same run is for the caller to say.
    """
    signals = find_hold_signals(window, mode.entered_at)
    if not signals:
        return []
    first = signals[0]
    same = [s for s in signals if (s.at - first.at).total_seconds() <= SAME_SECOND_S]
    names = tuple(dict.fromkeys(s.name for s in same))
    call = Call(CALL_HOLD, first.at, names, from_record=names == (SIGNAL_RECORD,))
    return [call, EnterMode(HOLD)]
