"""Hold signals into ``HOLD`` (build unit U17; design D20, D26, P19, P21, P22, P28, P33).

A pure function for the ``PRE_LAUNCH`` tree and the ``COUNTDOWN`` tree. Both call
``hold_exit(window, mode)`` and return what it gives. No Django import, no clock, no state,
no thread. It never logs a pulse value or a quote, and it puts none in the call.

One signal is enough (P19). There are four:

* the clock witness says ``stopped`` (D20). ``moving`` and ``no_clock`` are no signal (P21);
* the speech witness gives a ``read`` pulse with ``hold`` true (P22);
* the text witness gives a ``text`` pulse with ``hold_card`` true (P33);
* the launch record turns to a Hold status (D26). This signal is marked ``from_record`` (P28).

It also holds the status exit (build unit U28; design D33, A10): ``status_exit`` ends the
watch when the launch record turns to Success, Failure, Partial Failure, TBD or TBC. The runner
joins it in front of the hold rule and in front of the ``HOLD`` tree.

The names below are what this module reads from the witnesses. The witnesses are other units;
the coordinator checks each name against them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from launch_liftoff.engine.actions import Action, Call, EndWatch, EnterMode
from launch_liftoff.engine.decider import ModeState
from launch_liftoff.engine.modes import HOLD
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Event, Pulse, said_at
from launch_liftoff.engine.statuses import (
    FAILURE,
    IN_FLIGHT,
    PARTIAL_FAILURE,
    SUCCESS,
    TBC,
    TBD,
    launch_status_name,
)
from launch_liftoff.engine.statuses import HOLD as HOLD_STATUS

__all__ = [
    "CALL_HOLD",
    "END_STATUSES",
    "LOOK_FRAMES_KEY",
    "STATUS_EXIT_REASON",
    "SAME_SECOND_S",
    "SIGNAL_CLOCK",
    "SIGNAL_RECORD",
    "SIGNAL_SPEECH",
    "SIGNAL_TEXT",
    "HoldSignal",
    "find_hold_signals",
    "hold_exit",
    "in_flight_seen",
    "status_exit",
    "status_exit_reason",
    "status_of_reason",
]

# What a hold call is named, and the names of its signals (the witness names).
CALL_HOLD = "hold"
SIGNAL_CLOCK = "clock"
SIGNAL_SPEECH = "speech"
SIGNAL_TEXT = "text"
SIGNAL_RECORD = "record"

# Clock witness (U12, merged clock.py): witness "clock", the state is the kind.
CLOCK_WITNESS = "clock"
CLOCK_STOPPED_KIND = "stopped"
# Speech witness (U13, merged speech_read.py): witness "speech", kind "read".
SPEECH_WITNESS = "speech"
SPEECH_READ_KIND = "read"
SPEECH_HOLD_KEY = "hold"
# Text witness (U14, merged text.py): witness "text", kind "text".
TEXT_WITNESS = "text"
TEXT_KIND = "text"
TEXT_HOLD_CARD_KEY = "hold_card"
# Record sampler (U8, merged ``witnesses/record.py``).
RECORD_WITNESS = "record"
RECORD_STATUS_KIND = "record.status"
RECORD_STATUS_KEY = "new"
RECORD_BASELINE_KIND = "record.baseline"
RECORD_BASELINE_STATUS_KEY = "status"
# Look witness (U11, U23, ``witnesses/look.py``): witness "look", kind "look", ``yes`` in the
# value, and ``slow`` set by the slow witness. The trees read these names from here (the witness
# module loads the picture code, which the trees must not); a test compares the two.
LOOK_WITNESS = "look"
LOOK_KIND = "look"
LOOK_YES_KEY = "yes"
LOOK_SLOW_KEY = "slow"
# The number of frames in the strip of the look (Tasks#2176). A look that has fewer than
# ``look_frames`` has black tiles and does not count for a liftoff. A look without the key (an
# event file from before the key) counts as full.
LOOK_FRAMES_KEY = "frames"

# D33 and A10: these statuses end the watch. Hold and Go for Launch end nothing; In Flight starts
# the limit of D34 (the runner reads it with ``in_flight_seen``).
END_STATUSES = frozenset({SUCCESS, FAILURE, PARTIAL_FAILURE, TBD, TBC})
# The reason of the ``EndWatch`` that a status exit gives: ``status_exit:<status>``.
STATUS_EXIT_REASON = "status_exit"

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

    The time of a signal is ``pulses.said_at``: for speech, when the words were spoken.
    ``since`` drops the signals whose time is before it: a signal from before the watch
    entered its mode was answered then (or by the mode before), and must not move it again.
    """
    found = []
    for event in window:
        name = _signal_name(event)
        if name is None or (since is not None and said_at(event.pulse) < since):
            continue
        found.append((said_at(event.pulse), event.seq, name))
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


def status_exit_reason(status: str) -> str:
    """The ``EndWatch`` reason for an end status: ``status_exit:Success`` for example."""
    return f"{STATUS_EXIT_REASON}:{status}"


def status_of_reason(reason: str) -> str | None:
    """The status in a ``status_exit`` reason, or None when ``reason`` is not one."""
    head, sep, status = reason.partition(":")
    return status if head == STATUS_EXIT_REASON and sep and status else None


def _record_status(pulse: Pulse) -> str | None:
    """The engine's name for the status in a ``record.status`` pulse, or None."""
    if pulse.witness != RECORD_WITNESS or pulse.kind != RECORD_STATUS_KIND:
        return None
    raw = pulse.value.get(RECORD_STATUS_KEY)
    return launch_status_name(raw) if isinstance(raw, str) else None


def in_flight_seen(pulse: Pulse) -> bool:
    """True when ``pulse`` is a ``record.status`` pulse that turns the launch to In Flight."""
    return _record_status(pulse) == IN_FLIGHT


def status_exit(
    window: Iterable[Event], mode: ModeState, params: EngineParams | None = None
) -> list[Action]:
    """``[EndWatch("status_exit:<status>")]`` for the oldest end status in the window, else ``[]``.

    It is a tree-shaped rule for ``PRE_LAUNCH``, ``COUNTDOWN`` and ``HOLD`` (D33): the status of
    the record turned to Success, Failure, Partial Failure (A10), TBD or TBC. Hold and Go for
    Launch give nothing. The mode and the params are not read; the shape lets ``compose`` join it.
    """
    found = []
    for event in window:
        status = _record_status(event.pulse)
        if status in END_STATUSES:
            found.append((event.pulse.frame_at, event.seq, status))
    if not found:
        return []
    return [EndWatch(status_exit_reason(min(found)[2]))]
