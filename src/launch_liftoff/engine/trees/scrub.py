"""A scrub in any mode (Tasks#1862). Pure functions, no Django import, no clock, no state.

A scrub can come in any way, so the detector judges by evidence and not by order:

* The first called-off read of the speech witness, in any mode, is a *notice*, not a scrub:
  ``Call("scrub_pending")``. The watch moves to ``HOLD`` and goes on looking (``pending_rule``
  for ``PRE_LAUNCH`` and ``COUNTDOWN``, ``pending_call_in_hold`` for a ``HOLD`` that is on).
* A second, independent signal makes it final (``confirmations``): the words said again in a
  later sentence, a scrub card, Launch Library moving the NET to another day, or the source
  saying that the broadcast ended. A stopped or missing clock is not one: a real hold stops the
  clock too.
* If the count resumes first, the watch posts ``Call("count_resumed")`` and goes back to
  ``COUNTDOWN`` (``hold.py``).

"Not confirmed" is a state that outlives the 30 s window of the decider, so it lives in the calls
that the decider has returned (``ModeState.calls``): a ``scrub_pending`` call with no
``count_resumed`` call after it. The first called-off read is not kept anywhere else.

The tree never logs a pulse value or a quote and puts none in a call.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

from launch_liftoff.engine.actions import Action, Call, EnterMode
from launch_liftoff.engine.decider import ModeState
from launch_liftoff.engine.modes import HOLD
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Event, Pulse, said_at
from launch_liftoff.engine.trees.signals import (
    RECORD_WITNESS,
    SIGNAL_RECORD,
    SIGNAL_SPEECH,
    SIGNAL_TEXT,
    SPEECH_READ_KIND,
    SPEECH_WITNESS,
    TEXT_KIND,
    TEXT_WITNESS,
)
from launch_liftoff.timeutil import iso, parse_iso, to_utc

__all__ = [
    "CALL_COUNT_RESUMED",
    "CALL_SCRUB",
    "CALL_SCRUB_PENDING",
    "LEVEL_HIGH",
    "LEVEL_MEDIUM",
    "SCRUB_CARD_WINDOW_S",
    "SIGNAL_STREAM",
    "Confirmation",
    "Pending",
    "broadcast_ended",
    "confirmations",
    "count_resumed_call",
    "first_called_off",
    "net_to_another_day",
    "pending",
    "pending_call_in_hold",
    "pending_rule",
    "restored_call",
    "saved_state",
    "scrub_call",
]

# What the calls are named. ``scrub`` is the final call and still ends the row.
CALL_SCRUB = "scrub"
CALL_SCRUB_PENDING = "scrub_pending"
CALL_COUNT_RESUMED = "count_resumed"
LEVEL_MEDIUM = "medium"
LEVEL_HIGH = "high"

# "In the same minute" (D18): a scrub card that shows this long before the called-off words is
# still their second signal. A card after the words has no time limit (Tasks#1862).
SCRUB_CARD_WINDOW_S = 60.0

SPEECH_CALLED_OFF_KEY = "called_off"
SPEECH_PLACED_KEY = "placed"  # in a read pulse: False when the quote was not found in the words
SPEECH_QUOTE_END_KEY = "quote_end"  # in a read pulse: the end of the quoted words (ISO text)
TEXT_SCRUB_CARD_KEY = "scrub_card"
RECORD_NET_KIND = "record.net"
STREAM_WITNESS = "stream_live"
STREAM_LOST_KIND = "stream_lost"
STREAM_ENDED_STATUS = "ended"  # the source says the broadcast is over, not a stall or a replay
SIGNAL_STREAM = "stream"
QUOTE_END_KEY = "quote_end"  # in the detail of a ``scrub_pending`` call


@dataclass(frozen=True)
class Pending:
    """A scrub that was called and is not confirmed: the time of the first called-off words
    and the end of that sentence (the second words must start after it)."""

    at: datetime
    quote_end: datetime


@dataclass(frozen=True)
class Confirmation:
    """One second signal: its frame time, the signal that names it and whether it is not speech."""

    at: datetime
    signal: str
    independent: bool


def pending(calls: Iterable[Call]) -> Pending | None:
    """The open "scrub called, not confirmed" state, or None.

    It is open from a ``scrub_pending`` call until the next ``count_resumed`` call.
    """
    found: Pending | None = None
    for call in calls:
        if call.kind == CALL_SCRUB_PENDING:
            end = _quote_end(call)
            found = Pending(call.at, end if end is not None and end >= call.at else call.at)
        elif call.kind == CALL_COUNT_RESUMED:
            found = None
    return found


def _quote_end(call: Call) -> datetime | None:
    raw = call.detail.get(QUOTE_END_KEY)
    try:
        return to_utc(parse_iso(raw)) if isinstance(raw, str) else None
    except ValueError:
        return None


def _resumed_floor(calls: Iterable[Call]) -> datetime | None:
    """The time of the newest ``count_resumed`` call: a read at or before it belongs to the scrub
    that the count resuming answered."""
    return max((c.at for c in calls if c.kind == CALL_COUNT_RESUMED), default=None)


def _is_called_off(event: Event) -> bool:
    pulse = event.pulse
    return (
        pulse.witness == SPEECH_WITNESS
        and pulse.kind == SPEECH_READ_KIND
        and pulse.value.get(SPEECH_CALLED_OFF_KEY) is True
    )


def first_called_off(window: Iterable[Event], calls: Sequence[Call]) -> Event | None:
    """The earliest called-off read that is newer than the last time the count resumed, or None."""
    floor = _resumed_floor(calls)
    found = [e for e in window if _is_called_off(e) and (floor is None or said_at(e.pulse) > floor)]
    return min(found, key=lambda e: (said_at(e.pulse), e.seq), default=None)


def saved_state(found: Pending | None) -> dict[str, str] | None:
    """The open scrub as the runner saves it in the engine state (ISO times only), or None."""
    if found is None:
        return None
    return {"at": iso(found.at), "quote_end": iso(found.quote_end)}


def restored_call(saved: object) -> Call | None:
    """The ``scrub_pending`` call that an open scrub saved by ``saved_state`` stands for, or None
    when ``saved`` is missing or damaged (an engine state from before Tasks#1862 has none). A
    restart seeds the decider with it, so the watch still knows that a scrub is not confirmed."""
    if not isinstance(saved, dict):
        return None
    try:
        at = to_utc(parse_iso(saved["at"]))
        end = to_utc(parse_iso(saved["quote_end"]))
    except (KeyError, TypeError, ValueError):
        return None
    return Call(CALL_SCRUB_PENDING, at, (SIGNAL_SPEECH,), {QUOTE_END_KEY: iso(max(end, at))})


def _pending_call(first: Event) -> Call:
    end = first.pulse.value.get(SPEECH_QUOTE_END_KEY)
    detail = {QUOTE_END_KEY: end} if isinstance(end, str) else {}
    return Call(CALL_SCRUB_PENDING, said_at(first.pulse), (SIGNAL_SPEECH,), detail)


def pending_rule(window: tuple[Event, ...], mode: ModeState, params: EngineParams) -> list[Action]:
    """``PRE_LAUNCH`` and ``COUNTDOWN``: the first called-off read gives ``scrub_pending`` and the
    move to ``HOLD``. A tree-shaped rule: ``prelaunch.compose`` joins it."""
    first = first_called_off(window, mode.calls)
    if first is None or pending(mode.calls) is not None:
        return []
    return [_pending_call(first), EnterMode(HOLD)]


def pending_call_in_hold(window: Iterable[Event], mode: ModeState) -> list[Action]:
    """``HOLD`` with no scrub open: a called-off read gives ``scrub_pending`` and no move (the
    watch is in ``HOLD``). ``[]`` when there is none, or one is already open."""
    first = first_called_off(window, mode.calls)
    if first is None or pending(mode.calls) is not None:
        return []
    return [_pending_call(first)]


def _is_scrub_card(event: Event) -> bool:
    pulse = event.pulse
    return (
        pulse.witness == TEXT_WITNESS
        and pulse.kind == TEXT_KIND
        and pulse.value.get(TEXT_SCRUB_CARD_KEY) is True
    )


def net_to_another_day(event: Event) -> bool:
    """True for a ``record.net`` pulse that puts the NET on another UTC day than the old NET."""
    pulse = event.pulse
    if pulse.witness != RECORD_WITNESS or pulse.kind != RECORD_NET_KIND:
        return False
    try:
        old = to_utc(parse_iso(pulse.value["old"]))
        new = to_utc(parse_iso(pulse.value["new"]))
    except (KeyError, TypeError, ValueError):
        return False
    return old.date() != new.date()


def broadcast_ended(pulse: Pulse) -> bool:
    """True for a ``stream_lost`` pulse that says the broadcast ended."""
    return (
        pulse.witness == STREAM_WITNESS
        and pulse.kind == STREAM_LOST_KIND
        and pulse.value.get("status") == STREAM_ENDED_STATUS
    )


def confirmations(
    window: Iterable[Event], found: Pending, calls: Sequence[Call]
) -> list[Confirmation]:
    """The second signals for the open scrub ``found``, oldest first.

    * words again: a called-off read whose quote is placed in the audio and starts after the end
      of the first sentence. The same sentence read twice is one signal, so it never counts;
    * a scrub card: any time after the first words, or up to ``SCRUB_CARD_WINDOW_S`` before them;
    * a record pulse that moves the NET to another day (a move on the same day is a delay and
      is no signal);
    * the source saying the broadcast ended (``stream_lost`` with status ``ended``).

    A stopped or missing clock is no signal. Only a signal newer than the last resume counts.
    """
    floor = _resumed_floor(calls)
    out: list[Confirmation] = []
    for event in window:
        at = said_at(event.pulse)  # for speech: when the words were spoken
        if floor is not None and at <= floor:
            continue
        if _is_called_off(event):
            placed = event.pulse.value.get(SPEECH_PLACED_KEY) is not False
            if placed and at > found.quote_end:
                out.append(Confirmation(at, SIGNAL_SPEECH, False))
        elif _is_scrub_card(event):
            if (found.at - at).total_seconds() <= SCRUB_CARD_WINDOW_S:
                out.append(Confirmation(at, SIGNAL_TEXT, True))
        elif net_to_another_day(event):
            if at >= found.at:
                out.append(Confirmation(at, SIGNAL_RECORD, True))
        elif broadcast_ended(event.pulse) and at >= found.at:
            out.append(Confirmation(at, SIGNAL_STREAM, True))
    return sorted(out, key=lambda c: c.at)


def scrub_call(found: Pending, signals: Sequence[Confirmation]) -> Call:
    """The final ``scrub`` call: timed at the first words, with the speech signal first and each
    second signal once. The level is ``high`` when a signal that is not speech agrees, ``medium``
    when the second signal is the words again."""
    names = dict.fromkeys((SIGNAL_SPEECH, *(c.signal for c in signals)))
    level = LEVEL_HIGH if any(c.independent for c in signals) else LEVEL_MEDIUM
    return Call(CALL_SCRUB, found.at, tuple(names), {"level": level})


def count_resumed_call(at: datetime, signal: str, found: Pending) -> Call:
    """The ``count_resumed`` call: timed at the resume signal, with the signal that gave it."""
    return Call(CALL_COUNT_RESUMED, at, (signal,), {"scrub_at": iso(found.at)})
