"""The ``HOLD`` tree (build unit U19; design D18, D21, D22, P23, P29, P30).

A pure function, ``hold_tree(window, mode, params)``. No Django import, no clock, no state, no
thread. It never logs a pulse value or a quote, and it puts none in a call.

Four things end a hold:

* a scrub (D18): a speech ``read`` with ``called_off`` gives ``Call(scrub)`` and ``SCRUBBED``.
  The level is ``medium``; a text ``scrub_card`` in the same minute makes it ``high``;
* the count is on again: the clock ``moving`` after a ``stopped`` (D21), or a spoken
  ``resumed`` (P23), gives ``COUNTDOWN``;
* the NET changes in the record (D22): ``EndWatch("net_moved")`` and the mode ``ENDED`` (P30);
* a slow look says yes (U23, P24, D36, guess G20): ``COUNTDOWN``, with no call. A climb is called
  only in ``COUNTDOWN`` (P34) and by two yes in a row (P6), so one slow yes only opens the mode
  where the look runs each second. The look witness of ``HOLD`` runs at ``hold_look_every_s``.

When more than one is in the window, the one with the earlier frame time wins (P29).

Two rules hold for every signal:

* A signal older than ``mode.entered_at`` is ignored: it belongs to the time before the hold
  (the same rule as ``signals.hold_exit``). A look is ignored too when it is at the entry
  itself: the look that was running when the hold began says nothing about the count after it.
* The clock is a resume signal only when it stopped first. A hold can start from speech, a text
  card or the record while the clock on screen never stops; its witness then pulses ``moving``
  at every read, and the tree must not read that as "the count is on again", or the two modes
  would swap for ever. So ``moving`` counts only when a ``stopped`` pulse (not older than the
  hold) came before it. A hold with no ``stopped`` clock ends by a spoken ``resumed``, a NET
  change or a scrub. The runner must put ``stopped`` in ``keep_latest`` (``KEEP_LATEST``),
  or the ``stopped`` pulse leaves the window after 30 s and a long hold never resumes.

The call is returned together with its mode change, so a late event that moves the time of the
call finds the mode already left.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from launch_liftoff.engine.actions import Action, Call, EndWatch, EnterMode
from launch_liftoff.engine.decider import ModeState
from launch_liftoff.engine.modes import COUNTDOWN, HOLD, SCRUBBED
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Event
from launch_liftoff.engine.table import TreeRegistry
from launch_liftoff.engine.trees.countdown import LOOK_KIND, LOOK_WITNESS, YES_KEY
from launch_liftoff.engine.trees.signals import (
    CLOCK_STOPPED_KIND,
    CLOCK_WITNESS,
    RECORD_WITNESS,
    SIGNAL_SPEECH,
    SIGNAL_TEXT,
    SPEECH_READ_KIND,
    SPEECH_WITNESS,
    TEXT_KIND,
    TEXT_WITNESS,
)

__all__ = [
    "CALL_SCRUB",
    "END_NET_MOVED",
    "KEEP_LATEST",
    "LEVEL_HIGH",
    "LEVEL_MEDIUM",
    "SCRUB_CARD_WINDOW_S",
    "TREE_NAME",
    "hold_tree",
    "register",
]

# The tree name that the mode table uses for the HOLD row.
TREE_NAME = "hold"

# What the tree returns.
CALL_SCRUB = "scrub"
END_NET_MOVED = "net_moved"
LEVEL_MEDIUM = "medium"
LEVEL_HIGH = "high"

# "In the same minute" (D18): a scrub card this close to the called-off words, before or after,
# lifts the level. A guess: the design gives the word "minute" and no number. The decider keeps
# events for 30 s unless the runner raises its ``late_limit_s``, so a card older than that is
# gone from the window.
SCRUB_CARD_WINDOW_S = 60.0

# Witness names and kinds that U17 (signals.py) already holds are imported; the rest are new here.
# The witnesses are other units; tests compare the names with them.
CLOCK_MOVING_KIND = "moving"
SPEECH_RESUMED_KEY = "resumed"
SPEECH_CALLED_OFF_KEY = "called_off"
TEXT_SCRUB_CARD_KEY = "scrub_card"
RECORD_NET_KIND = "record.net"
LOOK_SLOW_KEY = "slow"  # in the value of a look of the slow witness (look.SLOW_KEY)

# Pulse kinds the runner must pass to ``Decider(keep_latest=...)``: the newest ``stopped`` stays
# in the window past the late limit, because the clock pulses it once and a hold can last
# minutes. ``moving``, the speech and the NET are read at the event, so they need no keep.
KEEP_LATEST = (CLOCK_STOPPED_KIND,)

# The exits, in the order that settles two at the same frame time (P29 gives no rule for a
# tie; a guess): a scrub is a call and the record wants it, so it goes first; a NET move ends
# the watch; the count on again comes last.
_RANK_SCRUB = 0
_RANK_NET = 1
_RANK_RESUME = 2
_RANK_LOOK = 3


@dataclass(frozen=True)
class _Exit:
    at: datetime
    rank: int
    actions: tuple[Action, ...]

    @property
    def order(self) -> tuple[datetime, int]:
        return (self.at, self.rank)


def _is(event: Event, witness: str, kind: str) -> bool:
    return event.pulse.witness == witness and event.pulse.kind == kind


def _fresh(event: Event, since: datetime | None) -> bool:
    """False for a signal older than the entry into the mode."""
    return since is None or event.pulse.frame_at >= since


def _flag(event: Event, witness: str, kind: str, key: str) -> bool:
    return _is(event, witness, kind) and event.pulse.value.get(key) is True


def _scrub_exit(window: tuple[Event, ...], since: datetime | None) -> _Exit | None:
    called = [
        e
        for e in window
        if _flag(e, SPEECH_WITNESS, SPEECH_READ_KIND, SPEECH_CALLED_OFF_KEY) and _fresh(e, since)
    ]
    if not called:
        return None
    first = min(called, key=lambda e: (e.pulse.frame_at, e.seq))
    at = first.pulse.frame_at
    carded = any(
        _flag(e, TEXT_WITNESS, TEXT_KIND, TEXT_SCRUB_CARD_KEY)
        and abs((e.pulse.frame_at - at).total_seconds()) <= SCRUB_CARD_WINDOW_S
        for e in window
    )
    signals = (SIGNAL_SPEECH, SIGNAL_TEXT) if carded else (SIGNAL_SPEECH,)
    level = LEVEL_HIGH if carded else LEVEL_MEDIUM
    call = Call(CALL_SCRUB, at, signals, {"level": level})
    return _Exit(at, _RANK_SCRUB, (call, EnterMode(SCRUBBED)))


def _net_exit(window: tuple[Event, ...], since: datetime | None) -> _Exit | None:
    moved = [e for e in window if _is(e, RECORD_WITNESS, RECORD_NET_KIND) and _fresh(e, since)]
    if not moved:
        return None
    first = min(moved, key=lambda e: (e.pulse.frame_at, e.seq))
    return _Exit(first.pulse.frame_at, _RANK_NET, (EndWatch(END_NET_MOVED),))


def _resume_times(window: tuple[Event, ...], since: datetime | None) -> list[datetime]:
    """Frame times at which the count is on again, oldest first."""
    times = [
        e.pulse.frame_at
        for e in window
        if _flag(e, SPEECH_WITNESS, SPEECH_READ_KIND, SPEECH_RESUMED_KEY) and _fresh(e, since)
    ]
    stops = [
        e.pulse.frame_at
        for e in window
        if _is(e, CLOCK_WITNESS, CLOCK_STOPPED_KIND) and _fresh(e, since)
    ]
    if stops:
        stopped_at = min(stops)
        times += [
            e.pulse.frame_at
            for e in window
            if _is(e, CLOCK_WITNESS, CLOCK_MOVING_KIND) and e.pulse.frame_at > stopped_at
        ]
    return sorted(times)


def _resume_exit(window: tuple[Event, ...], since: datetime | None) -> _Exit | None:
    times = _resume_times(window, since)
    if not times:
        return None
    return _Exit(times[0], _RANK_RESUME, (EnterMode(COUNTDOWN),))


def _look_exit(window: tuple[Event, ...], since: datetime | None) -> _Exit | None:
    """The first slow look that says yes after the entry into the hold: ``COUNTDOWN``, no call.

    Only a look marked ``slow`` counts: the slow witness runs in ``HOLD`` and nothing else makes
    that mark. "After" is strict: a look stamped at the entry frame is not newer than the hold
    signal."""
    yes = [
        e.pulse.frame_at
        for e in window
        if _flag(e, LOOK_WITNESS, LOOK_KIND, YES_KEY)
        and e.pulse.value.get(LOOK_SLOW_KEY) is True
        and (since is None or e.pulse.frame_at > since)
    ]
    if not yes:
        return None
    return _Exit(min(yes), _RANK_LOOK, (EnterMode(COUNTDOWN),))


def hold_tree(
    window: Iterable[Event], mode: ModeState, params: EngineParams | None = None
) -> list[Action]:
    """The decision tree of ``HOLD``: the earliest exit in the window, or ``[]``.

    Returns ``[Call(scrub), EnterMode(SCRUBBED)]``, ``[EnterMode(COUNTDOWN)]`` (the count is on
    again, or a slow look said yes) or ``[EndWatch("net_moved")]``. It returns nothing in any
    other mode: a scrub call is possible only in ``HOLD`` (D18).
    """
    if mode.name != HOLD:
        return []
    events = tuple(window)
    exits = [
        found
        for found in (
            _scrub_exit(events, mode.entered_at),
            _net_exit(events, mode.entered_at),
            _resume_exit(events, mode.entered_at),
            _look_exit(events, mode.entered_at),
        )
        if found is not None
    ]
    if not exits:
        return []
    return list(min(exits, key=lambda e: e.order).actions)


def register(registry: TreeRegistry) -> None:
    """Register ``hold_tree`` under the name the mode table uses."""
    registry.register(TREE_NAME, hold_tree)
