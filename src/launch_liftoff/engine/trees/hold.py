"""The ``HOLD`` tree (build unit U19; design D18, D21, D22, P23, P29, P30; Tasks#1862).

A pure function, ``hold_tree(window, mode, params)``. No Django import, no clock, no state, no
thread. It never logs a pulse value or a quote, and it puts none in a call.

A scrub is a notice first and a call second (Tasks#1862, ``scrub.py``). In ``HOLD`` with no scrub
open, a called-off read gives ``Call(scrub_pending)`` and the watch stays in ``HOLD``: one read is
never the scrub call. With a scrub open ("called, not confirmed") four things can end the hold:

* a scrub is confirmed by a second signal: the words again in a later sentence, a scrub card in
  the same minute, a NET move to another day, or the end of the broadcast. It gives
  ``Call(scrub)`` and ``SCRUBBED``. The level is ``high`` when a signal that is not speech agrees
  and ``medium`` when the second signal is the words again;
* the count is on again: the clock ``moving`` after a ``stopped`` (D21), a spoken ``resumed``
  (P23) or a slow look that says yes gives ``COUNTDOWN``; so does a clock that only runs,
  with no scrub open (see below). With a scrub open it also gives
  ``Call(count_resumed)``, so the watch says that the scrub was a false alarm;
* the NET changes in the record (D22): ``EndWatch("net_moved")`` and the mode ``ENDED`` (P30). A
  move to another day while a scrub is open is the second signal and gives the scrub;
* a liftoff, while a scrub is open: the look runs each second then (the runner starts the look of
  ``COUNTDOWN`` beside the slow look) and two yes looks in a row inside the climb span give
  ``Call(liftoff)`` and ``LIFTOFF_CONFIRMED``, by the rule of ``COUNTDOWN`` (``liftoff_rule``).
  No new mode: a scrub that is not confirmed must not make the liftoff slower;
* a slow look says yes (U23, P24, D36, guess G20): ``COUNTDOWN``, with no call. A climb is called
  only in ``COUNTDOWN`` (P34) and by two yes in a row (P6), so one slow yes only opens the mode
  where the look runs each second. The look witness of ``HOLD`` runs at ``hold_look_every_s``.
  A look counts for nothing when the newest clock state at its frame is ``stopped``: one yes on
  old footage must not end a hold that the clock still shows (Tasks#2155).

When more than one is in the window, the one with the earlier frame time wins (P29).

The count is on again only by a signal that is newer than every clock stop and spoken hold in
the window. A hold card and the Hold status of the record do not count there: the card is read
again every few seconds and the status can lag, and a spoken reply is handled after its words
were said, so both would look newer than the words. ``COUNTDOWN`` then counts from after the
newest hold signal of every kind (``EnterMode.at``). So a hold signal that the resume answered
does not move the watch back to ``HOLD``, also when the event that brought the resume is a read
of older words, and a card or status that comes later holds the count again (Tasks#1862). With a
scrub open a spoken ``resumed`` counts only when its words are after the words of the scrub.

Two rules hold for every signal:

* A signal older than ``mode.entered_at`` is ignored (for speech the time of the words counts,
  ``pulses.said_at``): it belongs to the time before the hold
  (the same rule as ``signals.hold_exit``). A look is ignored too when it is at the entry
  itself: the look that was running when the hold began says nothing about the count after it.
* A clock that stopped in the hold (a ``stopped`` pulse not older than the hold) resumes at the
  first ``moving`` after it. The runner must put ``stopped`` in ``keep_latest``
  (``KEEP_LATEST``), or that pulse leaves the window after 30 s and a long hold never sees it.
  A hold can also start from speech, a text card or the record while the clock never stops; its
  witness then pulses ``moving`` at every read. With no ``stopped`` in the hold and no scrub
  open, ``moving`` counts only as a run of ``hold_clock_run_s`` after the newest hold signal of
  every kind (Tasks#2151): a card that stays up keeps the hold, and one ``moving`` is no resume.
  With a scrub open a run is not enough, for a resume then tells users that the count resumed.
  With a scrub open there is one more case (Tasks#1862): the clock stops, the words are said, the
  clock moves, and only then the reply comes. The hold starts at the words, so that stop is older
  than the hold. A ``moving`` pulse whose ``restarted_at`` is after the words gives the resume.
  It must be newer than the reply: the watch can be in ``COUNTDOWN`` again when the reply comes,
  and a move to ``HOLD`` and back in one event is a loop that the decider refuses.
  The tree does not take the old ``stopped`` pulse for this: it stays in the window also when the
  clock moved again before the words, and the ``moving`` pulses that show it are gone by then.

The call is returned together with its mode change, so a late event that moves the time of the
call finds the mode already left.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

from launch_liftoff.engine.actions import Action, Call, EndWatch, EnterMode
from launch_liftoff.engine.decider import ModeState
from launch_liftoff.engine.modes import COUNTDOWN, HOLD, SCRUBBED
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import RESTARTED_AT_KEY, Event, said_at
from launch_liftoff.engine.table import TreeRegistry
from launch_liftoff.engine.trees import scrub
from launch_liftoff.engine.trees.countdown import LOOK_KIND, LOOK_WITNESS, YES_KEY, liftoff_rule
from launch_liftoff.engine.trees.scrub import (
    CALL_SCRUB,
    LEVEL_HIGH,
    LEVEL_MEDIUM,
    RECORD_NET_KIND,
    SCRUB_CARD_WINDOW_S,
    SPEECH_CALLED_OFF_KEY,
    TEXT_SCRUB_CARD_KEY,
    Pending,
)
from launch_liftoff.engine.trees.signals import (
    CLOCK_STOPPED_KIND,
    CLOCK_WITNESS,
    RECORD_WITNESS,
    SIGNAL_CLOCK,
    SIGNAL_SPEECH,
    SPEECH_READ_KIND,
    SPEECH_WITNESS,
    find_hold_signals,
)
from launch_liftoff.timeutil import utc_or_none

__all__ = [
    "CALL_SCRUB",
    "END_NET_MOVED",
    "KEEP_LATEST",
    "LEVEL_HIGH",
    "LEVEL_MEDIUM",
    "SCRUB_CARD_WINDOW_S",
    "SIGNAL_LOOK",
    "SPEECH_CALLED_OFF_KEY",
    "TEXT_SCRUB_CARD_KEY",
    "TREE_NAME",
    "hold_tree",
    "register",
]

# The tree name that the mode table uses for the HOLD row.
TREE_NAME = "hold"

# What the tree returns.
END_NET_MOVED = "net_moved"
SIGNAL_LOOK = "look"  # the signal name of a slow look that opens the count again

# Witness names and kinds that U17 (signals.py) already holds are imported; the rest are new here.
# The witnesses are other units; tests compare the names with them.
CLOCK_MOVING_KIND = "moving"
CLOCK_NO_CLOCK_KIND = "no_clock"
CLOCK_STATE_KINDS = (CLOCK_STOPPED_KIND, CLOCK_MOVING_KIND, CLOCK_NO_CLOCK_KIND)
# Clock reads come each 2 s. With no ``moving`` for longer than this the clock was hidden or
# unreadable, and the run of a moving clock starts again (Tasks#2151).
_RUN_GAP_S = 10.0
SPEECH_RESUMED_KEY = "resumed"
LOOK_SLOW_KEY = "slow"  # in the value of a look of the slow witness (look.SLOW_KEY)

# Pulse kinds the runner must pass to ``Decider(keep_latest=...)``: the newest ``stopped`` stays
# in the window past the late limit, because the clock pulses it once and a hold can last
# minutes. The newest ``no_clock`` stays too: the slow look asks which clock state is the newest,
# and an old ``stopped`` must not look newest when the clock has left the screen. ``moving``, the
# speech and the NET are read at the event, so they need no keep.
KEEP_LATEST = (CLOCK_STOPPED_KIND, CLOCK_NO_CLOCK_KIND)

# The exits, in the order that settles two at the same frame time (P29 gives no rule for a
# tie; a guess): a scrub is a call and the record wants it, so it goes first; a NET move ends
# the watch; the count on again comes last.
_RANK_LIFTOFF = 0
_RANK_SCRUB = 1
_RANK_NET = 2
_RANK_RESUME = 3
_RANK_LOOK = 4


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
    return since is None or said_at(event.pulse) >= since


def _flag(event: Event, witness: str, kind: str, key: str) -> bool:
    return _is(event, witness, kind) and event.pulse.value.get(key) is True


def _scrub_exit(window: tuple[Event, ...], found: Pending, mode: ModeState) -> _Exit | None:
    """The scrub call, when a second signal confirms the scrub that is open."""
    confirmed = scrub.confirmations(window, found, mode.calls)
    if not confirmed:
        return None
    call = scrub.scrub_call(found, confirmed)
    return _Exit(confirmed[0].at, _RANK_SCRUB, (call, EnterMode(SCRUBBED)))


def _liftoff_exit(window: tuple[Event, ...], mode: ModeState, params: EngineParams) -> _Exit | None:
    """The liftoff call of ``COUNTDOWN`` while a scrub is open (the note of a pair outside the
    climb span is dropped here: ``COUNTDOWN`` gives it, and this mode is not the place). Both
    looks run then: the pair is two looks of the fast one, so a slow look between them does not
    break it (``_look_exit`` reads the slow one)."""
    fast = tuple(e for e in window if not _flag(e, LOOK_WITNESS, LOOK_KIND, LOOK_SLOW_KEY))
    actions = liftoff_rule(fast, mode, params)
    if not any(isinstance(action, EnterMode) for action in actions):
        return None
    call = actions[0]
    assert isinstance(call, Call)
    return _Exit(call.at, _RANK_LIFTOFF, tuple(actions))


def _net_exit(
    window: tuple[Event, ...], since: datetime | None, found: Pending | None = None
) -> _Exit | None:
    """``EndWatch("net_moved")`` for the first NET change after the entry. With a scrub open, a
    move to another day is the second signal of the scrub (``_scrub_exit``), not a NET move."""
    moved = [
        e
        for e in window
        if _is(e, RECORD_WITNESS, RECORD_NET_KIND)
        and _fresh(e, since)
        and not (found is not None and e.pulse.frame_at >= found.at and scrub.net_to_another_day(e))
    ]
    if not moved:
        return None
    first = min(moved, key=lambda e: (e.pulse.frame_at, e.seq))
    return _Exit(first.pulse.frame_at, _RANK_NET, (EndWatch(END_NET_MOVED),))


def _restarted_after(event: Event, at: datetime) -> bool:
    """True when the clock of this ``moving`` pulse started to move again after ``at``."""
    restarted = utc_or_none(event.pulse.value.get(RESTARTED_AT_KEY))
    return restarted is not None and restarted > at


def _held_until(window: tuple[Event, ...]) -> datetime | None:
    """The time of the newest clock stop or spoken hold in the window: a resume signal must be
    newer. A card or a record status only repeats a state, so it is no newer hold."""
    events = (SIGNAL_CLOCK, SIGNAL_SPEECH)
    return max((s.at for s in find_hold_signals(window) if s.name in events), default=None)


def _resume_floor(window: tuple[Event, ...], found: Pending | None) -> datetime | None:
    """A resume signal must be newer than this: the newest hold that still stands and, with a
    scrub open, the scrub words."""
    floors = (_held_until(window), None if found is None else found.at)
    return max((at for at in floors if at is not None), default=None)


def _ran_at(window: tuple[Event, ...], since: datetime | None, run_s: float) -> datetime | None:
    """The first ``moving`` at which the clock has run for ``run_s`` with no gap, counted after
    the entry and the newest hold signal of every kind."""
    held = max((s.at for s in find_hold_signals(window)), default=None)
    moving = sorted(
        e.pulse.frame_at
        for e in window
        if _is(e, CLOCK_WITNESS, CLOCK_MOVING_KIND) and _fresh(e, since)
    )
    first = last = None
    for at in moving:
        if held is not None and at <= held:
            continue
        if last is None or (at - last).total_seconds() > _RUN_GAP_S:
            first = at
        last = at
        if (at - first).total_seconds() >= run_s:
            return at
    return None


def _resume_times(
    window: tuple[Event, ...],
    since: datetime | None,
    found: Pending | None,
    params: EngineParams,
) -> list[tuple[datetime, str]]:
    """Times at which the count is on again, oldest first, each with its signal name (for speech
    the time of the words)."""
    times = [
        (said_at(e.pulse), SIGNAL_SPEECH)
        for e in window
        if _flag(e, SPEECH_WITNESS, SPEECH_READ_KIND, SPEECH_RESUMED_KEY)
        and _fresh(e, since)
        and (found is None or said_at(e.pulse) > found.at)
    ]
    stops = [
        e.pulse.frame_at
        for e in window
        if _is(e, CLOCK_WITNESS, CLOCK_STOPPED_KIND) and _fresh(e, since)
    ]
    if stops:
        stopped_at = min(stops)
        times += [
            (e.pulse.frame_at, SIGNAL_CLOCK)
            for e in window
            if _is(e, CLOCK_WITNESS, CLOCK_MOVING_KIND) and e.pulse.frame_at > stopped_at
        ]
    elif found is None:  # no stop in this hold: the clock only runs
        ran = _ran_at(window, since, params.hold_clock_run_s)
        if ran is not None:
            times.append((ran, SIGNAL_CLOCK))
    if found is not None:  # a stop from before the words; the clock moved again after them
        replies = [
            e.pulse.frame_at
            for e in window
            if _flag(e, SPEECH_WITNESS, SPEECH_READ_KIND, SPEECH_CALLED_OFF_KEY)
        ]
        replied = max(replies, default=None)
        times += [
            (e.pulse.frame_at, SIGNAL_CLOCK)
            for e in window
            if _is(e, CLOCK_WITNESS, CLOCK_MOVING_KIND)
            and (replied is None or e.pulse.frame_at > replied)
            and _restarted_after(e, found.at)
        ]
    floor = _resume_floor(window, found)
    return sorted(t for t in times if floor is None or t[0] > floor)


def _count_on(
    window: tuple[Event, ...], at: datetime, signal: str, found: Pending | None
) -> tuple[Action, ...]:
    """The move back to ``COUNTDOWN``. With a scrub open it brings ``Call(count_resumed)``.

    ``COUNTDOWN`` counts from ``at``, or from just after the newest hold signal when that is
    later: every hold signal in the window is answered."""
    answered = [s.at + timedelta(microseconds=1) for s in find_hold_signals(window)]
    move = EnterMode(COUNTDOWN, max([at, *answered]))
    if found is None:
        return (move,)
    return (scrub.count_resumed_call(at, signal, found), move)


def _resume_exit(
    window: tuple[Event, ...],
    since: datetime | None,
    found: Pending | None,
    params: EngineParams,
) -> _Exit | None:
    times = _resume_times(window, since, found, params)
    if not times:
        return None
    at, signal = times[0]
    return _Exit(at, _RANK_RESUME, _count_on(window, at, signal, found))


def _clock_stands(window: tuple[Event, ...], at: datetime) -> bool:
    """True when the newest clock state at ``at`` is ``stopped`` (a failed read is no state)."""
    states = [
        e
        for e in window
        if e.pulse.witness == CLOCK_WITNESS
        and e.pulse.kind in CLOCK_STATE_KINDS
        and e.pulse.frame_at <= at
    ]
    if not states:
        return False
    return max(states, key=lambda e: (e.pulse.frame_at, e.seq)).pulse.kind == CLOCK_STOPPED_KIND


def _look_exit(
    window: tuple[Event, ...], since: datetime | None, found: Pending | None
) -> _Exit | None:
    """The first slow look that says yes after the entry into the hold: ``COUNTDOWN``.

    Only a look marked ``slow`` counts: the slow witness runs in ``HOLD`` and nothing else makes
    that mark. "After" is strict: a look stamped at the entry frame is not newer than the hold
    signal. A look while the clock stands does not count (``_clock_stands``)."""
    floor = _resume_floor(window, found)
    yes = [
        e.pulse.frame_at
        for e in window
        if _flag(e, LOOK_WITNESS, LOOK_KIND, YES_KEY)
        and e.pulse.value.get(LOOK_SLOW_KEY) is True
        and (since is None or e.pulse.frame_at > since)
        and (floor is None or e.pulse.frame_at > floor)
        and not _clock_stands(window, e.pulse.frame_at)
    ]
    if not yes:
        return None
    return _Exit(min(yes), _RANK_LOOK, _count_on(window, min(yes), SIGNAL_LOOK, found))


def hold_tree(
    window: Iterable[Event], mode: ModeState, params: EngineParams | None = None
) -> list[Action]:
    """The decision tree of ``HOLD``: the earliest exit in the window, or ``[]``.

    With no scrub open, a called-off read gives ``Call(scrub_pending)`` first (the watch stays in
    ``HOLD``; a second signal that is already in the window follows it in the same list). Then it
    returns ``[Call(liftoff), EnterMode(LIFTOFF_CONFIRMED)]`` (a scrub is open and two yes looks
    in a row show the climb), ``[Call(scrub), EnterMode(SCRUBBED)]`` (a second signal confirms an
    open scrub), ``[EnterMode(COUNTDOWN)]`` (the count is on again, or a slow look said yes; with a
    scrub open also ``Call(count_resumed)`` first) or
    ``[EndWatch("net_moved")]``. It returns nothing in any other mode.
    """
    if mode.name != HOLD:
        return []
    events = tuple(window)
    params = params or EngineParams()
    found = scrub.pending(mode.calls)
    started: list[Action] = []
    if found is None:
        # The first called-off read: the notice. The signals already in the window are looked at
        # in the same run (a scrub card that came first is a second signal), as in the run that
        # follows the move of ``scrub.pending_rule`` into ``HOLD``.
        started = scrub.pending_call_in_hold(events, mode)
        found = scrub.pending(a for a in started if isinstance(a, Call))
    candidates = (
        _liftoff_exit(events, mode, params) if found is not None else None,
        _scrub_exit(events, found, mode) if found is not None else None,
        _net_exit(events, mode.entered_at, found),
        _resume_exit(events, mode.entered_at, found, params),
        _look_exit(events, mode.entered_at, found),
    )
    exits = [found_exit for found_exit in candidates if found_exit is not None]
    if not exits:
        return started
    return [*started, *min(exits, key=lambda e: e.order).actions]


def register(registry: TreeRegistry) -> None:
    """Register ``hold_tree`` under the name the mode table uses."""
    registry.register(TREE_NAME, hold_tree)
