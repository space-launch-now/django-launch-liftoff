"""The ``COUNTDOWN`` decision tree (build unit U15). No Django import, no clock, no state.

Liftoff (P4, P6): two looks in a row that say yes. "In a row" means next to each other in frame
order and not more than ``LOOK_GAP_FACTOR`` look steps apart. The call time is the frame time of
the second yes. A climb counts only from ``climb_before_s`` before to ``climb_after_s`` after the
NET of the newest record pulse (D28); a pair outside that span gives no call and one note (a
``Call`` of kind ``CALL_OUT_OF_SPAN``, so the decider gives it once). The call has no level (O8).
Speech takes no part (P4, P5).

Two guards against a false call (Tasks#2176; the clock is not read by either):

* A look that has fewer than ``look_frames`` frames in its strip (the first looks after the
  witness starts: black tiles) does not count, as a yes or as a no. A look with no ``frames`` key
  (an event file from before the key) counts as full.
* Before the NET, two yes looks are not enough. A pair whose second yes is before the NET needs
  a wire that is on (the light or motion wire, as the exit below reads it) or a third yes in a row;
  the call then comes at the third yes. From the NET on, two yes looks are enough, as before.

A late entry (Tasks#2022, changes D28): when the mode was entered ``climb_after_s`` or more after
the NET (a slow look or a heard count of the late ``PRE_LAUNCH``, or a slow look of ``HOLD``) and
the record status at the entry was Go for Launch, the span runs from the entry to the entry plus
``climb_after_s``, the same time as the exit below. The NET that Launch Library holds is then
known to be wrong, so the entry stands in for it. The status is the one at the entry
(``prelaunch.status_at``): Launch Library often sets In Flight during the climb, and that must not
take the span away. With any other status at the entry (Hold, In Flight and so on) the span is the
one around the NET, as before Tasks#2022.

Exits to ``PRE_LAUNCH``: a record NET pulse after the entry that leaves the NET more than
``net_move_exit_s`` ahead of the newest tick (P15), and ``climb_after_s`` after the NET with no
wire on (D17, P17), counted from the entry when the mode was entered later than that (P16). A wire
is on when its newest ``light`` or ``motion`` pulse in the window says ``on``; with no pulse it is
off. A wire that is on keeps the mode open until it goes off.

A blind wire is not an off wire (Tasks#1960). When the feed of the wires is stalled or has ended,
the wire witness pulses ``light.blind`` and ``motion.blind`` (``witnesses/wires.py``). A wire is
blind while its newest blind pulse came after its newest state pulse (by ``seq``). A blind wire
tells nothing, so the ``climb_after_s`` deadline moves later while any wire is blind, by at most
``BLIND_DEADLINE_EXTRA_S``, counted from the plain deadline (the NET plus ``climb_after_s``, or the
entry plus ``climb_after_s`` when that is later), not from the start of the blindness. After that
the tree leaves ``COUNTDOWN`` as the deadline does, with a ``CALL_BLIND_EXIT`` note that says the
wires were blind. The deadline is the plain one again on the first run after a state pulse follows.
``PRE_LAUNCH`` and ``HOLD`` run no wire and read none, so a blind wire changes nothing there.

The tree runs again on every event with the whole window, so it returns the mode change together
with the call: the decider then stops at the final mode and the call comes once.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from datetime import datetime, timedelta

from launch_liftoff.engine.actions import Action, Call, EnterMode
from launch_liftoff.engine.decider import ModeState
from launch_liftoff.engine.modes import LIFTOFF_CONFIRMED, PRE_LAUNCH
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Event, Pulse
from launch_liftoff.engine.table import TreeRegistry
from launch_liftoff.engine.trees.prelaunch import KEEP_LATEST, late_go_entry, latest_net, now_of
from launch_liftoff.engine.trees.signals import LOOK_FRAMES_KEY, LOOK_KIND, LOOK_WITNESS
from launch_liftoff.engine.trees.signals import LOOK_YES_KEY as YES_KEY
from launch_liftoff.engine.witnesses.wires import LIGHT_NAME, MOTION_NAME, blind_kind

__all__ = [
    "BASELINE_KIND",
    "BLIND_DEADLINE_EXTRA_S",
    "CALL_BLIND_EXIT",
    "EARLY_YES_RUN",
    "CALL_LIFTOFF",
    "CALL_OUT_OF_SPAN",
    "KEEP_LATEST_KINDS",
    "LOOK_GAP_FACTOR",
    "LOOK_KIND",
    "LOOK_WITNESS",
    "NET_KIND",
    "RECORD_WITNESS",
    "WIRE_NAMES",
    "WIRE_ON_KEY",
    "TREE_NAME",
    "YES_KEY",
    "countdown_tree",
    "liftoff_rule",
    "newest_wire_pulse",
    "register",
]

# The name the mode table gives the tree of COUNTDOWN (``DEFAULT_ROWS``).
TREE_NAME = "countdown"

# What the tree reads. The look witness (U11) pulses ``look`` / ``look`` with ``yes`` in its value
# (true, false or None); the names come from ``signals``. The record sampler (U8) pulses
# ``record.baseline`` with the NET in ``net`` and ``record.net`` with the new NET in ``new`` and
# the move in ``delta_s``.
RECORD_WITNESS = "record"
BASELINE_KIND = "record.baseline"
NET_KIND = "record.net"
# The wire witnesses (U22) pulse ``light`` / ``light`` and ``motion`` / ``motion`` with ``on``.
WIRE_NAMES = (LIGHT_NAME, MOTION_NAME)
WIRE_ON_KEY = "on"

# The runner passes these to ``Decider(keep_latest=...)``: the record speaks only on a change, so
# without it the 30 s window would forget the NET.
KEEP_LATEST_KINDS = KEEP_LATEST


# The kinds of what the tree returns. ``CALL_OUT_OF_SPAN`` is a note, not a detector call: it
# names a climb that was refused because of its distance from the NET.
CALL_LIFTOFF = "liftoff"
CALL_OUT_OF_SPAN = "climb_out_of_span"
# A note (like ``CALL_OUT_OF_SPAN``): the tree left COUNTDOWN because the wires were still blind
# ``BLIND_DEADLINE_EXTRA_S`` after the no-wire deadline.
CALL_BLIND_EXIT = "wires_blind_exit"

# Blind wires move the no-wire deadline later by at most this many seconds (Tasks#1960). A module
# constant for now: the owner may change the number.
BLIND_DEADLINE_EXTRA_S = 300.0

# Tasks#2176: before the NET, with no wire on, a liftoff call needs this many yes looks in a row.
# A module constant for now: the owner may change the number.
EARLY_YES_RUN = 3

# Guess G11 of the build plan: two looks are "in a row" when their frames are at most this many
# look steps (``look_every_s``) apart.
LOOK_GAP_FACTOR = 1.5


def register(trees: TreeRegistry) -> None:
    """Register ``countdown_tree`` under the name the mode table uses. The watch runner calls it."""
    trees.register(TREE_NAME, countdown_tree)


def countdown_tree(
    window: tuple[Event, ...], mode: ModeState, params: EngineParams
) -> Iterator[Action]:
    if not window:
        return
    net = latest_net(window)
    now = now_of(window)
    found = liftoff_rule(window, mode, params)
    yield from found
    if any(isinstance(action, EnterMode) for action in found):
        return
    moved = _net_moved(window, net, now, mode, params)
    wire_exit = _wire_exit(window, net, now, mode, params)
    if wire_exit == _BLIND_EXIT and not moved and now is not None and net is not None:
        yield Call(
            kind=CALL_BLIND_EXIT,
            at=now,
            signals=WIRE_NAMES,
            detail={
                "net": net.isoformat(),
                "reason": "the wires were blind past the no-wire deadline plus "
                f"{BLIND_DEADLINE_EXTRA_S:g} s",
            },
        )
    if moved or wire_exit is not None:
        yield EnterMode(PRE_LAUNCH)


def liftoff_rule(window: tuple[Event, ...], mode: ModeState, params: EngineParams) -> list[Action]:
    """The liftoff rule of ``COUNTDOWN`` (P4, P6, D28): ``[Call(liftoff), EnterMode(
    LIFTOFF_CONFIRMED)]`` for the first pair of yes looks inside the climb span that the guards
    of the module text let through; the one note ``CALL_OUT_OF_SPAN`` when every pair is outside
    the span; ``[]`` with no pair, no NET, or a pair that a guard refused. ``HOLD`` uses it
    too while a scrub is not confirmed (Tasks#1862), so the liftoff is called the same way."""
    net = latest_net(window)
    if net is None:
        return []
    pairs = _yes_pairs(window, params)
    start = late_go_entry(window, mode.entered_at, params)
    in_span = [(t, run) for t, run in pairs if _in_span(t, net, start, params)]
    inside = [t for t, run in in_span if not _early_refused(window, net, t, run)]
    if inside:
        return [_call(CALL_LIFTOFF, inside[0], net), EnterMode(LIFTOFF_CONFIRMED)]
    if not in_span and pairs:
        return [_call(CALL_OUT_OF_SPAN, pairs[0][0], net)]
    return []


def _call(kind: str, at: datetime, net: datetime) -> Call:
    return Call(
        kind=kind,
        at=at,
        signals=(LOOK_WITNESS,),
        detail={"net": net.isoformat(), "seconds_from_net": (at - net).total_seconds()},
    )


def _yes_pairs(window: tuple[Event, ...], params: EngineParams) -> list[tuple[datetime, int]]:
    """The frame time of the second yes of each pair of looks in a row, oldest first, each with
    the number of yes looks in its run (2 for a first pair, 3 when a third yes follows). A look
    with too few frames is left out (``_full_look``)."""
    max_gap_s = params.look_every_s * LOOK_GAP_FACTOR
    looks = [
        e.pulse
        for e in window
        if e.pulse.witness == LOOK_WITNESS
        and e.pulse.kind == LOOK_KIND
        and _full_look(e.pulse, params)
    ]
    found = []
    yes_run = 1
    for first, second in zip(looks, looks[1:], strict=False):
        both = first.value.get(YES_KEY) is True and second.value.get(YES_KEY) is True
        in_row = 0 < (second.frame_at - first.frame_at).total_seconds() <= max_gap_s
        yes_run = yes_run + 1 if both and in_row else 1
        if yes_run > 1:
            found.append((second.frame_at, yes_run))
    return found


def _early_refused(window: tuple[Event, ...], net: datetime, at: datetime, yes_run: int) -> bool:
    """Tasks#2176: a pair whose second yes is before the NET counts only with a wire that is on
    or ``EARLY_YES_RUN`` yes looks in a row."""
    if at >= net or yes_run >= EARLY_YES_RUN:
        return False
    return not any(_wire_on(window, name) for name in WIRE_NAMES)


def _full_look(look: Pulse, params: EngineParams) -> bool:
    """False for a look whose strip had fewer than ``look_frames`` frames (Tasks#2176)."""
    frames = look.value.get(LOOK_FRAMES_KEY)
    return not isinstance(frames, int) or isinstance(frames, bool) or frames >= params.look_frames


def _late_entry(net: datetime, mode: ModeState, params: EngineParams) -> datetime | None:
    """The entry time when the mode was entered ``climb_after_s`` or more after the NET, else
    None (Tasks#2022)."""
    entered = mode.entered_at
    if entered is not None and entered >= net + timedelta(seconds=params.climb_after_s):
        return entered
    return None


def _in_span(at: datetime, net: datetime, late: datetime | None, params: EngineParams) -> bool:
    """D28: from ``climb_before_s`` before to ``climb_after_s`` after the NET; after a late entry
    with status Go (``late``, from ``prelaunch.late_go_entry``), from the entry to
    ``climb_after_s`` after it."""
    if late is not None:
        return late <= at <= late + timedelta(seconds=params.climb_after_s)
    offset = (at - net).total_seconds()
    return -params.climb_before_s <= offset <= params.climb_after_s


def _net_moved(
    window: tuple[Event, ...],
    net: datetime | None,
    now: datetime | None,
    mode: ModeState,
    params: EngineParams,
) -> bool:
    """P15: a record NET pulse came after the entry and the newest NET is now more than
    ``net_move_exit_s`` ahead of the newest tick. With no tick or no NET there is no exit.

    The distance is from "now", not the size of the move: it is the exact opposite of the
    ``PRE_LAUNCH`` time rule (it opens at 30 s or less), so the two trees cannot loop. A NET that
    was already far away at the entry has no pulse after it, so it does not close the mode. A NET
    moved into the past is the two-minute exit below.
    """
    if net is None or now is None:
        return False
    if (net - now).total_seconds() <= params.net_move_exit_s:
        return False
    return any(
        e.pulse.witness == RECORD_WITNESS
        and e.pulse.kind == NET_KIND
        and (mode.entered_at is None or e.pulse.frame_at > mode.entered_at)
        for e in window
    )


def newest_wire_pulse(pulses: Iterable[Pulse], name: str) -> Pulse | None:
    """The pulse of wire ``name`` with the newest frame time, or None."""
    wire = [p for p in pulses if p.witness == name and p.kind == name]
    return max(wire, key=lambda p: p.frame_at, default=None)


def _wire_on(window: tuple[Event, ...], name: str) -> bool:
    """True when the newest pulse of wire ``name`` in the window says ``on``; no pulse is off."""
    newest = newest_wire_pulse((e.pulse for e in window), name)
    return newest is not None and newest.value.get(WIRE_ON_KEY) is True


def _newest_seq(window: tuple[Event, ...], witness: str, kind: str) -> int | None:
    """The ``seq`` of the newest event of ``witness`` with ``kind`` in the window, or None."""
    return max(
        (e.seq for e in window if e.pulse.witness == witness and e.pulse.kind == kind),
        default=None,
    )


def _wire_blind(window: tuple[Event, ...], name: str) -> bool:
    """True when wire ``name`` is blind: its newest blind pulse came after its newest state pulse,
    or it has a blind pulse and no state pulse in the window."""
    blind = _newest_seq(window, name, blind_kind(name))
    if blind is None:
        return False
    state = _newest_seq(window, name, name)
    return state is None or blind > state


_NO_WIRE_EXIT = "no_wire"
_BLIND_EXIT = "blind"


def _wire_exit(
    window: tuple[Event, ...],
    net: datetime | None,
    now: datetime | None,
    mode: ModeState,
    params: EngineParams,
) -> str | None:
    """D17, P17, P16: ``climb_after_s`` after the NET (or after the entry, when the mode opened
    later than that) and no wire on. The wires are read from the window each time (the tree has no
    state): a wire that is on keeps the mode open, and the first run after it goes off closes it.
    A blind wire is unknown, not off: while any wire is blind the deadline is
    ``BLIND_DEADLINE_EXTRA_S`` later. Returns ``"no_wire"`` (the plain deadline), ``"blind"`` (the
    later one, with a blind wire) or None."""
    if net is None or now is None:
        return None
    deadline = net + timedelta(seconds=params.climb_after_s)
    late = _late_entry(net, mode, params)
    if late is not None:  # an entry at the plain deadline itself also gets its two minutes
        deadline = late + timedelta(seconds=params.climb_after_s)
    if now < deadline or any(_wire_on(window, name) for name in WIRE_NAMES):
        return None
    if not any(_wire_blind(window, name) for name in WIRE_NAMES):
        return _NO_WIRE_EXIT
    if now >= deadline + timedelta(seconds=BLIND_DEADLINE_EXTRA_S):
        return _BLIND_EXIT
    return None
