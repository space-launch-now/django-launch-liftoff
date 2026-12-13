"""The ``COUNTDOWN`` decision tree (build unit U15). No Django import, no clock, no state.

Liftoff (P4, P6): two looks in a row that say yes. "In a row" means next to each other in frame
order and not more than ``LOOK_GAP_FACTOR`` look steps apart. The call time is the frame time of
the second yes. A climb counts only from ``climb_before_s`` before to ``climb_after_s`` after the
NET of the newest record pulse (D28); a pair outside that span gives no call and one note (a
``Call`` of kind ``CALL_OUT_OF_SPAN``, so the decider gives it once). The call has no level (O8).
Light, motion and speech take no part (P4, P5).

Exits to ``PRE_LAUNCH``: a NET move of more than ``net_move_exit_s`` in a record pulse after the
mode was entered (P15), and ``climb_after_s`` after the NET with no wire on (D17, P17), counted
from the entry when the mode was entered later than that (P16).

The tree runs again on every event with the whole window, so it returns the mode change together
with the call: the decider then stops at the final mode and the call comes once.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta

from launch_liftoff.engine.actions import Action, Call, EnterMode
from launch_liftoff.engine.decider import ModeState
from launch_liftoff.engine.modes import LIFTOFF_CONFIRMED, PRE_LAUNCH
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Event
from launch_liftoff.engine.table import TreeRegistry
from launch_liftoff.timeutil import parse_iso

__all__ = [
    "BASELINE_KIND",
    "CALL_LIFTOFF",
    "CALL_OUT_OF_SPAN",
    "KEEP_LATEST_KINDS",
    "LOOK_GAP_FACTOR",
    "LOOK_KIND",
    "LOOK_WITNESS",
    "NET_KIND",
    "RECORD_WITNESS",
    "TICK_KIND",
    "TICK_WITNESS",
    "TREE_NAME",
    "YES_KEY",
    "countdown_tree",
    "register",
]

# The name the mode table gives the tree of COUNTDOWN (``DEFAULT_ROWS``).
TREE_NAME = "countdown"

# What the tree reads. The look witness (U11) pulses ``look`` / ``look`` with ``yes`` in its value
# (true, false or None); the record sampler (U8) pulses ``record.baseline`` with the NET in
# ``net`` and ``record.net`` with the new NET in ``new`` and the move in ``delta_s``.
LOOK_WITNESS = "look"
LOOK_KIND = "look"
YES_KEY = "yes"
RECORD_WITNESS = "record"
BASELINE_KIND = "record.baseline"
NET_KIND = "record.net"
NET_KEY_BASELINE = "net"
NET_KEY_MOVE = "new"
DELTA_KEY = "delta_s"

# The runner passes these to ``Decider(keep_latest=...)``: the record speaks only on a change, so
# without it the 30 s window would forget the NET.
KEEP_LATEST_KINDS = (BASELINE_KIND, NET_KIND)

# The clock tick (U8): its frame time is the tree's "now" for the two-minute exit.
TICK_WITNESS = "tick"
TICK_KIND = "tick"

# The kinds of what the tree returns. ``CALL_OUT_OF_SPAN`` is a note, not a detector call: it
# names a climb that was refused because of its distance from the NET.
CALL_LIFTOFF = "liftoff"
CALL_OUT_OF_SPAN = "climb_out_of_span"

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
    net = _latest_net(window)
    now = _latest_tick(window)
    if net is not None:
        pairs = _yes_pairs(window, params.look_every_s * LOOK_GAP_FACTOR)
        inside = [t for t in pairs if _in_span(t, net, params)]
        if inside:
            yield _call(CALL_LIFTOFF, inside[0], net)
            yield EnterMode(LIFTOFF_CONFIRMED)
            return
        if pairs:
            yield _call(CALL_OUT_OF_SPAN, pairs[0], net)
    if _net_moved(window, mode, params) or _no_wire_deadline_passed(net, now, mode, params):
        yield EnterMode(PRE_LAUNCH)


def _call(kind: str, at: datetime, net: datetime) -> Call:
    return Call(
        kind=kind,
        at=at,
        signals=(LOOK_WITNESS,),
        detail={"net": net.isoformat(), "seconds_from_net": (at - net).total_seconds()},
    )


def _latest_tick(window: tuple[Event, ...]) -> datetime | None:
    """The frame time of the newest tick pulse, the only clock the tree has."""
    for event in reversed(window):
        if event.pulse.witness == TICK_WITNESS and event.pulse.kind == TICK_KIND:
            return event.pulse.frame_at
    return None


def _latest_net(window: tuple[Event, ...]) -> datetime | None:
    """The NET of the newest record pulse that carries one (the window is in frame order)."""
    for event in reversed(window):
        pulse = event.pulse
        if pulse.witness != RECORD_WITNESS:
            continue
        if pulse.kind == NET_KIND:
            return parse_iso(pulse.value[NET_KEY_MOVE])
        if pulse.kind == BASELINE_KIND:
            return parse_iso(pulse.value[NET_KEY_BASELINE])
    return None


def _yes_pairs(window: tuple[Event, ...], max_gap_s: float) -> list[datetime]:
    """The frame time of the second yes of each pair of looks in a row, oldest first."""
    looks = [
        e.pulse for e in window if e.pulse.witness == LOOK_WITNESS and e.pulse.kind == LOOK_KIND
    ]
    return [
        second.frame_at
        for first, second in zip(looks, looks[1:], strict=False)
        if first.value.get(YES_KEY) is True
        and second.value.get(YES_KEY) is True
        and 0 < (second.frame_at - first.frame_at).total_seconds() <= max_gap_s
    ]


def _in_span(at: datetime, net: datetime, params: EngineParams) -> bool:
    offset = (at - net).total_seconds()
    return -params.climb_before_s <= offset <= params.climb_after_s


def _net_moved(window: tuple[Event, ...], mode: ModeState, params: EngineParams) -> bool:
    """P15: a record pulse after the entry moved the NET by more than ``net_move_exit_s``.

    A move at or before the entry does not count: a NET that was already far away when the mode
    opened does not close it.
    """
    return any(
        abs(e.pulse.value[DELTA_KEY]) > params.net_move_exit_s
        for e in window
        if e.pulse.witness == RECORD_WITNESS
        and e.pulse.kind == NET_KIND
        and (mode.entered_at is None or e.pulse.frame_at > mode.entered_at)
    )


def _no_wire_deadline_passed(
    net: datetime | None, now: datetime | None, mode: ModeState, params: EngineParams
) -> bool:
    """D17, P17, P16: ``climb_after_s`` after the NET (or after the entry, when the mode opened
    later than that) and no wire on. Until the wire witnesses exist (U22) no wire is on (guess
    G12 of the build plan); this is the one place to read them."""
    if net is None or now is None:
        return False
    deadline = net + timedelta(seconds=params.climb_after_s)
    if mode.entered_at is not None and mode.entered_at > deadline:
        deadline = mode.entered_at + timedelta(seconds=params.climb_after_s)
    return now >= deadline
