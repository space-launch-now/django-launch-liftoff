"""The ``PRE_LAUNCH`` tree: the time rule (build plan U16). No Django import, no clock, no state.

``PRE_LAUNCH`` is the mode a watch starts in. This tree opens ``COUNTDOWN`` when the tick time is
within ``countdown_opens_s`` (30 s, D13) of the NET in the newest record pulse (P13). The stream
runs behind real time, so this opens early in stream terms and never late (design, section 7.2).
It opens only while ``now - net < climb_after_s`` (120 s): from that time on the ``COUNTDOWN``
tree exits to ``PRE_LAUNCH`` (D17, P17), and a tree that reopened it would loop with that one.
The window is ``-climb_after_s < net - now <= countdown_opens_s``.

The late state (Tasks#2022, changes D17 and D28): the tick is ``climb_after_s`` or more past the
NET and the newest record status is Go for Launch (``late_watch``). Launch Library often moves the
NET only after a late liftoff, so the watch goes on looking: while the mode is ``PRE_LAUNCH``
and the state holds, the runner starts the slow look (``LATE_WITNESSES``, the ``look_slow``
witness of ``HOLD``, one look each ``hold_look_every_s``) and stops the clock witness
(``LATE_DROPPED``, one read each 2 s), so a long late wait stays inside ``max_model_calls``.
In that state a hold comes only from the record or from speech. ``late_look_rule`` opens
``COUNTDOWN`` on a slow look that says yes. A heard countdown opens it too. The ``COUNTDOWN``
tree then counts its two minutes and the climb span from the entry (P16), so the two trees
cannot loop. Only a yes newer than the entry into ``PRE_LAUNCH`` and not older than the late
state counts, so the yes that opened the last ``COUNTDOWN`` cannot open it again. With any other
status nothing changes.

No liftoff call is possible here (P34): the tree never returns a ``Call``, whatever the window
holds. The hold exits are U17.

A NET move (U27, D32, P25): when the newest NET pulse is a ``record.net`` (a move, not a
``record.baseline``) and the new NET is more than ``prelaunch_net_move_end_s`` (5 minutes) after
the tick time, ``net_move_end_rule`` returns ``EndWatch("net_moved")`` and the mode is ``ENDED``
(P30). A new watch for the new NET starts by the start rule (U24). A move that leaves the NET
that near or nearer changes nothing: the watch stays and the time rule follows the new NET. The
distance counts from the tick time, as the start rule does, not from the old NET (guess G28).
The rule has no entry condition: ``PRE_LAUNCH`` is re-entered only from ``COUNTDOWN``. After a
time-out the NET is in the past, so the rule cannot fire; after a P15 exit the NET moved, and a NET
more than 5 minutes away ends the watch in the same ``feed``.

"Now" is the frame time of the newest ``tick`` pulse in the window. A pulse of any other kind,
the look included, never moves it.

What the decider must keep: the record sampler pulses only on a change, so the decider must hold
the newest NET pulse and the newest status pulse past its late limit. Build the ``Decider`` with
``keep_latest=KEEP_LATEST``.

A heard countdown (U21, D13, D19): a speech ``countdown`` pulse opens ``COUNTDOWN`` before the
time rule; with none heard the time rule still opens it. "The NET at 30 s or a countdown heard,
the first of the two."

Joining the hold exits (U17): ``register`` takes ``rules``, tree-shaped functions that run first.
The first rule that moves the mode ends the run. The order is: the caller's rules (a hold must
win, it is a stop signal), the NET rule (a NET far away ends the watch, and a stale count must
not keep it alive), the heard-countdown rule, the late-look rule, the time rule (the fallback
when nothing was heard).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta

from launch_liftoff.engine.actions import Action, EndWatch, EnterMode
from launch_liftoff.engine.decider import ModeState, Tree
from launch_liftoff.engine.modes import COUNTDOWN, HOLD, PRE_LAUNCH
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Event
from launch_liftoff.engine.statuses import is_go_for_launch
from launch_liftoff.engine.table import TreeRegistry
from launch_liftoff.engine.trees.signals import (
    LOOK_KIND,
    LOOK_SLOW_KEY,
    LOOK_WITNESS,
    LOOK_YES_KEY,
    RECORD_BASELINE_KIND,
    RECORD_BASELINE_STATUS_KEY,
    RECORD_STATUS_KEY,
)
from launch_liftoff.engine.trees.signals import RECORD_STATUS_KIND as _MOVE_STATUS_KIND
from launch_liftoff.engine.witnesses.speech import COUNTDOWN_KIND, SPEECH
from launch_liftoff.timeutil import parse_iso

__all__ = [
    "KEEP_LATEST",
    "LATE_DROPPED",
    "LATE_WITNESSES",
    "TREE_NAME",
    "compose",
    "heard_countdown_rule",
    "late_look_rule",
    "late_go_entry",
    "late_state",
    "late_watch",
    "latest_net",
    "net_move_end_rule",
    "now_of",
    "read_at_hold_rate",
    "register",
    "status_at",
    "status_of",
    "time_rule",
    "witnesses_for",
]

# The tree name the mode table gives the PRE_LAUNCH row (``modes.DEFAULT_ROWS``).
TREE_NAME = "pre_launch"

# The pulse kinds that carry a NET, and the key of the value that holds it (U8).
_NET_KEYS = {"record.baseline": "net", "record.net": "new"}
_MOVE_KIND = "record.net"
END_NET_MOVED = "net_moved"
# The pulse kinds that carry the record status, and the key of the value that holds it (U8).
_STATUS_KEYS = {
    RECORD_BASELINE_KIND: RECORD_BASELINE_STATUS_KEY,
    _MOVE_STATUS_KIND: RECORD_STATUS_KEY,
}

# Pass this to ``Decider(keep_latest=...)``: a NET or a status pulse can be older than the late
# limit.
KEEP_LATEST = tuple(dict.fromkeys((*_NET_KEYS, *_STATUS_KEYS)))

# The witnesses the runner adds to the ``PRE_LAUNCH`` row while ``late_watch`` holds, and the
# ones it takes out: the clock reads each 2 s, five times the rate of the slow look.
LATE_WITNESSES = ("look_slow",)
LATE_DROPPED = ("clock",)
# ``late_look_rule`` reads a look of the slow witness by the look names of ``signals``.


def now_of(window: Sequence[Event]) -> datetime | None:
    """The frame time of the newest tick, or None when the window holds no tick."""
    for event in reversed(window):
        if event.pulse.kind == "tick":
            return event.pulse.frame_at
    return None


def latest_net(window: Sequence[Event]) -> datetime | None:
    """The NET in the newest record pulse that carries one, or None.

    A NET that cannot be read (a missing key, a bad string, a naive time) gives None and does not
    fall back to an older pulse: an old NET is no better than none.
    """
    for event in reversed(window):
        key = _NET_KEYS.get(event.pulse.kind)
        if key is None:
            continue
        try:
            net = parse_iso(event.pulse.value[key])
        except (KeyError, TypeError, ValueError):
            return None
        return net if net.tzinfo is not None and net.utcoffset() is not None else None
    return None


def _newest_net_is_a_move(window: Sequence[Event]) -> bool:
    """True when the newest NET pulse is a move (``record.net``) and not a baseline."""
    for event in reversed(window):
        if event.pulse.kind in _NET_KEYS:
            return event.pulse.kind == _MOVE_KIND
    return False


def net_move_end_rule(
    window: tuple[Event, ...], mode: ModeState, params: EngineParams
) -> list[Action]:
    """``EndWatch("net_moved")`` when a NET move leaves the NET more than
    ``prelaunch_net_move_end_s`` after the tick time (D32, G28)."""
    now = now_of(window)
    net = latest_net(window)
    if now is None or net is None or not _newest_net_is_a_move(window):
        return []
    if net - now > timedelta(seconds=params.prelaunch_net_move_end_s):
        return [EndWatch(END_NET_MOVED)]
    return []


def _past_climb_span(window: Sequence[Event], params: EngineParams) -> bool:
    """True when the tick is ``climb_after_s`` or more past the NET: ``COUNTDOWN`` exits there
    (U15, D17), so the time rule never opens it from then on. Only the late state may (see
    ``late_watch``): its ``COUNTDOWN`` counts its time-out from the entry."""
    now = now_of(window)
    net = latest_net(window)
    if now is None or net is None:
        return False
    return now - net >= timedelta(seconds=params.climb_after_s)


def status_of(window: Sequence[Event]) -> str | None:
    """The status in the newest record pulse that carries one (the raw text), or None."""
    for event in reversed(window):
        key = _STATUS_KEYS.get(event.pulse.kind)
        if key is not None:
            raw = event.pulse.value.get(key)
            return raw if isinstance(raw, str) else None
    return None


def status_at(window: Sequence[Event], at: datetime) -> str | None:
    """The record status at frame time ``at`` (the raw text), or None.

    A status change after ``at`` holds the status before it (``old``), so the oldest change after
    ``at`` gives the answer even when the decider has let the pulse before ``at`` go (it keeps
    only the newest pulse of each kind past its late limit). With no change after ``at``, the
    newest status pulse at or before it gives the answer. Two changes after ``at``, the first
    already past the late limit, read as one: a short ``COUNTDOWN`` seldom sees two."""
    ordered = sorted(window, key=lambda e: (e.pulse.frame_at, e.seq))
    for event in ordered:
        if event.pulse.kind == _MOVE_STATUS_KIND and event.pulse.frame_at > at:
            raw = event.pulse.value.get("old")
            return raw if isinstance(raw, str) else None
    for event in reversed(ordered):
        key = _STATUS_KEYS.get(event.pulse.kind)
        if key is not None and event.pulse.frame_at <= at:
            raw = event.pulse.value.get(key)
            return raw if isinstance(raw, str) else None
    return None


def late_watch(window: Sequence[Event], params: EngineParams) -> bool:
    """The late state (Tasks#2022): the tick is ``climb_after_s`` or more past the NET and the
    newest record status is Go for Launch. The runner changes the witnesses of ``PRE_LAUNCH``
    while it holds (``witnesses_for``)."""
    return _past_climb_span(window, params) and is_go_for_launch(status_of(window))


def late_state(mode: str, window: Sequence[Event], params: EngineParams) -> bool:
    """True when the mode is ``PRE_LAUNCH`` and ``late_watch`` holds."""
    return mode == PRE_LAUNCH and late_watch(window, params)


def late_go_entry(
    window: Sequence[Event], entered_at: datetime | None, params: EngineParams
) -> datetime | None:
    """``entered_at`` when the mode was entered ``climb_after_s`` or more after the NET and the
    record status at the entry (``status_at``) was Go for Launch, else None. A ``COUNTDOWN``
    entered so counts its climb span from the entry and runs no clock witness."""
    net = latest_net(window)
    if net is None or entered_at is None:
        return None
    if entered_at < net + timedelta(seconds=params.climb_after_s):
        return None
    return entered_at if is_go_for_launch(status_at(window, entered_at)) else None


def read_at_hold_rate(
    window: Sequence[Event],
    now: datetime | None,
    mode: str,
    entered_at: datetime | None,
    params: EngineParams,
) -> bool:
    """True when speech is read at the ``HOLD`` rate at frame time ``now`` (None: no tick yet), so
    an abort is heard soon where it can happen (Tasks#2150, Tasks#2160). That is: in ``HOLD``;
    from the NET to ``climb_after_s`` after it; and, in a ``COUNTDOWN`` entered late with status
    Go (``late_go_entry``), from the entry to ``climb_after_s`` after it. The end of a span counts,
    as in the climb span of ``COUNTDOWN``. The span before the NET (``climb_before_s``) does not:
    no abort of a climb is heard there.

    The one rate switch of the loop: the speech witness is the one timer; nothing else asks for
    reads at this rate."""
    if mode == HOLD:
        return True
    if now is None:
        return False
    span = timedelta(seconds=params.climb_after_s)
    net = latest_net(window)
    if net is not None and net <= now <= net + span:
        return True
    late = late_go_entry(window, entered_at, params) if mode == COUNTDOWN else None
    return late is not None and late <= now <= late + span


def witnesses_for(
    mode: str,
    row: Iterable[str],
    window: Sequence[Event],
    params: EngineParams,
    entered_at: datetime | None = None,
) -> tuple[str, ...]:
    """The witnesses to run for ``mode`` (entered at ``entered_at``): the mode row, with two
    changes (Tasks#2022).

    * In the late state (``late_state``): the row without ``LATE_DROPPED`` and with
      ``LATE_WITNESSES`` added.
    * In a ``COUNTDOWN`` entered late with status Go (``late_go_entry``): the row without
      ``LATE_DROPPED``. The NET is past, so a countdown clock on screen often stands still; a
      clock witness that starts at the entry would read it as ``stopped`` after
      ``clock_still_s`` and move the watch to ``HOLD`` during the climb, with a hold notice at
      each late entry. A hold from the record or from speech still works there.

    A ``COUNTDOWN`` entered in time and ``HOLD`` run their rows as they are. A witness that stops
    emits nothing after its stop, so the stop gives no hold signal."""
    if late_state(mode, window, params):
        kept = (name for name in row if name not in LATE_DROPPED)
        return tuple(dict.fromkeys((*kept, *LATE_WITNESSES)))
    if mode == COUNTDOWN and late_go_entry(window, entered_at, params) is not None:
        return tuple(name for name in row if name not in LATE_DROPPED)
    return tuple(row)


def heard_countdown_rule(
    window: tuple[Event, ...], mode: ModeState, params: EngineParams
) -> list[Action]:
    """``EnterMode(COUNTDOWN)`` when the speech witness heard a count of seconds (D13, D19).

    Only a ``countdown`` pulse that is newer than the entry into ``PRE_LAUNCH`` counts: after an
    exit from ``COUNTDOWN`` (P15, time-out) the old pulse can still be in the window and must not
    reopen the mode. A count heard when the tick is past the climb span opens the mode only in the
    late state (``late_watch``: status Go), and only a count not older than the start of the late
    state (``_late_from``), as in ``late_look_rule``. An older count would open a ``COUNTDOWN``
    that is not a late entry and whose two minutes are over, and the two trees would loop. With
    any other status it opens nothing.
    """
    floor = None
    if _past_climb_span(window, params):
        if not late_watch(window, params):
            return []
        floor = _late_from(window, params)
    heard = any(
        event.pulse.witness == SPEECH
        and event.pulse.kind == COUNTDOWN_KIND
        and (mode.entered_at is None or event.pulse.frame_at > mode.entered_at)
        and (floor is None or event.pulse.frame_at >= floor)
        for event in window
    )
    return [EnterMode(COUNTDOWN)] if heard else []


def _late_from(window: Sequence[Event], params: EngineParams) -> datetime | None:
    """The start of the late state: the NET plus ``climb_after_s``, or None with no NET."""
    net = latest_net(window)
    return None if net is None else net + timedelta(seconds=params.climb_after_s)


def late_look_rule(
    window: tuple[Event, ...], mode: ModeState, params: EngineParams
) -> list[Action]:
    """``EnterMode(COUNTDOWN)`` in the late state when a slow look says yes (Tasks#2022).

    The look must carry the slow mark, be newer than the entry into ``PRE_LAUNCH`` (strictly: the
    yes that opened the last ``COUNTDOWN`` is older than the exit from it) and not be older than
    the start of the late state (NET plus ``climb_after_s``). No call is made here (P34): the
    ``COUNTDOWN`` tree calls liftoff on two yes looks in a row, as from ``HOLD``.
    """
    late_from = _late_from(window, params)
    if late_from is None or not late_watch(window, params):
        return []
    for event in window:
        pulse = event.pulse
        if (
            pulse.witness == LOOK_WITNESS
            and pulse.kind == LOOK_KIND
            and pulse.value.get(LOOK_YES_KEY) is True
            and pulse.value.get(LOOK_SLOW_KEY) is True
            and pulse.frame_at >= late_from
            and (mode.entered_at is None or pulse.frame_at > mode.entered_at)
        ):
            return [EnterMode(COUNTDOWN)]
    return []


def time_rule(window: tuple[Event, ...], mode: ModeState, params: EngineParams) -> list[Action]:
    """``EnterMode(COUNTDOWN)`` when the tick is within ``countdown_opens_s`` of the NET and less
    than ``climb_after_s`` past it."""
    now = now_of(window)
    net = latest_net(window)
    if now is None or net is None:
        return []
    # Past the climb span is the exit of COUNTDOWN (U15, D17); see ``_past_climb_span``.
    if _past_climb_span(window, params):
        return []
    if net - now <= timedelta(seconds=params.countdown_opens_s):
        return [EnterMode(COUNTDOWN)]
    return []


def compose(*rules: Tree) -> Tree:
    """One tree from several. Each rule runs in order on the same window; the actions add up.

    The run stops after the first rule that moves the mode (``EnterMode`` or ``EndWatch``), so
    two rules never both move the mode in one run.
    """

    def tree(window: tuple[Event, ...], mode: ModeState, params: EngineParams) -> list[Action]:
        out: list[Action] = []
        for rule in rules:
            actions = list(rule(window, mode, params))
            out.extend(actions)
            if any(isinstance(action, EnterMode | EndWatch) for action in actions):
                break
        return out

    return tree


def register(registry: TreeRegistry, rules: Iterable[Tree] = ()) -> None:
    """Register the ``PRE_LAUNCH`` tree under ``TREE_NAME``.

    ``rules`` run before the NET rule, the heard-countdown rule, the late-look rule and the time
    rule (U17 passes its hold exits here).
    """
    registry.register(
        TREE_NAME,
        compose(*rules, net_move_end_rule, heard_countdown_rule, late_look_rule, time_rule),
    )
