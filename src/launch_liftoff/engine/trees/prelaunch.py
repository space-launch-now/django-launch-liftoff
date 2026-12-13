"""The ``PRE_LAUNCH`` tree: the time rule (build plan U16). No Django import, no clock, no state.

``PRE_LAUNCH`` is the mode a watch starts in. This tree opens ``COUNTDOWN`` when the tick time is
within ``countdown_opens_s`` (30 s, D13) of the NET in the newest record pulse (P13). The stream
runs behind real time, so this opens early in stream terms and never late (design, section 7.2).
It opens only while ``now - net < climb_after_s`` (120 s): from that time on the ``COUNTDOWN``
tree exits to ``PRE_LAUNCH`` (D17, P17), and a tree that reopened it would loop with that one.
The window is ``-climb_after_s < net - now <= countdown_opens_s``.

No liftoff call is possible here (P34): the tree never returns a ``Call``, whatever the window
holds. The heard-countdown exit is U21, the hold exits are U17 and a NET move is U27.

"Now" is the frame time of the newest ``tick`` pulse in the window. A pulse of any other kind,
the look included, never moves it.

What the decider must keep: the record sampler pulses only on a change, so the decider must hold
the newest NET pulse past its late limit. Build the ``Decider`` with ``keep_latest=KEEP_LATEST``.

Joining the hold exits (U17): ``register`` takes ``rules``, tree-shaped functions that run before
the time rule. The first rule that moves the mode ends the run, so a hold wins over the time rule.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta

from launch_liftoff.engine.actions import Action, EndWatch, EnterMode
from launch_liftoff.engine.decider import ModeState, Tree
from launch_liftoff.engine.modes import COUNTDOWN
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Event
from launch_liftoff.engine.table import TreeRegistry
from launch_liftoff.timeutil import parse_iso

__all__ = [
    "KEEP_LATEST",
    "TREE_NAME",
    "compose",
    "latest_net",
    "now_of",
    "register",
    "time_rule",
]

# The tree name the mode table gives the PRE_LAUNCH row (``modes.DEFAULT_ROWS``).
TREE_NAME = "pre_launch"

# The pulse kinds that carry a NET, and the key of the value that holds it (U8).
_NET_KEYS = {"record.baseline": "net", "record.net": "new"}

# Pass this to ``Decider(keep_latest=...)``: a NET pulse can be older than the late limit.
KEEP_LATEST = tuple(_NET_KEYS)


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


def time_rule(window: tuple[Event, ...], mode: ModeState, params: EngineParams) -> list[Action]:
    """``EnterMode(COUNTDOWN)`` when the tick is within ``countdown_opens_s`` of the NET and less
    than ``climb_after_s`` past it."""
    now = now_of(window)
    net = latest_net(window)
    if now is None or net is None:
        return []
    to_net = net - now
    # The upper limit is the exit of COUNTDOWN (unit U15: ``now - net >= climb_after_s``, D17).
    # Without it the two trees would move the mode back and forth inside one event.
    if (
        -timedelta(seconds=params.climb_after_s)
        < to_net
        <= timedelta(seconds=params.countdown_opens_s)
    ):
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

    ``rules`` run before the time rule (U17 passes its hold exits here).
    """
    registry.register(TREE_NAME, compose(*rules, time_rule))
