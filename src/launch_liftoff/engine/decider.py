"""The decider (build plan U10). No Django import, no clock, no thread, no database.

The decider is the only part of the engine that judges (D8). It reads ``Event`` objects, puts
them in order by frame time and not by arrival time (P7), and asks the decision tree of the
current mode what to do. It holds no rule of the design: a tree is a function that the mode
table names and the ``TreeRegistry`` holds.

The same code runs live and in replay (D7). It reads no wall clock; its only time is the frame
time of the events. Replay feeds the events in ``seq`` order (P10), so it gives the live result.

What a tree must meet (the contract of units U15 to U19)
---------------------------------------------------------
``tree(window, mode, params) -> Iterable[Action]``

* ``window`` is a tuple of every event the decider still holds, sorted by ``(frame_at, seq)``.
  The tree reads the whole window each time: it runs again on each new event, and a late event
  can change what the window shows.
* ``mode`` is a ``ModeState``: the mode name, the frame time of the event that moved the
  watch into it (None for the start mode), the mode it came from and the calls the decider has
  returned so far. A tree
  that needs a state that outlives the 30 s window ("a scrub was called and is not confirmed")
  reads it from these calls.
* ``params`` is the ``EngineParams`` the decider was made with.
* It returns ``EnterMode``, ``Call`` and ``EndWatch`` objects, or nothing. ``EnterMode.at``
  sets the ``entered_at`` of the new mode; without it that is the time of the event, or the
  newest ``at`` of an earlier move of the same run when that is later. It is a pure function of
  its three arguments: it reads no clock, keeps no state between runs, changes nothing it was
  given and starts no thread. The time of a ``Call`` is the frame time of the event that
  decided it, and the tree sets it.
* The decider asks the tree again on every event, so it will return the same ``Call`` again
  and again. The decider returns a given ``Call`` once and drops the repeats. A call is final:
  a later event that no longer shows it never takes it back.
"""

from __future__ import annotations

import json
import logging
from bisect import insort
from collections import deque
from collections.abc import Collection, Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from numbers import Real
from typing import Protocol

from launch_liftoff.engine.actions import Action, Call, EndWatch, EnterMode
from launch_liftoff.engine.modes import ENDED, ModeError
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Event, said_at
from launch_liftoff.engine.table import ModeTable, TreeRegistry

__all__ = ["LATE_LIMIT_S", "Decider", "ModeState", "Tree", "TreeError"]

logger = logging.getLogger(__name__)

# An event more than this many seconds behind the newest frame time is dropped. This is guess
# G9 of the build plan (`ops/plans/2026-12-12-liftoff-detector-build.md` in the Contracts
# repository, section 9, unit U10); it is not a decision of the design.
LATE_LIMIT_S = 30.0

# How many dropped events the decider keeps for a look; ``dropped_count`` counts them all.
_DROPPED_KEPT = 64


class TreeError(ModeError):
    """A tree did something the decider cannot use: a wrong return, a move the table does not
    allow, or a loop of mode changes inside one event."""


@dataclass(frozen=True)
class ModeState:
    """The mode a tree runs in. ``entered_at`` is the ``at`` of the ``EnterMode`` that moved the
    watch into this mode, or with none the time of the event (``pulses.said_at``: its frame time,
    or for a speech read the time of its words; see the module text). It is None for the start
    mode. ``calls`` is every call returned so far, in
    order, with the ones of the same run before a mode change; the decider fills it for each tree
    run, so a mode that a test builds by hand has none. ``came_from`` is the mode before this one
    (None for the start mode, also after a restart). ``came_by`` is the ``EnterMode.by`` of the
    move into this mode (None when the tree named no signal)."""

    name: str
    entered_at: datetime | None = None
    calls: tuple[Call, ...] = ()
    came_from: str | None = None
    came_by: str | None = None


class Tree(Protocol):
    """The shape of a decision tree. See the module text for the contract."""

    def __call__(
        self, window: tuple[Event, ...], mode: ModeState, params: EngineParams
    ) -> Iterable[Action]: ...


def _order(event: Event) -> tuple[datetime, int]:
    return (event.pulse.frame_at, event.seq)


def _call_key(call: Call) -> tuple:
    """What makes two calls the same call."""
    return (
        call.kind,
        call.at,
        call.signals,
        call.from_record,
        json.dumps(call.detail, sort_keys=True),
    )


class Decider:
    """``feed(event)`` gives the actions that the event brings, each one once.

    ``keep_latest`` names pulse kinds whose newest event stays in the window even when it is
    older than the late limit. A source that pulses only on a change (the launch record, U8)
    needs it, or a tree would lose the last NET after 30 s. It is empty by default.

    ``start_mode`` makes the decider begin in another mode than the table's start mode, with an
    empty window (a watch that restarts enters the mode it saved). It must be a mode of the
    table and not a final one. ``start_calls`` are calls that an earlier run of the watch made and
    that the mode still needs (an open scrub, Tasks#1862): the decider holds them as returned, so
    a tree reads them in ``ModeState.calls`` and never returns them again.

    A mode change inside ``feed`` takes effect at once: the tree of the new mode runs on the
    same window before ``feed`` returns, so one event can bring a mode change and the call that
    follows it. A run can leave a mode and come back to it (a scrub notice and the count on again
    in one event); a run that enters one mode twice is a loop. A final mode stops the decider: it
    takes no more events.
    """

    def __init__(
        self,
        table: ModeTable,
        trees: TreeRegistry,
        params: EngineParams,
        *,
        late_limit_s: float = LATE_LIMIT_S,
        keep_latest: Collection[str] = (),
        start_mode: str | None = None,
        start_calls: Iterable[Call] = (),
    ) -> None:
        if (
            isinstance(late_limit_s, bool)
            or not isinstance(late_limit_s, Real)
            or not late_limit_s > 0
        ):
            raise ValueError(f"late_limit_s must be a positive number, got {late_limit_s!r}")
        for row in table.rows:
            if row.tree is not None and row.tree not in trees:
                raise ModeError(f"{row.name}: no tree is registered as {row.tree!r}")
        self._table = table
        self._trees = trees
        self._params = params
        self._late = timedelta(seconds=late_limit_s)
        self._keep_latest = frozenset(keep_latest)
        if start_mode is not None and (
            start_mode not in {row.name for row in table.rows} or table.row(start_mode).final
        ):
            raise ModeError(f"start_mode {start_mode!r} is unknown or final")
        self._mode = ModeState(table.start if start_mode is None else start_mode)
        self._window: list[Event] = []
        self._calls: list[Call] = list(start_calls)
        self._issued: set[tuple] = {_call_key(call) for call in self._calls}
        self._dropped: deque[Event] = deque(maxlen=_DROPPED_KEPT)
        self._dropped_count = 0

    @property
    def mode(self) -> str:
        """The name of the current mode."""
        return self._mode.name

    @property
    def entered_at(self) -> datetime | None:
        """``ModeState.entered_at`` of the current mode (None for the start mode)."""
        return self._mode.entered_at

    @property
    def done(self) -> bool:
        """True when the watch is in a final mode."""
        return self._table.row(self._mode.name).final

    @property
    def window(self) -> tuple[Event, ...]:
        """The events held now, sorted by ``(frame_at, seq)``."""
        return tuple(self._window)

    @property
    def calls(self) -> tuple[Call, ...]:
        """Every call returned so far, in the order returned."""
        return tuple(self._calls)

    @property
    def dropped(self) -> tuple[Event, ...]:
        """The newest events that were dropped as late (at most 64)."""
        return tuple(self._dropped)

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def feed(self, event: Event) -> list[Action]:
        """Take one event and return the new actions it brings (often none).

        Raises ``TreeError`` when a tree breaks its contract; the mode and the calls are then
        as they were before the event, and the event stays in the window.
        """
        if self.done:
            return []
        if self._window and event.pulse.frame_at < self._window[-1].pulse.frame_at - self._late:
            self._drop(event)
            return []
        insort(self._window, event, key=_order)
        self._prune()
        return self._decide(said_at(event.pulse))

    def _drop(self, event: Event) -> None:
        self._dropped.append(event)
        self._dropped_count += 1
        lag = (self._window[-1].pulse.frame_at - event.pulse.frame_at).total_seconds()
        # Never log the pulse value: it can hold text a model wrote.
        logger.warning(
            "late event dropped: seq=%s witness=%s kind=%s lag=%.1fs",
            event.seq,
            event.pulse.witness,
            event.pulse.kind,
            lag,
        )

    def _prune(self) -> None:
        cutoff = self._window[-1].pulse.frame_at - self._late
        if self._window[0].pulse.frame_at >= cutoff:
            return
        kept: list[Event] = []
        seen: set[str] = set()
        for event in reversed(self._window):
            kind = event.pulse.kind
            if event.pulse.frame_at >= cutoff or (kind in self._keep_latest and kind not in seen):
                kept.append(event)
            seen.add(kind)
        kept.reverse()
        self._window = kept

    def _decide(self, at: datetime) -> list[Action]:
        window = tuple(self._window)
        mode = self._mode
        out: list[Action] = []
        new_keys: set[tuple] = set()
        new_calls: list[Call] = []
        entered: set[str] = set()  # not the mode the event found: a run can come back to it
        while True:
            row = self._table.row(mode.name)
            if row.final:
                break
            moved = False
            seen = (*self._calls, *new_calls)
            for action in self._run_tree(row.tree, window, replace(mode, calls=seen)):
                if isinstance(action, Call):
                    key = _call_key(action)
                    if key in self._issued or key in new_keys:
                        continue
                    new_keys.add(key)
                    new_calls.append(action)
                else:
                    target = ENDED if isinstance(action, EndWatch) else action.mode
                    if not self._table.allows(mode.name, target):
                        raise TreeError(f"{mode.name} has no exit to {target}")
                    since = action.at if isinstance(action, EnterMode) else None
                    if since is not None:
                        at = max(at, since)  # a later move of this run counts from no earlier
                    by = action.by if isinstance(action, EnterMode) else None
                    mode = ModeState(target, since or at, came_from=mode.name, came_by=by)
                    moved = True
                out.append(action)
            if not moved:
                break
            if mode.name in entered:
                raise TreeError(f"a loop of mode changes inside one event, back to {mode.name}")
            entered.add(mode.name)
        self._mode = mode
        self._issued |= new_keys
        self._calls.extend(new_calls)
        return out

    def _run_tree(
        self, name: str | None, window: tuple[Event, ...], mode: ModeState
    ) -> list[Action]:
        assert name is not None  # a mode that is not final has a tree (ModeRow checks it)
        result = self._trees.get(name)(window, mode, self._params)
        if result is None or isinstance(result, str | bytes):
            raise TreeError(f"tree {name!r} must return actions, not {type(result).__name__}")
        actions = list(result)
        for action in actions:
            if not isinstance(action, Action):
                raise TreeError(f"tree {name!r} returned a {type(action).__name__}, not an action")
        return actions
