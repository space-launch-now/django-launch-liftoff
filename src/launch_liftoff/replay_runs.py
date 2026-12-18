"""The calls that a replay summary compares: those of the replay (``WatchedDecider``) and those
of the live run, from an event file (``read_live_calls``) or the database (``find_live_run``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from django.core.management.base import CommandError

from launch_liftoff.engine.actions import Action, Call, EndWatch
from launch_liftoff.engine.decider import Decider
from launch_liftoff.engine.eventlog import EngineParts, EventLogError, read_events, replay_calls
from launch_liftoff.engine.pulses import Event
from launch_liftoff.engine.runner import parse_event_file
from launch_liftoff.models import CallKind, LiftoffCall, LiftoffDetection
from launch_liftoff.replay_report import RESULT_KINDS, ReplayCall

_OPEN_END = "none: the events end with the watch open"


# --- The replay of the events ---------------------------------------------------------------------


def _replay_call(call: Call) -> ReplayCall:
    level = call.detail.get("level") if call.kind == CallKind.SCRUB else None
    level = level if level in LiftoffCall.Level.values else ""
    return ReplayCall(call.kind, call.at, tuple(call.signals), level)


class WatchedDecider:
    """A decider for ``replay_calls`` that also keeps what a report needs. It passes each event on
    and gives back the actions as they are, so it changes nothing."""

    def __init__(self, decider: Decider):
        self._decider = decider
        self._end: str | None = None

    def feed(self, event: Event) -> list[Action]:
        actions = self._decider.feed(event)
        for action in actions:
            if isinstance(action, EndWatch) and self._end is None:
                self._end = action.reason
        return actions

    @property
    def calls(self) -> tuple[ReplayCall, ...]:
        return tuple(_replay_call(call) for call in self._decider.calls)

    @property
    def mode(self) -> str:
        return self._decider.mode

    @property
    def dropped_count(self) -> int:
        return self._decider.dropped_count

    @property
    def end_reason(self) -> str:
        """The ``EndWatch`` reason; else the call that brought a final mode; else none."""
        if self._end is not None:
            return self._end
        if not self._decider.done:
            return _OPEN_END
        final = [call.kind for call in self._decider.calls if call.kind in RESULT_KINDS]
        return final[-1] if final else f"the watch reached {self.mode}"


def read_live_calls(
    path: str, parts: EngineParts, note: Callable[[str], None], *, lenient: bool = False
) -> tuple[ReplayCall, ...]:
    """The calls of ``--live``: its event file through a fresh decider of ``parts``."""
    try:
        result = read_events(path, lenient=lenient)
    except EventLogError as exc:
        raise CommandError(f"--live: {exc}") from exc
    for line in result.notes:
        note(f"--live: {line}")
    watched = WatchedDecider(parts.decider())
    try:
        for _ in replay_calls(result.events, watched):
            pass
    except Exception as exc:  # a tree's own error text could hold a pulse value
        raise CommandError(f"--live: a decision tree failed: {type(exc).__name__}") from exc
    return watched.calls


# --- The live run in the database -----------------------------------------------------------------


@dataclass(frozen=True)
class LiveRun:
    """What is known of the live run. ``calls`` is None when they are not known: its row was not
    read, or the row does not hold the calls of the whole run (see ``_stored_calls``)."""

    detection_id: int | None = None
    launch_key: str | None = None
    attempt: int | None = None
    calls: tuple[ReplayCall, ...] | None = None


def _stored_calls(
    row: LiftoffDetection, note: Callable[[str], None]
) -> tuple[ReplayCall, ...] | None:
    """The live calls that ``row`` holds. None, with a note, when they are not the calls of the
    whole run: the run has not ended, or it ended with a call that was not stored."""
    unknown = f"the stored calls are not known: detection {row.pk}"
    if row.state == LiftoffDetection.State.WATCHING:
        note(f"{unknown} is still watching")
        return None
    calls = tuple(
        ReplayCall(c.kind, c.called_at, tuple(c.signals), c.level)
        for c in row.calls_made.filter(live=True).order_by("called_at", "decided_seq")
    )
    with_a_call = (LiftoffDetection.Outcome.LIFTOFF, LiftoffDetection.Outcome.SCRUB)
    if row.outcome in with_a_call and row.outcome not in {call.kind for call in calls}:
        note(f"{unknown} ended with {row.outcome} but has no {row.outcome} call row")
        return None
    return calls


def find_live_run(
    detection_id: int | None, note: Callable[[str], None], event_file: str | None = None
) -> LiveRun:
    """The live run of ``--detection``; with none, of an event file named as the runner names it
    (``parse_event_file``). A database error is noted by its type and never raised."""
    named = parse_event_file(event_file) if event_file else None
    key, attempt = named or (None, None)
    if detection_id is not None:
        wanted = {"pk": detection_id}
    elif named:
        wanted = {"launch_key": key, "attempt": attempt}
    else:
        return LiveRun()
    try:
        columns = ("launch_key", "attempt", "state", "outcome")
        row = LiftoffDetection.objects.filter(**wanted).only(*columns).first()
        if row is not None:
            return LiveRun(row.pk, row.launch_key, row.attempt, _stored_calls(row, note))
        if detection_id is not None:
            note(f"no detection {detection_id} in the database")
    except Exception as exc:  # the error text could hold a host name or a password
        note(f"the detection was not read from the database: {type(exc).__name__}")
    return LiveRun(detection_id, key, attempt)
