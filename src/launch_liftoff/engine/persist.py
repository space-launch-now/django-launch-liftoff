"""The row, the lease, the stream and the notice for the modes runner (build plan U18).

This is the one engine file that imports Django and the persistence modules (``store.py``,
``notify.py``, ``attempts.py``, ``models.py``). It is the named exception in the import rules
(``[tool.importlinter]`` in ``pyproject.toml``); it leaves ``engine/`` in Tasks#1861. The runner
(``runner.py``) talks only to ``WatchRow``. Everything here runs on the runner's loop thread,
which is the only thread that touches the database, with one named exception: the stored event
writer (``EventStore``, thread ``liftoff-eventstore``, U32) writes batches of events from its
own thread and closes its connection when it ends.

It adds no table, no model field and no outcome value (the two tables of the event log and the
calls are in ``models.py``; this file fills them): a row is made, leased, saved and ended
as ``watch_step`` does it, and ``finish_and_notify`` claims the one notice.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from django.db import DatabaseError, IntegrityError, connections, transaction
from django.db.models import Max

from launch_liftoff import conf
from launch_liftoff.attempts import (
    LEASED,
    acquire,
    globally_enabled,
    latest_rows,
    live_check_only,
    may_start_attempt,
    next_attempt,
    take_lease,
)
from launch_liftoff.context import StepContext
from launch_liftoff.engine.actions import Call
from launch_liftoff.engine.commentary import AGREES
from launch_liftoff.engine.eventlog import StoredEventWriter
from launch_liftoff.engine.evidence import Evidence
from launch_liftoff.engine.hook import MODES
from launch_liftoff.engine.pulses import Event, Pulse
from launch_liftoff.engine.spend import UsageSnapshot
from launch_liftoff.engine.statuses import is_in_flight
from launch_liftoff.engine.trees.hold import LEVEL_HIGH, LEVEL_MEDIUM
from launch_liftoff.mode_changes import MODE_CHANGES_KEY
from launch_liftoff.models import (
    CallKind,
    LiftoffCall,
    LiftoffDetection,
    LiftoffEvent,
    LiftoffSwitch,
    LiftoffWitnessEvent,
)
from launch_liftoff.notify import (
    EVENT_NOTICES_KEY,
    HEARD_KEY,
    REASONS_KEY,
    REPLAY_KEY,
    SPEECH_KEY,
    finish_and_notify,
    is_replay,
    notify_event,
    progress_of,
)
from launch_liftoff.store import (
    EVIDENCE_KEEP,
    LEASE_MIN_S,
    end_row,
    finish_row,
    held_keys,
    new_row,
    release_stream,
    round_money,
)
from launch_liftoff.timeutil import iso, parse_iso
from launch_liftoff.types import Deps, LaunchSpec, LiveStream, WatchResult

__all__ = [
    "Acquired",
    "EventStore",
    "Refused",
    "WatchRow",
    "prune_event_log",
    "stored_events",
]

logger = logging.getLogger(__name__)

ENGINE_NAME = MODES

# The signal a hold carries when only the launch record gave it (P28). The tree names it
# ``record``; the notice says what it means.
FROM_THE_RECORD = "from the record"
# The levels of a scrub call (D18). The row keeps the level as its confidence.
SCRUB_LEVELS = (LEVEL_MEDIUM, LEVEL_HIGH)


def liftoff_level(wires: Mapping[str, bool | None] | None, speech_verdict: str) -> str:
    """The level of a liftoff call, from the signals of that call (the one place that sets it).

    Every liftoff call carries the look. ``high`` when a second kind of signal agrees at the frame
    time of the call: a wire that is on, or commentary that agrees (``commentary.AGREES``);
    ``medium`` when the look alone made the call. A wire with no state (``None``, not run or
    blind) and any other speech verdict do not agree.

    The wire state is what the running watch saw (``runner._WireLog`` is in memory): a watch that
    resumed after a restart does not know the pulses of the watch before it, so a liftoff that it
    calls on the look alone is ``medium``, even if a wire was on before the restart."""
    wire_on = any(on is True for on in (wires or {}).values())
    return LEVEL_HIGH if wire_on or speech_verdict == AGREES else LEVEL_MEDIUM


_CALL_KINDS = frozenset(CallKind.values)  # a call of another kind is a note, not a row


class EventStore:
    """Store the events of one watch, a batch at a time. Runs on the writer thread (U32).

    A repeated ``seq`` is skipped, not stored twice: the unique key ``(detection, seq)`` refuses
    it, and one repeat must not cost the rest of its batch (a restart can repeat a number when
    its last save was old). Nothing here logs a pulse value.
    """

    def __init__(self, detection_id: int) -> None:
        self._detection_id = detection_id

    def __call__(self, batch: list[Event]) -> None:
        rows = [
            LiftoffWitnessEvent(
                detection_id=self._detection_id,
                seq=event.seq,
                witness=event.pulse.witness,
                kind=event.pulse.kind,
                value=event.pulse.value,
                frame_at=event.pulse.frame_at,
                arrived_at=event.pulse.arrived_at,
            )
            for event in batch
        ]
        with transaction.atomic():
            LiftoffWitnessEvent.objects.bulk_create(rows, ignore_conflicts=True)

    @staticmethod
    def close_connection() -> None:
        """End this thread's database connections. The writer thread calls it as it ends."""
        connections.close_all()


def stored_events(detection_id: int) -> tuple[Event, ...]:
    """The events of one watch from the table, in ``seq`` order (the order of the live run).

    The result is what ``eventlog.read_events`` gives for the file of the same watch, so
    ``replay_calls`` can read it.
    """
    rows = LiftoffWitnessEvent.objects.filter(detection_id=detection_id).order_by("seq")
    return tuple(
        Event(
            pulse=Pulse(
                witness=row.witness,
                kind=row.kind,
                value=row.value,
                frame_at=row.frame_at,
                arrived_at=row.arrived_at,
            ),
            seq=row.seq,
        )
        for row in rows.iterator()
    )


def prune_event_log(now: datetime) -> int:
    """Delete the events older than ``EVENT_LOG_DAYS`` before ``now``. Return how many.

    Only ``LiftoffWitnessEvent`` rows go: calls, truth and scores are kept. The module has no
    scheduler; the host calls this.
    """
    days = int(conf.get("EVENT_LOG_DAYS"))
    deleted, _ = LiftoffWitnessEvent.objects.filter(
        frame_at__lt=now - timedelta(days=days)
    ).delete()
    return deleted


def _usage_columns(usage: UsageSnapshot | None, model_calls: int) -> dict[str, Any]:
    """The token columns of the row (Tasks#2040). ``unpriced_calls`` is every model call whose
    cost ``api_cost_usd`` does not fully hold: failed, unanswered, with no tokens or no price,
    or made before the columns."""
    if usage is None:
        return {}
    return {
        "input_tokens": usage.input_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "output_tokens": usage.output_tokens,
        "model_usage": usage.model_usage,
        "api_cost_usd": round_money(usage.api_cost_usd),
        "unpriced_calls": max(0, model_calls - usage.priced_calls),
    }


def _resumes_in_flight(spec: LaunchSpec, latest: LiftoffDetection | None) -> bool:
    """True for a row still ``watching`` of a launch that the host calls not open because it is in
    flight (or past In Flight, at Payload Deployed): the watch goes on and the limit after In
    Flight ends it. A launch in flight with no ``watching`` row starts no watch (Tasks#1950)."""
    return (
        latest is not None
        and latest.state == LiftoffDetection.State.WATCHING
        and is_in_flight(spec.status)
    )


CONTENDED = "contended"  # the detail of a begin that lost a race for the key; try next tick


@dataclass(frozen=True)
class Refused:
    """The watch does not run. ``outcome`` is what the call returns (None when another watch
    holds the lease, or when NOTIFY is off and nothing was read)."""

    outcome: str | None
    detail: str = ""


@dataclass(frozen=True)
class Acquired:
    """What a stream search gave: a live ``stream``, or no stream and then either an ``outcome``
    (``stream_ended``, ``stream_refused`` or ``not_live``) or ``wait_s`` (try again later)."""

    stream: LiveStream | None
    wait_s: float = 0.0
    outcome: str | None = None
    detail: str = ""


class WatchRow:
    """The row of one watch, its lease and its stream search. One per ``run_modes_watch``."""

    def __init__(
        self,
        spec: LaunchSpec,
        deps: Deps,
        sleep: Callable[[float], None],
        *,
        replay: bool = False,
    ) -> None:
        self._spec = spec
        self._replay = replay
        self._deps = deps
        self._sleep = sleep
        self._row: LiftoffDetection | None = None
        self._ctx: StepContext | None = None
        self.saved_engine: dict[str, Any] = {}

    # -- begin ------------------------------------------------------------------------------

    def begin(self, now: datetime) -> Refused | None:
        """Take or make the row and the lease. None when the watch may run; else why not.

        A live watch reads only live rows (``latest_rows`` leaves out the rows of a replay). A
        replay (``replay=True``) always gets a new attempt row of its own for its key and is never
        refused by an older row, live or replay; it touches no other row (``_begin_replay``)."""
        if self._replay:
            return self._begin_replay(now)
        spec, deps = self._spec, self._deps
        latest = latest_rows([spec.key]).get(spec.key)
        if latest is not None and latest.state == LiftoffDetection.State.DONE:
            if latest.outcome in ("liftoff", "scrub"):
                # A restart after the call. The claim makes this send nothing a second time; it
                # only sends when the first run died between the row and the notice.
                finish_and_notify(latest, deps)
                return Refused(latest.outcome, "already done")
        if self.switched_off(spec):
            return self._ended(end_row(latest, spec.key, "disabled", now, deps, "switched off"))
        if not spec.open and not _resumes_in_flight(spec, latest):
            host = "the host closed the launch"
            return self._ended(end_row(latest, spec.key, "host_closed", now, deps, host))
        if conf.notify_mode() == "off":
            return self._ended(live_check_only(spec, deps, now, self._sleep))

        created = False
        if latest is not None and latest.state == LiftoffDetection.State.WATCHING:
            row = latest
        else:
            if latest is not None and not may_start_attempt(spec, latest, now):
                return Refused(latest.outcome, "already done")
            try:
                row = self._new_live_row(now)
                created = True
            except IntegrityError:
                found = self._watching_row()
                if found is None:
                    # The insert met a unique entry that is not visible yet (a row of another
                    # watch that has not committed). The supervisor sees a step that did not run
                    # (outcome None, 0 steps, detail ``CONTENDED``) and tries again at its tick.
                    return Refused(None, CONTENDED)
                if is_replay(found):  # a replay that never ended must not hold the key
                    finish_row(found.pk, now, "host_closed", deps)
                    row = self._new_live_row(now)
                    created = True
                else:
                    row = found
        if (
            not created
            and row.lease_until is not None
            and row.lease_until > now
            and spec.key not in held_keys(deps)
        ):
            return Refused(None, LEASED)
        if not take_lease(row, now):
            return Refused(None, LEASED)
        held_keys(deps).add(spec.key)

        return self._start(row, now)

    def _watching_row(self) -> LiftoffDetection | None:
        """The ``watching`` row of the key. One retry of the read: the row that blocked an insert
        may commit between the insert and the read."""
        query = LiftoffDetection.objects.filter(
            launch_key=self._spec.key, state=LiftoffDetection.State.WATCHING
        )
        return query.first() or query.first()

    def _new_live_row(self, now: datetime) -> LiftoffDetection:
        with transaction.atomic():
            return new_row(self._spec, next_attempt(self._spec.key), now)

    def _begin_replay(self, now: datetime) -> Refused | None:
        """The row of a replay: new, marked at birth, with the next free attempt number of the key.

        It never adopts, ends or reads another row. A watch that is running for the key (the
        unique key allows one ``watching`` row for each launch) refuses the replay, whoever it
        belongs to. ``finish_and_notify`` is not called for an older row: the replay sends only
        its own notices."""
        spec, deps = self._spec, self._deps
        if self.switched_off(spec):
            return Refused("disabled", "switched off")
        if not spec.open:
            return Refused("host_closed", "the host closed the launch")
        if conf.notify_mode() == "off":
            return self._ended(live_check_only(spec, deps, now, self._sleep))
        try:
            with transaction.atomic():
                row = new_row(spec, next_attempt(spec.key), now)
                self._mark_replay(row)
        except IntegrityError:
            return Refused(None, "a watch of this launch key is running")
        held_keys(deps).add(spec.key)
        return self._start(row, now)

    def _start(self, row: LiftoffDetection, now: datetime) -> None:
        """Keep the row and build the step context."""
        spec, deps = self._spec, self._deps
        self._row = row
        extra = progress_of(row)["extra"]
        svc = extra.get("svc") or {}
        svc["name"] = spec.name
        svc.setdefault("net0", iso(spec.net))
        self._ctx = StepContext(
            spec=spec,
            deps=deps,
            now=now,
            sleep=self._sleep,
            svc=svc,
            attempt=row.attempt,
            base_cost=Decimal(row.cost_usd),
        )
        saved = extra.get("engine")
        self.saved_engine = dict(saved) if isinstance(saved, dict) else {}
        return None

    @staticmethod
    def _mark_replay(row: LiftoffDetection) -> None:
        """Mark the row as the watch of a recording: ``progress.extra["replay"] = True``. Every
        notice of the row then carries ``replay=True``, and a kept row tells itself from a live
        watch. No column: the mark is in the JSON the row already has."""
        progress = progress_of(row)
        progress["extra"][REPLAY_KEY] = True
        row.progress = progress
        row.save(update_fields=["progress"])

    @staticmethod
    def _ended(result: Any) -> Refused:
        return Refused(result.outcome, result.detail)

    # -- what the loop reads -----------------------------------------------------------------

    @property
    def started_at(self) -> datetime:
        assert self._row is not None
        return self._row.started_at

    @property
    def attempt(self) -> int:
        assert self._row is not None
        return self._row.attempt

    @property
    def key(self) -> str:
        """The launch key: the one name of the launch that a log line may carry."""
        return self._spec.key

    @property
    def stream_kind(self) -> str:
        """The kind of the bound stream (``youtube`` or ``x``), or ``""`` before one is bound."""
        assert self._ctx is not None
        return (self._ctx.svc.get("stream") or {}).get("kind", "")

    @property
    def saved_calls(self) -> int:
        """The model calls that the ``calls`` column holds (0 for a new row)."""
        assert self._row is not None
        return max(int(self._row.calls or 0), 0)

    @property
    def saved_model_usage(self) -> Any:
        """The ``model_usage`` column (None for a new row)."""
        assert self._row is not None
        return self._row.model_usage

    @property
    def saved_priced_calls(self) -> int:
        """The model calls of earlier runs whose cost the saved columns hold in full."""
        assert self._row is not None
        unpriced = self._row.unpriced_calls
        return 0 if unpriced is None or unpriced < 0 else max(self.saved_calls - unpriced, 0)

    @property
    def base_cost(self) -> Decimal:
        """What earlier runs of this attempt already spent."""
        assert self._ctx is not None
        return self._ctx.base_cost

    @property
    def net0(self) -> datetime:
        """The NET when the attempt began (the NET-moved rule measures from it)."""
        assert self._ctx is not None
        return parse_iso(self._ctx.svc["net0"])

    def switched_off(self, spec: LaunchSpec) -> bool:
        """True when the global switch, the spec or the per-launch switch turned the watch off."""
        return (
            not globally_enabled()
            or not spec.enabled
            or LiftoffSwitch.objects.filter(launch_key=spec.key, enabled=False).exists()
        )

    # -- the stream ---------------------------------------------------------------------------

    def acquire(self, now: datetime, spec: LaunchSpec | None = None) -> Acquired:
        """Find a live stream with the existing search (breaker and dead list included).

        ``spec`` is the launch as the step reads it: the search then uses its links, NET and
        window end, so a link that Launch Library adds during the wait is found (Tasks#2022). The
        dead list stays: it is in the row, not in the spec."""
        assert self._ctx is not None
        self._ctx.now = now
        if spec is not None:
            self._ctx.spec = spec
        found = acquire(self._ctx)
        return Acquired(found.stream, found.wait_s, found.outcome, found.detail)

    @property
    def detection(self) -> LiftoffDetection:
        """The row of this watch (for the truth tracker and the scorer)."""
        assert self._row is not None
        return self._row

    @property
    def detection_id(self) -> int:
        assert self._row is not None
        return self._row.pk

    # -- the event log and the calls (U32) ----------------------------------------------------

    def event_writer(self) -> StoredEventWriter:
        """A stored event writer for this watch (not started). The runner starts and closes it."""
        return StoredEventWriter(EventStore(self.detection_id), on_end=EventStore.close_connection)

    def last_stored_seq(self) -> int:
        """The newest ``seq`` of this watch in the table, or 0: a restart numbers after it."""
        newest = LiftoffWitnessEvent.objects.filter(detection_id=self.detection_id).aggregate(
            newest=Max("seq")
        )["newest"]
        return newest or 0

    def record_call(
        self,
        call: Call,
        *,
        decider: str,
        live: bool,
        decided_seq: int,
        decided_at: datetime,
        wires: dict[str, bool | None],
    ) -> LiftoffCall | None:
        """Write the row of one call (T2); None for a note that is no call.

        ``called_at`` is the frame time of the call, ``decided_seq`` the ``seq`` of the event
        that decided it and ``decided_at`` the clock when the decider returned it. ``wires`` is
        the state of the two wires at the call. ``live`` is False for a shadow decider. A hold
        points at its ``LiftoffEvent`` (found by the frame time, as ``open_hold`` made it). The
        same call written twice gives one row. A database fault is logged and returns None: the
        notice matters more than the record.
        """
        if call.kind not in _CALL_KINDS:
            return None
        level = call.detail.get("level")
        try:
            with transaction.atomic():
                hold = None
                if call.kind == CallKind.HOLD:
                    hold = self._find_event_row(self.detection, call.at, None)
                stored, _ = LiftoffCall.objects.get_or_create(
                    detection_id=self.detection_id,
                    decider=decider,
                    kind=call.kind,
                    decided_seq=decided_seq,
                    defaults={
                        "called_at": call.at,
                        "decided_at": decided_at,
                        "from_record": call.from_record,
                        "live": live,
                        "wire_light": wires.get("light"),
                        "wire_motion": wires.get("motion"),
                        "level": level
                        if call.kind == CallKind.SCRUB and level in SCRUB_LEVELS
                        else "",
                        "signals": list(call.signals),
                        "event": hold,
                    },
                )
        except DatabaseError as exc:
            logger.error("call row not stored: %s", type(exc).__name__)
            return None
        return stored

    # -- holds --------------------------------------------------------------------------------

    def open_hold(
        self,
        call: Call,
        evidence: Evidence | None = None,
        mode_changes: list[dict[str, str]] | None = None,
        notice: str | None = None,
    ) -> bool:
        """Write the event row of a hold call and send its one notice. True when this call sent it.

        ``notice`` is ``scrub_pending`` or ``count_resumed`` for a scrub that is not confirmed
        (Tasks#1862): the row is still a hold row, and a marker on the watch row gives the notice
        its form (no new column, no new choice).

        The row is found by the frame time of the call, so a replay of the same call makes no
        second row; a second hold at another time makes a second row. The claim sends the notice
        once, so a restart that finds the row sends nothing more (and sends the notice that the
        first run never sent, if it died between the row and the notice). ``evidence`` (the
        reason lines and the picture of the hold) is kept with the signals, so a retry sends the
        same notice. ``mode_changes`` (the list of the watch now) goes on the row object first, as
        ``progress.extra["engine"]["mode_changes"]`` and nothing else of the engine state: the
        saved mode and number stay at the last checkpoint, so a watch that dies before the notice
        resumes in the older mode and makes this call again. The write that keeps the signals
        carries the list and the notice shows the mode changes up to this hold, with no write of
        its own.
        """
        row = self._row
        assert row is not None
        if mode_changes is not None:
            progress = progress_of(row)
            saved = progress["extra"].get("engine")
            progress["extra"]["engine"] = {
                **(saved if isinstance(saved, dict) else {}),
                MODE_CHANGES_KEY: list(mode_changes),
            }
            row.progress = progress
        event = self._event_row(row, call.at, notice)
        signals = (FROM_THE_RECORD,) if call.from_record else tuple(call.signals)
        evidence = evidence or Evidence()
        return notify_event(
            event.pk,
            self._deps,
            signals=signals,
            detection=row,
            reasons=evidence.reasons,
            sheet=evidence.sheet,
            heard=evidence.heard,
            speech=(evidence.speech_verdict, evidence.speech_note),
            notice=notice,
        )

    @staticmethod
    def _find_event_row(
        row: LiftoffDetection, at: datetime, notice: str | None
    ) -> LiftoffEvent | None:
        """The hold row at ``at`` with the form ``notice`` (None is a plain hold), or None."""
        named = progress_of(row)["extra"].get(EVENT_NOTICES_KEY) or {}
        for found in LiftoffEvent.objects.filter(
            detection=row, kind=LiftoffEvent.Kind.HOLD, first_seen_at=at
        ).order_by("pk"):
            if (named.get(str(found.pk)) or None) == notice:
                return found
        return None

    @classmethod
    def _event_row(cls, row: LiftoffDetection, at: datetime, notice: str | None) -> LiftoffEvent:
        """The hold row of one call: found by its frame time and its form (a plain hold, or the
        ``notice`` that the marker of the watch row names), made when it is not there. A hold and a
        notice at the same frame time are two rows, so one never takes the other's notice."""
        found = cls._find_event_row(row, at, notice)
        if found is not None:
            return found
        return LiftoffEvent.objects.create(
            detection=row, kind=LiftoffEvent.Kind.HOLD, first_seen_at=at
        )

    def close_holds(self, now: datetime) -> None:
        """The watch left ``HOLD``: every open hold of this row is resolved."""
        row = self._row
        assert row is not None
        row.events.filter(kind=LiftoffEvent.Kind.HOLD, resolved_at__isnull=True).update(
            resolved_at=now
        )

    def reopen_hold(self) -> None:
        """The watch is back in ``HOLD`` with no new call (the same hold, Tasks#2155): the
        newest hold of this row is open again."""
        row = self._row
        assert row is not None
        holds = row.events.filter(kind=LiftoffEvent.Kind.HOLD)
        newest = holds.order_by("-first_seen_at", "-pk").values_list("pk", flat=True)[:1]
        holds.filter(pk__in=list(newest)).update(resolved_at=None)

    # -- saving -------------------------------------------------------------------------------

    def checkpoint(
        self,
        now: datetime,
        engine: dict[str, Any],
        cost: Decimal,
        model_calls: int,
        *,
        usage: UsageSnapshot | None = None,
    ) -> bool:
        """Save the engine state, the cost, the model calls, the tokens and the lease. The row
        stays ``watching``. ``model_calls`` goes to the ``calls`` column.

        The write is an update on the row that is still ``watching``: it never writes over a row
        that another process ended (``row.save()`` would write every field, ``state`` too, and
        bring a done row back). False means the row is no longer ``watching``; the watch must
        end with no notice of its own."""
        row, ctx = self._row, self._ctx
        assert row is not None and ctx is not None
        progress = progress_of(row)
        progress["extra"]["svc"] = ctx.svc
        progress["extra"]["engine"] = engine
        fields: dict[str, Any] = {
            "progress": progress,
            "calls": model_calls,
            "last_step_at": now,
            "lease_until": now + timedelta(seconds=LEASE_MIN_S),
            "cost_usd": round_money(cost),
            **_usage_columns(usage, model_calls),
        }
        stream = ctx.svc.get("stream")
        if stream:
            fields["stream_kind"], fields["stream_url"] = stream["kind"], stream["url"][:500]
        kept = LiftoffDetection.objects.filter(
            pk=row.pk, state=LiftoffDetection.State.WATCHING
        ).update(**fields)
        if kept:
            for name, value in fields.items():
                setattr(row, name, value)
        return bool(kept)

    def finish(
        self,
        outcome: str,
        now: datetime,
        *,
        detail: str,
        engine: dict[str, Any],
        cost: Decimal,
        model_calls: int,
        usage: UsageSnapshot | None = None,
        call: Call | None = None,
        evidence: Evidence | None = None,
        wires: Mapping[str, bool | None] | None = None,
    ) -> bool:
        """End the row with ``outcome`` and send its one notice. True when this call sent it.

        ``call`` is the liftoff or the scrub call: its frame time becomes ``event_seen_at``, the
        time that the notice shows, and its signals go to the notice. The level of a scrub call
        (``medium`` or ``high``) is kept as the confidence of the row, so the notice shows it. A
        liftoff call gets its level from ``liftoff_level`` (``wires`` is the state of the wires at
        the call; the speech verdict comes from ``evidence``).
        ``model_calls`` is the count of model calls of the watch; it goes to the ``calls`` column.
        ``evidence`` is the picture (kept in ``evidence_sheet``), the reason lines (kept in
        ``progress.extra["reasons"]``) and the commentary (``heard`` and ``speech`` in the same
        place) of the call or of the no-result end.
        """
        row, ctx = self._row, self._ctx
        assert row is not None and ctx is not None
        ctx.svc["detail"] = ctx.svc.get("detail") or detail
        progress = progress_of(row)
        progress["extra"]["svc"] = ctx.svc
        progress["extra"]["engine"] = engine
        entry: dict[str, Any] = {"at": iso(now), "ended": outcome, "note": detail}
        fields: dict[str, Any] = {
            "last_step_at": now,
            "cost_usd": round_money(cost),
            "calls": model_calls,
            **_usage_columns(usage, model_calls),
        }
        if call is not None:
            progress["signals"] = list(call.signals)
            entry["call"] = {
                "kind": call.kind,
                "at": iso(call.at),
                "signals": list(call.signals),
                "detail": call.detail,
            }
            fields["event_seen_at"] = call.at
            fields["lag_s"] = ctx.svc.get("lag_s")
            level = call.detail.get("level")
            if call.kind == "scrub" and level in SCRUB_LEVELS:
                fields["confidence"] = level
            elif call.kind == "liftoff":
                verdict = evidence.speech_verdict if evidence is not None else ""
                fields["confidence"] = liftoff_level(wires, verdict)
        if evidence is not None:
            if evidence.sheet:
                fields["evidence_sheet"] = evidence.sheet
            progress["extra"][REASONS_KEY] = list(evidence.reasons)
            progress["extra"][HEARD_KEY] = list(evidence.heard)
            progress["extra"][SPEECH_KEY] = [evidence.speech_verdict, evidence.speech_note]
        fields["progress"] = progress
        fields["evidence"] = [*list(row.evidence or []), entry][-EVIDENCE_KEEP:]
        stream = ctx.svc.get("stream")
        if stream:
            fields["stream_kind"], fields["stream_url"] = stream["kind"], stream["url"][:500]
        finished = finish_row(row.pk, now, outcome, self._deps, fields=fields)
        return finish_and_notify(finished, self._deps)

    def release(self) -> None:
        """Let go of the lease marker and the stream held by this process."""
        release_stream(self._deps, self._spec.key)

    def result(self, outcome: str | None, steps: int, *, stopped: bool = False) -> WatchResult:
        row = (
            LiftoffDetection.objects.filter(launch_key=self._spec.key).order_by("-attempt").first()
        )
        return WatchResult(
            outcome=outcome,
            steps=steps,
            attempt=row.attempt if row else None,
            cost_usd=row.cost_usd if row else Decimal(0),
            stopped=stopped,
        )
