"""The row, the lease, the stream and the notice for the modes runner (build plan U18).

This is the one engine file that imports the private helpers of ``store.py``, ``notify.py`` and
``services.py``. The runner (``runner.py``) talks only to ``WatchRow``. Everything here runs on
the runner's loop thread, which is the only thread that touches the database.

It adds no table, no model field and no outcome value: a row is made, leased, saved and ended
as ``watch_step`` does it, and ``finish_and_notify`` claims the one notice.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from django.db import IntegrityError, transaction

from launch_liftoff import conf
from launch_liftoff.engine.actions import Call
from launch_liftoff.engine.hook import MODES
from launch_liftoff.models import LiftoffDetection, LiftoffEvent, LiftoffSwitch
from launch_liftoff.notify import _claim_and_send, _event_notification, finish_and_notify
from launch_liftoff.services import (
    LEASED,
    _acquire,
    _Ctx,
    _globally_enabled,
    _latest_rows,
    _live_check_only,
    _may_start_attempt,
    _take_lease,
)
from launch_liftoff.store import (
    EVIDENCE_KEEP,
    LEASE_MIN_S,
    _end_row,
    _finish,
    _held,
    _money,
    _new_row,
    _release,
)
from launch_liftoff.timeutil import iso, parse_iso
from launch_liftoff.types import Deps, LaunchSpec, LiveStream, Progress, WatchResult

__all__ = ["Acquired", "Refused", "WatchRow"]

logger = logging.getLogger(__name__)

ENGINE_NAME = MODES

# The signal a hold carries when only the launch record gave it (P28). The tree names it
# ``record``; the notice says what it means.
FROM_THE_RECORD = "from the record"
# The levels of a scrub call (D18). The row keeps the level as its confidence.
SCRUB_LEVELS = ("medium", "high")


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

    def __init__(self, spec: LaunchSpec, deps: Deps, sleep: Callable[[float], None]) -> None:
        self._spec = spec
        self._deps = deps
        self._sleep = sleep
        self._row: LiftoffDetection | None = None
        self._ctx: _Ctx | None = None
        self.saved_engine: dict[str, Any] = {}

    # -- begin ------------------------------------------------------------------------------

    def begin(self, now: datetime) -> Refused | None:
        """Take or make the row and the lease. None when the watch may run; else why not."""
        spec, deps = self._spec, self._deps
        latest = _latest_rows([spec.key]).get(spec.key)
        if latest is not None and latest.state == LiftoffDetection.State.DONE:
            if latest.outcome in ("liftoff", "scrub"):
                # A restart after the call. The claim makes this send nothing a second time; it
                # only sends when the first run died between the row and the notice.
                finish_and_notify(latest, deps)
                return Refused(latest.outcome, "already done")
        if self.switched_off(spec):
            return self._ended(_end_row(latest, spec.key, "disabled", now, deps, "switched off"))
        if not spec.open:
            host = "the host closed the launch"
            return self._ended(_end_row(latest, spec.key, "host_closed", now, deps, host))
        if conf.notify_mode() == "off":
            return self._ended(_live_check_only(spec, deps, now, self._sleep))

        attempt = latest.attempt if latest is not None else 1
        created = False
        if latest is not None and latest.state == LiftoffDetection.State.WATCHING:
            row = latest
        else:
            if latest is not None:
                if not _may_start_attempt(spec, latest, MODES):
                    return Refused(latest.outcome, "already done")
                attempt = latest.attempt + 1
            try:
                with transaction.atomic():
                    row = _new_row(spec, attempt, now)
                created = True
            except IntegrityError:
                found = LiftoffDetection.objects.filter(
                    launch_key=spec.key, state=LiftoffDetection.State.WATCHING
                ).first()
                if found is None:
                    raise
                row = found
        if (
            not created
            and row.lease_until is not None
            and row.lease_until > now
            and spec.key not in _held(deps)
        ):
            return Refused(None, LEASED)
        if not _take_lease(row, now):
            return Refused(None, LEASED)
        _held(deps).add(spec.key)

        self._row = row
        svc = ((row.progress or {}).get("extra") or {}).get("svc") or {}
        svc["name"] = spec.name
        svc.setdefault("net0", iso(spec.net))
        self._ctx = _Ctx(
            spec=spec,
            deps=deps,
            now=now,
            sleep=self._sleep,
            svc=svc,
            attempt=row.attempt,
            base_cost=Decimal(row.cost_usd),
        )
        saved = ((row.progress or {}).get("extra") or {}).get("engine")
        self.saved_engine = dict(saved) if isinstance(saved, dict) else {}
        return None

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
            not _globally_enabled()
            or not spec.enabled
            or LiftoffSwitch.objects.filter(launch_key=spec.key, enabled=False).exists()
        )

    # -- the stream ---------------------------------------------------------------------------

    def acquire(self, now: datetime) -> Acquired:
        """Find a live stream with the existing search (breaker and dead list included)."""
        assert self._ctx is not None
        self._ctx.now = now
        found = _acquire(self._ctx)
        return Acquired(found.stream, found.wait_s, found.outcome, found.detail)

    # -- holds --------------------------------------------------------------------------------

    def open_hold(self, call: Call) -> bool:
        """Write the event row of a hold call and send its one notice. True when this call sent it.

        The row is found by the frame time of the call, so a replay of the same call makes no
        second row; a second hold at another time makes a second row. The claim sends the notice
        once, so a restart that finds the row sends nothing more (and sends the notice that the
        first run never sent, if it died between the row and the notice).
        """
        row = self._row
        assert row is not None
        event, _ = LiftoffEvent.objects.get_or_create(
            detection=row, kind=LiftoffEvent.Kind.HOLD, first_seen_at=call.at
        )
        signals = (FROM_THE_RECORD,) if call.from_record else tuple(call.signals)
        return _claim_and_send(
            LiftoffEvent,
            event.pk,
            lambda e: replace(
                _event_notification(LiftoffEvent.objects.select_related("detection").get(pk=e.pk)),
                signals=signals,
            ),
            self._deps,
        )

    def close_holds(self, now: datetime) -> None:
        """The watch left ``HOLD``: every open hold of this row is resolved."""
        row = self._row
        assert row is not None
        row.events.filter(kind=LiftoffEvent.Kind.HOLD, resolved_at__isnull=True).update(
            resolved_at=now
        )

    # -- saving -------------------------------------------------------------------------------

    def checkpoint(self, now: datetime, engine: dict[str, Any], cost: Decimal) -> None:
        """Save the engine state, the cost and the lease. The row stays ``watching``."""
        row, ctx = self._row, self._ctx
        assert row is not None and ctx is not None
        progress = Progress.from_dict(row.progress)
        progress.extra["svc"] = ctx.svc
        progress.extra["engine"] = engine
        row.progress = progress.to_dict()
        row.last_step_at = now
        row.lease_until = now + timedelta(seconds=LEASE_MIN_S)
        row.cost_usd = _money(cost)
        stream = ctx.svc.get("stream")
        if stream:
            row.stream_kind, row.stream_url = stream["kind"], stream["url"][:500]
        row.save()

    def finish(
        self,
        outcome: str,
        now: datetime,
        *,
        detail: str,
        engine: dict[str, Any],
        cost: Decimal,
        call: Call | None = None,
    ) -> bool:
        """End the row with ``outcome`` and send its one notice. True when this call sent it.

        ``call`` is the liftoff or the scrub call: its frame time becomes ``event_seen_at``, the
        time that the notice shows, and its signals go to the notice. The level of a scrub call
        (``medium`` or ``high``) is kept as the confidence of the row, so the notice shows it.
        """
        row, ctx = self._row, self._ctx
        assert row is not None and ctx is not None
        ctx.svc["detail"] = ctx.svc.get("detail") or detail
        progress = Progress.from_dict(row.progress)
        progress.extra["svc"] = ctx.svc
        progress.extra["engine"] = engine
        entry: dict[str, Any] = {"at": iso(now), "ended": outcome, "note": detail}
        fields: dict[str, Any] = {"last_step_at": now, "cost_usd": _money(cost)}
        if call is not None:
            progress.signals = list(call.signals)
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
        fields["progress"] = progress.to_dict()
        fields["evidence"] = [*list(row.evidence or []), entry][-EVIDENCE_KEEP:]
        stream = ctx.svc.get("stream")
        if stream:
            fields["stream_kind"], fields["stream_url"] = stream["kind"], stream["url"][:500]
        finished = _finish(row.pk, now, outcome, self._deps, fields=fields)
        return finish_and_notify(finished, self._deps)

    def release(self) -> None:
        """Let go of the lease marker and the stream held by this process."""
        _release(self._deps, self._spec.key)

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
