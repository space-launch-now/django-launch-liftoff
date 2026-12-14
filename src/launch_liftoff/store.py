"""Row persistence: create, save, finish and end a ``LiftoffDetection`` (plan section 5)."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from django.db import transaction

from launch_liftoff.models import LiftoffDetection
from launch_liftoff.notify import finish_and_notify, svc_of
from launch_liftoff.timeutil import iso
from launch_liftoff.types import (
    Deps,
    LaunchSpec,
    LiveStream,
    StepResult,
    StreamRef,
)

LEASE_MIN_S = 180.0
EVIDENCE_KEEP = 20


def progress_of(row: LiftoffDetection | None) -> dict[str, Any]:
    """The ``progress`` JSON of a row, ready to change: a copy that holds ``signals`` and ``extra``.

    A modes row keeps only these two keys (a new row has no others; ``signals`` and ``extra`` are
    the keys that the module and the host read). A row written before the change still holds the
    keys of the removed rules engine (``mode``, ``tiles``, ``hold`` and the like): they are left
    as they are, never read and never written back with a new value. It never raises: a
    ``progress`` or an ``extra`` that is not a dict, or ``signals`` that is not a list or a tuple,
    gives the empty shape."""
    stored = row.progress if row is not None else None
    data = dict(stored) if isinstance(stored, dict) else {}
    signals = data.get("signals")
    data["signals"] = list(signals) if isinstance(signals, (list, tuple)) else []
    extra = data.get("extra")
    data["extra"] = dict(extra) if isinstance(extra, dict) else {}
    return data


def round_money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)


def open_streams(deps: Deps) -> dict[str, tuple[StreamRef, LiveStream]]:
    return deps.state.setdefault("streams", {})


def held_keys(deps: Deps) -> set[str]:
    return deps.state.setdefault("held", set())


def release_stream(deps: Deps, key: str) -> None:
    held = deps.state.get("held")
    if held is not None:
        held.discard(key)
    cur = open_streams(deps).pop(key, None)
    if cur is not None:
        try:
            cur[1].close()
        except Exception:  # noqa: S110  a close error must not hide the result
            pass


# --- Row work ----------------------------------------------------------------------------------


def new_row(spec: LaunchSpec, attempt: int, now: datetime) -> LiftoffDetection:
    progress = progress_of(None)
    progress["extra"]["svc"] = {"net0": iso(spec.net), "name": spec.name}
    return LiftoffDetection.objects.create(
        launch_key=spec.key,
        attempt=attempt,
        started_at=now,
        last_step_at=now,
        lease_until=now + timedelta(seconds=LEASE_MIN_S),
        progress=progress,
    )


def finish_row(
    row_id: int,
    now: datetime,
    outcome: str,
    deps: Deps,
    *,
    fields: dict[str, Any] | None = None,
) -> LiftoffDetection:
    """Write the outcome and ``state=done`` in one transaction, with the row locked."""
    with transaction.atomic():
        row = LiftoffDetection.objects.select_for_update().get(pk=row_id)
        if row.state == LiftoffDetection.State.DONE:
            return row
        for name, value in (fields or {}).items():
            setattr(row, name, value)
        row.state = LiftoffDetection.State.DONE
        row.outcome = outcome
        row.ended_at = now
        row.lease_until = None
        row.save()
        row.events.filter(resolved_at__isnull=True).update(resolved_at=now)
    release_stream(deps, row.launch_key)
    return row


def end_row(
    row: LiftoffDetection | None,
    spec_key: str,
    outcome: str,
    now: datetime,
    deps: Deps,
    detail: str,
) -> StepResult:
    """End a watching row with a no-notification outcome. Without a row, only report it."""
    notified = False
    if row is not None and row.state == LiftoffDetection.State.WATCHING:
        svc = svc_of(row)
        svc["detail"] = detail
        progress = progress_of(row)
        progress["extra"]["svc"] = svc
        finished = finish_row(row.pk, now, outcome, deps, fields={"progress": progress})
        notified = finish_and_notify(finished, deps)
    else:
        release_stream(deps, spec_key)
    return StepResult(done=True, outcome=outcome, next_in_s=0.0, notified=notified, detail=detail)
