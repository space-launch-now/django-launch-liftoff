"""Row persistence: create, save, finish and end a ``LiftoffDetection`` (plan section 5)."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from django.db import transaction

from launch_liftoff.context import StepContext
from launch_liftoff.models import LiftoffDetection, LiftoffEvent
from launch_liftoff.notify import finish_and_notify, notify_event, svc_of
from launch_liftoff.timeutil import iso
from launch_liftoff.types import (
    Decision,
    Deps,
    LaunchSpec,
    LiveStream,
    Progress,
    StepResult,
    StreamRef,
)

LEASE_MIN_S = 180.0
EVIDENCE_KEEP = 20


def round_money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)


def _lease_seconds(next_in_s: float) -> float:
    return max(3 * next_in_s, LEASE_MIN_S)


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
    progress = Progress()
    progress.extra["svc"] = {"net0": iso(spec.net), "name": spec.name}
    return LiftoffDetection.objects.create(
        launch_key=spec.key,
        attempt=attempt,
        started_at=now,
        last_step_at=now,
        lease_until=now + timedelta(seconds=LEASE_MIN_S),
        progress=progress.to_dict(),
    )


def _save_progress(
    row: LiftoffDetection,
    ctx: StepContext,
    progress: Progress,
    evidence: dict[str, Any],
    next_in_s: float,
) -> None:
    progress.extra["svc"] = ctx.svc
    row.progress = progress.to_dict()
    row.evidence = [*list(row.evidence or []), evidence][-EVIDENCE_KEEP:]
    row.last_step_at = ctx.now
    row.lease_until = ctx.now + timedelta(seconds=_lease_seconds(next_in_s))
    row.calls += ctx.calls
    row.cost_usd = round_money(Decimal(row.cost_usd) + ctx.cost)
    stream = ctx.svc.get("stream")
    if stream:
        row.stream_kind, row.stream_url = stream["kind"], stream["url"][:500]
    row.save()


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
        progress = Progress.from_dict(row.progress)
        progress.extra["svc"] = svc
        finished = finish_row(row.pk, now, outcome, deps, fields={"progress": progress.to_dict()})
        notified = finish_and_notify(finished, deps)
    else:
        release_stream(deps, spec_key)
    return StepResult(done=True, outcome=outcome, next_in_s=0.0, notified=notified, detail=detail)


def _apply_events(row: LiftoffDetection, decision: Decision, now: datetime, deps: Deps) -> None:
    """Hold rows (plan 9.1 S2 with the 2026-12-11 change). One row and one notice per episode."""
    if decision.hold_resolved:
        row.events.filter(kind="hold", resolved_at__isnull=True).update(resolved_at=now)
    opened = decision.hold_opened
    if opened is not None:
        event, created = LiftoffEvent.objects.get_or_create(
            detection=row,
            kind="hold",
            first_seen_at=opened.first_seen_at,
            defaults={"clock_value": opened.clock_text[:32]},
        )
        if created:
            notify_event(event.pk, deps)


def _finish_decision(
    row: LiftoffDetection, ctx: StepContext, decision: Decision, sheet: bytes | None
) -> LiftoffDetection:
    progress = decision.progress
    progress.signals = list(decision.signals)
    progress.extra["svc"] = ctx.svc
    evidence = [*list(row.evidence or []), decision.evidence][-EVIDENCE_KEEP:]
    fields: dict[str, Any] = {
        "progress": progress.to_dict(),
        "evidence": evidence,
        "confidence": decision.confidence,
        "event_seen_at": decision.event_seen_at,
        "last_step_at": ctx.now,
        "calls": row.calls + ctx.calls,
        "cost_usd": round_money(Decimal(row.cost_usd) + ctx.cost),
        "lag_s": ctx.svc.get("lag_s"),
        "evidence_sheet": sheet if decision.outcome in ("liftoff", "scrub") else None,
    }
    stream = ctx.svc.get("stream")
    if stream:
        fields["stream_kind"], fields["stream_url"] = stream["kind"], stream["url"][:500]
    assert decision.outcome is not None
    return finish_row(row.pk, ctx.now, decision.outcome, ctx.deps, fields=fields)


def _finish_with(
    row: LiftoffDetection, ctx: StepContext, outcome: str, progress: Progress, note: str
) -> StepResult:
    """End on an outcome that the rules did not give (budget, timeout, stream failures...)."""
    ctx.svc["detail"] = ctx.svc.get("detail") or note
    progress.extra["svc"] = ctx.svc
    stream = ctx.svc.get("stream")
    fields: dict[str, Any] = {
        "progress": progress.to_dict(),
        "evidence": [
            *list(row.evidence or []),
            {"at": iso(ctx.now), "ended": outcome, "note": note},
        ][-EVIDENCE_KEEP:],
        "last_step_at": ctx.now,
        "calls": row.calls + ctx.calls,
        "cost_usd": round_money(Decimal(row.cost_usd) + ctx.cost),
    }
    if stream:
        fields["stream_kind"], fields["stream_url"] = stream["kind"], stream["url"][:500]
    finished = finish_row(row.pk, ctx.now, outcome, ctx.deps, fields=fields)
    notified = finish_and_notify(finished, ctx.deps)
    return StepResult(done=True, outcome=outcome, next_in_s=0.0, notified=notified, detail=note)
