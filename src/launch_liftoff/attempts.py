"""What a watch does before and while it runs: the attempt rule, the lease and the stream.

The modes engine (``engine/persist.py``) uses these. They were private names in ``services.py``
(of the removed rules engine); here they are public. Nothing here runs a step or reads a
frame: it decides whether a watch may start, takes the lease, and finds a live stream.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Sequence
from datetime import datetime, timedelta
from typing import Any

from django.db import transaction
from django.db.models import Max, Q

from launch_liftoff import conf
from launch_liftoff.context import Acquisition, StepContext
from launch_liftoff.errors import NotLive, StreamEnded, StreamError, StreamRefused
from launch_liftoff.live_check import UPCOMING_RECHECK_S, check_live
from launch_liftoff.models import LiftoffDetection
from launch_liftoff.notify import (
    breaker_active,
    is_replay,
    notify_refusal,
    svc_of,
    trip_breaker,
)
from launch_liftoff.store import LEASE_MIN_S, open_streams, release_stream
from launch_liftoff.timeutil import iso, parse_iso, to_utc
from launch_liftoff.types import (
    RETRYABLE_OUTCOMES,
    Deps,
    LaunchSpec,
    LiveStream,
    StepResult,
    StreamRef,
)

__all__ = [
    "LEASED",
    "acquire",
    "candidates",
    "end_abandoned_rows",
    "globally_enabled",
    "latest_rows",
    "live_check_only",
    "may_start_attempt",
    "next_attempt",
    "record_failure",
    "take_lease",
]

logger = logging.getLogger(__name__)

LEASED = "leased"  # the detail of a step that did not run because another watch holds the lease
STREAM_ENDED = "stream_ended"
_CAP_LOGGED: set[tuple[str, int]] = set()  # (launch key, attempt) already logged as capped


def may_start_attempt(spec: LaunchSpec, row: LiftoffDetection, now: datetime) -> bool:
    """Plan 12: the latest row is done and the spec asks for a new attempt.

    A row that ended ``net_moved`` (D22) allows a new attempt at once:
    the gap does not apply to it (P25). A row that ended ``stream_ended`` (a lost stream) also
    allows one ``STREAM_LOST_RETRY_AFTER`` after it ended, whatever the NET is, while ``now`` is
    inside the watch window (up to ``window_end + GRACE``) and the run of lost-stream rows is
    under ``STREAM_LOST_MAX_ATTEMPTS`` for this NET (``_lost_stream_retry``; a cap of 0 turns the
    rule off). Every other outcome keeps the gap. ``now`` is the caller's clock.
    """
    if row.outcome == "liftoff":
        return False
    if row.outcome in ("disabled", "host_closed"):
        return True
    if row.outcome not in RETRYABLE_OUTCOMES:
        return False
    if row.outcome == "net_moved":
        return True
    ended = row.ended_at or row.last_step_at or row.started_at
    if spec.net >= ended + conf.get("NEW_ATTEMPT_GAP"):
        return True
    return row.outcome == STREAM_ENDED and _lost_stream_retry(spec, row, ended, now)


def _lost_stream_retry(
    spec: LaunchSpec, row: LiftoffDetection, ended: datetime, now: datetime
) -> bool:
    """A lost stream: a new attempt after the short wait, inside the window, up to the cap."""
    cap = conf.host_only("STREAM_LOST_MAX_ATTEMPTS")
    if cap <= 0:
        return False
    if now < ended + conf.host_only("STREAM_LOST_RETRY_AFTER"):
        return False
    if now > spec.window_end + conf.get("GRACE"):
        return False
    run = _lost_stream_run(spec, cap)
    if run <= cap:
        return True
    if (spec.key, row.attempt) not in _CAP_LOGGED:  # due_watches asks each tick; say it once
        _CAP_LOGGED.add((spec.key, row.attempt))
        logger.info(
            "launch %s: no new attempt after attempt %s: the stream was lost %s times in a row "
            "for this NET (cap %s new attempts)",
            spec.key,
            row.attempt,
            run,
            cap,
        )
    return False


def _same_net(spec: LaunchSpec, found: LiftoffDetection) -> bool:
    """True when the row watched this spec's NET: its stored ``net0`` is within the module's own
    tolerance for a NET move (``LONG_DELAY``, and the same UTC day: ``runner`` ends a watch
    ``net_moved`` past either). A row with no stored NET is not the same NET."""
    stored = svc_of(found).get("net0")
    if not stored:
        return False
    try:
        net0 = parse_iso(stored)
    except ValueError:
        return False
    return abs(spec.net - net0) <= conf.get("LONG_DELAY") and (
        to_utc(spec.net).date() == to_utc(net0).date()
    )


def _lost_stream_run(spec: LaunchSpec, cap: int) -> int:
    """The unbroken run of live ``stream_ended`` rows for this NET at the newest end of the key's
    history.

    A kept replay row is skipped (it neither counts nor breaks the run). Any other live outcome,
    a row still watching, or a row of another NET (or with none stored) ends the run.

    The read is one bounded slice, newest first, with only the fields used (never
    ``evidence_sheet``), and no server-side cursor (the database sits behind a pooler in
    transaction mode). A run longer than the cap gives the same answer, so ``cap + 1`` live rows
    are enough; the slice adds room for kept replay rows, which it skips.
    """
    limit = max(20, cap + 5)
    rows = list(
        LiftoffDetection.objects.filter(launch_key=spec.key)
        .only("attempt", "outcome", "progress")
        .order_by("-attempt")[:limit]
    )
    run = 0
    for found in rows:
        if is_replay(found):
            continue
        if found.outcome != STREAM_ENDED or not _same_net(spec, found):
            break
        run += 1
    return run


def latest_rows(keys: Sequence[str]) -> dict[str, LiftoffDetection]:
    """The newest live row of each key. A row that carries the replay mark (``liftoff_replay
    --keep``) is left out: a test tool must never refuse or block a live watch.

    The rows come without ``evidence_sheet`` (the film strip is up to 900 kB and ``due_watches``
    reads these rows each tick). Every reader uses plain fields only: ``due_watches`` (state,
    lease), ``may_start_attempt`` (outcome, times), ``WatchRow.begin`` (state, lease, outcome,
    ``progress``, ``save()``, which writes only the loaded fields), ``end_row`` and
    ``finish_and_notify`` (both read the row again by key).
    """
    latest: dict[str, LiftoffDetection] = {}
    rows = (
        LiftoffDetection.objects.filter(launch_key__in=keys)
        .defer("evidence_sheet")
        .order_by("launch_key", "-attempt")
    )
    for row in rows:
        if not is_replay(row):
            latest.setdefault(row.launch_key, row)
    return latest


def next_attempt(key: str) -> int:
    """The next free attempt number of a launch key, over every row (live and replay): the unique
    key is launch key plus attempt. A live watch after a kept replay takes the next free number,
    so the live numbers can have gaps (nothing reads them as a count)."""
    newest = LiftoffDetection.objects.filter(launch_key=key).aggregate(n=Max("attempt"))["n"]
    return (newest or 0) + 1


ABANDONED_PER_CALL = 50  # the most rows one call of ``end_abandoned_rows`` ends


def end_abandoned_rows(now: datetime, *, keep: Collection[str] = ()) -> int:
    """End the ``watching`` rows that no process will resume, as ``host_closed`` with no notice.

    The host starts a watch only for an open launch, so the row of a launch that flew while its
    watch was stopped stays ``watching`` for ever. A row counts as abandoned when its lease has
    run out and it started more than ``MAX_WATCH_H`` ago: no watch may run that long. Rows of the
    launch keys in ``keep`` (the launches the host still offers; their own watch ends them by its
    limits) and the rows of a replay are left alone. At most ``ABANDONED_PER_CALL`` rows, oldest
    first. Each row is read again under a lock and ended only while it is still ``watching`` with
    its lease out, so a live owner is never overwritten. Returns how many rows it ended."""
    cutoff = now - timedelta(hours=float(conf.get("MAX_WATCH_H")))
    stale = (
        LiftoffDetection.objects.filter(
            state=LiftoffDetection.State.WATCHING, started_at__lt=cutoff
        )
        .filter(Q(lease_until__isnull=True) | Q(lease_until__lte=now))
        .exclude(launch_key__in=list(keep))
        .order_by("started_at")
        .defer("evidence_sheet")
    )
    pks: list[int] = []
    for row in stale.iterator():
        if not is_replay(row):
            pks.append(row.pk)
            if len(pks) >= ABANDONED_PER_CALL:
                break
    ended = 0
    for pk in pks:
        with transaction.atomic():
            row = (
                LiftoffDetection.objects.select_for_update()
                .filter(pk=pk, state=LiftoffDetection.State.WATCHING)
                .filter(Q(lease_until__isnull=True) | Q(lease_until__lte=now))
                .first()
            )
            if row is None:
                continue
            extra = (row.progress or {}).setdefault("extra", {})
            extra.setdefault("svc", {})["detail"] = "no watch resumed this row"
            row.state = LiftoffDetection.State.DONE
            row.outcome = "host_closed"
            row.ended_at = now
            row.lease_until = None
            row.save(update_fields=["state", "outcome", "ended_at", "lease_until", "progress"])
            row.events.filter(resolved_at__isnull=True).update(resolved_at=now)
            ended += 1
    return ended


def globally_enabled() -> bool:
    return bool(conf.get("ENABLED"))


def candidates(spec: LaunchSpec) -> list[StreamRef]:
    sites = set(conf.get("SITES"))
    refs = [r for r in spec.streams if r.kind in sites]
    return sorted(refs, key=lambda r: 0 if r.kind == "youtube" else 1)


def record_failure(ctx: StepContext, ref: StreamRef, exc: Exception) -> str:
    """Note a stream failure. A refusal, an end or a non-live stream is never retried in this
    watch (the URL goes on the dead list). A refusal also trips the site breaker (plan 8.4).
    Returns refused, ended, notlive or wait."""
    svc = ctx.svc
    dead: list[str] = svc.setdefault("dead", [])
    kinds: list[str] = svc.setdefault("fail_kinds", [])
    ctx.notes.append(f"stream {ref.kind} failed: {exc}")
    if isinstance(exc, StreamRefused):
        site = exc.site or ref.kind
        reason = exc.reason or str(exc)
        svc["refused"] = {"site": site, "reason": reason}
        if trip_breaker(site, reason, ctx.now):
            notify_refusal(site, ctx.spec.key, ctx.spec.name, ctx.attempt, ctx.deps)
        kind = "refused"
    elif isinstance(exc, StreamEnded):
        kind = "ended"
    elif isinstance(exc, NotLive):
        kind = "notlive"
    else:  # StreamError: a soft failure; try again next step
        return "wait"
    dead.append(ref.url)
    if kind not in kinds:
        kinds.append(kind)
    return kind


def acquire(ctx: StepContext) -> Acquisition:
    """Find a live stream: the open one when its check is not due, else the first that passes."""
    spec, deps, svc, now = ctx.spec, ctx.deps, ctx.svc, ctx.now
    dead: list[str] = svc.setdefault("dead", [])
    kinds: list[str] = svc.setdefault("fail_kinds", [])
    seen: dict[str, bool] = {"wait": False}
    details: list[str] = []
    max_age = float(conf.get("MAX_FRAME_AGE"))

    def probe(stream: LiveStream) -> Any:
        return check_live(
            stream,
            spec,
            clock=lambda: max(now, deps.clock()),
            sleep=ctx.sleep,
            max_frame_age=max_age,
        )

    def fail(ref: StreamRef, exc: Exception) -> None:
        details.append(f"{ref.kind}: {exc}")
        if record_failure(ctx, ref, exc) == "wait":
            seen["wait"] = True

    cur = open_streams(deps).get(spec.key)
    if cur is not None:
        ref, stream = cur
        last = svc.get("last_live_check")
        every = float(conf.get("LIVE_CHECK_EVERY"))
        if last is not None and (now - parse_iso(last)).total_seconds() < every:
            return Acquisition(stream=stream, ref=ref)
        try:
            check = probe(stream)
            if not check.live:
                raise NotLive("the stream stopped being live")
            svc["last_live_check"] = iso(now)
            svc["lag_s"] = check.lag_s
            kinds.clear()
            return Acquisition(stream=stream, ref=ref)
        except (StreamRefused, StreamEnded, NotLive, StreamError) as exc:
            open_streams(deps).pop(spec.key, None)
            stream.close()
            fail(ref, exc)

    for ref in candidates(spec):
        if ref.url in dead:
            continue
        breaker = breaker_active(ref.kind, now)
        if breaker is not None:
            if "refused" not in kinds:
                kinds.append("refused")
            svc["refused"] = {"site": ref.kind, "reason": f"breaker until {breaker.until:%H:%M}"}
            details.append(f"{ref.kind}: breaker active")
            continue
        source = next((s for s in deps.frame_sources if s.kind == ref.kind), None)
        if source is None:
            details.append(f"{ref.kind}: no frame source")
            continue
        try:
            stream = source.open(ref)
            try:
                check = probe(stream)
            except BaseException:
                stream.close()
                raise
        except (StreamRefused, StreamEnded, NotLive, StreamError) as exc:
            fail(ref, exc)
            continue
        if not check.live:  # upcoming, before NET
            stream.close()
            seen["wait"] = True
            details.append(f"{ref.kind}: upcoming")
            continue
        open_streams(deps)[spec.key] = (ref, stream)
        svc["stream"] = {"kind": ref.kind, "url": ref.url}
        svc["last_live_check"] = iso(now)
        svc["lag_s"] = check.lag_s
        kinds.clear()
        return Acquisition(stream=stream, ref=ref)

    detail = "; ".join(details)
    if seen["wait"]:
        return Acquisition(wait_s=UPCOMING_RECHECK_S, detail=detail or "waiting for the stream")
    for kind, outcome in (
        ("refused", "stream_refused"),
        ("ended", "stream_ended"),
        ("notlive", "not_live"),
    ):
        if kind in kinds:
            return Acquisition(outcome=outcome, detail=detail)
    return Acquisition(outcome="not_live", detail=detail or "no usable stream")


def take_lease(row: LiftoffDetection, now: datetime) -> bool:
    """Take the lease with a compare-and-set on the value this process read.

    The write succeeds only while ``lease_until`` still holds what ``row`` read, so two
    processes that both saw an expired lease cannot both continue: the loser gets False.
    """
    seen = row.lease_until
    new_until = now + timedelta(seconds=LEASE_MIN_S)
    guard = {"lease_until__isnull": True} if seen is None else {"lease_until": seen}
    won = LiftoffDetection.objects.filter(pk=row.pk, **guard).update(lease_until=new_until)
    if won:
        row.lease_until = new_until
    return bool(won)


def live_check_only(
    spec: LaunchSpec, deps: Deps, now: datetime, sleep: Callable[[float], None]
) -> StepResult:
    """NOTIFY off (plan 11): the live check, then nothing is written."""
    svc = deps.state.setdefault("off", {}).setdefault(spec.key, {})
    ctx = StepContext(spec=spec, deps=deps, now=now, sleep=sleep, svc=svc)
    acq = acquire(ctx)
    if acq.stream is not None:
        release_stream(deps, spec.key)
        return StepResult(True, None, 0.0, detail="live; NOTIFY is off, so nothing was read")
    if acq.outcome is None:
        return StepResult(False, None, acq.wait_s, detail=acq.detail)
    return StepResult(True, acq.outcome, 0.0, detail=acq.detail)
