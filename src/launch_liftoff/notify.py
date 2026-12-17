"""Notification build, send and retry, and the per-site circuit breaker (plan 5, 8.4, 11)."""

from __future__ import annotations

import base64
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from django.db import transaction

from launch_liftoff import conf
from launch_liftoff.mode_changes import SCRUB_OPEN_KEY, mode_change_lines
from launch_liftoff.models import LiftoffDetection, LiftoffEvent, LiftoffSiteBreaker
from launch_liftoff.timeutil import parse_iso, to_utc
from launch_liftoff.types import Deps, Notification, NotificationKind, notification_kind_for

__all__ = [
    "HOLD_SHEETS_KEEP",
    "NO_RESULT_REASONS",
    "detection_notification",
    "event_notification",
    "finish_and_notify",
    "is_replay",
    "lag_note",
    "lost_stream_run",
    "notify_event",
    "retry_event_notification",
    "retry_notification",
]

STREAM_ENDED = "stream_ended"  # the outcome of a lost stream; attempts.py imports it

NO_RESULT_REASONS = {
    "window_closed": "the window closed with no liftoff and no scrub",
    "budget": "the cost cap for this attempt was reached",
    "timeout": "the watch ran out of time",
    "vision_failed": "the vision model failed too many times in a row",
    "stream_ended": "the stream ended with no result",
    "stream_refused": "a site refused the stream",
}


def lag_note(seen_at: datetime | None, lag_s: float | None = None) -> str:
    """The notification's time text (plan 7.4). It never gives a liftoff time to the second."""
    if seen_at is None:
        return "the stream runs behind real time"
    text = f"seen on the stream at {to_utc(seen_at):%H:%M:%S} UTC; the stream runs behind real time"
    if lag_s is not None:
        text += f" (measured lag {lag_s:.0f} s)"
    return text


# --- The notify claim (plan 5 and 11) ---------------------------------------------------------


def _claim_and_send(
    model: Any,
    pk: Any,
    build: Callable[[Any], Notification],
    deps: Deps,
    *,
    claim_extra: dict[str, Any] | None = None,
) -> bool:
    """Claim once with an atomic UPDATE, then send. True only when the notifier returned.

    NOTIFY ``off`` does nothing. ``log`` claims and records ``log_only`` without a call.
    A notifier error sets ``notify_error`` and leaves the claim, so nothing sends twice.
    """
    mode = conf.notify_mode()
    if mode == "off":
        return False
    objects = model.objects
    claimed = objects.filter(pk=pk, notify_claimed_at__isnull=True).update(
        notify_claimed_at=deps.clock(), **(claim_extra or {})
    )
    if claimed != 1:
        return False
    if mode == "log":
        objects.filter(pk=pk).update(notify_error="log_only")
        return False
    if deps.notifier is None:
        objects.filter(pk=pk).update(notify_error="no notifier configured")
        return False
    try:
        deps.notifier(build(objects.get(pk=pk)))
    except Exception as exc:
        objects.filter(pk=pk).update(notify_error=f"{type(exc).__name__}: {exc}"[:2000])
        return False
    objects.filter(pk=pk).update(notified_at=deps.clock(), notify_error="")
    return True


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


def extra_of(row: LiftoffDetection) -> dict[str, Any]:
    """``progress["extra"]`` of a row, read only; ``{}`` for a damaged row (see ``progress_of``).
    No copy: the readers of a list of rows call it often."""
    progress = row.progress
    extra = progress.get("extra") if isinstance(progress, dict) else None
    return extra if isinstance(extra, dict) else {}


def svc_of(row: LiftoffDetection) -> dict[str, Any]:
    svc = extra_of(row).get("svc")
    return svc if isinstance(svc, dict) else {}


# What a watch keeps on its row so that a retry of a notice sends the same picture and lines. All
# of it is in ``progress.extra`` (JSON); the module adds no column.
REASONS_KEY = "reasons"  # the lines of the call that ended the row
REPLAY_KEY = "replay"  # True on the row of a watch that read a recording
HOLD_REASONS_KEY = "hold_reasons"  # ``{<event pk>: [line, ...]}``
HOLD_SHEETS_KEY = "hold_sheets"  # ``{<event pk>: <base64 of the JPEG>}``
HEARD_KEY = "heard"  # the commentary lines of the call that ended the row
SPEECH_KEY = "speech"  # ``[verdict, note]`` of the call that ended the row
HOLD_HEARD_KEY = "hold_heard"  # ``{<event pk>: [line, ...]}``
HOLD_SPEECH_KEY = "hold_speech"  # ``{<event pk>: [verdict, note]}``
HOLD_SHEETS_KEEP = 1  # only the newest hold keeps its picture: the row is saved every 15 seconds


def is_replay(row: LiftoffDetection) -> bool:
    """True when the row is the watch of a recording (``liftoff_replay --keep``), not a live
    watch. Scores and people read the mark here: ``progress.extra["replay"]``."""
    return extra_of(row).get(REPLAY_KEY) is True


LOST_STREAMS_KEY = "lost_streams"  # in ``svc``: the run of lost streams that ended at this row
CAP_HIT_KEY = "lost_stream_cap_hit"  # in ``svc``: True when no new attempt follows that run


def _same_net(net: datetime, found: LiftoffDetection) -> bool:
    """True when the row watched this NET: its stored ``net0`` is within the module's own
    tolerance for a NET move (``LONG_DELAY``, and the same UTC day: ``runner`` ends a watch
    ``net_moved`` past either). A row with no stored NET is not the same NET."""
    stored = svc_of(found).get("net0")
    if not stored:
        return False
    try:
        net0 = parse_iso(stored)
    except ValueError:
        return False
    return abs(net - net0) <= conf.get("LONG_DELAY") and (to_utc(net).date() == to_utc(net0).date())


def lost_stream_run(key: str, net: datetime, cap: int, up_to: int | None = None) -> int:
    """The unbroken run of live ``stream_ended`` rows for this NET at the newest end of the key's
    history (or, with ``up_to``, ending at that attempt).

    A kept replay row is skipped (it neither counts nor breaks the run). Any other live outcome,
    a row still watching, or a row of another NET (or with none stored) ends the run.

    The read is one bounded slice, newest first, with only the fields used (never
    ``evidence_sheet``), and no server-side cursor (the database sits behind a pooler in
    transaction mode). A run longer than the cap gives the same answer, so ``cap + 1`` live rows
    are enough; the slice adds room for kept replay rows, which it skips.
    """
    limit = max(20, cap + 5)
    found_rows = LiftoffDetection.objects.filter(launch_key=key)
    if up_to is not None:
        found_rows = found_rows.filter(attempt__lte=up_to)
    rows = list(found_rows.only("attempt", "outcome", "progress").order_by("-attempt")[:limit])
    run = 0
    for found in rows:
        if is_replay(found):
            continue
        if found.outcome != STREAM_ENDED or not _same_net(net, found):
            break
        run += 1
    return run


def _lost_stream_run_of(row: LiftoffDetection) -> int:
    """How many live ``stream_ended`` rows in a row end at this one, for the NET the row stored
    (``net0``). 0 for a row that did not end ``stream_ended`` or has no stored NET. The notice of
    the row uses it to say that the cap was hit (``notify.finish_and_notify``)."""
    stored = svc_of(row).get("net0")
    if row.outcome != STREAM_ENDED or not stored:
        return 0
    try:
        net = parse_iso(stored)
    except ValueError:
        return 0
    return lost_stream_run(
        row.launch_key, net, conf.host_only("STREAM_LOST_MAX_ATTEMPTS"), row.attempt
    )


def _keep_lost_stream_count(row: LiftoffDetection) -> None:
    """Keep the run of lost streams on a ``stream_ended`` row, once, and whether it hit the cap
    (a cap of 0 turns the rule off, so it never does). The notice and a retry read it back."""
    if is_replay(row) or row.outcome != STREAM_ENDED or LOST_STREAMS_KEY in svc_of(row):
        return
    run = _lost_stream_run_of(row)
    if not run:
        return
    cap = conf.host_only("STREAM_LOST_MAX_ATTEMPTS")
    progress = progress_of(row)
    svc = progress["extra"]["svc"] = dict(svc_of(row))
    svc[LOST_STREAMS_KEY] = run
    svc[CAP_HIT_KEY] = cap > 0 and run > cap
    row.progress = progress
    row.save(update_fields=["progress"])


def detection_notification(row: LiftoffDetection, kind: NotificationKind) -> Notification:
    svc = svc_of(row)
    detail = ""
    if kind == "no_result":
        detail = svc.get("detail") or NO_RESULT_REASONS.get(row.outcome or "", row.outcome or "")
        if svc.get(CAP_HIT_KEY):
            detail += f"\nStream lost {svc[LOST_STREAMS_KEY]} times. No more attempts for this NET."
    seen = row.event_seen_at or (row.ended_at if kind in ("liftoff", "scrub") else None)
    return Notification(
        kind=kind,
        launch_key=row.launch_key,
        launch_name=svc.get("name") or row.launch_key,
        attempt=row.attempt,
        confidence=row.confidence or None,
        event_seen_at=row.event_seen_at,
        stream_kind=row.stream_kind,
        lag_note=lag_note(seen, row.lag_s) if kind in ("liftoff", "scrub") else "",
        signals=tuple(progress_of(row)["signals"]),
        sheet=bytes(row.evidence_sheet) if row.evidence_sheet else None,
        detail=detail,
        reasons=tuple(extra_of(row).get(REASONS_KEY) or ()),
        replay=is_replay(row),
        heard=tuple(extra_of(row).get(HEARD_KEY) or ()),
        mode_changes=mode_change_lines(extra_of(row).get("engine")),
        **_speech_fields(extra_of(row).get(SPEECH_KEY)),
    )


def _result_kind(row: LiftoffDetection) -> NotificationKind | None:
    """The kind of the notice of a finished row. A NET move sends none, but one with a scrub that
    was called and not confirmed is a no result, and the notice says so (Tasks#1862). The outcome
    stays ``net_moved``."""
    kind = notification_kind_for(row.outcome)
    if kind is None and row.outcome == "net_moved":
        engine = extra_of(row).get("engine")
        if isinstance(engine, dict) and SCRUB_OPEN_KEY in engine:
            return "no_result"
    return kind


def finish_and_notify(detection: LiftoffDetection | int, deps: Deps) -> bool:
    """Claim and send the one notification for a finished row (plan 5, "Stopping a second").

    Returns True only when this call sent it. A second call, a restart or another process
    changes zero rows and sends nothing.
    """
    pk = detection if isinstance(detection, int) else detection.pk
    row = LiftoffDetection.objects.get(pk=pk)
    kind = _result_kind(row)
    if row.state != LiftoffDetection.State.DONE or kind is None:
        return False
    _keep_lost_stream_count(row)
    if row.outcome == "stream_refused":
        # The site breaker sends one notice per site per period. This row adds none.
        site = (svc_of(row).get("refused") or {}).get("site") or row.stream_kind
        if site:
            notify_refusal(site, row.launch_key, svc_of(row).get("name", ""), row.attempt, deps)
        LiftoffDetection.objects.filter(pk=pk, notify_claimed_at__isnull=True).update(
            notify_kind="no_result", notify_error="covered by the site breaker notice"
        )
        return False
    return _claim_and_send(
        LiftoffDetection,
        pk,
        lambda r: detection_notification(r, kind),
        deps,
        claim_extra={"notify_kind": kind},
    )


def retry_notification(detection_id: int, deps: Deps) -> bool:
    """A person runs this. Clear the claim and send once more. Nothing calls it by itself."""
    LiftoffDetection.objects.filter(pk=detection_id).update(
        notify_claimed_at=None, notified_at=None, notify_error=""
    )
    return finish_and_notify(detection_id, deps)


HOLD_SIGNALS_KEY = "hold_signals"
# ``{<event pk>: "scrub_pending" | "count_resumed"}``: the notice form of an event row that is not
# a plain hold (Tasks#1862). The row is a hold row; a row with no entry here is a hold notice.
EVENT_NOTICES_KEY = "event_notices"
EVENT_NOTICE_KINDS: tuple[NotificationKind, ...] = ("scrub_pending", "count_resumed")


def _hold_signals(detection: LiftoffDetection, event_pk: int) -> tuple[str, ...]:
    """The signals stored for one hold: ``progress.extra["hold_signals"][<event pk>]``."""
    kept = ((detection.progress or {}).get("extra") or {}).get(HOLD_SIGNALS_KEY) or {}
    return tuple(kept.get(str(event_pk)) or ())


def _speech_fields(kept: Any) -> dict[str, str]:
    """``speech_verdict`` and ``speech_note`` from the stored ``[verdict, note]`` pair."""
    verdict, note = (list(kept) + ["", ""])[:2] if isinstance(kept, list | tuple) else ("", "")
    return {"speech_verdict": verdict, "speech_note": note}


def _event_kind(detection: LiftoffDetection, event_pk: int) -> NotificationKind:
    """The notice form of an event row: ``hold``, or the one that ``EVENT_NOTICES_KEY`` names."""
    kept = extra_of(detection).get(EVENT_NOTICES_KEY) or {}
    named = kept.get(str(event_pk))
    return named if named in EVENT_NOTICE_KINDS else "hold"


def _hold_reasons(detection: LiftoffDetection, event_pk: int) -> tuple[str, ...]:
    kept = extra_of(detection).get(HOLD_REASONS_KEY) or {}
    return tuple(kept.get(str(event_pk)) or ())


def _hold_sheet(detection: LiftoffDetection, event_pk: int) -> bytes | None:
    kept = (extra_of(detection).get(HOLD_SHEETS_KEY) or {}).get(str(event_pk))
    return base64.b64decode(kept) if kept else None


def _newest(kept: dict[str, Any]) -> dict[str, Any]:
    """The ``HOLD_SHEETS_KEEP`` entries with the highest event pk."""
    newest = sorted(kept, key=int)[-HOLD_SHEETS_KEEP:]
    return {key: kept[key] for key in newest}


def _store_hold_signals(
    detection: LiftoffDetection,
    event_pk: int,
    signals: tuple[str, ...],
    reasons: tuple[str, ...] = (),
    sheet: bytes | None = None,
    heard: tuple[str, ...] = (),
    speech: tuple[str, str] = ("", ""),
    notice: str | None = None,
) -> None:
    """Keep the signals, the reason lines, the picture and the commentary of a hold on the watch
    row, so a retry sends the same notice. ``notice`` names the form of a notice that is not a
    plain hold (``EVENT_NOTICE_KINDS``).

    ``LiftoffEvent`` has no field for them and takes no new one. The change goes into the
    row object the caller holds, so a later save of that object keeps it. The pictures of the
    newest ``HOLD_SHEETS_KEEP`` holds stay; an older hold keeps its lines and loses its picture.
    """
    progress = dict(detection.progress or {})
    extra = dict(progress.get("extra") or {})
    for key, value in (
        (HOLD_SIGNALS_KEY, list(signals)),
        (HOLD_REASONS_KEY, list(reasons)),
        (HOLD_HEARD_KEY, list(heard)),
        (HOLD_SPEECH_KEY, list(speech)),
    ):
        kept = dict(extra.get(key) or {})
        kept[str(event_pk)] = value
        extra[key] = kept
    if notice in EVENT_NOTICE_KINDS:
        notices = dict(extra.get(EVENT_NOTICES_KEY) or {})
        notices[str(event_pk)] = notice
        extra[EVENT_NOTICES_KEY] = notices
    if sheet:
        sheets = dict(extra.get(HOLD_SHEETS_KEY) or {})
        sheets[str(event_pk)] = base64.b64encode(sheet).decode("ascii")
        extra[HOLD_SHEETS_KEY] = _newest(sheets)
    progress["extra"] = extra
    detection.progress = progress
    detection.save(update_fields=["progress"])


def event_notification(event: LiftoffEvent) -> Notification:
    detection = event.detection
    svc = svc_of(detection)
    return Notification(
        kind=_event_kind(detection, event.pk),
        launch_key=detection.launch_key,
        launch_name=svc.get("name") or detection.launch_key,
        attempt=detection.attempt,
        confidence=None,
        event_seen_at=event.first_seen_at,
        stream_kind=detection.stream_kind,
        lag_note=lag_note(event.first_seen_at),
        signals=_hold_signals(detection, event.pk),
        sheet=_hold_sheet(detection, event.pk),
        detail=event.clock_value,
        reasons=_hold_reasons(detection, event.pk),
        replay=is_replay(detection),
        heard=tuple((extra_of(detection).get(HOLD_HEARD_KEY) or {}).get(str(event.pk)) or ()),
        mode_changes=mode_change_lines(extra_of(detection).get("engine")),
        **_speech_fields((extra_of(detection).get(HOLD_SPEECH_KEY) or {}).get(str(event.pk))),
    )


def notify_event(
    event_id: int,
    deps: Deps,
    *,
    signals: tuple[str, ...] | None = None,
    detection: LiftoffDetection | None = None,
    reasons: tuple[str, ...] = (),
    sheet: bytes | None = None,
    heard: tuple[str, ...] = (),
    speech: tuple[str, str] = ("", ""),
    notice: str | None = None,
) -> bool:
    """Claim and send the hold notification for one episode, on the event row.

    ``signals`` (the engine's hold), its ``reasons``, its ``sheet`` (the picture) and its
    commentary (``heard`` and the ``speech`` verdict and note) are stored first, on ``detection``
    when the caller holds that row, so a retry sends them again. A caller with no signals
    passes none. ``notice`` is ``scrub_pending`` or ``count_resumed`` for the notice forms of a
    scrub that is not confirmed (Tasks#1862); the row stays a hold row.
    """
    if signals is not None:
        owner = (
            detection or LiftoffEvent.objects.select_related("detection").get(pk=event_id).detection
        )
        _store_hold_signals(owner, event_id, signals, reasons, sheet, heard, speech, notice)
    return _claim_and_send(
        LiftoffEvent,
        event_id,
        lambda e: event_notification(LiftoffEvent.objects.select_related("detection").get(pk=e.pk)),
        deps,
    )


def retry_event_notification(event_id: int, deps: Deps) -> bool:
    """A person runs this. Clear the claim and send the hold notice once more, signals kept."""
    LiftoffEvent.objects.filter(pk=event_id).update(
        notify_claimed_at=None, notified_at=None, notify_error=""
    )
    return notify_event(event_id, deps)


# --- The site breaker (plan 8.4) ---------------------------------------------------------------


def breaker_active(site: str, now: datetime) -> LiftoffSiteBreaker | None:
    return LiftoffSiteBreaker.objects.filter(site=site, until__gt=now).first()


def trip_breaker(site: str, reason: str, now: datetime) -> bool:
    """Start a breaker period for the site. False when a period is already running."""
    until = now + timedelta(hours=float(conf.get("REFUSAL_BREAKER_H")))
    with transaction.atomic():
        breaker = LiftoffSiteBreaker.objects.select_for_update().filter(site=site).first()
        if breaker is not None and breaker.until > now:
            return False
        fresh = {
            "until": until,
            "reason": reason[:500],
            "notify_claimed_at": None,
            "notified_at": None,
            "notify_error": "",
        }
        if breaker is None:
            LiftoffSiteBreaker.objects.create(site=site, **fresh)
        else:
            for name, value in fresh.items():
                setattr(breaker, name, value)
            breaker.save()
    return True


def notify_refusal(site: str, key: str, name: str, attempt: int, deps: Deps) -> bool:
    breaker = LiftoffSiteBreaker.objects.filter(site=site).first()
    if breaker is None:
        return False
    hours = conf.get("REFUSAL_BREAKER_H")

    def build(b: LiftoffSiteBreaker) -> Notification:
        return Notification(
            kind="no_result",
            launch_key=key,
            launch_name=name or key,
            attempt=attempt,
            confidence=None,
            event_seen_at=None,
            stream_kind=site,
            lag_note="",
            detail=f"{site} refused the stream ({b.reason}); no reads from {site} for {hours} h",
        )

    return _claim_and_send(LiftoffSiteBreaker, breaker.pk, build, deps)
