"""The service functions (plan sections 5, 6, 8.4, 11 and 12). There is no runner in here.

The host calls ``due_watches`` each minute and runs ``watch_launch`` for each due launch (in a
child process, see plan 6.1). Every function takes a clock or ``now``, so tests need no real
time. Nothing here writes a launch status.

Changes from the plan text (Caleb, 2026-12-11), also in the README:

- A hold is a third kind of detection. It writes a ``LiftoffEvent`` and sends one notification
  of kind ``hold`` per episode. It never ends the watch and never gives a scrub.
- ``NOTIFY=off`` runs the switches and the live check only: no frame, no model call and no
  detection row.
- A row that ended ``disabled`` or ``host_closed`` allows a new attempt at once (it was not an
  attempt that ran to a result), without the 15-minute rule.
"""

from __future__ import annotations

import dataclasses
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any
from urllib.parse import urlparse

from django.db import IntegrityError, transaction

from launch_liftoff import conf
from launch_liftoff.errors import (
    BudgetExceeded,
    NotLive,
    StreamEnded,
    StreamError,
    StreamRefused,
    VisionError,
)
from launch_liftoff.live_check import UPCOMING_RECHECK_S, check_live
from launch_liftoff.models import (
    LiftoffDetection,
    LiftoffEvent,
    LiftoffSiteBreaker,
    LiftoffSwitch,
)
from launch_liftoff.parse import parse_frame, parse_scrub_call, parse_tiles
from launch_liftoff.phrases import has_scrub_phrase
from launch_liftoff.prompts import (
    fast_frame_prompt,
    fast_sheet_prompt,
    strong_sheet_prompt,
    transcript_prompt,
)
from launch_liftoff.rules import choose_mode, evaluate
from launch_liftoff.sheet import build_sheet
from launch_liftoff.types import (
    RETRYABLE_OUTCOMES,
    Decision,
    Deps,
    LaunchSpec,
    LiveStream,
    Notification,
    NotificationKind,
    Observation,
    Progress,
    ScrubCall,
    StepResult,
    StreamRef,
    TileReading,
    VisionReply,
    WatchResult,
    notification_kind_for,
)

__all__ = [
    "LEASED",
    "disable_launch",
    "due_watches",
    "enable_launch",
    "finish_and_notify",
    "lag_note",
    "model_price",
    "purge_evidence",
    "retry_event_notification",
    "retry_notification",
    "streams_from_vid_urls",
    "watch_launch",
    "watch_step",
]

LEASED = "leased"
LEASE_MIN_S = 180.0
FAR_FRAME_STEP_S = 60.0
CLOSE_TILES = 9
CLOSE_TILE_STEP_S = 5.0
TRANSCRIPT_WINDOW = timedelta(minutes=2)
TRANSCRIPT_ASK_GAP = timedelta(seconds=30)
EVIDENCE_KEEP = 20
SOFT_ERRORS_MAX = 10
NO_RESULT_REASONS = {
    "window_closed": "the window closed with no liftoff and no scrub",
    "budget": "the cost cap for this attempt was reached",
    "timeout": "the watch ran out of time",
    "vision_failed": "the vision model failed too many times in a row",
    "stream_ended": "the stream ended with no result",
    "stream_refused": "a site refused the stream",
}


# --- Small helpers ---------------------------------------------------------------------------


def _iso(value: datetime) -> str:
    return value.isoformat()


def _dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


def lag_note(seen_at: datetime | None, lag_s: float | None = None) -> str:
    """The notification's time text (plan 7.4). It never gives a liftoff time to the second."""
    if seen_at is None:
        return "the stream runs behind real time"
    text = f"seen on the stream at {_utc(seen_at):%H:%M:%S} UTC; the stream runs behind real time"
    if lag_s is not None:
        text += f" (measured lag {lag_s:.0f} s)"
    return text


def model_price(reply: VisionReply) -> Decimal:
    """USD for one reply, from ``PRICES`` (USD per million tokens, matched by model name)."""
    prices = conf.get("PRICES")
    entry = prices.get(reply.model)
    if entry is None:
        matches = [name for name in prices if reply.model.startswith(name)]
        entry = prices[max(matches, key=len)] if matches else None
    if entry is None:
        return Decimal(0)
    total = Decimal(reply.tokens_in) * Decimal(entry["input"]) + Decimal(
        reply.tokens_out
    ) * Decimal(entry["output"])
    return total / Decimal(1_000_000)


def _money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)


def _step_seconds(mode: str) -> float:
    return float(conf.get("STEP_CLOSE" if mode == "close" else "STEP_FAR"))


def _lease_seconds(next_in_s: float) -> float:
    return max(3 * next_in_s, LEASE_MIN_S)


# --- Switches, streams_from_vid_urls, purge --------------------------------------------------


def disable_launch(key: str, reason: str = "", by: str = "") -> LiftoffSwitch:
    """Turn the launch off. A watch in progress ends at its next step with ``disabled``."""
    switch, _ = LiftoffSwitch.objects.update_or_create(
        launch_key=key, defaults={"enabled": False, "reason": reason, "set_by": by}
    )
    return switch


def enable_launch(key: str, by: str = "") -> LiftoffSwitch:
    switch, _ = LiftoffSwitch.objects.update_or_create(
        launch_key=key, defaults={"enabled": True, "reason": "", "set_by": by}
    )
    return switch


def purge_evidence(older_than: datetime | timedelta, *, now: datetime | None = None) -> int:
    """Clear ``evidence_sheet`` on rows that ended before the cutoff. Returns the row count.

    ``older_than`` is a cutoff time, or a ``timedelta`` back from ``now``.
    """
    if isinstance(older_than, timedelta):
        if now is None:
            raise ValueError("purge_evidence needs now when older_than is a timedelta")
        older_than = now - older_than
    return LiftoffDetection.objects.filter(
        ended_at__lt=older_than, evidence_sheet__isnull=False
    ).update(evidence_sheet=None)


_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "music.youtube.com",
}
_X_HOSTS = {"x.com", "www.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com"}


def streams_from_vid_urls(vid_urls: Iterable[Any]) -> list[StreamRef]:
    """Turn LL's ``vid_urls`` into ``StreamRef`` objects, YouTube first.

    Shape of LL's field (Terminus ``VidURLs`` model and the launch serializers): a list of
    objects with ``url`` (the model column is ``vid_url``), ``priority``, ``title``, ``source``,
    ``description``, ``feature_image``, ``type`` and ``language``. This function accepts a dict
    with a ``url`` key (or ``vid_url``) or a plain string. A YouTube link becomes ``youtube``;
    an x.com or twitter.com broadcast (``/i/broadcasts/...``) or status (``/status/...``) link
    becomes ``x``; anything else is dropped. The order inside each site is the order given
    (LL sorts by its own priority). A URL appears once.
    """
    youtube: list[StreamRef] = []
    x_links: list[StreamRef] = []
    seen: set[str] = set()
    for item in vid_urls or ():
        url = item.get("url") or item.get("vid_url") if isinstance(item, dict) else item
        if not isinstance(url, str):
            continue
        url = url.strip()
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in ("http", "https") or url in seen:
            continue
        if host in _YOUTUBE_HOSTS:
            seen.add(url)
            youtube.append(StreamRef(kind="youtube", url=url))
        elif host in _X_HOSTS and re.search(r"/(i/broadcasts|status|i/web/status)/", parsed.path):
            seen.add(url)
            x_links.append(StreamRef(kind="x", url=url))
    return youtube + x_links


# --- due_watches and the new-attempt rule (plan 6 and 12) --------------------------------------


def _may_start_attempt(spec: LaunchSpec, row: LiftoffDetection) -> bool:
    """Plan 12: the latest row is done and the spec asks for a new attempt."""
    if row.outcome == "liftoff":
        return False
    if row.outcome in ("disabled", "host_closed"):
        return True
    if row.outcome not in RETRYABLE_OUTCOMES:
        return False
    ended = row.ended_at or row.last_step_at or row.started_at
    return spec.net >= ended + conf.get("NEW_ATTEMPT_GAP")


def _latest_rows(keys: Sequence[str]) -> dict[str, LiftoffDetection]:
    latest: dict[str, LiftoffDetection] = {}
    for row in LiftoffDetection.objects.filter(launch_key__in=keys).order_by(
        "launch_key", "-attempt"
    ):
        latest.setdefault(row.launch_key, row)
    return latest


def _globally_enabled() -> bool:
    return bool(conf.get("ENABLED"))


def due_watches(specs: Iterable[LaunchSpec], now: datetime) -> list[LaunchSpec]:
    """Return the specs that need a watch now. Makes no stream call and writes nothing."""
    if not _globally_enabled():
        return []
    specs = list(specs)
    keys = [s.key for s in specs]
    off = set(
        LiftoffSwitch.objects.filter(launch_key__in=keys, enabled=False).values_list(
            "launch_key", flat=True
        )
    )
    liftoff = set(
        LiftoffDetection.objects.filter(launch_key__in=keys, outcome="liftoff").values_list(
            "launch_key", flat=True
        )
    )
    latest = _latest_rows(keys)
    sites = set(conf.get("SITES"))
    lead, grace = conf.get("LEAD"), conf.get("GRACE")
    due: list[LaunchSpec] = []
    for spec in specs:
        if not spec.enabled or not spec.open or spec.key in off or spec.key in liftoff:
            continue
        if not any(ref.kind in sites for ref in spec.streams):
            continue
        if not spec.net - lead <= now <= spec.window_end + grace:
            continue
        row = latest.get(spec.key)
        if row is not None:
            if row.state == LiftoffDetection.State.WATCHING:
                if row.lease_until is not None and row.lease_until > now:
                    continue
            elif not _may_start_attempt(spec, row):
                continue
        due.append(spec)
    return due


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


def _svc_of(row: LiftoffDetection) -> dict[str, Any]:
    return ((row.progress or {}).get("extra") or {}).get("svc") or {}


def _detection_notification(row: LiftoffDetection, kind: NotificationKind) -> Notification:
    svc = _svc_of(row)
    detail = ""
    if kind == "no_result":
        detail = svc.get("detail") or NO_RESULT_REASONS.get(row.outcome or "", row.outcome or "")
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
        signals=tuple((row.progress or {}).get("signals") or ()),
        sheet=bytes(row.evidence_sheet) if row.evidence_sheet else None,
        detail=detail,
    )


def finish_and_notify(detection: LiftoffDetection | int, deps: Deps) -> bool:
    """Claim and send the one notification for a finished row (plan 5, "Stopping a second").

    Returns True only when this call sent it. A second call, a restart or another process
    changes zero rows and sends nothing.
    """
    pk = detection if isinstance(detection, int) else detection.pk
    row = LiftoffDetection.objects.get(pk=pk)
    kind = notification_kind_for(row.outcome)
    if row.state != LiftoffDetection.State.DONE or kind is None:
        return False
    if row.outcome == "stream_refused":
        # The site breaker sends one notice per site per period. This row adds none.
        site = (_svc_of(row).get("refused") or {}).get("site") or row.stream_kind
        if site:
            _notify_refusal(site, row.launch_key, _svc_of(row).get("name", ""), row.attempt, deps)
        LiftoffDetection.objects.filter(pk=pk, notify_claimed_at__isnull=True).update(
            notify_kind="no_result", notify_error="covered by the site breaker notice"
        )
        return False
    return _claim_and_send(
        LiftoffDetection,
        pk,
        lambda r: _detection_notification(r, kind),
        deps,
        claim_extra={"notify_kind": kind},
    )


def retry_notification(detection_id: int, deps: Deps) -> bool:
    """A person runs this. Clear the claim and send once more. Nothing calls it by itself."""
    LiftoffDetection.objects.filter(pk=detection_id).update(
        notify_claimed_at=None, notified_at=None, notify_error=""
    )
    return finish_and_notify(detection_id, deps)


def _event_notification(event: LiftoffEvent) -> Notification:
    detection = event.detection
    svc = _svc_of(detection)
    return Notification(
        kind="hold",
        launch_key=detection.launch_key,
        launch_name=svc.get("name") or detection.launch_key,
        attempt=detection.attempt,
        confidence=None,
        event_seen_at=event.first_seen_at,
        stream_kind=detection.stream_kind,
        lag_note=lag_note(event.first_seen_at),
        detail=event.clock_value,
    )


def _notify_event(event_id: int, deps: Deps) -> bool:
    """Claim and send the hold notification for one episode, on the event row."""
    return _claim_and_send(
        LiftoffEvent,
        event_id,
        lambda e: _event_notification(
            LiftoffEvent.objects.select_related("detection").get(pk=e.pk)
        ),
        deps,
    )


def retry_event_notification(event_id: int, deps: Deps) -> bool:
    LiftoffEvent.objects.filter(pk=event_id).update(
        notify_claimed_at=None, notified_at=None, notify_error=""
    )
    return _notify_event(event_id, deps)


# --- The site breaker (plan 8.4) ---------------------------------------------------------------


def _breaker_active(site: str, now: datetime) -> LiftoffSiteBreaker | None:
    return LiftoffSiteBreaker.objects.filter(site=site, until__gt=now).first()


def _trip_breaker(site: str, reason: str, now: datetime) -> bool:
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


def _notify_refusal(site: str, key: str, name: str, attempt: int, deps: Deps) -> bool:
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


# --- The step ------------------------------------------------------------------------------------


@dataclass
class _Ctx:
    spec: LaunchSpec
    deps: Deps
    now: datetime
    sleep: Callable[[float], None]
    svc: dict[str, Any]
    attempt: int = 0
    base_cost: Decimal = Decimal(0)
    cost: Decimal = Decimal(0)
    calls: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass
class _Acq:
    stream: LiveStream | None = None
    ref: StreamRef | None = None
    wait_s: float = 0.0
    outcome: str | None = None  # stream_refused, stream_ended or not_live
    detail: str = ""


def _streams(deps: Deps) -> dict[str, tuple[StreamRef, LiveStream]]:
    return deps.state.setdefault("streams", {})


def _held(deps: Deps) -> set[str]:
    return deps.state.setdefault("held", set())


def _release(deps: Deps, key: str) -> None:
    held = deps.state.get("held")
    if held is not None:
        held.discard(key)
    cur = _streams(deps).pop(key, None)
    if cur is not None:
        try:
            cur[1].close()
        except Exception:  # noqa: S110  a close error must not hide the result
            pass


def _candidates(spec: LaunchSpec) -> list[StreamRef]:
    sites = set(conf.get("SITES"))
    refs = [r for r in spec.streams if r.kind in sites]
    return sorted(refs, key=lambda r: 0 if r.kind == "youtube" else 1)


def _record_failure(ctx: _Ctx, ref: StreamRef, exc: Exception) -> str:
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
        if _trip_breaker(site, reason, ctx.now):
            _notify_refusal(site, ctx.spec.key, ctx.spec.name, ctx.attempt, ctx.deps)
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


def _acquire(ctx: _Ctx) -> _Acq:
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
        if _record_failure(ctx, ref, exc) == "wait":
            seen["wait"] = True

    cur = _streams(deps).get(spec.key)
    if cur is not None:
        ref, stream = cur
        last = svc.get("last_live_check")
        every = float(conf.get("LIVE_CHECK_EVERY"))
        if last is not None and (now - _dt(last)).total_seconds() < every:
            return _Acq(stream=stream, ref=ref)
        try:
            check = probe(stream)
            if not check.live:
                raise NotLive("the stream stopped being live")
            svc["last_live_check"] = _iso(now)
            svc["lag_s"] = check.lag_s
            kinds.clear()
            return _Acq(stream=stream, ref=ref)
        except (StreamRefused, StreamEnded, NotLive, StreamError) as exc:
            _streams(deps).pop(spec.key, None)
            stream.close()
            fail(ref, exc)

    for ref in _candidates(spec):
        if ref.url in dead:
            continue
        breaker = _breaker_active(ref.kind, now)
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
        _streams(deps)[spec.key] = (ref, stream)
        svc["stream"] = {"kind": ref.kind, "url": ref.url}
        svc["last_live_check"] = _iso(now)
        svc["lag_s"] = check.lag_s
        kinds.clear()
        return _Acq(stream=stream, ref=ref)

    detail = "; ".join(details)
    if seen["wait"]:
        return _Acq(wait_s=UPCOMING_RECHECK_S, detail=detail or "waiting for the stream")
    for kind, outcome in (
        ("refused", "stream_refused"),
        ("ended", "stream_ended"),
        ("notlive", "not_live"),
    ):
        if kind in kinds:
            return _Acq(outcome=outcome, detail=detail)
    return _Acq(outcome="not_live", detail=detail or "no usable stream")


# --- Model calls -------------------------------------------------------------------------------


def _ask(ctx: _Ctx, image: bytes, prompt: str, tier: str) -> VisionReply:
    cap = Decimal(str(conf.get("MAX_COST_USD")))
    if ctx.base_cost + ctx.cost >= cap:
        raise BudgetExceeded(f"MAX_COST_USD reached: {ctx.base_cost + ctx.cost} of {cap}")
    reply = ctx.deps.vision.ask(image, prompt, tier)  # type: ignore[arg-type]
    ctx.calls += 1
    ctx.cost += model_price(reply)
    return reply


@dataclass
class _Gathered:
    tiles: list[TileReading]
    image: bytes
    times: tuple[datetime, ...]
    frame_times: tuple[datetime, ...]


def _gather(ctx: _Ctx, stream: LiveStream, mode: str) -> _Gathered:
    """Take frames and ask the fast model. Raises StreamError, VisionError or BudgetExceeded."""
    if mode == "close":
        frames = stream.frames(CLOSE_TILES, CLOSE_TILE_STEP_S)
    else:
        frames = stream.frames(1, _step_seconds("far"))
    if not frames:
        raise StreamError("the stream gave no frame")
    age = (ctx.now - frames[-1].taken_at).total_seconds()
    if age > float(conf.get("MAX_FRAME_AGE")):
        raise NotLive(f"the newest frame is {age:.0f} s old")
    if mode == "close":
        sheet = build_sheet(frames)
        reply = _ask(ctx, sheet.jpeg, fast_sheet_prompt(len(sheet.frames)), "fast")
        tiles = parse_tiles(reply.text, sheet.times)
        return _Gathered(tiles, sheet.jpeg, sheet.times, tuple(f.taken_at for f in sheet.frames))
    frame = frames[-1]
    reply = _ask(ctx, frame.jpeg, fast_frame_prompt(), "fast")
    return _Gathered(
        [parse_frame(reply.text, frame.taken_at)], frame.jpeg, (frame.taken_at,), (frame.taken_at,)
    )


def _strong_look(ctx: _Ctx, got: _Gathered) -> tuple[TileReading, ...]:
    reply = _ask(ctx, got.image, strong_sheet_prompt(len(got.times)), "strong")
    return tuple(parse_tiles(reply.text, got.times))


def _listen(
    ctx: _Ctx, stream: LiveStream, mode: str, want_check: bool, step_s: float
) -> ScrubCall | None:
    """Plan 9.2: listen in close mode, in far mode after NET, and when the rules ask."""
    transcriber = ctx.deps.transcriber
    if transcriber is None:
        return None
    if not (mode == "close" or ctx.now >= ctx.spec.net or want_check):
        return None
    seconds = 120.0 if want_check else max(30.0, 2 * step_s)
    try:
        clip = stream.audio(seconds)
        if clip is None:
            return None
        segments = transcriber.transcribe(clip)
    except Exception as exc:
        ctx.notes.append(f"audio failed: {type(exc).__name__}: {exc}")
        return None
    text = " ".join(s.text.strip() for s in segments if s.text.strip())
    cutoff = ctx.now - TRANSCRIPT_WINDOW
    buffer = [e for e in ctx.svc.get("transcript", []) if _dt(e["t"]) >= cutoff]
    if text:
        buffer.append({"t": _iso(ctx.now), "text": text})
    ctx.svc["transcript"] = buffer
    window = " ".join(e["text"] for e in buffer)
    if not (has_scrub_phrase(text) or (want_check and has_scrub_phrase(window))):
        return None
    last = ctx.svc.get("last_transcript_ask")
    if last is not None and ctx.now - _dt(last) < TRANSCRIPT_ASK_GAP:
        return None
    ctx.svc["last_transcript_ask"] = _iso(ctx.now)
    reply = _ask(ctx, b"", transcript_prompt(window), "strong")
    return parse_scrub_call(reply.text, at=ctx.now)


def _merge(first: Decision, second: Decision) -> Decision:
    """Join the decision before the follow-up reads with the one after them."""
    evidence = dict(second.evidence)
    evidence["new_tiles"] = first.evidence.get("new_tiles", [])
    evidence["notes"] = list(first.evidence.get("notes", [])) + list(
        second.evidence.get("notes", [])
    )
    return dataclasses.replace(
        second,
        hold_opened=first.hold_opened or second.hold_opened,
        hold_resolved=first.hold_resolved or second.hold_resolved,
        evidence=evidence,
    )


def _evaluate(progress: Progress, obs: Observation, ctx: _Ctx) -> Decision:
    return evaluate(
        progress,
        obs,
        ctx.spec,
        ctx.now,
        grace=conf.get("GRACE"),
        close_before=conf.get("CLOSE_BEFORE"),
        close_after=conf.get("CLOSE_AFTER"),
    )


# --- Row work ----------------------------------------------------------------------------------


def _new_row(spec: LaunchSpec, attempt: int, now: datetime) -> LiftoffDetection:
    progress = Progress()
    progress.extra["svc"] = {"net0": _iso(spec.net), "name": spec.name}
    return LiftoffDetection.objects.create(
        launch_key=spec.key,
        attempt=attempt,
        started_at=now,
        last_step_at=now,
        lease_until=now + timedelta(seconds=LEASE_MIN_S),
        progress=progress.to_dict(),
    )


def _save_progress(
    row: LiftoffDetection, ctx: _Ctx, progress: Progress, evidence: dict[str, Any], next_in_s: float
) -> None:
    progress.extra["svc"] = ctx.svc
    row.progress = progress.to_dict()
    row.evidence = [*list(row.evidence or []), evidence][-EVIDENCE_KEEP:]
    row.last_step_at = ctx.now
    row.lease_until = ctx.now + timedelta(seconds=_lease_seconds(next_in_s))
    row.calls += ctx.calls
    row.cost_usd = _money(Decimal(row.cost_usd) + ctx.cost)
    stream = ctx.svc.get("stream")
    if stream:
        row.stream_kind, row.stream_url = stream["kind"], stream["url"][:500]
    row.save()


def _finish(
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
    _release(deps, row.launch_key)
    return row


def _end_row(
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
        svc = _svc_of(row)
        svc["detail"] = detail
        progress = Progress.from_dict(row.progress)
        progress.extra["svc"] = svc
        finished = _finish(row.pk, now, outcome, deps, fields={"progress": progress.to_dict()})
        notified = finish_and_notify(finished, deps)
    else:
        _release(deps, spec_key)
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
            _notify_event(event.pk, deps)


def _finish_decision(
    row: LiftoffDetection, ctx: _Ctx, decision: Decision, sheet: bytes | None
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
        "cost_usd": _money(Decimal(row.cost_usd) + ctx.cost),
        "lag_s": ctx.svc.get("lag_s"),
        "evidence_sheet": sheet if decision.outcome in ("liftoff", "scrub") else None,
    }
    stream = ctx.svc.get("stream")
    if stream:
        fields["stream_kind"], fields["stream_url"] = stream["kind"], stream["url"][:500]
    assert decision.outcome is not None
    return _finish(row.pk, ctx.now, decision.outcome, ctx.deps, fields=fields)


def _finish_with(
    row: LiftoffDetection, ctx: _Ctx, outcome: str, progress: Progress, note: str
) -> StepResult:
    """End on an outcome that the rules did not give (budget, timeout, stream failures...)."""
    ctx.svc["detail"] = ctx.svc.get("detail") or note
    progress.extra["svc"] = ctx.svc
    stream = ctx.svc.get("stream")
    fields: dict[str, Any] = {
        "progress": progress.to_dict(),
        "evidence": [
            *list(row.evidence or []),
            {"at": _iso(ctx.now), "ended": outcome, "note": note},
        ][-EVIDENCE_KEEP:],
        "last_step_at": ctx.now,
        "calls": row.calls + ctx.calls,
        "cost_usd": _money(Decimal(row.cost_usd) + ctx.cost),
    }
    if stream:
        fields["stream_kind"], fields["stream_url"] = stream["kind"], stream["url"][:500]
    finished = _finish(row.pk, ctx.now, outcome, ctx.deps, fields=fields)
    notified = finish_and_notify(finished, ctx.deps)
    return StepResult(done=True, outcome=outcome, next_in_s=0.0, notified=notified, detail=note)


def _wait(
    row: LiftoffDetection, ctx: _Ctx, progress: Progress, seconds: float, note: str
) -> StepResult:
    ctx.notes.append(note)
    _save_progress(
        row,
        ctx,
        progress,
        {"at": _iso(ctx.now), "waiting": note, "notes": list(ctx.notes)},
        seconds,
    )
    return StepResult(done=False, outcome=None, next_in_s=seconds, detail=note)


def watch_step(
    spec: LaunchSpec,
    deps: Deps,
    now: datetime | None = None,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> StepResult:
    """Do one cycle (plan 6.2). Returns ``StepResult``; ``done`` means the watch is over."""
    now = now or deps.clock()
    mode = conf.notify_mode()
    latest = _latest_rows([spec.key]).get(spec.key)
    if latest is not None and latest.state == LiftoffDetection.State.DONE:
        if latest.outcome == "liftoff":
            return StepResult(True, "liftoff", 0.0, detail="already done")

    # 1. The switches.
    off = (
        not _globally_enabled()
        or not spec.enabled
        or LiftoffSwitch.objects.filter(launch_key=spec.key, enabled=False).exists()
    )
    if off:
        return _end_row(latest, spec.key, "disabled", now, deps, "switched off")
    # 2. The spec.
    if not spec.open:
        return _end_row(latest, spec.key, "host_closed", now, deps, "the host closed the launch")

    if mode == "off":
        return _live_check_only(spec, deps, now, sleep)

    attempt = latest.attempt if latest is not None else 1
    row: LiftoffDetection
    created = False
    if latest is not None and latest.state == LiftoffDetection.State.WATCHING:
        row = latest
    else:
        if latest is not None:
            if not _may_start_attempt(spec, latest):
                return StepResult(True, latest.outcome, 0.0, detail="already done")
            attempt = latest.attempt + 1
        try:
            with transaction.atomic():
                row = _new_row(spec, attempt, now)
            created = True
        except IntegrityError:
            row = LiftoffDetection.objects.filter(
                launch_key=spec.key, state=LiftoffDetection.State.WATCHING
            ).first()  # type: ignore[assignment]
            if row is None:
                raise
    if (
        not created
        and row.lease_until is not None
        and row.lease_until > now
        and spec.key not in _held(deps)
    ):
        return StepResult(
            False, None, max(1.0, (row.lease_until - now).total_seconds()), detail=LEASED
        )
    if not _take_lease(row, now):
        return StepResult(False, None, float(LEASE_MIN_S), detail=LEASED)
    _held(deps).add(spec.key)

    svc = ((row.progress or {}).get("extra") or {}).get("svc") or {}
    svc["name"] = spec.name
    svc.setdefault("net0", _iso(spec.net))
    progress = Progress.from_dict(row.progress)
    ctx = _Ctx(
        spec=spec,
        deps=deps,
        now=now,
        sleep=sleep,
        svc=svc,
        attempt=row.attempt,
        base_cost=Decimal(row.cost_usd),
    )
    try:
        return _run_step(row, ctx, progress)
    except BudgetExceeded as exc:
        return _finish_with(row, ctx, "budget", progress, str(exc))


def _take_lease(row: LiftoffDetection, now: datetime) -> bool:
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


def _live_check_only(
    spec: LaunchSpec, deps: Deps, now: datetime, sleep: Callable[[float], None]
) -> StepResult:
    """NOTIFY off (plan 11): the live check, then nothing is written."""
    svc = deps.state.setdefault("off", {}).setdefault(spec.key, {})
    ctx = _Ctx(spec=spec, deps=deps, now=now, sleep=sleep, svc=svc)
    acq = _acquire(ctx)
    if acq.stream is not None:
        _release(deps, spec.key)
        return StepResult(True, None, 0.0, detail="live; NOTIFY is off, so nothing was read")
    if acq.outcome is None:
        return StepResult(False, None, acq.wait_s, detail=acq.detail)
    return StepResult(True, acq.outcome, 0.0, detail=acq.detail)


def _run_step(row: LiftoffDetection, ctx: _Ctx, progress: Progress) -> StepResult:
    spec, deps, now, svc = ctx.spec, ctx.deps, ctx.now, ctx.svc
    # Limits.
    if now - row.started_at > timedelta(hours=float(conf.get("MAX_WATCH_H"))):
        return _finish_with(row, ctx, "timeout", progress, "MAX_WATCH_H reached")
    if ctx.base_cost >= Decimal(str(conf.get("MAX_COST_USD"))):
        return _finish_with(row, ctx, "budget", progress, "MAX_COST_USD reached")
    # NET moved (plan 12).
    net0 = _dt(svc["net0"])
    if spec.net > net0 and (
        spec.net - net0 > conf.get("LONG_DELAY") or _utc(spec.net).date() != _utc(net0).date()
    ):
        return _finish_with(row, ctx, "net_moved", progress, f"NET moved from {svc['net0']}")

    while True:
        acq = _acquire(ctx)
        if acq.stream is None:
            if acq.outcome is None:
                if now > spec.window_end + conf.get("GRACE"):
                    return _finish_with(row, ctx, "window_closed", progress, acq.detail)
                return _wait(row, ctx, progress, acq.wait_s, acq.detail)
            return _finish_stream_failure(row, ctx, progress, acq)
        assert acq.ref is not None
        ctx.now = max(ctx.now, deps.clock())  # the live check may have slept
        now = ctx.now
        mode = choose_mode(
            progress,
            spec,
            now,
            close_before=conf.get("CLOSE_BEFORE"),
            close_after=conf.get("CLOSE_AFTER"),
        )
        try:
            got = _gather(ctx, acq.stream, mode)
            svc["vision_errors"] = 0
            svc["soft_errors"] = 0
        except (StreamRefused, StreamEnded, NotLive) as exc:
            _streams(deps).pop(spec.key, None)
            acq.stream.close()
            _record_failure(ctx, acq.ref, exc)
            continue  # another stream, or a final outcome from _acquire
        except StreamError as exc:
            svc["soft_errors"] = svc.get("soft_errors", 0) + 1
            if svc["soft_errors"] >= SOFT_ERRORS_MAX:
                return _finish_with(row, ctx, "stream_ended", progress, f"stream errors: {exc}")
            return _wait(row, ctx, progress, _step_seconds(mode), f"stream error: {exc}")
        except VisionError as exc:
            svc["vision_errors"] = svc.get("vision_errors", 0) + 1
            ctx.notes.append(f"vision error: {exc}")
            if svc["vision_errors"] >= int(conf.get("VISION_ERRORS_MAX")):
                return _finish_with(row, ctx, "vision_failed", progress, str(exc))
            got = None
        break
    return _apply_observation(row, ctx, progress, acq.stream, mode, got)


def _finish_stream_failure(
    row: LiftoffDetection, ctx: _Ctx, progress: Progress, acq: _Acq
) -> StepResult:
    """No stream is left. A stream that ended may still carry a scrub (it is a support signal)."""
    assert acq.outcome is not None
    if acq.outcome == "stream_ended":
        obs = Observation(observed_at=ctx.now, mode=progress.mode, stream_ended=True)
        decision = _evaluate(progress, obs, ctx)
        if decision.done:
            _apply_events(row, decision, ctx.now, ctx.deps)
            finished = _finish_decision(row, ctx, decision, None)
            notified = finish_and_notify(finished, ctx.deps)
            return StepResult(True, decision.outcome, 0.0, notified, acq.detail)
        progress = decision.progress
    return _finish_with(row, ctx, acq.outcome, progress, acq.detail)


def _apply_observation(
    row: LiftoffDetection,
    ctx: _Ctx,
    progress: Progress,
    stream: LiveStream,
    mode: str,
    got: _Gathered | None,
) -> StepResult:
    deps, now = ctx.deps, ctx.now
    obs = Observation(
        observed_at=now,
        mode=mode,  # type: ignore[arg-type]
        tiles=tuple(got.tiles) if got else (),
        frame_times=got.frame_times if got else (),
        lag_s=ctx.svc.get("lag_s"),
    )
    first = _evaluate(progress, obs, ctx)
    decision = first
    try:
        if not first.done and got is not None:
            strong_reads: tuple[tuple[TileReading, ...], ...] = ()
            if first.want_strong_look:
                try:
                    strong_reads = (_strong_look(ctx, got),)
                except VisionError as exc:
                    ctx.notes.append(f"strong look failed: {exc}")
                    ctx.svc["vision_errors"] = ctx.svc.get("vision_errors", 0) + 1
            call = None
            try:
                call = _listen(ctx, stream, mode, first.want_transcript_check, _step_seconds(mode))
            except VisionError as exc:
                ctx.notes.append(f"transcript read failed: {exc}")
            if strong_reads or call is not None:
                second = _evaluate(
                    first.progress,
                    Observation(
                        observed_at=now,
                        mode=mode,  # type: ignore[arg-type]
                        strong_reads=strong_reads,
                        scrub_call=call,
                    ),
                    ctx,
                )
                decision = _merge(first, second)
    except BudgetExceeded:
        raise
    if ctx.svc.get("vision_errors", 0) >= int(conf.get("VISION_ERRORS_MAX")):
        return _finish_with(row, ctx, "vision_failed", decision.progress, "too many vision errors")
    decision.evidence["notes"] = list(decision.evidence.get("notes", [])) + ctx.notes
    decision.evidence["calls"] = ctx.calls
    decision.evidence["cost_usd"] = str(_money(ctx.cost))
    _apply_events(row, decision, now, deps)
    if decision.done:
        finished = _finish_decision(row, ctx, decision, got.image if got else None)
        notified = finish_and_notify(finished, deps)
        return StepResult(True, decision.outcome, 0.0, notified, ", ".join(decision.signals))
    next_in = _step_seconds(decision.next_mode)
    if ctx.base_cost + ctx.cost >= Decimal(str(conf.get("MAX_COST_USD"))):
        return _finish_with(row, ctx, "budget", decision.progress, "MAX_COST_USD reached")
    _save_progress(row, ctx, decision.progress, decision.evidence, next_in)
    return StepResult(done=False, outcome=None, next_in_s=next_in)


# --- The loop ----------------------------------------------------------------------------------


def _result(
    key: str | None, outcome: str | None, steps: int, *, stopped: bool = False
) -> WatchResult:
    row = (
        LiftoffDetection.objects.filter(launch_key=key).order_by("-attempt").first()
        if key
        else None
    )
    return WatchResult(
        outcome=outcome,
        steps=steps,
        attempt=row.attempt if row else None,
        cost_usd=row.cost_usd if row else Decimal(0),
        stopped=stopped,
    )


def watch_launch(
    spec_for: Callable[[], LaunchSpec | None],
    deps: Deps,
    *,
    clock: Callable[[], datetime] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    stop: Any = None,
) -> WatchResult:
    """Loop ``watch_step`` for one launch until it is done (plan 6).

    ``spec_for()`` returns the launch's current spec each step, or None when the launch is
    gone (the row then ends ``host_closed``). ``stop`` is an object with ``is_set()`` (a
    ``threading.Event``): the loop returns with ``stopped=True`` and the row stays
    ``watching`` with its lease running out. A live lease held by another watch ends the call
    at once with no outcome.
    """
    clock = clock or deps.clock
    steps = 0
    key: str | None = None
    try:
        while True:
            if stop is not None and stop.is_set():
                return _result(key, None, steps, stopped=True)
            spec = spec_for()
            now = clock()
            if spec is None:
                if key is not None:
                    row = LiftoffDetection.objects.filter(
                        launch_key=key, state=LiftoffDetection.State.WATCHING
                    ).first()
                    _end_row(row, key, "host_closed", now, deps, "the host dropped the launch")
                return _result(key, "host_closed", steps)
            key = spec.key
            result = watch_step(spec, deps, now, sleep=sleep)
            steps += 1
            if result.detail == LEASED:
                return _result(key, None, steps)
            if result.done:
                return _result(key, result.outcome, steps)
            sleep(result.next_in_s)
    finally:
        if key is not None:
            _release(deps, key)
