"""The service functions (plan sections 5, 6, 8.4, 11 and 12). There is no runner in here.

The host calls ``due_watches`` each minute and runs ``watch_launch`` for each due launch (in a
child process, see plan 6.1). Every function takes a clock or ``now``, so tests need no real
time. Nothing here writes a launch status.

Changes from the plan text (Caleb, 2026-12-11), also in the README:

- A hold is a third kind of detection. It writes a ``LiftoffEvent`` and sends one notification
  of kind ``hold`` per episode. It never ends the watch and never gives a scrub.
- No decision uses the clock on the screen (Caleb, 2026-12-11). Liftoff, scrub and hold come
  from the picture, the speech and the schedule; see ``rules.py`` and the README.
- ``NOTIFY=off`` runs the switches and the live check only: no frame, no model call and no
  detection row.
- A row that ended ``disabled`` or ``host_closed`` allows a new attempt at once (it was not an
  attempt that ran to a result), without the 15-minute rule.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any
from urllib.parse import urlparse

from django.db import IntegrityError, transaction

from launch_liftoff import conf
from launch_liftoff.engine.hook import ENGINE_NAMES, MODES, run_engine
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.statuses import is_go_for_launch
from launch_liftoff.errors import (
    BudgetExceeded,
    NotLive,
    StreamEnded,
    StreamError,
    StreamRefused,
    VisionError,
)
from launch_liftoff.live_check import UPCOMING_RECHECK_S, check_live
from launch_liftoff.models import LiftoffDetection, LiftoffSwitch
from launch_liftoff.notify import (
    NO_RESULT_REASONS,  # noqa: F401  re-exported
    _breaker_active,
    _notify_event,  # noqa: F401  re-exported
    _notify_refusal,
    _trip_breaker,
    finish_and_notify,
    lag_note,
    retry_event_notification,
    retry_notification,
)
from launch_liftoff.parse import parse_frame, parse_speech_call, parse_tiles
from launch_liftoff.phrases import speech_triggers
from launch_liftoff.prompts import (
    fast_frame_prompt,
    fast_sheet_prompt,
    strong_sheet_prompt,
    transcript_prompt,
)
from launch_liftoff.rules import choose_mode, evaluate
from launch_liftoff.sheet import build_sheet
from launch_liftoff.store import (
    EVIDENCE_KEEP,  # noqa: F401  re-exported
    LEASE_MIN_S,
    _apply_events,
    _end_row,
    _finish_decision,
    _finish_with,
    _held,
    _money,
    _new_row,
    _release,
    _save_progress,
    _streams,
)
from launch_liftoff.switches import disable_launch, enable_launch, purge_evidence
from launch_liftoff.timeutil import iso, parse_iso, to_utc
from launch_liftoff.types import (
    RETRYABLE_OUTCOMES,
    AudioClip,
    Decision,
    Deps,
    LaunchSpec,
    LiveStream,
    Observation,
    Progress,
    Segment,
    SpeechCall,
    StepResult,
    StreamRef,
    TileReading,
    VisionReply,
    WatchResult,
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
FAR_FRAME_STEP_S = 60.0
CLOSE_TILES = 9
CLOSE_TILE_STEP_S = 5.0
TRANSCRIPT_WINDOW = timedelta(minutes=2)
TRANSCRIPT_ASK_GAP = timedelta(seconds=30)
SOFT_ERRORS_MAX = 10
NO_STATUS_LOG_EVERY = timedelta(hours=1)

logger = logging.getLogger(__name__)
# launch key -> when a spec with no status was last logged; per process, for ``due_watches``.
_NO_STATUS_LOGGED: dict[str, datetime] = {}


# --- Small helpers ---------------------------------------------------------------------------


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


def _step_seconds(mode: str) -> float:
    return float(conf.get("STEP_CLOSE" if mode == "close" else "STEP_FAR"))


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


def _may_start_attempt(spec: LaunchSpec, row: LiftoffDetection, engine: str | None = None) -> bool:
    """Plan 12: the latest row is done and the spec asks for a new attempt.

    For the ``modes`` engine a row that ended ``net_moved`` (D22) allows a new attempt at once:
    the gap does not apply to it (P25). Every other outcome keeps the gap.
    """
    if row.outcome == "liftoff":
        return False
    if row.outcome in ("disabled", "host_closed"):
        return True
    if row.outcome not in RETRYABLE_OUTCOMES:
        return False
    if engine == MODES and row.outcome == "net_moved":
        return True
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


def _modes_start_ok(spec: LaunchSpec, now: datetime, params: EngineParams) -> bool:
    """D23, P26, P27: the NET is less than the start lead away and the status is Go."""
    return spec.net - now < timedelta(seconds=params.watch_start_before_s) and is_go_for_launch(
        spec.status
    )


def _log_no_status(spec: LaunchSpec, now: datetime) -> None:
    """Say once an hour that a spec has no status, so a host that forgot it is visible (G17)."""
    last = _NO_STATUS_LOGGED.get(spec.key)
    if last is not None and now - last < NO_STATUS_LOG_EVERY:
        return
    _NO_STATUS_LOGGED[spec.key] = now
    logger.warning("launch %s has no status; the modes engine does not watch it", spec.key)


def _engine_name(engine: str | None) -> str:
    """The engine to use: the argument, else the ``ENGINE`` setting. An unknown name is an error."""
    name = conf.get("ENGINE") if engine is None else engine
    if name not in ENGINE_NAMES:
        raise ValueError(f"unknown engine {name!r}; choose one of {', '.join(ENGINE_NAMES)}")
    return name


def due_watches(
    specs: Iterable[LaunchSpec],
    now: datetime,
    engine: str | None = None,
    params: EngineParams | None = None,
) -> list[LaunchSpec]:
    """Return the specs that need a watch now. Makes no stream call and writes no row.

    ``engine`` ``None`` takes the ``ENGINE`` setting (``rules`` by default); ``"rules"`` keeps the
    old rule: the NET is ``LEAD`` away or less. For ``"modes"`` a watch starts when the NET is less
    than ``params.watch_start_before_s`` away (the setting; 5 minutes by default; ``params``
    overrides it) and the status is Go for Launch; a spec without a status is skipped
    and logged once an hour. The upper limit ``window_end + GRACE`` is the same for both.
    """
    engine = _engine_name(engine)
    modes = engine == MODES
    if modes:
        params = params or EngineParams.from_settings(conf.get)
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
        if modes:
            if spec.status is None:
                _log_no_status(spec, now)
            if not _modes_start_ok(spec, now, params):
                continue
        row = latest.get(spec.key)
        if row is not None:
            if row.state == LiftoffDetection.State.WATCHING:
                if row.lease_until is not None and row.lease_until > now:
                    continue
            elif not _may_start_attempt(spec, row, engine):
                continue
        due.append(spec)
    return due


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
        if last is not None and (now - parse_iso(last)).total_seconds() < every:
            return _Acq(stream=stream, ref=ref)
        try:
            check = probe(stream)
            if not check.live:
                raise NotLive("the stream stopped being live")
            svc["last_live_check"] = iso(now)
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
        svc["last_live_check"] = iso(now)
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


def _remember_segments(
    ctx: _Ctx, clip: AudioClip, segments: Sequence[Segment]
) -> list[dict[str, str]]:
    """Add the new segments of a clip to the transcript buffer, with their wall times, and
    drop what is older than ``TRANSCRIPT_WINDOW``. Return the segments added.

    A clip overlaps the one before it, so a segment that ends no later than the newest stored
    end is not added again.
    """
    last_end = ctx.svc.get("transcript_end")
    floor = parse_iso(last_end) + timedelta(seconds=0.5) if last_end else None
    added: list[dict[str, str]] = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        end = clip.started_at + timedelta(seconds=seg.end_s)
        if floor is not None and end <= floor:
            continue
        start = clip.started_at + timedelta(seconds=seg.start_s)
        added.append({"s": iso(start), "e": iso(end), "text": text})
    cutoff = ctx.now - TRANSCRIPT_WINDOW
    buffer = [e for e in ctx.svc.get("transcript", []) if parse_iso(e["e"]) >= cutoff]
    buffer.extend(added)
    ctx.svc["transcript"] = buffer
    if added:
        ctx.svc["transcript_end"] = max(e["e"] for e in added)
    return added


def _transcript_lines(ctx: _Ctx, buffer: Sequence[dict[str, str]]) -> str:
    """One line per segment for the prompt: how long ago it ended, then the words."""
    return "\n".join(
        f"[{max(0.0, (ctx.now - parse_iso(e['e'])).total_seconds()):.0f} s ago] {e['text']}"
        for e in buffer
    )


def _said_at(buffer: Sequence[dict[str, str]], quote: str, default: datetime) -> datetime:
    """When the words of a quote were spoken: the end of the newest segment that holds them."""
    words = re.sub(r"[^a-z0-9 ]", "", quote.lower()).split()
    probe = " ".join(words[:4])
    if probe:
        for entry in reversed(buffer):
            if probe in re.sub(r"[^a-z0-9 ]", "", entry["text"].lower()):
                return parse_iso(entry["e"])
    return default


def _listen(
    ctx: _Ctx, stream: LiveStream, mode: str, want_check: bool, step_s: float
) -> SpeechCall | None:
    """Plan 9.2: listen in close mode, in far mode after NET, and when the rules ask.

    New speech that holds a liftoff, scrub, hold or resume phrase starts one read by the strong
    model of the last two minutes (at most one read each ``TRANSCRIPT_ASK_GAP``; a read that
    waits for the gap is done at the next step).
    """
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
    added = _remember_segments(ctx, clip, segments)
    buffer = ctx.svc["transcript"]
    window = " ".join(e["text"] for e in buffer)
    kinds = speech_triggers(" ".join(e["text"] for e in added))
    if want_check or ctx.svc.pop("ask_pending", False):
        kinds |= speech_triggers(window)
    if not kinds:
        return None
    last = ctx.svc.get("last_transcript_ask")
    if last is not None and ctx.now - parse_iso(last) < TRANSCRIPT_ASK_GAP:
        ctx.svc["ask_pending"] = True
        return None
    ctx.svc["last_transcript_ask"] = iso(ctx.now)
    reply = _ask(ctx, b"", transcript_prompt(_transcript_lines(ctx, buffer)), "strong")
    return _place_in_time(ctx, parse_speech_call(reply.text, at=ctx.now), buffer)


def _place_in_time(ctx: _Ctx, call: SpeechCall, buffer: Sequence[dict[str, str]]) -> SpeechCall:
    """Note what the read heard, and date each call by when its words were spoken."""
    calls = (
        ("liftoff", call.lifted_off, call.lifted_quote),
        ("scrub", call.called_off, call.quote),
        ("hold", call.hold, call.hold_quote),
        ("resume", call.resumed, call.resumed_quote),
    )
    heard = [f"{name}: {quote}" for name, flag, quote in calls if flag]
    ctx.notes.append("speech read: " + ("; ".join(heard) if heard else "nothing"))

    def said(flag: bool, quote: str) -> datetime | None:
        return _said_at(buffer, quote, default=ctx.now) if flag else None

    return dataclasses.replace(
        call,
        lifted_at=said(call.lifted_off, call.lifted_quote),
        hold_at=said(call.hold, call.hold_quote),
        resumed_at=said(call.resumed, call.resumed_quote),
    )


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


def _wait(
    row: LiftoffDetection, ctx: _Ctx, progress: Progress, seconds: float, note: str
) -> StepResult:
    ctx.notes.append(note)
    _save_progress(
        row,
        ctx,
        progress,
        {"at": iso(ctx.now), "waiting": note, "notes": list(ctx.notes)},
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
    svc.setdefault("net0", iso(spec.net))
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
    net0 = parse_iso(svc["net0"])
    if spec.net > net0 and (
        spec.net - net0 > conf.get("LONG_DELAY") or to_utc(spec.net).date() != to_utc(net0).date()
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
                        speech=call,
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
    engine: str | None = None,
) -> WatchResult:
    """Loop ``watch_step`` for one launch until it is done (plan 6).

    ``spec_for()`` returns the launch's current spec each step, or None when the launch is
    gone (the row then ends ``host_closed``). ``stop`` is an object with ``is_set()`` (a
    ``threading.Event``): the loop returns with ``stopped=True`` and the row stays
    ``watching`` with its lease running out. A live lease held by another watch ends the call
    at once with no outcome.

    ``engine`` picks the detector: ``"rules"`` runs the loop below; ``"modes"`` hands the same
    arguments to the runner registered in ``engine.hook``, with the ``EngineParams`` read from the
    settings once, now: a change in the admin applies to the next watch. ``None`` takes the
    ``ENGINE`` setting (``rules`` by default); a name given here wins. An unknown name is a
    ``ValueError``; ``"modes"`` with no runner registered is a ``LiftoffError``.
    """
    clock = clock or deps.clock
    engine = _engine_name(engine)
    if engine == MODES:
        params = EngineParams.from_settings(conf.get)
        return run_engine(
            engine, spec_for, deps, clock=clock, sleep=sleep, stop=stop, params=params
        )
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
