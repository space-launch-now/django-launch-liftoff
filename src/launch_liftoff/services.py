"""The service functions the host calls (plan sections 5, 6, 8.4, 11 and 12). No runner in here.

The host calls ``due_watches`` each minute and runs ``watch_launch`` for each due launch (in a
child process, see plan 6.1). Every function takes a clock or ``now``, so tests need no real
time. Nothing here writes a launch status. ``watch_launch`` hands the watch to the modes runner
that the host registered in ``engine.hook``; the modes engine is the only engine.

Rules of the module, also in the README:

- A hold is a third kind of detection. It writes a ``LiftoffEvent`` and sends one notification
  of kind ``hold`` per episode. It never ends the watch and never gives a scrub.
- No decision uses the time that the clock on the screen shows (Caleb, 2026-12-11). The clock
  witness says only whether it moves or stands still; a clock that stands still is one hold
  signal. Liftoff comes from the looks at the picture, a scrub from the speech, and a hold from
  the stopped clock, the speech, hold text on the screen or the Launch Library status.
- ``NOTIFY=off`` runs the switches and the live check only: no frame, no model call and no
  detection row.
- A row that ended ``disabled`` or ``host_closed`` allows a new attempt at once (it was not an
  attempt that ran to a result), without the 15-minute rule.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any
from urllib.parse import urlparse

from django.db import DatabaseError, transaction

from launch_liftoff import conf
from launch_liftoff.attempts import (
    end_abandoned_rows,
    globally_enabled,
    latest_rows,
    may_start_attempt,
)
from launch_liftoff.engine.hook import run_engine
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.statuses import is_go_for_launch
from launch_liftoff.models import LiftoffDetection, LiftoffSwitch
from launch_liftoff.notify import (
    finish_and_notify,
    is_replay,
    lag_note,
    retry_event_notification,
    retry_notification,
)
from launch_liftoff.switches import disable_launch, enable_launch, purge_evidence
from launch_liftoff.types import Deps, LaunchSpec, StreamRef, VisionReply, WatchResult

__all__ = [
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
]

NO_STATUS_LOG_EVERY = timedelta(hours=1)

logger = logging.getLogger(__name__)
# launch key -> when a spec with no status was last logged; per process, for ``due_watches``.
_NO_STATUS_LOGGED: dict[str, datetime] = {}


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


def _end_abandoned(now: datetime, keep: list[str]) -> None:
    """Close the rows that no process resumes (Tasks#1952). A fault here never stops the tick."""
    try:
        with transaction.atomic():
            ended = end_abandoned_rows(now, keep=keep)
    except DatabaseError as exc:
        logger.warning("ending abandoned watch rows failed: %s", type(exc).__name__)
        return
    if ended:
        logger.warning("ended %d watching rows that no process resumed", ended)


def due_watches(
    specs: Iterable[LaunchSpec],
    now: datetime,
    params: EngineParams | None = None,
) -> list[LaunchSpec]:
    """Return the specs that need a watch now. Makes no stream call.

    This is the one write: each call first ends the ``watching`` rows that no process resumes, as
    ``host_closed`` with no notice (``attempts.end_abandoned_rows``). It writes nothing else.

    A watch starts when the NET is less than ``params.watch_start_before_s`` away (the setting;
    5 minutes by default; ``params`` overrides it) and the status is Go for Launch; a spec
    without a status is skipped and logged once an hour. No watch starts before ``NET - LEAD``
    or after ``window_end + GRACE``.
    """
    conf.engine_name()  # a settings value that names no engine is an error
    params = params or EngineParams.from_settings(conf.get)
    if not globally_enabled():
        return []
    specs = list(specs)
    keys = [s.key for s in specs]
    _end_abandoned(now, keys)
    off = set(
        LiftoffSwitch.objects.filter(launch_key__in=keys, enabled=False).values_list(
            "launch_key", flat=True
        )
    )
    liftoff = {  # a kept replay row (``liftoff_replay --keep``) never counts as a liftoff
        row.launch_key
        for row in LiftoffDetection.objects.filter(launch_key__in=keys, outcome="liftoff")
        .defer("evidence_sheet")
        .iterator()
        if not is_replay(row)
    }
    latest = latest_rows(keys)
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
        if spec.status is None:
            _log_no_status(spec, now)
        if not _modes_start_ok(spec, now, params):
            continue
        row = latest.get(spec.key)
        if row is not None:
            if row.state == LiftoffDetection.State.WATCHING:
                if row.lease_until is not None and row.lease_until > now:
                    continue
            elif not may_start_attempt(spec, row, now):
                continue
        due.append(spec)
    return due


def watch_launch(
    spec_for: Callable[[], LaunchSpec | None],
    deps: Deps,
    *,
    clock: Callable[[], datetime] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    stop: Any = None,
) -> WatchResult:
    """Run the watch for one launch until it is done (plan 6).

    ``spec_for()`` returns the launch's current spec each step, or None when the launch is
    gone (the row then ends ``host_closed``). ``stop`` is an object with ``is_set()`` (a
    ``threading.Event``): the loop returns with ``stopped=True`` and the row stays
    ``watching`` with its lease running out. A live lease held by another watch ends the call
    at once with no outcome.

    The watch goes to the runner registered in ``engine.hook`` for ``modes``, with the
    ``EngineParams`` read from the settings once, now: a change in the admin applies to the
    next watch. No runner registered is a ``LiftoffError``. An ``ENGINE`` setting that names
    another engine is a ``ValueError`` (a stored ``rules`` runs ``modes``; see
    ``conf.engine_name``).
    """
    clock = clock or deps.clock
    engine = conf.engine_name()
    params = EngineParams.from_settings(conf.get)
    return run_engine(engine, spec_for, deps, clock=clock, sleep=sleep, stop=stop, params=params)
