"""The live check (plan section 8.3). Live only: a replay, a recording or a stalled stream fails.

A stream counts as live when all four hold:

1. The source says it is live now (``LiveCheck.live`` and status ``live``).
2. Time moves: two probes 30 s apart show the position advancing by 30 s, give or take 5 s.
   The module can test this only when the source reports ``position_s``.
3. The start time fits: the source's own start time lies between ``net - 12 h`` and
   ``net + 1 h``. A source that gives no start time fails this test: the module cannot tell a
   replay from a live stream without it.
4. The newest frame is no older than ``MAX_FRAME_AGE``.

What each failure means for the watch:

- ``upcoming`` before NET: the watch waits and checks again (``check_live`` returns it).
- ``upcoming`` at or after NET, ``replay``, ``stalled``: ``NotLive``.
- ``ended``: ``StreamEnded``.
- A refusal (``StreamRefused``) passes through; the caller trips the site breaker.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta

from launch_liftoff.errors import NotLive, StreamEnded
from launch_liftoff.types import LaunchSpec, LiveCheck, LiveStream

PROBE_GAP_S = 30.0
PROBE_TOLERANCE_S = 5.0
START_BEFORE = timedelta(hours=12)
START_AFTER = timedelta(hours=1)
UPCOMING_RECHECK_S = 60.0


def classify(
    check: LiveCheck, spec: LaunchSpec, now: datetime, *, max_frame_age: float
) -> LiveCheck:
    """Apply tests 1, 3 and 4 and the upcoming rule to one probe. Pure. Returns a LiveCheck.

    The result has ``live`` true only when the stream is live. Its ``status`` says why not.
    """
    if check.status == "ended":
        return replace(check, live=False)
    if check.status == "upcoming":
        if now >= spec.net:
            return replace(
                check, live=False, status="replay", reason="the stream was still upcoming at NET"
            )
        return replace(check, live=False)
    if check.status == "stalled":
        return replace(check, live=False)
    if not check.live or check.status != "live":
        return replace(check, live=False, status="replay", reason=check.reason or "not live")
    started = check.started_at
    if started is None:
        return replace(check, live=False, status="replay", reason="the source gave no start time")
    if not spec.net - START_BEFORE <= started <= spec.net + START_AFTER:
        return replace(
            check,
            live=False,
            status="replay",
            reason=f"start time {started.isoformat()} is outside NET -12 h to +1 h",
        )
    age = check.newest_frame_age_s
    if age is not None and age > max_frame_age:
        return replace(
            check, live=False, status="stalled", reason=f"newest frame is {age:.0f} s old"
        )
    return replace(check, live=True, status="live")


def raise_for(check: LiveCheck) -> LiveCheck:
    """Raise the error that a failed check maps to. Return the check when live or upcoming."""
    if check.live or check.status == "upcoming":
        return check
    if check.status == "ended":
        raise StreamEnded(check.reason or "the stream has ended")
    raise NotLive(check.reason or check.status)


def check_live(
    stream: LiveStream,
    spec: LaunchSpec,
    *,
    clock: Callable[[], datetime],
    sleep: Callable[[float], None],
    max_frame_age: float,
    probe_gap_s: float = PROBE_GAP_S,
    tolerance_s: float = PROBE_TOLERANCE_S,
) -> LiveCheck:
    """Run the live check with two probes. Return a live or upcoming check, or raise.

    Raises ``NotLive`` (replay, stalled, time does not move), ``StreamEnded``, or whatever the
    source raises (``StreamRefused``, ``StreamError``).
    """
    first = raise_for(classify(stream.live_check(), spec, clock(), max_frame_age=max_frame_age))
    if not first.live:
        return first  # upcoming: no second probe
    if first.position_s is None:
        return first  # the source cannot report a position, so time moving is not testable
    sleep(probe_gap_s)
    second = raise_for(classify(stream.live_check(), spec, clock(), max_frame_age=max_frame_age))
    if not second.live:
        return second
    if second.position_s is None:
        raise NotLive("the source stopped reporting a position")
    moved = second.position_s - first.position_s
    if abs(moved - probe_gap_s) > tolerance_s:
        raise NotLive(f"time does not move normally: {moved:.0f} s in {probe_gap_s:.0f} s")
    return second
