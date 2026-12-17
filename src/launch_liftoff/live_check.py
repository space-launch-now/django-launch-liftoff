"""The live check (plan section 8.3). Live only: a replay, a recording or a stalled stream fails.

A stream counts as live when all four hold:

1. The source says it is live now (``LiveCheck.live`` and status ``live``).
2. Time moves: two probes 30 s apart show the position advancing by 30 s, give or take 5 s.
   The module can test this only when the source reports ``position_s``.
3. The start time fits: the source's own start time lies between ``net - 12 h`` and the latest
   start (``latest_start``): ``net + 1 h``, or the end of the watch window (window end plus the
   grace) when that is later. The lower limit keeps out old recordings and 24/7 streams; a
   webcast that starts late inside the window passes. A source that gives no start time fails
   this test: the module cannot tell a replay from a live stream without it.
4. The newest frame is no older than ``MAX_FRAME_AGE``.

What each failure means for the watch:

- ``upcoming``, before or after NET: no failure. The watch waits and checks again
  (``check_live`` returns it) each ``UPCOMING_RECHECK_S``, until a watch rule ends it (the window
  end plus the grace, a NET move, the host closes the launch). A webcast can go live after the
  NET (Tasks#2022).
- ``replay``, ``stalled``: ``NotLive``.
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
# Seconds between two probes of a link that is still upcoming, before and after the NET. Each
# probe asks the site once for each link, so a link costs one request a minute. YouTube refuses
# a client that asks too often, and one refusal stops the site for ``REFUSAL_BREAKER_H``.
UPCOMING_RECHECK_S = 60.0


def latest_start(spec: LaunchSpec, grace: timedelta = timedelta(0)) -> datetime:
    """The latest start time of a live stream: NET + 1 h, or the window end plus ``grace`` (the
    end of the watch) when that is later. A webcast that starts late inside the watch is live."""
    return max(spec.net + START_AFTER, spec.window_end + grace)


def classify(
    check: LiveCheck,
    spec: LaunchSpec,
    now: datetime,
    *,
    max_frame_age: float,
    grace: timedelta = timedelta(0),
) -> LiveCheck:
    """Apply tests 1, 3 and 4 to one probe. Pure. Returns a LiveCheck.

    The result has ``live`` true only when the stream is live. Its ``status`` says why not; an
    ``upcoming`` stream stays ``upcoming`` at any time. ``grace`` is the module's ``GRACE``: it
    moves the latest start to the end of the watch. ``now`` is the caller's clock; no test reads
    it since an upcoming stream after the NET stopped being a failure (Tasks#2022).
    """
    if check.status in ("ended", "upcoming", "stalled"):
        return replace(check, live=False)
    if not check.live or check.status != "live":
        return replace(check, live=False, status="replay", reason=check.reason or "not live")
    started = check.started_at
    if started is None:
        return replace(check, live=False, status="replay", reason="the source gave no start time")
    latest = latest_start(spec, grace)
    if not spec.net - START_BEFORE <= started <= latest:
        return replace(
            check,
            live=False,
            status="replay",
            reason=f"start time {started.isoformat()} is outside NET -12 h to {latest.isoformat()}",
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
    grace: timedelta = timedelta(0),
) -> LiveCheck:
    """Run the live check with two probes. Return a live or upcoming check, or raise.

    Raises ``NotLive`` (replay, stalled, time does not move), ``StreamEnded``, or whatever the
    source raises (``StreamRefused``, ``StreamError``). ``grace`` goes to ``classify``.
    """

    def probe() -> LiveCheck:
        check = stream.live_check()
        return raise_for(classify(check, spec, clock(), max_frame_age=max_frame_age, grace=grace))

    first = probe()
    if not first.live:
        return first  # upcoming: no second probe
    if first.position_s is None:
        return first  # the source cannot report a position, so time moving is not testable
    sleep(probe_gap_s)
    second = probe()
    if not second.live:
        return second
    if second.position_s is None:
        raise NotLive("the source stopped reporting a position")
    moved = second.position_s - first.position_s
    if abs(moved - probe_gap_s) > tolerance_s:
        raise NotLive(f"time does not move normally: {moved:.0f} s in {probe_gap_s:.0f} s")
    return second
