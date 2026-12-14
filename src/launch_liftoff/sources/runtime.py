"""``RunTime``: the time of the units of one live stream, counted from a run time.

A live stream reaches ffmpeg one segment at a time, so the instant at which a piece of audio or
a frame leaves the pipe says little about when it was on air: all the frames of a segment leave
within milliseconds. The time of a unit here is counted in units: the time of the first unit of
the run plus its index over the rate. The audio (``_PcmBuffer``, a unit is one byte) and the
frames (``_FrameStamper``, a unit is one frame) use this one rule, so there is one copy of it.
Each stream is a run of its own and guesses its own run time: two runs of one stream (the audio
and a feed, or two feeds) differ by a constant offset inside a run, which a live run measured at
0.4 to 1.6 s between audio and frames, and tens of milliseconds between two feeds.

The run time is a guess: "the newest unit is from this instant" (``observe`` takes the position
after the newest unit and the wall time: the guess is the wall time minus the units before that
position). It keeps the least guess until it is *frozen*, and it has stayed put ``first_settle_s``
before it may freeze (``settled``). After that the time of a unit never changes in its run.

A stall makes the stream time fall behind the wall clock. A catch-up after the stall brings the
lag down again and nothing is lost. So ``observe`` does not act on a lag over ``max_lag_s`` at
once: it waits until the lag has stopped shrinking (by ``catch_up_s``) for ``settle_s``, and then
says that a new run is due (the stream skipped). A group of units that arrives each segment is
no stall: the lag rises by a segment at each group and falls back by the group.

Where the run time freezes inside the saw-tooth of the lag is chance (a real stream: the lag rose
0.8 s a minute for 6 minutes, then one double group dropped it by 5 s), and a line frozen too late
puts later units after their arrival. With ``slew`` above zero the frozen line follows the least
guess: ``target`` is the running minimum, over the run, of the guess of each ``observe`` (a unit
cannot arrive before it exists, so it is a valid upper bound for the line, and it is never
raised). While the line is above ``target`` it is a debt that each unit pays: the step between two
units is ``(1 - slew) / rate`` instead of ``1 / rate``, and the line never goes below ``target``.
So a catch-up group that shows the line 4.2 s too late is paid off over the next ``4.2 / slew``
seconds of units, also by units that are not themselves ahead. The first catch-up group of a run
is still stamped late by that much: about 5 s measured, and in principle up to
``max_lag_s`` (15 s), beyond which a new run starts. No unit that was
handed out changes, and the times still rise. A new run restarts the minimum. Audio passes
``slew=0``: its frozen line never moves (Tasks#1949 owns the audio side). There is no upward
slew: a stream that truly runs slow lets the lag grow, and when it has stayed over ``max_lag_s``
for ``settle_s`` without shrinking, one new run starts and the times jump forward by about
``max_lag_s``. A real stream measured over 26 minutes showed no trend, so that jump is the
fallback for a stream that runs slow for good (1 % slow reaches the limit after about 25 minutes).

This module imports no Django, starts no thread and holds no lock: the caller serialises calls.
"""

from __future__ import annotations

from datetime import datetime, timedelta

__all__ = ["CATCH_UP_S", "RunTime"]

# A fall of the lag by this much shows that a catch-up is going on.
CATCH_UP_S = 0.2


class RunTime:
    def __init__(
        self,
        units_per_s: float,
        *,
        max_lag_s: float,
        settle_s: float,
        first_settle_s: float,
        catch_up_s: float = CATCH_UP_S,
        slew: float = 0.0,
    ) -> None:
        self._rate = units_per_s
        self._max_lag_s = max_lag_s
        self._settle_s = settle_s
        self._first_settle_s = first_settle_s
        self._catch_up_s = catch_up_s
        self._slew = slew
        self._position = 0  # the position at the last ``observe``
        self._target: datetime | None = None  # the least guess seen in this run
        self.moved_s = 0.0  # how far a frozen line has slewed down in all
        self.start = 0  # the index of the first unit of the current run
        self.time: datetime | None = None  # the time of that unit; None before the first guess
        self.frozen = False
        self.runs = 1  # how many runs have started
        self._lag_floor: float | None = None  # the least lag seen since it passed the limit
        self._lag_since: datetime | None = None  # when the lag last fell, rose, or passed the limit
        self._moved_at: datetime | None = None  # when the guess of the run last moved

    def span(self, units: int) -> timedelta:
        return timedelta(seconds=units / self._rate)

    def time_at(self, index: int) -> datetime:
        """The time of unit ``index`` of the current run. Call ``observe`` first."""
        assert self.time is not None
        return self.time + self.span(index - self.start)

    def observe(self, position: int, now: datetime) -> bool:
        """Take the position after the newest unit, which is on air at ``now`` at the latest.

        Before the freeze the run time moves down to a lower guess. Returns True when the stream
        has skipped: the lag stayed over the limit without shrinking for ``settle_s``. The caller
        then chooses the first unit of the new run and calls ``start_run``.
        """
        guess = now - self.span(position - self.start)
        units, self._position = position - self._position, position
        if self._target is None or guess < self._target:
            self._target = guess
        if self.time is None:
            self.time, self._moved_at = guess, now
            return False
        lag_s = (guess - self.time).total_seconds()
        if lag_s <= self._max_lag_s:
            self._lag_floor = None
            if lag_s < 0 and not self.frozen:
                self.time, self._moved_at = guess, now
            elif self.frozen and self._slew and self.time > self._target:  # a debt: pay a step
                debt_s = (self.time - self._target).total_seconds()
                step = min(debt_s, self._slew * units / self._rate)
                self.time -= timedelta(seconds=step)
                self.moved_s += step
            return False
        if self._lag_floor is None or lag_s < self._lag_floor - self._catch_up_s:
            self._lag_floor, self._lag_since = lag_s, now  # a catch-up gets its chance
            return False
        assert self._lag_since is not None
        return (now - self._lag_since).total_seconds() >= self._settle_s

    def start_run(self, start: int, position: int, now: datetime) -> None:
        """Start a new run whose first unit is ``start``, with the newest unit at ``position``."""
        self.start = start
        self._position = position
        self.time, self._moved_at = now - self.span(position - start), now
        self._target = self.time
        self.frozen, self._lag_floor = False, None
        self.runs += 1

    def settled(self, now: datetime) -> bool:
        """True when the guess has stayed put for ``first_settle_s`` (or the run is frozen)."""
        if self.frozen:
            return True
        assert self._moved_at is not None
        return (now - self._moved_at).total_seconds() >= self._first_settle_s

    def freeze(self) -> None:
        """The time of the units of this run is final."""
        self.frozen = True
