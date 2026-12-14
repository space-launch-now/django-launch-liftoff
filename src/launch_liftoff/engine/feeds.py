"""``FrameFeed``: the newest frames of a stream, a frame each second or faster (plan U4).

A feed is a rolling buffer measured in seconds. The reader thread of a stream pushes each frame
when it leaves the ffmpeg pipe, and the frame carries its picture time in ``taken_at``: counted
in frames from a run time, so the frames of one segment that leave the pipe together are
``1/fps`` apart (``sources/ytdlp.py``, ``_FrameStamper``). The newest frame can therefore be
several seconds older than the moment it arrived: a group arrives together, and its first frame
is the oldest. A witness reads with ``latest`` and ``newest_age_s``, or ``subscribe``s to be
called on the reader thread for each new frame.

A feed also says how its reader is doing (``FeedHealth``): ``ok``, ``stalled`` since a time (the
``ffmpeg`` lives, or is being opened again, and no frame comes), or ``ended`` with the cause. The
reader sets it; a witness does not need it (``FrameFeedLike`` stays small), and the watch reads it
through ``health``.

This module imports no Django and starts no thread and no process.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

from launch_liftoff.types import Frame

__all__ = [
    "BUFFER_S",
    "ENDED",
    "OK",
    "STALLED",
    "FeedHealth",
    "FrameFeed",
    "FrameFeedLike",
    "Subscribers",
    "pick_spaced",
]

log = logging.getLogger(__name__)

BUFFER_S = 60.0  # how many seconds of frames a live feed keeps

OK, STALLED, ENDED = "ok", "stalled", "ended"


@dataclass(frozen=True)
class FeedHealth:
    """How the reader of a feed is doing.

    ``ok``: frames come. ``stalled``: no new frame for too long; ``since`` is the wall time of the
    last frame (or of the open, before the first one) and ``reason`` says whether the ``ffmpeg``
    is alive or is being opened again. ``ended``: the reader gave up or the feed was closed;
    ``since`` is when, and ``reason`` is the cause, with no media address in it.
    """

    state: str = OK
    since: datetime | None = None
    reason: str = ""


@runtime_checkable
class FrameFeedLike(Protocol):
    """What a witness uses. ``FrameFeed`` (live) and ``FileFeed`` (replay) both fit."""

    def latest(self, count: int, step_s: float, *, slack_s: float = 0.0) -> list[Frame]: ...

    def newest_age_s(self) -> float | None: ...

    def subscribe(self, callback: Callable[[Frame], None]) -> Callable[[], None]: ...


def pick_spaced(
    frames: Sequence[Frame], count: int, step_s: float, *, slack_s: float = 0.0
) -> list[Frame]:
    """Up to ``count`` frames, oldest first, the newest one last, each at least
    ``step_s - slack_s`` seconds after the one before it. ``frames`` must be ordered oldest
    first.

    Why the slack: a time that is a sum of rounded steps can fall a few microseconds short of
    ``step_s``, and a replay or a feed that skipped has gaps such as 0.97 s and 1.03 s. With a
    strict ``step_s`` the 0.97 s neighbour is skipped and the picked frames cover 4 to 6 s, not
    the 3 s that four frames 1 s apart should. A caller that wants "one frame each second" passes
    a small ``slack_s``, such as 0.1."""
    if count <= 0 or not frames:
        return []
    picked = [frames[-1]]
    for frame in reversed(frames[:-1]):
        if len(picked) >= count:
            break
        if (picked[-1].taken_at - frame.taken_at).total_seconds() >= step_s - slack_s:
            picked.append(frame)
    picked.reverse()
    return picked


class Subscribers:
    """The callbacks of a feed. ``notify`` never lets one callback stop the others."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[Frame], None]] = []

    def add(self, callback: Callable[[Frame], None]) -> Callable[[], None]:
        with self._lock:
            self._callbacks.append(callback)

        def remove() -> None:
            with self._lock:
                if callback in self._callbacks:
                    self._callbacks.remove(callback)

        return remove

    def clear(self) -> None:
        with self._lock:
            self._callbacks.clear()

    def notify(self, frame: Frame) -> None:
        with self._lock:
            callbacks = list(self._callbacks)
        for callback in callbacks:
            try:
                callback(frame)
            except Exception:  # a witness bug must not stop the reader or the replay
                log.exception("a frame subscriber failed")


class FrameFeed:
    """A thread-safe rolling buffer of the newest frames, with subscribers."""

    def __init__(
        self,
        clock: Callable[[], datetime] | None = None,
        *,
        keep_s: float = BUFFER_S,
    ):
        self._clock = clock or (lambda: datetime.now(UTC))
        self._keep_s = keep_s
        self._lock = threading.Lock()
        self._frames: deque[Frame] = deque()
        self._subscribers = Subscribers()
        self.ended = False  # set when the reader stops: it gave up, or the feed was closed
        self._health = FeedHealth()

    def push(self, frame: Frame) -> None:
        """Add a frame (reader thread), drop the ones older than the buffer, call subscribers."""
        with self._lock:
            if self.ended:
                return
            self._frames.append(frame)
            while (frame.taken_at - self._frames[0].taken_at).total_seconds() > self._keep_s:
                self._frames.popleft()
        self._subscribers.notify(frame)

    def finish(self, reason: str = "closed") -> None:
        """The reader has stopped for good. Later pushes are ignored and no callback runs again.
        The first ``reason`` stays."""
        with self._lock:
            if not self.ended:
                self._health = FeedHealth(ENDED, self._clock(), reason)
            self.ended = True
        self._subscribers.clear()

    def health(self) -> FeedHealth:
        """The state the reader last gave (``ok`` until it says otherwise), or ``ended``."""
        with self._lock:
            return self._health

    def set_health(self, health: FeedHealth) -> None:
        """The reader's word on its state (reader thread). Ignored once the feed has ended."""
        with self._lock:
            if not self.ended:
                self._health = health

    def latest(self, count: int, step_s: float, *, slack_s: float = 0.0) -> list[Frame]:
        """Up to ``count`` frames at least ``step_s - slack_s`` apart (see ``pick_spaced`` for
        the slack), oldest first, fewer if the buffer holds fewer. Their times rise."""
        with self._lock:
            frames = list(self._frames)
        return pick_spaced(frames, count, step_s, slack_s=slack_s)

    def newest_age_s(self) -> float | None:
        """Seconds from the picture time of the newest frame to now, or ``None`` before the first
        frame. A group of frames arrives together, so right after its first frame the newest frame
        is up to one group (about 5 s on a live stream) old, and a limit on this age must be
        wider than that."""
        with self._lock:
            newest = self._frames[-1] if self._frames else None
        if newest is None:
            return None
        return (self._clock() - newest.taken_at).total_seconds()

    def subscribe(self, callback: Callable[[Frame], None]) -> Callable[[], None]:
        """Call ``callback(frame)`` on the reader thread for each new frame. Returns the
        function that removes it."""
        return self._subscribers.add(callback)
