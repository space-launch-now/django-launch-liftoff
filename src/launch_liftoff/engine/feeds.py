"""``FrameFeed``: the newest frames of a stream, a frame each second or faster (plan U4).

A feed is a rolling buffer measured in seconds. The reader thread of a stream pushes each frame
when it leaves the ffmpeg pipe (its ``taken_at`` is the wall time of that moment, as for
``frames``). A witness reads with ``latest`` and ``newest_age_s``, or ``subscribe``s to be called
on the reader thread for each new frame.

This module imports no Django and starts no thread and no process.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

from launch_liftoff.types import Frame

__all__ = ["BUFFER_S", "FrameFeed", "FrameFeedLike", "Subscribers", "pick_spaced"]

log = logging.getLogger(__name__)

BUFFER_S = 60.0  # how many seconds of frames a live feed keeps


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

    Why the slack: a live frame is stamped when it leaves the pipe, so a feed at one frame a
    second has gaps such as 0.97 s and 1.03 s. With a strict ``step_s`` the 0.97 s neighbour is
    skipped and the picked frames cover 4 to 6 s, not the 3 s that four frames 1 s apart should.
    A caller that wants "one frame each second" passes a small ``slack_s``, such as 0.1."""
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
        self.ended = False  # set when the reader stops: the stream ended or the feed closed

    def push(self, frame: Frame) -> None:
        """Add a frame (reader thread), drop the ones older than the buffer, call subscribers."""
        with self._lock:
            if self.ended:
                return
            self._frames.append(frame)
            while (frame.taken_at - self._frames[0].taken_at).total_seconds() > self._keep_s:
                self._frames.popleft()
        self._subscribers.notify(frame)

    def finish(self) -> None:
        """The reader has stopped. Later pushes are ignored and no callback runs again."""
        with self._lock:
            self.ended = True
        self._subscribers.clear()

    def latest(self, count: int, step_s: float, *, slack_s: float = 0.0) -> list[Frame]:
        """Up to ``count`` frames at least ``step_s - slack_s`` apart (see ``pick_spaced`` for
        the slack), oldest first, fewer if the buffer holds fewer. Their times rise."""
        with self._lock:
            frames = list(self._frames)
        return pick_spaced(frames, count, step_s, slack_s=slack_s)

    def newest_age_s(self) -> float | None:
        """Seconds since the newest frame was taken, or ``None`` before the first frame."""
        with self._lock:
            newest = self._frames[-1] if self._frames else None
        if newest is None:
            return None
        return (self._clock() - newest.taken_at).total_seconds()

    def subscribe(self, callback: Callable[[Frame], None]) -> Callable[[], None]:
        """Call ``callback(frame)`` on the reader thread for each new frame. Returns the
        function that removes it."""
        return self._subscribers.add(callback)
