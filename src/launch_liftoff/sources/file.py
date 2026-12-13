"""``FileFrameSource``: a frame source for tests and replays. It never touches a network.

It reads a list of ``Frame`` objects, or a directory of JPEG files named by wall time
(``20261220T135930Z.jpg``, optionally with milliseconds: ``20261220T135930.500Z.jpg``).
A simulated clock decides what the stream shows: no frame is ever revealed after ``now``.
The stream says it is live only when the source was built with ``simulate_live=True``.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from launch_liftoff.engine.feeds import pick_spaced
from launch_liftoff.errors import StreamEnded, StreamError
from launch_liftoff.types import AudioClip, Frame, LiveCheck, LiveStream, StreamRef

_NAME = re.compile(r"^(\d{8}T\d{6})(\.\d{1,6})?Z$")


def frame_filename(taken_at: datetime) -> str:
    """The file name for a frame taken at ``taken_at`` (UTC)."""
    utc = taken_at.astimezone(UTC)
    stamp = utc.strftime("%Y%m%dT%H%M%S")
    micro = f".{utc.microsecond:06d}".rstrip("0") if utc.microsecond else ""
    return f"{stamp}{micro}Z.jpg"


def parse_frame_time(name: str) -> datetime:
    match = _NAME.match(Path(name).stem)
    if not match:
        raise StreamError(f"Frame file name is not a wall time: {name}")
    base = datetime.strptime(match.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
    if match.group(2):
        base += timedelta(microseconds=int(float("0" + match.group(2)) * 1_000_000))
    return base


def load_frames(directory: str | Path) -> list[Frame]:
    """Read every ``*.jpg`` in a directory, ordered by the wall time in its name."""
    frames = [
        Frame(jpeg=path.read_bytes(), taken_at=parse_frame_time(path.name))
        for path in Path(directory).glob("*.jpg")
    ]
    return sorted(frames, key=lambda f: f.taken_at)


class FileFeed:
    """The replay twin of ``FrameFeed``: it shows only the frames taken at or before the
    simulated now, never one after it. ``fps`` thins the recording to that many frames a second.

    Nothing runs by itself. ``subscribe`` callbacks run from ``advance()``, which the replay
    loop calls after it moves the clock.
    """

    def __init__(self, frames: Sequence[Frame], clock: Callable[[], datetime], fps: float = 1.0):
        gap = 1.0 / fps if fps > 0 else 0.0
        kept: list[Frame] = []
        for frame in sorted(frames, key=lambda f: f.taken_at):
            if not kept or (frame.taken_at - kept[-1].taken_at).total_seconds() >= gap - 1e-6:
                kept.append(frame)
        self._frames = kept
        self._clock = clock
        self._lock = threading.Lock()
        self._subscribers: list[Callable[[Frame], None]] = []
        self._delivered = 0  # how many frames the subscribers have been told about

    def _visible(self) -> list[Frame]:
        now = self._clock()
        return [f for f in self._frames if f.taken_at <= now]

    def latest(self, count: int, step_s: float) -> list[Frame]:
        return pick_spaced(self._visible(), count, step_s)

    def newest_age_s(self) -> float | None:
        visible = self._visible()
        if not visible:
            return None
        return (self._clock() - visible[-1].taken_at).total_seconds()

    def subscribe(self, callback: Callable[[Frame], None]) -> Callable[[], None]:
        with self._lock:
            self._subscribers.append(callback)

        def unsubscribe() -> None:
            with self._lock:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return unsubscribe

    def advance(self) -> int:
        """Tell the subscribers about each frame that became visible since the last call, oldest
        first. Returns how many frames that was."""
        visible = self._visible()
        with self._lock:
            fresh = visible[self._delivered :]
            self._delivered = len(visible)
            subscribers = list(self._subscribers)
        for frame in fresh:
            for callback in subscribers:
                callback(frame)
        return len(fresh)


class FileStream:
    def __init__(
        self,
        frames: Sequence[Frame],
        clock: Callable[[], datetime],
        *,
        simulate_live: bool,
        started_at: datetime | None,
    ):
        self._frames = sorted(frames, key=lambda f: f.taken_at)
        self._clock = clock
        self._simulate_live = simulate_live
        self._started_at = started_at
        self.closed = False

    def _visible(self) -> list[Frame]:
        now = self._clock()
        return [f for f in self._frames if f.taken_at <= now]

    def live_check(self) -> LiveCheck:
        if not self._simulate_live:
            return LiveCheck(live=False, status="replay", reason="a file source is not live")
        if not self._frames:
            return LiveCheck(live=False, status="ended", reason="no frames")
        now = self._clock()
        first, last = self._frames[0].taken_at, self._frames[-1].taken_at
        if now < first:
            return LiveCheck(live=False, status="upcoming", reason="before the first frame")
        visible = self._visible()
        age = (now - visible[-1].taken_at).total_seconds()
        started = self._started_at or first
        if now > last + timedelta(seconds=60):
            return LiveCheck(live=False, status="ended", started_at=started, reason="out of frames")
        return LiveCheck(
            live=True,
            status="live",
            started_at=started,
            position_s=(now - first).total_seconds(),
            newest_frame_age_s=age,
        )

    def frames(self, count: int, step_s: float) -> list[Frame]:
        visible = self._visible()
        if not visible:
            raise StreamError("no frame is visible yet")
        if self._clock() > self._frames[-1].taken_at + timedelta(seconds=60):
            raise StreamEnded("the recording has no more frames")
        picked = [visible[-1]]
        for frame in reversed(visible[:-1]):
            if len(picked) >= count:
                break
            if (picked[-1].taken_at - frame.taken_at).total_seconds() >= step_s - 0.5:
                picked.append(frame)
        picked.reverse()
        return picked

    def open_feed(self, fps: float = 1.0) -> FileFeed:
        """A feed over the recording on the simulated clock, with no look-ahead."""
        return FileFeed(self._frames, self._clock, fps)

    def audio(self, seconds: float) -> AudioClip | None:
        return None

    def close(self) -> None:
        self.closed = True


class FileFrameSource:
    """For tests and replays only. ``frames`` is a list of ``Frame`` or a directory path."""

    def __init__(
        self,
        frames: Sequence[Frame] | str | Path,
        clock: Callable[[], datetime],
        *,
        kind: str = "youtube",
        simulate_live: bool = False,
        started_at: datetime | None = None,
    ):
        self.kind = kind
        self._frames = load_frames(frames) if isinstance(frames, str | Path) else list(frames)
        self._clock = clock
        self._simulate_live = simulate_live
        self._started_at = started_at
        self.opened: list[StreamRef] = []

    @property
    def frames(self) -> list[Frame]:
        return list(self._frames)

    def open(self, ref: StreamRef) -> LiveStream:
        self.opened.append(ref)
        return FileStream(
            self._frames,
            self._clock,
            simulate_live=self._simulate_live,
            started_at=self._started_at,
        )
