"""``YtDlpFrameSource``: read a YouTube or X live stream with ``yt-dlp`` and ``ffmpeg``.

Install the extra: ``pip install django-launch-liftoff[ytdlp]`` (and put ``ffmpeg`` on the PATH).

- Lazy. Importing this module starts nothing. ``open`` makes no call. The first call that needs
  the stream runs ``yt-dlp -J`` through ``runner``.
- No cookie, proxy, login, header or user-agent option exists here, and none may be added
  (plan 8.4). A refusal from the site (HTTP 403 or 429, a sign-in or bot check, a captcha)
  becomes ``StreamRefused`` with the site and the reason, and the caller stops reading that site.
- ``runner(args, timeout)`` runs a short command and returns an object with ``returncode``,
  ``stdout`` and ``stderr``. ``popen(args, **kw)`` starts a long ``ffmpeg`` process. Tests inject
  fakes for both, so no process starts in a test.

Audio comes from a background ``ffmpeg`` that writes 16 kHz mono PCM into a rolling buffer;
``audio`` reads it.

The modes engine reads frames through ``open_feed(fps)``: its own ``ffmpeg`` at ``fps`` frames a
second, a ``FrameFeed`` that it fills. A frame of a feed gets its picture time, counted in
frames from a run time by the rule that the audio uses (``RunTime``).

The ``ffmpeg`` of each feed and of the audio is watched (``sources/reader.py``, Tasks#1956): an end
or a stall is logged, the process is opened again when it ended, and ``audio()`` and the feeds say
what their reader is doing. The ``frames`` path is not watched.
"""

from __future__ import annotations

import io
import json
import logging
import math
import re
import subprocess
import threading
import time
import wave
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from launch_liftoff.engine.feeds import ENDED, STALLED, FrameFeed
from launch_liftoff.errors import NotLive, StreamEnded, StreamError, StreamRefused
from launch_liftoff.sources.reader import Child, Reader, StderrTail, scrub
from launch_liftoff.sources.runtime import RunTime
from launch_liftoff.types import AudioClip, Frame, LiveCheck, LiveStream, StreamRef

logger = logging.getLogger(__name__)

AUDIO_RATE = 16000
AUDIO_BUFFER_S = 150
# The three limits below are the time rule of the audio and of the frames of a feed (``RunTime``).
# The most that the time of a run may fall behind the wall clock before a new run starts.
RUN_MAX_LAG_S = 15.0
# How long the lag must stay over the limit without shrinking before the stream counts as skipped
# (the live edge moved on) and not as a catch-up that is still under way.
RUN_SETTLE_S = 10.0
# A run hands out no clip until its time guess has stayed put this long: the audio of a start-up
# burst (15 s in under 2 s) moves the guess with each lump, and a time frozen in the middle of it
# would be up to the length of the burst too late for the rest of the watch. A frame is handed out
# at once, but its run freezes after the same time.
RUN_FIRST_SETTLE_S = 2.0
# The old names, from when only the audio used them. The audio takes the lag limit as a bound on
# the creep of its troughs (``_SkipWatch``): a new run starts when they are this much over the
# first of the run.
AUDIO_MAX_LAG_S = RUN_MAX_LAG_S
AUDIO_SETTLE_S = RUN_SETTLE_S
AUDIO_FIRST_SETTLE_S = RUN_FIRST_SETTLE_S
# A frozen line that is above the least guess moves down this share of each frame (``RunTime``):
# the step between two frames is then 0.95 / fps, which the look's slack of 0.1 s covers at 1 fps.
FRAME_SLEW = 0.05
# A clip reaches back this far before the end of the last one, whatever length was asked, so that
# audio that came in a burst (a catch-up after a stall) is not skipped. It is the overlap that the
# speech witness asks for (``OVERLAP_S``): a test holds the two together.
AUDIO_REACH_BACK_S = 10.0
# The skip rule of the audio (``_SkipWatch``, Tasks#1949). The audio comes in groups with the
# rhythm of the stream segments, so its lag has a saw-tooth of one segment and the least lag of a
# window (the trough) is the lag of the stream. A skip lifts the troughs, and a catch-up lowers
# them again. The window is a little longer than a segment.
AUDIO_TROUGH_WINDOW_S = RUN_SETTLE_S
# The older troughs that the recent ones are compared with: the span before the window.
AUDIO_BASE_SPAN_S = 30.0
# A trough this much over the older ones is a rise: a skip, or a catch-up that is under way. The
# jitter of the groups alone moves a trough by about 0.8 s, and a segment that comes late lifts it
# for a moment, so a skip under this is accepted (see ``_SkipWatch``).
AUDIO_SKIP_MIN_S = 3.0
# A further rise of the trough by this much, while a rise is being watched, is a second stall:
# the wait for the catch-up starts again.
AUDIO_SKIP_RISE_S = 1.5
# The group of audio that carries a rise falls by a segment while it arrives: that is no
# catch-up. A fall counts only this long after the rise began.
AUDIO_GROUP_S = 3.0
# A fall of the trough by this much shows that a catch-up is under way. More than the jitter of
# the groups (about 0.8 s), which moves the troughs up and down. A catch-up has to gain this much
# in ``RUN_SETTLE_S``: about 1.1 times real time.
AUDIO_FALL_S = 1.0
# A rise that has not fallen holds the clips back this long at the most (counted from its first
# rise): then a new run starts, whatever the troughs do (a stream that rises each 12 s).
AUDIO_SUSPECT_MAX_S = 30.0

YTDLP_TIMEOUT_S = 60.0
# ``close`` gives each ffmpeg this long (all of them together) to end after ``terminate``, and
# each reader thread (all together) this long to see the end of its pipe. A process that is still
# alive then is killed and waited for.
CLOSE_WAIT_S = 1.0
_TICK = timedelta(microseconds=1)

_REFUSAL_MARKERS = (
    "http error 403",
    "http error 429",
    "403: forbidden",
    "429: too many requests",
    "too many requests",
    "sign in to confirm",
    "confirm you're not a bot",
    "confirm you’re not a bot",
    "not a bot",
    "captcha",
    "sign in",
    "log in",
    "login required",
    "forbidden",
)
_UPCOMING_MARKERS = (
    "is upcoming",
    "is_upcoming",
    "will begin in",
    "premieres in",
    "live event will begin",
)
_ENDED_MARKERS = ("was live", "post_live", "live event has ended", "recording is not available")


def run_command(args: Sequence[str], timeout: float) -> Any:
    """The default runner: ``subprocess.run`` with captured output and a timeout."""
    return subprocess.run(  # noqa: S603
        list(args), capture_output=True, text=True, timeout=timeout, check=False
    )


# What the server said, in the forms of ffmpeg ("Server returned 403 Forbidden (access denied)",
# "Server returned 4XX Client Error, but not one of 40{0,1,3,4}") and of yt-dlp ("HTTP Error 429").
_HTTP_4XX = re.compile(r"(?:server returned|http error)[: ]*(4\d\d|4xx)")


def _http_refusal(lowered: str) -> str | None:
    """The code of an HTTP 4xx in ``lowered`` that is a refusal: every 4xx but 404 (a live segment
    can be gone for a moment) and 408 (a time-out). ``4xx`` is ffmpeg's line for a 4xx it has no
    name for: in ffmpeg 7.1 a 408, a 410 and a 429-like code all come as that one line, which
    cannot be told apart, so it stays a refusal. Only text that names 408 (yt-dlp's ``HTTP Error
    408``) is retried."""
    for code in _HTTP_4XX.findall(lowered):
        if code not in ("404", "408"):
            return f"http {code}"
    return None


# The most of a refusal line that is kept. The breaker keeps 500 characters of a reason too.
REFUSAL_LINE_MAX = 500
# ``scrub`` keeps the tail of a line. A refusal keeps the head (it names the check), so ``scrub``
# gets room for the whole line and the head is cut after.
_SCRUB_WHOLE_LINE = 10_000


def _refusal_line(text: str, shows: Callable[[str], bool]) -> str:
    """The first line of ``text`` that ``shows`` the refusal (the first line that has text, when
    none does), scrubbed to one line (no address, no video id) and cut to ``REFUSAL_LINE_MAX``.
    The full line shows which check the site made (Tasks#2167): ``sign in to confirm`` alone does
    not."""
    lines = [line for line in text.splitlines() if line.strip()]
    line = next((x for x in lines if shows(x.lower())), lines[0] if lines else "")
    return scrub(line, limit=_SCRUB_WHOLE_LINE)[:REFUSAL_LINE_MAX]


def classify_error(stderr: str, site: str) -> Exception:
    """Map yt-dlp or ffmpeg error text to an error. A refusal is never retried by the module.

    A refusal keeps the whole line of the text that shows it, as ``reason`` and in its message,
    so the detection row, the breaker and the notice name the check that the site made."""
    text = (stderr or "").strip()
    lowered = text.lower()
    code = _http_refusal(lowered)
    if code is not None:
        reason = _refusal_line(text, lambda line: _HTTP_4XX.search(line) is not None)
        return StreamRefused(f"{site} refused the stream: {reason}", site=site, reason=reason)
    for marker in _REFUSAL_MARKERS:
        if marker in lowered:
            reason = _refusal_line(text, lambda line, marker=marker: marker in line)
            return StreamRefused(f"{site} refused the stream: {reason}", site=site, reason=reason)
    return StreamError(text[-300:] or "the stream tool failed")


def _status_from_text(stderr: str) -> str | None:
    lowered = (stderr or "").lower()
    if any(m in lowered for m in _UPCOMING_MARKERS):
        return "upcoming"
    if any(m in lowered for m in _ENDED_MARKERS):
        return "ended"
    return None


def live_check_from_info(info: dict[str, Any]) -> LiveCheck:
    """Read the ``yt-dlp -J`` fields: ``live_status``, ``is_live`` and the start time."""
    stamp = info.get("release_timestamp") or info.get("timestamp")
    started = datetime.fromtimestamp(float(stamp), UTC) if stamp else None
    status = info.get("live_status")
    if status == "is_live" or (status is None and info.get("is_live") is True):
        return LiveCheck(live=True, status="live", started_at=started)
    if status == "is_upcoming":
        return LiveCheck(live=False, status="upcoming", started_at=started, reason="is upcoming")
    if status in ("was_live", "post_live"):
        return LiveCheck(live=False, status="ended", started_at=started, reason=str(status))
    return LiveCheck(
        live=False, status="replay", started_at=started, reason=f"live_status={status}"
    )


def media_url(info: dict[str, Any]) -> str:
    """The URL for ffmpeg: the top-level one, else the tallest video format up to 720 p."""
    if info.get("url"):
        return str(info["url"])
    formats = [f for f in info.get("formats") or [] if f.get("url") and f.get("vcodec") != "none"]
    if not formats:
        raise StreamError("yt-dlp gave no stream URL")
    small = [f for f in formats if (f.get("height") or 0) <= 720] or formats
    return str(max(small, key=lambda f: f.get("height") or 0)["url"])


def _run_time(units_per_s: float, slew: float = 0.0, max_lag_s: float = RUN_MAX_LAG_S) -> RunTime:
    """The time rule of this module for a stream of ``units_per_s`` units a second."""
    return RunTime(
        units_per_s,
        max_lag_s=max_lag_s,
        settle_s=RUN_SETTLE_S,
        first_settle_s=RUN_FIRST_SETTLE_S,
        slew=slew,
    )


class _JpegCutter:
    """Cut a byte stream into JPEG images (SOI ``FFD8`` to EOI ``FFD9``). Each frame is stamped
    with ``stamp()`` (called once for each frame, in order) and handed to ``on_frame``."""

    def __init__(self, stamp: Callable[[], datetime], on_frame: Callable[[Frame], None]):
        self._stamp = stamp
        self._on_frame = on_frame
        self._pending = b""

    def reset(self) -> None:
        """Drop a half frame: the process it came from has ended."""
        self._pending = b""

    def feed(self, chunk: bytes) -> None:
        self._pending += chunk
        while True:
            start = self._pending.find(b"\xff\xd8")
            if start == -1:
                # keep a trailing 0xFF: the next chunk may start with 0xD8 (a split SOI)
                self._pending = b"\xff" if self._pending.endswith(b"\xff") else b""
                return
            end = self._pending.find(b"\xff\xd9", start + 2)
            if end == -1:
                self._pending = self._pending[start:]
                return
            jpeg = self._pending[start : end + 2]
            self._pending = self._pending[end + 2 :]
            self._on_frame(Frame(jpeg=jpeg, taken_at=self._stamp()))


class _SkipWatch:
    """Sees a skip of the audio from the troughs of its lag (Tasks#1949).

    The guess of an ``observe`` is the wall time minus the audio fed so far: how long the newest
    sample was on air, at the latest. Audio comes in groups with the rhythm of the stream
    segments, so the guess rises by a segment during a group's wait and falls back when the group
    arrives. Its least value over a window (the trough) is steady, to within the jitter of the
    groups. A skip makes the audio that follows later than the sample clock says, for good: each
    trough is higher by the size of the skip. A stall that holds the audio back and then lets it
    catch up lifts the troughs as well, but they fall again. So the watch compares the troughs of
    the last ``AUDIO_TROUGH_WINDOW_S`` with the older ones. A rise of ``AUDIO_SKIP_MIN_S`` that
    has not fallen by ``AUDIO_FALL_S`` for ``RUN_SETTLE_S`` is a skip. A further rise (a second
    stall inside a catch-up) starts that wait again: the catch-up is then judged from the new top.
    The settle wait and the window are the same number (10 s) on purpose: a window that has
    passed since the rise holds only troughs of the new level.

    While a rise is watched and has not fallen yet, the audio may be a skip, and a clip would be
    stamped on the old time line: ``suspect`` says so, and the buffer gives no clip. Rises that
    keep coming (a stream at 0.8 times real time, or a small skip each 15 s) restart the wait
    each time, so the decision is also forced when the time spent in the suspect state adds up to
    ``AUDIO_SUSPECT_MAX_S``: a new run starts, which is a forward jump like a skip. The total
    grows only while the state is suspect, and is cleared at a new run and when the troughs are
    back within ``AUDIO_SKIP_MIN_S`` of the older ones. A fall and a rise again does not start
    the count again (Tasks#1975: a trough that falls and rises in step with the listens held the
    clips back for ever), and a long catch-up with a second stall in it is left alone (the time
    since its first rise is no bound). The audio is without a clip for about ``AUDIO_SUSPECT_MAX_S``
    divided by the share of time that it is suspect, at the most.
    ``observe`` logs one INFO line when the suspect state starts and one when it ends (its length
    and why: ``fell`` (a catch-up),
    ``settled`` (the troughs are back at the base), ``cap`` or ``new run``).

    A lag that creeps up without a rise (a reader that is a little slow) shows as the trough
    over the first trough of the run: more than ``AUDIO_MAX_LAG_S`` of it starts a new run, so a
    slow reader's times are never more than that behind. The creep of a real stream (0.8 s a
    minute) reaches it after about 19 minutes.

    A new run that this watch forces (the lag bound above, or ``AUDIO_SUSPECT_MAX_S``) moves the
    time line forward like a real skip, though the audio had no gap. A stream that runs slow for
    good starts one about each 5 minutes (15 s of lag at 0.05 s a second) and moves the line by
    about 15 s. The speech witness sees a clip that starts 15 s after the end of the last one and
    logs "speech lost N s" for it: a false loss, as no audio was dropped. Nothing tells the
    witness that a run was forced. To do so, ``AudioClip`` would need a reason (for example
    ``run_reason``: ``None``, ``"lag"``, ``"cap"`` or ``"skip"``, set by ``_PcmBuffer._new_run``
    and passed on by ``tail`` and ``audio``), and ``SpeechWitness._note_good_listen`` would log
    "time line moved N s (forced run)" when it is set.

    Known limits. A skip that lifts the troughs by less than ``AUDIO_SKIP_MIN_S`` (3 s) is no more
    than a late segment and goes unseen. A catch-up slower than 1.1 times real time falls by
    less than ``AUDIO_FALL_S`` in ``RUN_SETTLE_S`` and counts as a skip. The watch is blind for the
    first ``AUDIO_TROUGH_WINDOW_S`` of a run and of a stream after ``reopen``: it has nothing
    older to compare with, so a skip there is seen when the window has passed (late, not never,
    because the troughs from before the skip stay in the base for 30 s). A skip of 3 to 10 s
    leaves the troughs from before it in the window for about (10 - skip) s: a clip given in
    that time holds audio after the skip on the old line, early by at most the skip, and not more
    than about 10 s of audio. A stream whose segments are longer than the window shows a
    saw-tooth in the troughs and may be held back for a window.
    """

    def __init__(self, bytes_per_s: int) -> None:
        self._rate = bytes_per_s
        self._seen: list[tuple[float, float, int]] = []  # (wall s, guess s, position)
        self._base = 0.0  # the least older trough, as a guess
        self._origin: float | None = None  # the first base of the run
        self._jump = 0  # the position at which the audio after the rise starts
        self._floor: float | None = None  # the least trough since the rise began
        self._since = 0.0  # when the troughs last fell, or rose
        self._began = 0.0  # when the rise began, or rose again
        self._suspect_total = 0.0  # seconds spent suspect since the troughs left the base
        self._fell = False
        self._suspect_began: float | None = None  # when the suspect state started (a log line)
        self._now = 0.0  # the stream time of the newest ``observe``
        self._due_why = "new run"  # why ``_step`` asked for a new run

    def reset(self) -> None:
        if self._suspect_began is not None:  # a new run (or a re-open) ends the suspect state
            self._end_suspect(self._now, "new run")
        self._suspect_total = 0.0
        self._seen.clear()
        self._floor = None
        self._fell = False
        self._jump = 0
        self._origin = None

    @property
    def suspect(self) -> bool:
        """A rise of the troughs is watched and has not fallen yet."""
        return self._floor is not None and not self._fell

    @property
    def jump(self) -> int:
        """The position of the first sample after the last trough that was not lifted: the audio
        from there on follows the skip. 0 when there is none."""
        return self._jump

    def observe(self, now: datetime, position: int) -> bool:
        """Take the position after the newest sample. True when a new run is due."""
        t = self._now = now.timestamp()
        was = self.suspect
        due = self._step(t, position)
        if self.suspect and not was:
            logger.info(
                "audio time suspect: the lag rose %.1f s over the older troughs; no clip until it "
                "settles (at most %.0f s)",
                (self._floor or 0.0) - self._base,
                AUDIO_SUSPECT_MAX_S,
            )
            self._suspect_began = t
        if self._suspect_began is not None and (due or not self.suspect):
            self._end_suspect(
                t, self._due_why if due else "fell" if self._floor is not None else "settled"
            )
        if self._floor is None:  # the troughs are back at the base: a new episode
            self._suspect_total = 0.0
        return due

    def _end_suspect(self, t: float, why: str) -> None:
        length = t - (self._suspect_began or t)
        logger.info("audio time suspect ended after %.0f s: %s", length, why)
        self._suspect_total += length
        self._suspect_began = None

    def _step(self, t: float, position: int) -> bool:
        self._due_why = "new run"
        self._seen.append((t, t - position / self._rate, position))
        cut, first = self._split(t)
        if self._floor is None and cut == 0:  # nothing older than the window to compare with
            return False
        top = min(g for _, g, _ in self._seen[cut:])
        if self._floor is None:
            self._base = min(g for _, g, _ in self._seen[first:cut])
            if self._origin is None:
                self._origin = self._base
        if top - self._base < AUDIO_SKIP_MIN_S:
            self._floor, self._jump = None, 0
            del self._seen[:first]
            assert self._origin is not None
            return top - self._origin > AUDIO_MAX_LAG_S
        self._track(t, top, first, cut)
        del self._seen[:cut]
        if t - self._since >= RUN_SETTLE_S:
            return True
        self._due_why = "cap"
        # The total adds up over a whole episode: a long catch-up with several stalls whose suspect
        # time sums to the cap forces a new run. That is rare, and the wait is still bounded.
        began = t if self._suspect_began is None else self._suspect_began
        return self.suspect and self._suspect_total + t - began >= AUDIO_SUSPECT_MAX_S

    def _split(self, t: float) -> tuple[int, int]:
        """Where the window starts in ``_seen`` (the samples before it are older than it), and
        where the base starts (the samples before it are more than ``AUDIO_BASE_SPAN_S`` before
        the newest older one). Only a watch that is not in a rise needs the base."""
        seen = self._seen
        edge = t - AUDIO_TROUGH_WINDOW_S
        cut = 0
        while seen[cut][0] <= edge:  # the newest sample is in the window: this ends
            cut += 1
        first = cut
        if self._floor is None and cut:
            keep = seen[cut - 1][0] - AUDIO_BASE_SPAN_S
            first = 0
            while seen[first][0] < keep:
                first += 1
        return cut, first

    def _track(self, t: float, top: float, first: int, cut: int) -> None:
        """The state machine of a rise of the troughs."""
        if self._floor is None:  # a rise begins: note where the audio after it starts
            self._jump = self._last_low(first, cut)
            self._floor, self._since, self._began, self._fell = top, t, t, False
        elif top > self._floor + AUDIO_SKIP_RISE_S:  # a second stall: the wait starts again
            self._floor, self._since, self._began = top, t, t
            self._fell = False  # suspect again; the cap adds up the suspect time
        elif top < self._floor - AUDIO_FALL_S:
            # The group that carries the rise falls by a segment as it arrives: no catch-up yet.
            self._floor, self._since = top, t
            self._fell = self._fell or t - self._began >= AUDIO_GROUP_S

    def _last_low(self, first: int, cut: int) -> int:
        """The position after the newest older sample that is not lifted, or 0."""
        low = self._base + AUDIO_SKIP_MIN_S / 2
        for _, guess, position in reversed(self._seen[first:cut]):
            if guess < low:
                return position
        return 0


class _PcmBuffer:
    """The newest ``keep_s`` seconds of audio, with the time of each sample.

    ffmpeg reads the stream in lumps and has no ``-re``, so the instant a lump arrives says little
    about the time of its samples: the same audio would get a different time in each clip. The
    time of a sample here is counted in samples: the time of the first sample of the run plus its
    index over the rate. The rule itself (the guess, the freeze, the stall and the new run) is
    ``RunTime``, which the frames of a feed use as well; the text below says what it does here.

    A run starts with a guess: "the newest sample is from this instant" (each lump gives one: now
    minus the audio fed so far). Until the first clip is handed out the run keeps the least guess,
    so a burst of audio at the start settles, and ``tail`` gives no clip until the guess has stayed
    put for ``RUN_FIRST_SETTLE_S``. The first clip freezes the time of the run: after that, the
    time of a sample never changes in its run, and a new run never starts before the first sample
    that no clip has held, so the stream time does not go back.

    A stall makes the stream time fall behind the wall clock. A catch-up after the stall brings
    the lag down again, and nothing is lost; a skip (the live edge moved on) does not. ``RunTime``
    tells them apart by a lag limit for the frames (``RUN_MAX_LAG_S``). The audio does not use that
    limit: the lag of audio that comes in groups has a saw-tooth of one segment, so a limit under
    one segment finds nothing, and a limit over it finds no skip of 12 s or less, and also takes a
    second stall inside a catch-up for a skip (Tasks#1949). The buffer uses ``_SkipWatch``, which
    compares the troughs of the lag with the older ones: a rise of 3 s or more that does not fall
    for ``RUN_SETTLE_S`` is a skip, and a second stall in a catch-up restarts the wait. While a
    rise has not fallen, ``tail`` gives no clip (nothing is lost: the next clip reaches back), so
    that no clip is stamped on the old time line. A new run then starts at the first sample after
    the skip (or at the first that no clip has held, when that is later), with the time jump equal
    to the lag that is left. A clip never crosses the start of a run.

    What the watch does not tell. A skip that lifts the troughs by under ``AUDIO_SKIP_MIN_S`` is a
    late segment and goes unseen. A catch-up slower than about 1.1 times real time counts as a
    skip. The audio of a word that the skip cuts is cut: the word may be stored as two pieces. The
    sample clock drifts from the wall clock (100 ppm is 0.4 s in an hour) and no step shows it.
    Nothing here changes the time of a sample that a clip holds, so the line stays where the first
    clip froze it: it can be up to the jitter of the first groups (a few seconds on a live
    stream) later than the least guess, which the frames now correct (``FRAME_SLEW``).

    Whole samples only: an odd byte at the end of a chunk waits for the next chunk.
    """

    def __init__(self, keep_s: int = AUDIO_BUFFER_S, clock: Callable[[], datetime] | None = None):
        self._lock = threading.Lock()
        self._data = bytearray()
        self._keep = keep_s * AUDIO_RATE * 2
        self._clock = clock or (lambda: datetime.now(UTC))
        self._carry = b""  # the first byte of a sample that is not whole yet
        self._first = 0  # bytes fed before the first byte of ``_data``
        self._fed = 0  # bytes fed in all (whole samples)
        # A unit is one byte. ``RunTime`` finds no skip here (no limit): ``_SkipWatch`` does.
        self._time = _run_time(AUDIO_RATE * 2, max_lag_s=math.inf)
        self._skip = _SkipWatch(AUDIO_RATE * 2)
        self._handed: int | None = None  # the byte index after the newest clip
        self._reopened = False  # a new ffmpeg has started and has given no chunk yet

    @property
    def runs(self) -> int:
        """How many runs have started."""
        return self._time.runs

    def feed(self, chunk: bytes) -> None:
        now = self._clock()
        with self._lock:
            chunk = self._carry + chunk
            whole = len(chunk) - len(chunk) % 2
            self._carry, chunk = chunk[whole:], chunk[:whole]
            if not chunk:
                return
            if self._reopened:
                self._reopened = False
                self._time.start_run(max(self._fed, self._first), self._fed, now)
                self._skip.reset()
            self._data += chunk
            self._fed += whole
            if len(self._data) > self._keep:
                drop = len(self._data) - self._keep
                del self._data[:drop]
                self._first += drop
            self._time.observe(self._fed, now)
            if self._skip.observe(now, self._fed):
                self._new_run(now)

    def reopen(self) -> None:
        """The ``ffmpeg`` ended and a new one starts: a new run begins at the first chunk it gives,
        not now (its first audio comes seconds after the open, and the run time only moves down,
        so a run started at the open would stamp every clip early). Until that chunk, ``tail``
        gives nothing. An odd byte of the old process is dropped. A clip never crosses the start
        of a run, so nothing of the old run is handed out as new."""
        with self._lock:
            self._carry = b""
            self._reopened = True

    def _new_run(self, now: datetime) -> None:
        """The audio skipped: a new run starts at the first sample after the skip (not at the
        sample that the skip was found at, which is a window and a settle time later), or at the
        first sample that no clip has held, when that is later."""
        start = max(self._skip.jump, self._time.start, self._first)
        if self._handed is not None:
            start = max(start, self._handed)
        self._time.start_run(start, self._fed, now)
        self._skip.reset()

    def tail(self, seconds: float) -> tuple[bytes, datetime | None]:
        """The newest ``seconds`` of the current run, and the time of its first sample.

        The clip starts earlier when that is needed to hold the audio since the newest clip, and
        ``AUDIO_REACH_BACK_S`` before it. Empty bytes and no time when the run holds no audio, or
        has not settled (``RUN_FIRST_SETTLE_S``).
        """
        size = int(seconds * AUDIO_RATE) * 2
        with self._lock:
            if (
                self._reopened
                or not size
                or self._time.time is None
                or self._fed == self._time.start
                or self._skip.suspect  # the audio may have skipped: wait to see
            ):
                return b"", None
            if not self._time.settled(self._clock()):
                return b"", None  # the guess is still moving: wait for it to settle
            begin = self._fed - size
            if self._handed is not None:  # reach back to the audio that no clip has held
                begin = min(begin, self._handed - int(AUDIO_REACH_BACK_S * AUDIO_RATE) * 2)
            begin = max(begin, self._time.start, self._first)
            self._time.freeze()
            self._handed = self._fed
            return bytes(self._data[begin - self._first :]), self._time.time_at(begin)


class _FrameStamper:
    """The time of each frame of one feed: the picture time, counted in frames from a run time.

    Live video reaches ffmpeg one segment at a time, so the frames of a segment leave the pipe
    within milliseconds of each other. The time of frame ``n`` of a run is the run time plus
    ``n`` over the rate (``RunTime``, the rule of the audio), so the frames of one group are
    ``1/fps`` apart.

    A frame goes to the readers at once, and its time never changes. So the frames before the
    run time has settled are stamped with the least guess so far (the guess moves down when a
    group of frames arrives faster than real time). Such a frame is never earlier than its
    settled time and never later than the moment it left the pipe, minus one frame: the frames
    of one burst (the start of a feed, or of a new run) get nearly one time, and the error is
    at most the length of the burst: up to 12.7 s at 5 fps (11.7 s at 1 fps) for the first 71
    (13) frames of a feed, all within about 1.5 s of wall time. A feed that is opened again in
    the middle of a watch has that start-up too: a liftoff in the first group after the re-open
    can be mis-timed by up to that much, and a look sees one or two frames during the burst.
    A new run can also start in the middle of a group (a skip ends at some frame): the rest of
    that group is stamped like a burst, at most one group (about 5 s) late and almost at one time.

    After the guess has stayed put ``RUN_FIRST_SETTLE_S`` the run time freezes and every later
    frame is exactly ``1/fps`` after the one before, except that a frozen line that is above the
    least guess seen in the run (the run froze late in the saw-tooth of the lag, and a catch-up
    group showed it) is a debt that every frame pays: each frame is ``(1 - FRAME_SLEW) / fps``
    after the one before until the line is at the least guess. The first catch-up group of a run
    is still stamped late by the size of that drop: about 5 s measured, and in principle up to the
    new-run limit (``RUN_MAX_LAG_S``, 15 s), beyond which a new run starts. The debt of 4.2 s is
    paid in 84 s of frames, and later teeth start right.

    The times of a feed rise by at least one microsecond from frame to frame, also when the
    clock goes back. One reader thread calls it: it takes no lock.
    """

    def __init__(self, fps: float, clock: Callable[[], datetime]) -> None:
        self._clock = clock
        self._time = _run_time(fps, FRAME_SLEW)
        self._count = 0  # frames stamped so far
        self._last: datetime | None = None
        self._reopened = False

    def new_run(self) -> None:
        """The ``ffmpeg`` of the feed ended and a new one starts: the next frame begins a new run
        of the time line (``RunTime.start_run``), whose time is guessed again. The first group
        after the open is stamped like the start of a feed (see above), and the times still rise."""
        self._reopened = True

    def __call__(self) -> datetime:
        now = self._clock()
        index = self._count
        self._count += 1
        if self._reopened:
            self._reopened = False
            self._time.start_run(index, index, now)
        if self._time.observe(self._count, now):  # the stream skipped: a new run at this frame
            self._time.start_run(index, self._count, now)
        if self._time.settled(now):
            self._time.freeze()
        stamp = self._time.time_at(index)
        if self._last is not None and stamp <= self._last:
            stamp = self._last + _TICK
        self._last = stamp
        return stamp


def _now() -> float:
    """The clock of ``close``; a test replaces it."""
    return time.monotonic()


def _try(call: Callable[[], Any]) -> None:
    try:
        call()
    except Exception:  # noqa: BLE001, S110
        pass


def _wait_all(procs: Sequence[Any], deadline: float) -> list[Any]:
    """Wait for each process until ``deadline`` (a ``_now`` value) and return those still alive."""
    alive = []
    for proc in procs:
        try:
            proc.wait(timeout=max(0.0, deadline - _now()))
        except subprocess.TimeoutExpired:
            alive.append(proc)
        except Exception:  # noqa: BLE001, S110
            pass
    return alive


class YtDlpStream:
    def __init__(
        self,
        ref: StreamRef,
        *,
        ytdlp: str,
        ffmpeg: str,
        runner: Callable[[Sequence[str], float], Any],
        popen: Callable[..., Any] | None,
        clock: Callable[[], datetime],
        sleep: Callable[[float], None],
        timeout: float,
        supervise: bool = True,
    ):
        self.ref = ref
        self._ytdlp, self._ffmpeg = ytdlp, ffmpeg
        self._runner, self._popen = runner, popen
        self._clock, self._sleep = clock, sleep
        self._timeout = timeout
        self._supervise = supervise
        self._url: str | None = None
        self._url_lock = threading.Lock()  # only ever held for a read or a write of ``_url``
        self._resolve_lock = threading.Lock()  # one ``yt-dlp`` call for an address at a time
        self._reg_lock = threading.Lock()  # the lists of processes and threads below
        self._readers: dict[str, Reader] = {}
        self._pcm = _PcmBuffer(clock=clock)
        self._procs: dict[str, Any] = {}
        self._stderr: dict[str, StderrTail] = {}
        self._feeds: dict[float, FrameFeed] = {}
        self._threads: list[threading.Thread] = []

    @property
    def site(self) -> str:
        return self.ref.kind

    # --- yt-dlp ---------------------------------------------------------------------------

    def _info(self) -> dict[str, Any]:
        args = [self._ytdlp, "-J", "--no-warnings", "--no-playlist", self.ref.url]
        result = self._runner(args, self._timeout)
        if result.returncode != 0:
            status = _status_from_text(result.stderr)
            refusal = classify_error(result.stderr, self.site)
            if isinstance(refusal, StreamRefused):
                raise refusal
            if status == "upcoming":
                return {"live_status": "is_upcoming"}
            if status == "ended":
                return {"live_status": "was_live"}
            raise refusal
        try:
            info = json.loads(result.stdout)
        except (TypeError, ValueError) as exc:
            raise StreamError("yt-dlp did not return JSON") from exc
        if not isinstance(info, dict):
            raise StreamError("yt-dlp did not return an object")
        return info

    def live_check(self) -> LiveCheck:
        info = self._info()
        check = live_check_from_info(info)
        with self._url_lock:
            if check.live and self._url is None:
                self._url = media_url(info)
        return check

    # --- the media address ------------------------------------------------------------------

    def _media_url(self) -> str:
        """The media address: one ``yt-dlp`` call, the first time that anyone asks."""
        return self._resolve(None)

    def _new_media_url(self, failed: str) -> str:
        """A new address after ``failed`` did not work: one new ``yt-dlp`` call, which also
        serves a second reader that asks while it runs."""
        return self._resolve(failed)

    def _resolve(self, failed: str | None) -> str:
        """The address, asked for again only when it is still ``failed``. The ``yt-dlp`` call (up
        to 60 s) runs under ``_resolve_lock`` and outside ``_url_lock``, so ``live_check`` and the
        other readers are never held up by it; a reader that waits on ``_resolve_lock`` finds the
        new address when its turn comes and makes no second call."""
        with self._resolve_lock:
            with self._url_lock:
                current = self._url
            if current is not None and current != failed:
                return current
            url = media_url(self._info())
            with self._url_lock:
                self._url = url
            return url

    # --- ffmpeg ---------------------------------------------------------------------------

    def _spawn(
        self,
        name: str,
        url: str,
        args: list[str],
        sink: Callable[[bytes], None],
        on_end: Callable[[], None] | None = None,
    ) -> Child:
        """Start one ``ffmpeg`` on ``url`` and register its process and threads under ``name``."""
        popen = self._popen or subprocess.Popen
        proc = popen(  # noqa: S603
            [self._ffmpeg, "-hide_banner", "-loglevel", "error", "-i", url, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        child = Child(proc, sink, on_end)
        with self._reg_lock:
            self._procs[name] = proc
            if child.tail is not None:
                self._stderr[name] = child.tail
            self._threads.append(child.thread)
        return child

    def _unregister(self, name: str, child: Child) -> None:
        """Take an ended child out of the lists, so that ``close`` does not wait for it."""
        with self._reg_lock:
            if self._procs.get(name) is child.proc:
                del self._procs[name]
                self._stderr.pop(name, None)
            if child.thread in self._threads:
                self._threads.remove(child.thread)

    def _start(
        self,
        name: str,
        args: list[str],
        sink: Callable[[bytes], None],
    ) -> None:
        """The process of the ``frames`` reader: not watched."""
        if name in self._procs:
            return
        self._spawn(name, self._media_url(), args, sink)

    def _reader(
        self,
        name: str,
        label: str,
        args: list[str],
        sink: Callable[[bytes], None],
        *,
        on_new_run: Callable[[], None],
        feed: FrameFeed | None = None,
    ) -> Reader:
        """Build a watched ``ffmpeg`` (``Reader``) that writes into ``sink``. It is not started:
        ``sink`` calls ``reader.note_unit``, so the caller names the reader first, then ``_begin``.
        """
        reader = Reader(
            label,
            launch=lambda url: self._spawn(name, url, args, sink, reader.wake),
            retire=lambda child: self._unregister(name, child),
            address=self._media_url,
            new_address=self._new_media_url,
            refused=lambda text: isinstance(classify_error(text, self.site), StreamRefused),
            clock=self._clock,
            on_new_run=on_new_run,
            on_health=feed.set_health if feed is not None else None,
            on_give_up=feed.finish if feed is not None else None,
            supervise=self._supervise,
        )
        return reader

    def _begin(self, name: str, reader: Reader) -> None:
        """Start the process of ``reader`` (the first data may come at once) and keep it."""
        reader.start()
        self._readers[name] = reader

    def open_feed(self, fps: float = 1.0) -> FrameFeed:
        """Start one ``ffmpeg`` that writes ``fps`` frames a second and return the feed it fills.

        Each frame gets its picture time (``_FrameStamper``), not the time it leaves the pipe. The
        feed keeps the newest ``BUFFER_S`` seconds. A second call with the same ``fps`` returns
        the same feed; a different ``fps`` starts its own process.
        """
        if fps <= 0:
            raise StreamError("a frame feed needs a rate above zero")
        feed = self._feeds.get(fps)
        if feed is None:
            feed = FrameFeed(self._clock)
            stamper = _FrameStamper(fps, self._clock)

            def on_frame(frame: Frame) -> None:
                reader.note_unit()
                feed.push(frame)

            cutter = _JpegCutter(stamper, on_frame)

            def new_run() -> None:
                cutter.reset()
                stamper.new_run()

            args = [
                "-an",
                "-vf",
                f"fps={fps:g},scale=640:-2",
                "-f",
                "image2pipe",
                "-c:v",
                "mjpeg",
                "-q:v",
                "5",
                "-",
            ]
            reader = self._reader(
                f"feed-{fps:g}",
                f"feed {fps:g} fps",
                args,
                cutter.feed,
                on_new_run=new_run,
                feed=feed,
            )
            self._begin(f"feed-{fps:g}", reader)
            self._feeds[fps] = feed
        return feed

    def _start_audio(self) -> None:
        if "audio" in self._procs or "audio" in self._readers:
            return
        args = ["-vn", "-ac", "1", "-ar", str(AUDIO_RATE), "-f", "s16le", "-"]

        def sink(chunk: bytes) -> None:
            reader.note_unit()
            self._pcm.feed(chunk)

        reader = self._reader("audio", "audio", args, sink, on_new_run=self._pcm.reopen)
        self._begin("audio", reader)

    def audio(self, seconds: float) -> AudioClip | None:
        self._start_audio()
        reader = self._readers.get("audio")
        if reader is not None:
            health = reader.health()
            if health.state == ENDED:
                raise StreamEnded(f"the audio ended: {health.reason}")
            if health.state == STALLED:
                return None  # the clip that the buffer holds is old: never give it out as new
        pcm, started_at = self._pcm.tail(seconds)
        if not pcm:
            return None
        out = io.BytesIO()
        with wave.open(out, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(AUDIO_RATE)
            wav.writeframes(pcm)
        duration = len(pcm) / (AUDIO_RATE * 2)
        return AudioClip(
            data=out.getvalue(),
            started_at=started_at,
            duration_s=duration,
            sample_rate=AUDIO_RATE,
            encoding="wav",
        )

    def close(self) -> None:
        """Stop every ``ffmpeg``, end every feed (no subscriber runs again) and leave no process
        and no thread behind.

        Every process gets ``terminate`` and then ``CLOSE_WAIT_S`` (all together) to end. Each
        one that is still alive is killed and waited for (``CLOSE_WAIT_S`` for all of them), so
        none stays as a zombie. A reader thread ends when its pipe closes, which is when the
        process is gone: the threads get ``CLOSE_WAIT_S`` in all. The worst case is three times
        ``CLOSE_WAIT_S``; with processes that end at once it is a few milliseconds.
        """
        readers = list(self._readers.values())
        for reader in readers:
            reader.halt()  # first: no process is opened again while the rest closes
        for feed in self._feeds.values():
            feed.finish()
        with self._reg_lock:
            procs = list(self._procs.values())
            threads = [*self._threads, *(t.thread for t in self._stderr.values())]
        for proc in procs:
            _try(proc.terminate)
        alive = _wait_all(procs, _now() + CLOSE_WAIT_S)
        for proc in alive:
            _try(proc.kill)
        _wait_all(alive, _now() + CLOSE_WAIT_S)
        deadline = _now() + CLOSE_WAIT_S
        for thread in [*threads, *(r.thread for r in readers if r.thread is not None)]:
            thread.join(timeout=max(0.0, deadline - _now()))
        with self._reg_lock:
            self._procs.clear()
            self._stderr.clear()
            self._threads.clear()
        self._readers.clear()
        self._feeds.clear()


class YtDlpFrameSource:
    """A ``FrameSource`` for one site. Build one for ``youtube`` and one for ``x``."""

    def __init__(
        self,
        kind: str = "youtube",
        *,
        ytdlp: str = "yt-dlp",
        ffmpeg: str = "ffmpeg",
        runner: Callable[[Sequence[str], float], Any] | None = None,
        popen: Callable[..., Any] | None = None,
        clock: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = YTDLP_TIMEOUT_S,
        supervise: bool = True,
    ):
        self.kind = kind
        self._kw: dict[str, Any] = {
            "ytdlp": ytdlp,
            "ffmpeg": ffmpeg,
            "runner": runner or run_command,
            "popen": popen,
            "clock": clock or (lambda: datetime.now(UTC)),
            "sleep": sleep,
            "timeout": timeout,
            "supervise": supervise,
        }

    def open(self, ref: StreamRef) -> LiveStream:
        if ref.kind != self.kind:
            raise NotLive(f"this source reads {self.kind}, not {ref.kind}")
        return YtDlpStream(ref, **self._kw)
