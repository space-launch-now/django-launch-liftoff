"""``Reader``: one long ``ffmpeg`` of a stream, watched until it ends (Tasks#1956).

A live run showed the gap this closes: all three ``ffmpeg`` of a stream (the 1 fps feed, the 5 fps
feed and the audio) ended together on a TLS error, and nothing noticed. The feeds gave no more
frames, ``audio()`` handed out the same last clip for 13 minutes, and the dead processes stayed as
zombies until ``close``. Other runs showed a feed or the audio that stood still for 20 to 33 s
while ``ffmpeg`` reconnected by itself.

A ``Reader`` owns the process of one such reader (``label`` is ``feed 1 fps``, ``feed 5 fps`` or
``audio``) and a supervisor thread that calls ``check`` about once a second (at once when the pipe
ends). ``check`` does this:

* **ended**: the process has exited (or its pipe has closed). It is reaped in that call, one
  WARNING line gives the exit code and the stderr tail (no address), and the reader opens it again:
  the same address first, a new ``yt-dlp`` call from the second try on, ``RESTART_PAUSES_S`` apart
  (2, 5, 10, 20 and 30 s), at most ``RESTART_MAX`` (5) tries in a row. The count goes back to 0
  only when a process has given units for ``GOOD_RUN_S`` (60 s) from its open: a process that
  dies sooner is the next try, so a flapping feed gives up after its tries and opens at most once
  a minute. A refusal in the stderr (any HTTP 4xx but 404, a sign-in) is never tried again. When
  the tries are used up (about 70 s of pauses, plus the time each process lives) the reader is
  ``ended`` for good, and ``on_give_up`` runs (the feed ends).
* **stalled**: the process is alive and no new unit (a frame for a feed, a lump of audio) came for
  ``STALL_S`` seconds (``STALL_FIRST_S`` before the first unit of a process). One WARNING line says
  so, and ``health`` says ``stalled`` since the time of the last unit. When a unit comes, one INFO
  line says how long it was. ``ffmpeg`` often heals itself, so a stall changes nothing else until it
  has lasted ``STALL_RESTART_S``: then the process is stopped and reaped and counts as an end.

Every line names the reader and gives seconds, and holds neither the address of the webcast nor a
launch name: the stderr tail goes through ``scrub``.

Imports no Django and nothing from the engine but ``engine.feeds``. Tests drive ``check`` with a
fake clock and a fake process, so no real second passes and no ``ffmpeg`` starts.
"""

from __future__ import annotations

import logging
import re
import subprocess
import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from launch_liftoff.engine.feeds import ENDED, OK, STALLED, FeedHealth
from launch_liftoff.errors import NotLive, StreamError, StreamRefused

__all__ = [
    "RESTART_MAX",
    "RESTART_PAUSES_S",
    "STALL_FIRST_S",
    "STALL_RESTART_S",
    "STALL_S",
    "TICK_S",
    "Child",
    "Reader",
    "scrub",
]

log = logging.getLogger(__name__)

# Frames come in groups about every 5 s (a double group now and then, about 10 s), and the first
# frames of a new process take up to about 13 s. ``ffmpeg`` reconnected by itself after stalls of
# 20 s (audio) and 32.6 s (a feed) in live runs.
STALL_S = 15.0  # three group rhythms, 5 s above a double group: a normal feed never reaches it
STALL_FIRST_S = 30.0  # before the first unit of a process: more than twice the slowest start
STALL_RESTART_S = 45.0  # 12 s above the longest stall that healed itself: stop and open again
# A network gap of half a minute must not end a liftoff watch: 5 tries, 67 s of pauses in all.
RESTART_MAX = 5  # tries to open it again in a row, until a process has run GOOD_RUN_S
RESTART_PAUSES_S = (2.0, 5.0, 10.0, 20.0, 30.0)  # the pause before try 1 to 5
GOOD_RUN_S = 60.0  # a process that gave units this long from its open gives the tries back
TICK_S = 1.0  # how often a quiet reader is checked: an end or a stall is seen within this
STOP_WAIT_S = 1.0  # how long a stopped process gets to end, before it is killed
STDERR_SHOWN = 200  # characters of the stderr tail that a log line shows

READ_SIZE = 65536
STDERR_TAIL_BYTES = 4096

_REST = r"(?:[/?#][^\s'\"]*)?"  # a path, a query or a fragment: it goes with its host
_URL = re.compile(r"\b[A-Za-z][A-Za-z0-9+.-]*://[^\s'\"]+")
_IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?" + _REST)
_HOST = re.compile(r"\b(?=[\w.-]*[A-Za-z])[\w-]+(?:\.[\w-]+)+(?::\d+)?" + _REST)
_H = r"[0-9A-Fa-f]{1,4}"
# An IPv6 address has 8 groups, or a ``::``; a time such as 12:30:15 has neither.
_IPV6 = re.compile(
    r"(?<![\w:])\[?(?:(?:"
    + _H
    + r":){7}"
    + _H
    + r"|(?:"
    + _H
    + r":){1,7}:(?:"
    + _H
    + r"(?::"
    + _H
    + r"){0,6})?|::(?:"
    + _H
    + r"(?::"
    + _H
    + r"){0,6})?)\]?(?:%[\w.-]+)?(?::\d+)?(?![\w:])"
)
# ``[youtube] AbCdEfGhIjK: Downloading ...``: the id names the video.
_QUERY = re.compile(r"(?<![\w/])\?[^\s'\"]+")  # a query with no host before it
_EXTRACTOR_ID = re.compile(r"(\[[A-Za-z0-9:_-]+\]\s+)[\w-]{8,}(?=:)")


def scrub(text: str, limit: int = STDERR_SHOWN) -> str:
    """One line of ``text`` for a log, with every address (a URL, an IP, a host name, with its
    path and query) replaced by ``<address>`` and a video id by ``<id>``, cut to the last
    ``limit`` characters."""
    line = " ".join((text or "").split())
    line = _EXTRACTOR_ID.sub(r"\1<id>", line)
    for pattern in (_URL, _IPV6, _IPV4, _HOST, _QUERY):
        line = pattern.sub("<address>", line)
    return line[-limit:]


# --- the process and its pipes -----------------------------------------------------------------


def read_some(stream: Any) -> bytes:
    """Bytes that are there now, at most ``READ_SIZE``, waiting only for the first one.

    ``Popen(stdout=PIPE)`` gives a ``BufferedReader`` whose ``read(n)`` waits for ``n`` bytes, so
    a JPEG of 20 KB waited for the frames behind it (Tasks#1944). ``read1`` makes one read of the
    pipe and returns what that gave: on Linux (``read`` of the descriptor) and on Windows (the
    pipe read) alike. It also works on any buffered reader, so the pipe and the arguments of
    ``Popen`` stay as they were. A stream without ``read1`` (a bare fake) falls back to ``read``.
    """
    reader = getattr(stream, "read1", None)
    return reader(READ_SIZE) if reader is not None else stream.read(READ_SIZE)


class StderrTail:
    """Read the stderr of one child until it ends and keep the last ``STDERR_TAIL_BYTES``.

    Nobody else reads that pipe, and a full pipe blocks the child. The tail is the error text
    for ``classify_error``; the rest is dropped.
    """

    def __init__(self, stream: Any) -> None:
        self._lock = threading.Lock()
        self._tail = b""
        self.thread = threading.Thread(target=self._drain, args=(stream,), daemon=True)
        self.thread.start()

    def _drain(self, stream: Any) -> None:
        try:
            while True:
                chunk = read_some(stream)
                if not chunk:
                    return
                with self._lock:
                    self._tail = (self._tail + chunk)[-STDERR_TAIL_BYTES:]
        except (OSError, ValueError):  # the pipe closed under us
            return

    def text(self, wait_s: float = 0.0) -> str:
        """The tail as text. With ``wait_s``, first wait that long for the pipe to end."""
        if wait_s:
            self.thread.join(timeout=wait_s)
        with self._lock:
            return self._tail.decode("utf-8", "replace")


def pump(
    stream: Any, sink: Callable[[bytes], None], on_end: Callable[[], None] | None = None
) -> None:
    try:
        while True:
            chunk = read_some(stream)
            if not chunk:
                return
            sink(chunk)
    finally:
        if on_end is not None:
            on_end()


class Child:
    """One started ``ffmpeg``: the process, the thread that pumps its stdout into ``sink`` and the
    reader of its stderr. ``on_end`` runs when stdout ends."""

    def __init__(
        self, proc: Any, sink: Callable[[bytes], None], on_end: Callable[[], None] | None = None
    ) -> None:
        self.proc = proc
        self.tail = StderrTail(proc.stderr) if getattr(proc, "stderr", None) is not None else None
        self.thread = threading.Thread(target=pump, args=(proc.stdout, sink, on_end), daemon=True)
        self.thread.start()

    def stderr_text(self, wait_s: float = 0.0) -> str:
        return self.tail.text(wait_s) if self.tail is not None else ""

    def join(self, timeout: float) -> None:
        self.thread.join(timeout=timeout)
        if self.tail is not None:
            self.tail.thread.join(timeout=timeout)


def _try(call: Callable[[], Any]) -> Any:
    try:
        return call()
    except Exception:  # noqa: BLE001, S110
        return None


def stop_process(proc: Any, wait_s: float = STOP_WAIT_S) -> Any:
    """End ``proc`` and reap it: ``terminate``, a wait, ``kill`` if it is still there, a wait.
    Returns the exit code (None when it never ended)."""
    _try(proc.terminate)
    try:
        return proc.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        _try(proc.kill)
    except Exception:  # noqa: BLE001
        return None
    try:
        return proc.wait(timeout=wait_s)
    except Exception:  # noqa: BLE001
        return None


# --- the reader --------------------------------------------------------------------------------


class Reader:
    """One ``ffmpeg`` kept in sight: notices its end and its stalls, opens it again, says its state.

    ``launch(url)`` starts the process and returns its ``Child`` (the stream registers it).
    ``retire(child)`` takes it out of the stream's lists. ``address()`` gives the media address and
    ``new_address(failed)`` a new one after a try with ``failed`` did not work.
    ``refused(stderr)`` says whether the text is a refusal.
    ``on_new_run`` runs before each try after the first, so the time line of the units starts a new
    run (a feed's stamper and its cutter, the audio buffer). ``on_health`` gets each new
    ``FeedHealth``; ``on_give_up(reason)`` runs once when the reader has ended for good.
    ``supervise=False`` starts no thread: a test calls ``check`` by hand.
    """

    def __init__(
        self,
        label: str,
        *,
        launch: Callable[[str], Child],
        retire: Callable[[Child], None],
        address: Callable[[], str],
        new_address: Callable[[str], str],
        refused: Callable[[str], bool],
        clock: Callable[[], datetime],
        on_new_run: Callable[[], None] | None = None,
        on_health: Callable[[FeedHealth], None] | None = None,
        on_give_up: Callable[[str], None] | None = None,
        supervise: bool = True,
    ) -> None:
        self.label = label
        self._launch, self._retire = launch, retire
        self._address, self._new_address = address, new_address
        self._refused, self._clock = refused, clock
        self._on_new_run, self._on_health, self._on_give_up = on_new_run, on_health, on_give_up
        self._supervise = supervise
        self._lock = threading.RLock()  # ``check`` and ``start`` only; ``note_unit`` takes none
        self._wake = threading.Event()
        self._closed = False
        self._child: Child | None = None
        self._url = ""
        self._opened_at: datetime | None = None
        self._last_unit: datetime | None = None  # the arrival of the newest unit, any process
        self._got_unit = False  # a unit has come from the current process
        self._since: datetime | None = None  # the start of the open episode (a stall or an end)
        self._tries = 0  # tries to open it again since the last unit
        self._retry_at: datetime | None = None
        self._health = FeedHealth()
        self._failed_check = ""
        self.thread: threading.Thread | None = None

    # -- what the reader of the pipe and the stream call ---------------------------------------

    def note_unit(self) -> None:
        """A unit came (reader thread): a frame, or a lump of audio."""
        self._last_unit = self._clock()
        self._got_unit = True

    def wake(self) -> None:
        """The pipe ended: look at once, do not wait for the tick."""
        self._wake.set()

    def health(self) -> FeedHealth:
        return self._health

    @property
    def child(self) -> Child | None:
        return self._child

    def start(self) -> None:
        """Open the process for the first time. Raises what ``address`` or ``launch`` raise: the
        caller (``open_feed``, ``audio``) fails as it did before."""
        with self._lock:
            self._open(first=True)
        if self._supervise:
            self.thread = threading.Thread(
                target=self._run, name=f"liftoff-reader-{self.label}", daemon=True
            )
            self.thread.start()

    def halt(self) -> None:
        """Stop watching (``close`` of the stream ends the process). No new process starts after."""
        self._closed = True
        self._wake.set()

    # -- the supervisor ----------------------------------------------------------------------

    def _run(self) -> None:
        while not self._closed and self._health.state != ENDED:
            self._wake.wait(TICK_S)
            self._wake.clear()
            try:
                self.check()
            except Exception as exc:  # a bug here must not end the watching of the others
                if type(exc).__name__ != self._failed_check:
                    self._failed_check = type(exc).__name__
                    log.warning("%s: the check failed: %s", self.label, self._failed_check)

    def check(self) -> None:
        """One look: an end, a stall, a retry that is due. Never blocks except for a try to open
        the process (a ``yt-dlp`` call on the second try on) or the 1 s wait for a stderr tail."""
        with self._lock:
            if self._closed or self._health.state == ENDED:
                return
            now = self._clock()
            child = self._child
            if child is None:
                if self._retry_at is not None and now >= self._retry_at:
                    self._try_again()
                return
            self._recover_if_units()
            self._settle_tries()
            code = child.proc.poll()
            if code is None and not child.thread.is_alive():  # stdout closed, process not yet gone
                code = stop_process(child.proc)
                code = 0 if code is None else code
            if code is not None:
                self._ended(now, code)
                return
            self._watch_units(now, child)

    # -- the three states ----------------------------------------------------------------------

    def _recover_if_units(self) -> bool:
        """A unit came since the episode began: one INFO line. The tries are not given back yet:
        ``_settle_tries`` does that after ``GOOD_RUN_S``."""
        last = self._last_unit
        if self._since is None or not self._got_unit or last is None or last <= self._since:
            return False
        log.info("%s recovered after %.0f s", self.label, (last - self._since).total_seconds())
        self._since = None
        self._set(FeedHealth(OK))
        return True

    def _settle_tries(self) -> None:
        """The tries go back to 0 when the process has given units for ``GOOD_RUN_S`` from its
        open. A process that gave one unit and died is the next try (Tasks#1956 review)."""
        last, opened = self._last_unit, self._opened_at
        if (
            self._tries
            and self._got_unit
            and last is not None
            and opened is not None
            and (last - opened).total_seconds() >= GOOD_RUN_S
        ):
            self._tries = 0

    def _watch_units(self, now: datetime, child: Child) -> None:
        got, last = self._got_unit, self._last_unit
        base = last if got else self._opened_at
        quiet = (now - base).total_seconds() if base is not None else 0.0
        if self._since is None and quiet >= (STALL_S if got else STALL_FIRST_S):
            self._since = last or self._opened_at
            log.warning("%s stalled: no new data for %.0f s", self.label, quiet)
            self._set(FeedHealth(STALLED, self._since, "ffmpeg is alive but gives no data"))
        if self._since is not None and quiet >= STALL_RESTART_S:
            code = stop_process(child.proc)
            self._ended(now, code, quiet=quiet)

    def _ended(self, now: datetime, code: Any, *, quiet: float | None = None) -> None:
        """The process is gone (``poll`` reaped it, or ``stop_process`` did). Say why, drop its
        pipes, and open it again or give up."""
        what = (
            f"ffmpeg exit {code}"
            if quiet is None
            else f"no data for {quiet:.0f} s, ffmpeg stopped (exit {code})"
        )
        try:
            child = self._child
            self._settle_tries()
            text = child.stderr_text(wait_s=1.0) if child is not None else ""
            self._drop_child()
            cause = scrub(text)
            what += f": {cause}" if cause else ""
            refused = self._refused(text)
        except Exception as exc:  # noqa: BLE001  never leave no child and no retry time
            self._child = None  # whatever was dropped half way
            what += f" (the check of the end failed: {type(exc).__name__})"
            refused = False
        self._lost(now, what, refused=refused)

    def _lost(self, now: datetime, what: str, *, refused: bool = False) -> None:
        since = self._since or self._last_unit or self._opened_at or now
        if refused or self._tries >= RESTART_MAX:
            why = (
                "refused by the site, not tried again"
                if refused
                else (f"gave up after {self._tries} tries to open it again")
            )
            log.warning("%s ended for good: %s; %s", self.label, what, why)
            self._finish(now, f"{what}; {why}")
            return
        pause = RESTART_PAUSES_S[min(self._tries, len(RESTART_PAUSES_S) - 1)]
        self._tries += 1
        self._retry_at = now + timedelta(seconds=pause)
        self._since = since
        log.warning(
            "%s ended: %s; opening it again in %.0f s (try %d of %d)",
            self.label,
            what,
            pause,
            self._tries,
            RESTART_MAX,
        )
        self._set(FeedHealth(STALLED, since, "ffmpeg ended; opening it again"))

    def _try_again(self) -> None:
        """Try ``n`` of ``RESTART_MAX``: the same address on the first, a new ``yt-dlp`` call on
        the later ones."""
        self._retry_at = None
        try:
            self._open(first=False)
        except StreamRefused as exc:
            self._lost(self._clock(), f"opening it again failed: {scrub(str(exc))}", refused=True)
        except (StreamError, NotLive) as exc:
            what = f"opening it again failed: {type(exc).__name__}: {scrub(str(exc))}"
            self._lost(self._clock(), what)
        except (OSError, subprocess.SubprocessError) as exc:
            # The text of these can hold the address: the type only.
            self._lost(self._clock(), f"opening it again failed: {type(exc).__name__}")
        except Exception as exc:  # noqa: BLE001  any other fault is one more lost try, never a hang
            self._lost(self._clock(), f"opening it again failed: {type(exc).__name__}")

    def _open(self, *, first: bool) -> None:
        if self._closed:  # no ffmpeg starts after ``close``
            return
        if first:
            self._url = self._address()
        elif self._tries >= 2:
            self._url = self._new_address(self._url)
        if not first and self._on_new_run is not None:
            self._on_new_run()
        child = self._launch(self._url)
        if self._closed:  # the stream closed while the process started
            stop_process(child.proc)
            self._retire(child)
            return
        self._child = child
        self._opened_at = self._clock()
        self._got_unit = False

    def _drop_child(self) -> None:
        child, self._child = self._child, None
        if child is not None:
            child.join(STOP_WAIT_S)
            self._retire(child)

    def _finish(self, now: datetime, reason: str) -> None:
        self._set(FeedHealth(ENDED, now, reason))
        if self._on_give_up is not None:
            self._on_give_up(reason)

    def _set(self, health: FeedHealth) -> None:
        self._health = health
        if self._on_health is not None and health.state != ENDED:
            self._on_health(health)
