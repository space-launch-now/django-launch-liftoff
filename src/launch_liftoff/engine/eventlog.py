"""The event file: JSON lines of events, written off the loop thread, read for replay (U30).

No Django import. The file path always comes from the host; the repository holds no event file
except hand-written ones in tests. A pulse value can hold text that a model wrote or words from
a webcast, so nothing here logs a value: a log line names the seq, the witness, the kind, the
line number or the exception class, never the content.

The writer
----------
``EventWriter.put`` never waits. It puts the event on a bounded queue and returns. A thread of
the writer's own takes batches off the queue and appends them to the file. When the queue is
full (the file is slow or blocked) the event is dropped and counted in ``dropped``, and a log
line says so now and then. A write that fails is counted in ``lost``; the next batch opens the
file again. The loop thread meets neither a wait nor an exception.

The runner starts the writer with ``start()`` (or ``with``), calls ``put(event)`` for each event
it takes off the intake, and calls ``close()`` when the watch ends. ``close`` writes what the
queue still holds, within ``timeout`` seconds.

The reader
----------
``read_events`` returns the events sorted by ``seq`` (the order of the live run: the intake takes
the number and the queue slot together) and the notes of what it skipped. A last line without a
newline that is not an event is a cut write: it is skipped with a note. A bad line anywhere
else, or a repeated ``seq``, raises ``EventLogError``.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

from launch_liftoff.engine.actions import Call
from launch_liftoff.engine.decider import Decider
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Event, from_json, to_json
from launch_liftoff.engine.table import ModeTable, TreeRegistry

__all__ = [
    "EngineParts",
    "EventLogError",
    "EventWriter",
    "ReadResult",
    "no_calls",
    "read_events",
    "replay_calls",
]

logger = logging.getLogger(__name__)

# Log the first drop and then every this many, so a blocked file cannot flood the log.
_LOG_EVERY = 1000
_POLL_S = 0.05


@dataclass(frozen=True)
class EngineParts:
    """What a decider is made of. The runner and the replay command build it the same way."""

    table: ModeTable
    trees: TreeRegistry
    params: EngineParams
    keep_latest: Collection[str] = ()

    def decider(self) -> Decider:
        return Decider(self.table, self.trees, self.params, keep_latest=self.keep_latest)


def no_calls(window, mode, params):
    """A tree that decides nothing."""
    return []


class EventLogError(ValueError):
    """The event file is not usable. The message names a line number, never a line."""


def _open_append(path: Path) -> IO[str]:
    """Open the file for append. If a cut write left no final newline, end that line first."""
    needs_newline = False
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as existing:
            existing.seek(-1, 2)
            needs_newline = existing.read(1) != b"\n"
    stream = path.open("a", encoding="utf-8", newline="\n")
    if needs_newline:
        stream.write("\n")
    return stream


class EventWriter:
    """Append events to ``path`` as JSON lines, from a thread of its own.

    ``max_queue`` is how many events may wait; a full queue drops the new event. ``batch_max``
    is how many events one write holds. ``opener`` gives the file (a text stream with ``write``,
    ``flush`` and ``close``); tests replace it.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        max_queue: int = 10_000,
        batch_max: int = 256,
        opener: Callable[[], IO[str]] | None = None,
    ) -> None:
        if max_queue < 1 or batch_max < 1:
            raise ValueError("max_queue and batch_max must be 1 or more")
        self._path = Path(path)
        self._open = opener or (lambda: _open_append(self._path))
        self._batch_max = batch_max
        self._queue: queue.Queue[Event] = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._counts_lock = threading.Lock()
        self._written = 0
        self._dropped = 0
        self._lost = 0
        self._thread: threading.Thread | None = None

    # -- counters ---------------------------------------------------------------------------

    @property
    def written(self) -> int:
        """Events written and flushed."""
        with self._counts_lock:
            return self._written

    @property
    def dropped(self) -> int:
        """Events refused because the queue was full or the writer was closed."""
        with self._counts_lock:
            return self._dropped

    @property
    def lost(self) -> int:
        """Events taken off the queue whose write failed, or that were still queued at close."""
        with self._counts_lock:
            return self._lost

    # -- the loop thread's side -------------------------------------------------------------

    def start(self) -> EventWriter:
        if self._thread is not None:
            raise RuntimeError("the writer is already started")
        self._thread = threading.Thread(target=self._run, name="liftoff-eventlog", daemon=True)
        self._thread.start()
        return self

    def put(self, event: Event) -> bool:
        """Queue the event. True when queued; False when dropped. Never waits, never raises."""
        if self._stop.is_set():
            self._count_dropped(event)
            return False
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            self._count_dropped(event)
            return False
        return True

    def close(self, timeout: float = 5.0) -> bool:
        """Stop the writer after it writes what is queued. True when it finished in time.

        On False the file is blocked: the thread is a daemon and does not hold the process, and
        the events still queued are counted in ``lost``.
        """
        self._stop.set()
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        if thread.is_alive():
            with self._counts_lock:
                self._lost += self._queue.qsize()
            logger.warning("event file writer did not finish in %.1fs: %s", timeout, self._path)
            return False
        return True

    def __enter__(self) -> EventWriter:
        return self.start() if self._thread is None else self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- the writer thread ------------------------------------------------------------------

    def _count_dropped(self, event: Event) -> None:
        with self._counts_lock:
            self._dropped += 1
            total = self._dropped
        if total == 1 or total % _LOG_EVERY == 0:
            # Never log the value of a pulse.
            logger.warning(
                "event dropped, the event file is slow or closed: seq=%s witness=%s kind=%s "
                "dropped=%d",
                event.seq,
                event.pulse.witness,
                event.pulse.kind,
                total,
            )

    def _run(self) -> None:
        stream: IO[str] | None = None
        try:
            while True:
                batch = self._next_batch()
                if batch is None:
                    break
                if batch:
                    stream = self._write(stream, batch)
        finally:
            self._shut(stream)

    def _next_batch(self) -> list[Event] | None:
        """Up to ``batch_max`` events; [] after a quiet poll; None when stopped and drained."""
        try:
            batch = [self._queue.get(timeout=_POLL_S)]
        except queue.Empty:
            return None if self._stop.is_set() else []
        while len(batch) < self._batch_max:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return batch

    def _write(self, stream: IO[str] | None, batch: list[Event]) -> IO[str] | None:
        try:
            if stream is None:
                stream = self._open()
            stream.write("".join(to_json(event) + "\n" for event in batch))
            stream.flush()
        except (OSError, ValueError) as exc:
            with self._counts_lock:
                self._lost += len(batch)
            logger.error(
                "event file write failed, %d events lost: %s", len(batch), type(exc).__name__
            )
            self._shut(stream)
            return None  # the next batch opens the file again
        with self._counts_lock:
            self._written += len(batch)
        return stream

    @staticmethod
    def _shut(stream: IO[str] | None) -> None:
        if stream is not None:
            try:
                stream.close()
            except (OSError, ValueError):
                pass


# -- the reader -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ReadResult:
    """The events, sorted by ``seq``, and a note for each line that was skipped."""

    events: tuple[Event, ...]
    notes: tuple[str, ...] = field(default=())


def read_events(path: str | Path, *, lenient: bool = False) -> ReadResult:
    """Read an event file. See the module text for what is skipped and what raises.

    ``lenient`` skips every bad line with a note, not only a cut last line.
    """
    events: list[Event] = []
    notes: list[str] = []
    seen: set[int] = set()
    try:
        with Path(path).open(encoding="utf-8", newline="") as stream:
            for number, raw in enumerate(stream, start=1):
                _take_line(number, raw, lenient, events, notes, seen)
    except OSError as exc:
        raise EventLogError(f"cannot read the event file: {type(exc).__name__}") from exc
    except UnicodeDecodeError:
        raise EventLogError("the event file is not UTF-8 text") from None
    events.sort(key=lambda e: e.seq)
    for note in notes:
        logger.warning("event file %s", note)
    return ReadResult(tuple(events), tuple(notes))


def _take_line(
    number: int, raw: str, lenient: bool, events: list[Event], notes: list[str], seen: set[int]
) -> None:
    line = raw.rstrip("\r\n")
    if not line.strip():
        return
    try:
        event = from_json(line)
    except ValueError:
        # Only the last line can lack its newline: that is a cut write.
        if not raw.endswith("\n"):
            notes.append(f"line {number}: cut last line (no newline), skipped")
        elif lenient:
            notes.append(f"line {number}: not an event, skipped")
        else:
            raise EventLogError(f"line {number}: not an event") from None
        return
    if event.seq in seen:
        raise EventLogError(f"line {number}: seq {event.seq} appears twice")
    seen.add(event.seq)
    events.append(event)


def replay_calls(events: Iterable[Event], decider: Decider) -> Iterator[tuple[Event, Call]]:
    """Feed the events in the order given and yield each new call with the event that brought it.

    Give it the events of ``read_events`` (in ``seq`` order). The decider reads no clock, so the
    calls are the ones of the live run of the same events.
    """
    for event in events:
        for action in decider.feed(event):
            if isinstance(action, Call):
                yield event, action
