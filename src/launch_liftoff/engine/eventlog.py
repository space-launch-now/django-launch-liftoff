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

The stored writer
-----------------
``StoredEventWriter`` has the same shape and puts the events in the database instead (U32). It
takes the function that stores one batch from the host side (``persist.EventStore``), so this
file still imports no Django. A batch holds up to 100 events or what arrived in 2 s. A database
fault is logged by its class, counted in ``lost`` and never reaches the loop thread.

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
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Self

from launch_liftoff.engine.actions import Call
from launch_liftoff.engine.decider import Decider
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Event, from_json, to_json
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from launch_liftoff.mode_changes import ENGINE_WITNESS

__all__ = [
    "EngineParts",
    "EventLogError",
    "EventWriter",
    "STORE_THREAD_NAME",
    "StoredEventWriter",
    "ReadResult",
    "no_calls",
    "read_events",
    "replay_calls",
]

logger = logging.getLogger(__name__)

# Log the first drop and then every this many, so a blocked file cannot flood the log.
_LOG_EVERY = 1000
_POLL_S = 0.05
_RETRY_S = 0.05  # the wait between two tries of one batch
STORE_THREAD_NAME = "liftoff-eventstore"  # the one database thread besides the loop thread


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


class _BatchWriter(ABC):
    """The shared part of the writers: a bounded queue and a thread of its own.

    A subclass gives ``_deliver(batch)`` (raise when the batch is not stored), ``_reset()`` (drop
    what a failed delivery left open) and ``_finish()`` (run on the writer thread when it ends).
    ``linger_s`` is how long the thread waits to fill a batch after its first event; with 0 it
    takes only what is queued now. ``attempts`` is how many times one batch is tried.
    """

    _label = "event log"
    _thread_name = "liftoff-eventlog"

    def __init__(
        self,
        *,
        max_queue: int,
        batch_max: int,
        linger_s: float = 0.0,
        attempts: int = 1,
    ) -> None:
        if max_queue < 1 or batch_max < 1 or attempts < 1:
            raise ValueError("max_queue, batch_max and attempts must be 1 or more")
        self._batch_max = batch_max
        self._linger_s = linger_s
        self._attempts = attempts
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

    def start(self) -> Self:
        if self._thread is not None:
            raise RuntimeError("the writer is already started")
        self._thread = threading.Thread(target=self._run, name=self._thread_name, daemon=True)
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

        On False the sink is blocked: the thread is a daemon and does not hold the process, and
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
            logger.warning("%s writer did not finish in %.1fs", self._label, timeout)
            return False
        return True

    def __enter__(self) -> Self:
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
                "event dropped, the %s writer is slow or closed: seq=%s witness=%s kind=%s "
                "dropped=%d",
                self._label,
                event.seq,
                event.pulse.witness,
                event.pulse.kind,
                total,
            )

    def _run(self) -> None:
        try:
            while True:
                batch = self._next_batch()
                if batch is None:
                    break
                if batch:
                    self._write(batch)
        finally:
            self._finish()

    def _next_batch(self) -> list[Event] | None:
        """Up to ``batch_max`` events; [] after a quiet poll; None when stopped and drained."""
        try:
            batch = [self._queue.get(timeout=_POLL_S)]
        except queue.Empty:
            return None if self._stop.is_set() else []
        deadline = time.monotonic() + self._linger_s
        while len(batch) < self._batch_max:
            try:
                batch.append(self._queue.get_nowait())
                continue
            except queue.Empty:
                pass
            wait = deadline - time.monotonic()
            if wait <= 0 or self._stop.is_set():
                break
            try:
                batch.append(self._queue.get(timeout=min(wait, _POLL_S)))
            except queue.Empty:
                pass
        return batch

    def _write(self, batch: list[Event]) -> None:
        for attempt in range(1, self._attempts + 1):
            try:
                self._deliver(batch)
            except Exception as exc:  # the thread must outlive any sink fault
                self._reset()
                if attempt < self._attempts:
                    self._stop.wait(_RETRY_S)
                    continue
                with self._counts_lock:
                    self._lost += len(batch)
                logger.error(
                    "%s write failed, %d events lost: %s",
                    self._label,
                    len(batch),
                    type(exc).__name__,
                )
                return
            with self._counts_lock:
                self._written += len(batch)
            return

    @abstractmethod
    def _deliver(self, batch: list[Event]) -> None:
        """Store the batch or raise."""

    @abstractmethod
    def _reset(self) -> None:
        """Called after a failed delivery; the next one starts clean."""

    @abstractmethod
    def _finish(self) -> None:
        """Called on the writer thread when it ends."""


class EventWriter(_BatchWriter):
    """Append events to ``path`` as JSON lines, from a thread of its own.

    ``max_queue`` is how many events may wait; a full queue drops the new event. ``batch_max``
    is how many events one write holds. ``opener`` gives the file (a text stream with ``write``,
    ``flush`` and ``close``); tests replace it.
    """

    _label = "event file"

    def __init__(
        self,
        path: str | Path,
        *,
        max_queue: int = 10_000,
        batch_max: int = 256,
        opener: Callable[[], IO[str]] | None = None,
    ) -> None:
        super().__init__(max_queue=max_queue, batch_max=batch_max)
        self._path = Path(path)
        self._open = opener or (lambda: _open_append(self._path))
        self._stream: IO[str] | None = None

    def _deliver(self, batch: list[Event]) -> None:
        if self._stream is None:
            self._stream = self._open()
        self._stream.write("".join(to_json(event) + "\n" for event in batch))
        self._stream.flush()

    def _reset(self) -> None:
        self._shut()  # the next batch opens the file again

    def _finish(self) -> None:
        self._shut()

    def _shut(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.close()
            except (OSError, ValueError):
                pass


class StoredEventWriter(_BatchWriter):
    """Store events in the database, from a thread of its own (U32, guess G23).

    ``store(batch)`` writes one batch (the host gives it: ``persist.EventStore``). ``on_end``
    runs on the writer thread when it ends; it closes the thread's database connection. A batch
    holds up to ``batch_max`` events, or what arrived in ``linger_s`` seconds. A failed batch is
    tried ``attempts`` times, then counted in ``lost``; the thread goes on and the loop never
    sees the fault. The thread is the only one besides the loop thread that uses the database.
    """

    _label = "stored event log"
    _thread_name = STORE_THREAD_NAME

    def __init__(
        self,
        store: Callable[[list[Event]], None],
        *,
        on_end: Callable[[], None] | None = None,
        max_queue: int = 10_000,
        batch_max: int = 100,
        linger_s: float = 2.0,
        attempts: int = 3,
    ) -> None:
        super().__init__(
            max_queue=max_queue, batch_max=batch_max, linger_s=linger_s, attempts=attempts
        )
        self._store = store
        self._on_end = on_end

    def _deliver(self, batch: list[Event]) -> None:
        self._store(batch)

    def _reset(self) -> None:
        self._end_connection()

    def _finish(self) -> None:
        self._end_connection()

    def _end_connection(self) -> None:
        if self._on_end is not None:
            try:
                self._on_end()
            except Exception as exc:
                logger.warning(
                    "stored event log could not close its connection: %s", type(exc).__name__
                )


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
        if event.pulse.witness == ENGINE_WITNESS:
            continue  # a mode change that the run kept (Tasks#1974): not a pulse, no tree reads it
        for action in decider.feed(event):
            if isinstance(action, Call):
                yield event, action
