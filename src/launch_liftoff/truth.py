"""The truth tracker (build unit U33): Launch Library status changes and NET moves, as rows.

The host's reader gives a ``LaunchSpec`` with the launch's ``ll_updated_at`` (Launch Library's
``last_updated``) and its status. The tracker keeps the values of the read before. When the
status or the NET differs, it writes one ``LiftoffTruth`` row (way A of the U33 finding):

* ``ll_updated_at`` is the edit time of the read that first showed the change;
* ``prev_ll_updated_at`` is the edit time of the read just before, so the real edit lies in that
  interval (the two differ whenever another field was saved in between);
* ``seen_at`` is the clock of the read, to the second, and ``source`` is ``host_model``.

A later edit time with no status and no NET change gives no row and touches no stored row (the
NROL-53 shape: an edit of another field 45 s after liftoff). The first read is a baseline and
gives no row. A row that exists already (same launch, edit time and status or NET) is found, not
written again, so the same snapshot read twice, even by two trackers, gives one row.

Threads: the tracker writes to the database, so only the runner's loop thread may call it. It
starts no thread. A reader or a write that raises gives one ``truth_error`` note (the exception
class only, never its text) and the next call goes on.

What the runner calls
---------------------
* each tick: ``observe(spec, now)`` with the spec of ``spec_for()`` that it reads anyway; or
  ``poll(spec_for, now)`` when the reader may raise;
* at a liftoff call: ``start_tail(now)``. While ``tail_open(now)`` is true the runner keeps
  calling ``poll`` after ``LIFTOFF_CONFIRMED`` has stopped the witnesses. The tail ends at the
  first new row for In Flight, Success, Failure or Partial Failure, or after ``truth_tail_s``;
* at the end of the watch: ``finish(spec_for, now)`` (one last read, closes the tail), then
  ``take_notes()`` to hand the notes to the log.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from launch_liftoff import conf
from launch_liftoff.engine import statuses
from launch_liftoff.engine.statuses import STATUS_IDS
from launch_liftoff.models import LiftoffDetection, LiftoffTruth
from launch_liftoff.types import LaunchSpec

__all__ = ["SOURCE", "STATUS_IDS", "TAIL_STATUSES", "TruthNote", "TruthTracker"]

logger = logging.getLogger(__name__)

SOURCE = "host_model"  # way A: the host's model gives the edit time with the spec

_NAMES_BY_LOWER = {name.lower(): name for name in STATUS_IDS}
# A status after liftoff: the change a liftoff call is waiting for.
TAIL_STATUSES: frozenset[str] = frozenset(
    {statuses.IN_FLIGHT, statuses.SUCCESS, statuses.FAILURE, statuses.PARTIAL_FAILURE}
)
_NAME_MAX = 32  # LiftoffTruth.status_name
_FAULT_LOG_EVERY = timedelta(minutes=1)  # a reader that keeps failing logs at most this often


@dataclass(frozen=True)
class TruthNote:
    """A note for the log. ``detail`` is an exception class name, never a message. After the
    first fault of a run, it also tells how many faults the note stands for."""

    kind: str
    detail: str = ""


def _status_name(raw: str | None) -> str | None:
    """The engine's (or Launch Library's) name for a status text; the trimmed text if unknown."""
    if not raw or not raw.strip():
        return None
    known = statuses.launch_status_name(raw) or _NAMES_BY_LOWER.get(raw.strip().lower())
    return known or raw.strip()


def _require_aware(value: datetime, what: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{what} must be a timezone-aware time, got a naive one")


class TruthTracker:
    """Not thread-safe: the runner's loop thread is the only caller.

    ``truth_tail_s`` is the longest the tail stays open; ``None`` reads the ``TRUTH_TAIL_S``
    setting when the tail starts. ``detection`` is the open watch, put on each row.
    """

    def __init__(
        self,
        *,
        truth_tail_s: float | None = None,
        detection: LiftoffDetection | None = None,
        source: str = SOURCE,
    ) -> None:
        self._tail_s = truth_tail_s
        self._detection = detection
        self._source = source
        self._last: LaunchSpec | None = None
        self._tail_until: datetime | None = None
        self._notes: list[TruthNote] = []
        self._faults = 0  # faults since the last one that was logged
        self._fault_logged_at: datetime | None = None

    # -- one snapshot -----------------------------------------------------------------------

    def observe(self, spec: LaunchSpec, now: datetime) -> list[LiftoffTruth]:
        """Take one snapshot. Returns the rows of the changes it showed (new or found).

        A spec with no ``ll_updated_at`` is skipped: a row needs the Launch Library time. A write
        that fails leaves the stored values as they were, so the next call tries again.
        """
        _require_aware(now, "now")
        if spec.ll_updated_at is None:
            return []
        _require_aware(spec.ll_updated_at, "ll_updated_at")
        previous = self._last
        rows: list[LiftoffTruth] = []
        if previous is not None and previous.ll_updated_at is not None:
            seen_at = now.replace(microsecond=0)
            if _status_name(previous.status) != _status_name(spec.status):
                rows.append(self._write_status(previous, spec, seen_at))
            if previous.net != spec.net:
                rows.append(self._write_net(previous, spec, seen_at))
        self._last = spec
        self._match_tail(rows)
        return rows

    def _write_status(self, previous: LaunchSpec, spec: LaunchSpec, seen_at: datetime):
        name = _status_name(spec.status)
        return self._write(
            previous,
            spec,
            seen_at,
            identity={"kind": LiftoffTruth.Kind.STATUS, "status_id": STATUS_IDS.get(name or "")},
            extra={
                "status_name": (name or "")[:_NAME_MAX],
                "prev_status_id": STATUS_IDS.get(_status_name(previous.status) or ""),
            },
        )

    def _write_net(self, previous: LaunchSpec, spec: LaunchSpec, seen_at: datetime):
        return self._write(
            previous,
            spec,
            seen_at,
            identity={"kind": LiftoffTruth.Kind.NET, "net": spec.net},
            extra={"prev_net": previous.net},
        )

    def _write(
        self,
        previous: LaunchSpec,
        spec: LaunchSpec,
        seen_at: datetime,
        *,
        identity: dict,
        extra: dict,
    ) -> LiftoffTruth:
        """Find or make the row. ``identity`` is the unique constraint's key (with the launch
        and the edit time added here); ``extra`` holds the fields the kind adds."""
        row, _ = LiftoffTruth.objects.get_or_create(
            launch_key=spec.key,
            ll_updated_at=spec.ll_updated_at,
            **identity,
            defaults={
                **extra,
                "detection": self._detection,
                "prev_ll_updated_at": previous.ll_updated_at,
                "seen_at": seen_at,
                "source": self._source,
            },
        )
        return row

    # -- a reader that may raise ------------------------------------------------------------

    def poll(self, reader: Callable[[], LaunchSpec | None], now: datetime) -> list[LiftoffTruth]:
        """Call the reader and observe what it gives.

        A reader or a write that raises gives no rows and the tracker goes on. The first fault of
        a run gives a ``truth_error`` note; a reader that keeps failing gives one more a minute,
        with the count in ``detail``. A reader that gives ``None`` is not an error. A naive
        ``now`` still raises.
        """
        _require_aware(now, "now")  # outside the try: a naive clock is a bug, not a read error
        try:
            spec = reader()
            rows = [] if spec is None else self.observe(spec, now)
        except Exception as exc:
            self._note_fault(exc, now)
            return []
        # A read that works ends the run: the next fault logs at once and counts from one.
        self._fault_logged_at = None
        self._faults = 0
        return rows

    def _note_fault(self, exc: Exception, now: datetime) -> None:
        """Log the first fault of a run, then one line a minute with the count since the last.

        Faults held back after the last logged line (up to 59 s of them) get no closing line when
        the tail ends. The count mixes fault types when the type changes inside a run; the line
        names the type of the fault that is logged.
        """
        self._faults += 1
        last = self._fault_logged_at
        if last is not None and now - last < _FAULT_LOG_EVERY:
            return
        name = type(exc).__name__
        count, self._faults = self._faults, 0
        self._fault_logged_at = now
        detail = name if count == 1 else f"{name} x{count}"
        self._notes.append(TruthNote("truth_error", detail))
        logger.warning("truth tracker read failed: %s", detail)

    def take_notes(self) -> list[TruthNote]:
        """The notes since the last call, oldest first."""
        notes, self._notes = self._notes, []
        return notes

    # -- the tail after a liftoff call --------------------------------------------------------

    def start_tail(self, now: datetime) -> None:
        """Open the tail at a liftoff call. It closes at a matching change or ``truth_tail_s``."""
        _require_aware(now, "now")
        length = self._tail_s if self._tail_s is not None else conf.get("TRUTH_TAIL_S")
        self._tail_until = now + timedelta(seconds=float(length))

    def tail_open(self, now: datetime) -> bool:
        """True while the runner should keep reading after a liftoff call."""
        return self._tail_until is not None and now < self._tail_until

    def finish(self, reader: Callable[[], LaunchSpec | None], now: datetime) -> list[LiftoffTruth]:
        """One last read at the end of the watch, then close the tail."""
        rows = self.poll(reader, now)
        self._tail_until = None
        return rows

    def _match_tail(self, rows: list[LiftoffTruth]) -> None:
        if self._tail_until is None:
            return
        if any(r.kind == LiftoffTruth.Kind.STATUS and r.status_name in TAIL_STATUSES for r in rows):
            self._tail_until = None
