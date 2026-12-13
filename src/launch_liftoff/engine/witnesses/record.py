"""The launch record as pulses (build unit U8). No Django import, no thread, no clock read.

The runner's loop thread reads the launch record (``spec_for``) and passes the ``LaunchSpec``
here with the loop's time. The sampler keeps the last values it saw and gives a pulse only for
what changed, so the decider hears of a Hold status, a moved NET or a closed launch once.
It decides nothing: what a change means is for the decider and its trees (D26, P28).
"""

from __future__ import annotations

from datetime import datetime

from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.engine.statuses import launch_status_name
from launch_liftoff.timeutil import iso
from launch_liftoff.types import LaunchSpec

__all__ = ["RecordSampler"]

WITNESS = "record"


def _status_key(raw: str | None) -> str | None:
    """The engine's name for a status, so "Go" and "Go for Launch" are one status."""
    return launch_status_name(raw) or raw


def _with_edit_time(value: dict, spec: LaunchSpec) -> dict:
    """Add ``ll_updated_at`` (the Launch Library edit time) when the host gave it."""
    if spec.ll_updated_at is not None:
        value["ll_updated_at"] = iso(spec.ll_updated_at)
    return value


class RecordSampler:
    """Not thread-safe: the loop thread is the only caller."""

    def __init__(self) -> None:
        self._last: LaunchSpec | None = None

    def sample(self, spec: LaunchSpec, now: datetime) -> list[Pulse]:
        """The pulses for what changed since the last sample (empty when nothing did).

        The first sample gives one ``record.baseline`` and nothing else. After that: a
        ``record.status`` (``from_record`` is always true: it is the host's status, not a
        witness's), a ``record.net`` (``old``, ``new`` and ``delta_s``, ``new`` minus
        ``old``) and a ``record.open``, in that order. ``frame_at`` and ``arrived_at`` are
        ``now``. A spec with ``ll_updated_at`` adds that time (ISO text) to the baseline, status and
        net pulses; one without leaves the key out. Raises ValueError for a naive ``now`` and then
        keeps its last values.
        """
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be a timezone-aware time, got a naive one")
        previous, self._last = self._last, spec
        if previous is None:
            return [
                self._pulse(
                    "record.baseline",
                    _with_edit_time(
                        {"status": spec.status, "net": iso(spec.net), "open": spec.open}, spec
                    ),
                    now,
                )
            ]
        pulses: list[Pulse] = []
        if _status_key(previous.status) != _status_key(spec.status):
            pulses.append(
                self._pulse(
                    "record.status",
                    _with_edit_time(
                        {"old": previous.status, "new": spec.status, "from_record": True}, spec
                    ),
                    now,
                )
            )
        if previous.net != spec.net:
            pulses.append(
                self._pulse(
                    "record.net",
                    _with_edit_time(
                        {
                            "old": iso(previous.net),
                            "new": iso(spec.net),
                            "delta_s": (spec.net - previous.net).total_seconds(),
                        },
                        spec,
                    ),
                    now,
                )
            )
        if previous.open != spec.open:
            pulses.append(self._pulse("record.open", {"old": previous.open, "new": spec.open}, now))
        return pulses

    @staticmethod
    def _pulse(kind: str, value: dict, now: datetime) -> Pulse:
        return Pulse(witness=WITNESS, kind=kind, value=value, frame_at=now, arrived_at=now)
