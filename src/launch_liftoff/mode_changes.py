"""The mode changes of a watch, as data the people who read a notice can use (Tasks#1974).

The engine moves a watch from one mode to another (``PRE_LAUNCH``, ``COUNTDOWN``, ``HOLD``).
Each move is kept in two places:

* an event in the event log (file and table) with witness ``engine`` and kind ``mode``. It is
  not a pulse of a witness: the decider never reads it (``replay_calls`` skips it), so it cannot
  change a call. A replay with ``store_events=False`` stores no event.
* the list ``progress.extra.engine.mode_changes`` on the row: the newest ``MODE_CHANGES_KEEP``
  moves, saved with each checkpoint and kept over a restart. It stays on the row of a replay too.

One change is a dict: ``at`` (the frame time of the event that caused it, ISO text), ``from``,
``to``, ``cause`` (plain words) and ``by`` (``<witness>/<kind>`` of that event). No Django import.
"""

from __future__ import annotations

from datetime import UTC

from launch_liftoff.timeutil import parse_iso

__all__ = [
    "ENGINE_WITNESS",
    "MODE_CHANGES_KEEP",
    "MODE_CHANGES_KEY",
    "MODE_KIND",
    "append_change",
    "format_change",
    "make_change",
    "mode_change_lines",
    "saved_changes",
]

MODE_CHANGES_KEY = "mode_changes"  # in ``progress.extra["engine"]``
MODE_CHANGES_KEEP = 20  # the newest moves kept on the row
ENGINE_WITNESS = "engine"  # the witness name of the stored event; no tree reads it
MODE_KIND = "mode"  # the kind of the stored event

# What the host's record said, in plain words (the pulses of ``witnesses/record.py``).
_CAUSES = {
    "record.status": "launch record status changed",
    "record.net": "NET moved",
    "record.open": "launch record opened or closed",
    "record.baseline": "launch record",
}
_FIELDS = ("at", "from", "to", "cause", "by")


def make_change(at: str, old: str, new: str, witness: str, kind: str) -> dict[str, str]:
    """One change. ``at`` is the frame time (ISO text) of the event that caused it."""
    return {
        "at": at,
        "from": old,
        "to": new,
        "cause": _CAUSES.get(kind, f"{witness} {kind}"),
        "by": f"{witness}/{kind}",
    }


def append_change(changes: list[dict[str, str]], change: dict[str, str]) -> None:
    """Add ``change`` at the end and drop the oldest moves over ``MODE_CHANGES_KEEP``."""
    changes.append(change)
    del changes[:-MODE_CHANGES_KEEP]


def saved_changes(raw: object) -> list[dict[str, str]]:
    """The list that an earlier run saved. An entry that is not a dict of text fields is dropped."""
    if not isinstance(raw, list):
        return []
    kept = [
        {name: entry[name] for name in _FIELDS}
        for entry in raw
        if isinstance(entry, dict) and all(isinstance(entry.get(name), str) for name in _FIELDS)
    ]
    return kept[-MODE_CHANGES_KEEP:]


def format_change(change: dict[str, str]) -> str:
    """``07:25:10 COUNTDOWN -> HOLD (launch record status changed)``: the time is UTC."""
    try:
        when = parse_iso(change["at"]).astimezone(UTC).strftime("%H:%M:%S")
    except (ValueError, TypeError):
        when = "--:--:--"
    return f"{when} {change['from']} -> {change['to']} ({change['cause']})"


def mode_change_lines(engine: object) -> tuple[str, ...]:
    """The lines for ``Notification.mode_changes``, oldest first, from ``progress.extra.engine``."""
    raw = engine.get(MODE_CHANGES_KEY) if isinstance(engine, dict) else None
    return tuple(format_change(change) for change in saved_changes(raw))
