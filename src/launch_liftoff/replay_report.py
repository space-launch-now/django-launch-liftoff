"""The one summary message of a replay (``--post``), for both replay commands.

``ReplayReport`` holds what a replay did and, when they are known, the calls of the live run.
``message`` writes it as plain text: the run, the summary and the analysis against the live run.
The commands fill the report (``replay_command``).

The message holds call kinds, times, signal names, a scrub level and the names of the witnesses
that were not replayed. It never holds another part of a call ``detail``, a pulse value, words
from a webcast or a webcast address.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime

from launch_liftoff.models import CallKind

RUN_PATH = "/d/sln-liftoff-run?var-run="  # the host's dashboard of one run, after ``link_base``
MATCH_WINDOW_S = 120.0  # a replay call and a live call of one kind further apart are two calls
MAX_LINES = 12  # call lines per part: a host channel cuts a long message from the end
RESULT_KINDS = (CallKind.LIFTOFF, CallKind.SCRUB)  # the calls that end a watch


# --- What a report holds --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayCall:
    """One call of the replay or of the live run. ``level`` is for a scrub, else empty."""

    kind: str
    at: datetime
    signals: tuple[str, ...] = ()
    level: str = ""


@dataclass(frozen=True)
class ReplayReport:
    """``live_calls`` is None when the calls of the live run are not known."""

    launch: str
    attempt: int | None
    detection_id: int | None
    module_version: str
    calls: tuple[ReplayCall, ...]
    final_mode: str
    end_reason: str
    events_read: int
    events_dropped: int
    live_calls: tuple[ReplayCall, ...] | None = None
    not_replayed: str = ""  # the witnesses the replay did not run; empty when it names none

    def message(self, link_base: str = "", clean: Callable[[str], str] = str) -> str:
        """The plain text of the report. The summary and the analysis each show at most
        ``MAX_LINES`` calls. ``link_base`` goes before the path of the run link.
        ``clean`` is applied to the text from outside the module (the launch name, the signals
        and the end reason), so a host can escape it for its channel."""
        times = [call.at for call in self.calls] or [c.at for c in self.live_calls or ()]
        day = min(times).astimezone(UTC).date() if times else None
        attempt = "" if self.attempt is None else f" (attempt {self.attempt})"
        if self.detection_id is None:
            run = ["detection: none (no link)", f"module: {self.module_version}"]
        else:
            run = [
                f"detection: {self.detection_id}",
                f"module: {self.module_version}",
                f"link: {link_base.rstrip('/')}{RUN_PATH}{self.detection_id}",
            ]
        if self.not_replayed:
            run.append(f"not replayed: {self.not_replayed}")
        calls = _capped([_summary_line(call, day, clean) for call in self.calls]) or ["- no calls"]
        return "\n".join(
            [
                f"TEST (replay) Replay summary: {clean(self.launch)}{attempt}",
                "",
                "Run",
                *run,
                "",
                f"Summary (times are UTC, {day.isoformat()})" if day else "Summary",
                *calls,
                f"final mode: {self.final_mode}",
                f"end reason: {clean(self.end_reason)}",
                f"events read: {self.events_read}",
                f"events dropped as late: {self.events_dropped}",
                "",
                "Analysis",
                *_analysis(self.calls, self.live_calls, day),
            ]
        )


def _time(value: datetime, day: date | None) -> str:
    """``HH:MM:SS`` in UTC, with the date only when it is not the date of the message."""
    utc = value.astimezone(UTC)
    return utc.strftime("%H:%M:%S" if utc.date() == day else "%Y-%m-%d %H:%M:%S")


def _capped(lines: list[str], leave_first: list[bool] | None = None) -> list[str]:
    """At most ``MAX_LINES`` of ``lines``, in their order, then one line that counts the others.
    The lines that ``leave_first`` marks are the first to be left out."""
    marked = leave_first or [False] * len(lines)
    ranked = sorted(range(len(lines)), key=marked.__getitem__)
    shown = [lines[i] for i in sorted(ranked[:MAX_LINES])]
    left = len(lines) - len(shown)
    return [*shown, f"- and {left} more"] if left else shown


def _summary_line(call: ReplayCall, day: date | None, clean: Callable[[str], str]) -> str:
    notes = []
    if call.signals:
        notes.append(f"signals {', '.join(clean(signal) for signal in call.signals)}")
    if call.level:
        notes.append(f"level {call.level}")
    tail = f" ({'; '.join(notes)})" if notes else ""
    return f"- {call.kind} at {_time(call.at, day)}{tail}"


# --- The analysis against the live run ------------------------------------------------------------


def _gap_s(replayed: ReplayCall, live: ReplayCall) -> float:
    """Replay minus live, in seconds."""
    return (replayed.at - live.at).total_seconds()


def _compared(calls: tuple[ReplayCall, ...]) -> list[ReplayCall]:
    """The calls that have a ``LiftoffCall`` row, in time order: a note has none."""
    return sorted((c for c in calls if c.kind in CallKind.values), key=lambda c: c.at)


def _pairs(
    replayed: list[ReplayCall], live: list[ReplayCall]
) -> list[tuple[ReplayCall | None, ReplayCall | None]]:
    """Pair the calls of one kind, the nearest first, within ``MATCH_WINDOW_S``. A call with no
    partner is paired with None. In time order."""
    near = sorted(
        (abs(_gap_s(r, x)), i, j)
        for i, r in enumerate(replayed)
        for j, x in enumerate(live)
        if r.kind == x.kind and abs(_gap_s(r, x)) <= MATCH_WINDOW_S
    )
    partner: dict[int, int] = {}
    for _, i, j in near:
        if i not in partner and j not in partner.values():
            partner[i] = j
    pairs = [(r, live[partner[i]] if i in partner else None) for i, r in enumerate(replayed)]
    pairs += [(None, x) for j, x in enumerate(live) if j not in partner.values()]
    return sorted(pairs, key=lambda pair: (pair[0] or pair[1]).at)


def _result(calls: list[ReplayCall]) -> ReplayCall | None:
    return next((call for call in calls if call.kind in RESULT_KINDS), None)


def _result_text(call: ReplayCall | None, day: date | None) -> str:
    if call is None:
        return "no liftoff and no scrub"
    level = f", level {call.level}" if call.level else ""
    return f"{call.kind} at {_time(call.at, day)}{level}"


def _verdict(
    replayed: list[ReplayCall],
    live: list[ReplayCall],
    pairs: list[tuple[ReplayCall | None, ReplayCall | None]],
    day: date | None,
) -> str:
    new, old = _result(replayed), _result(live)
    changed = (new is None) != (old is None) or (
        new is not None
        and (
            (new.kind, new.level) != (old.kind, old.level) or abs(_gap_s(new, old)) > MATCH_WINDOW_S
        )
    )
    if changed:
        return (
            f"The replay changed the result (live: {_result_text(old, day)}; "
            f"replay: {_result_text(new, day)})."
        )
    holds = any((r or x).kind == CallKind.HOLD and (r is None or x is None) for r, x in pairs)
    differ = " The hold calls differ." if holds else ""
    return f"The replay did not change the result ({_result_text(new, day)}).{differ}"


def _compared_line(replayed: ReplayCall | None, live: ReplayCall | None, day: date | None) -> str:
    if live is None:
        return f"- new: {_result_text(replayed, day)} (in the replay only)"
    if replayed is None:
        return f"- missing: {_result_text(live, day)} (live only)"
    was = f" (live: level {live.level or 'none'})" if live.level != replayed.level else ""
    gap = _gap_s(replayed, live)
    return f"- same: {_result_text(replayed, day)}{was} (replay minus live: {gap:+.1f} s)"


def _analysis(
    calls: tuple[ReplayCall, ...], live_calls: tuple[ReplayCall, ...] | None, day: date | None
) -> list[str]:
    if live_calls is None:
        return ["The live calls are not known, so nothing is compared."]
    replayed, live = _compared(calls), _compared(live_calls)
    pairs = _pairs(replayed, live)
    lines = [_compared_line(r, x, day) for r, x in pairs]
    same = [r is not None and x is not None for r, x in pairs]
    return [
        _verdict(replayed, live, pairs, day),
        *(_capped(lines, same) or ["- no calls to compare"]),
    ]
