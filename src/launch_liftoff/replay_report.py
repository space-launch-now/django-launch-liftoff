"""The one summary message of a replay (``--post``), for both replay commands.

``ReplayReport`` holds what a replay did and, when they are known, the calls of the live run.
``message`` writes it as plain text: the run, the summary and the analysis against the live run.
``finish`` prints that text and hands the report to the host's poster, the function that
``LAUNCH_LIFTOFF["REPLAY_POSTER"]`` names. It takes one ``ReplayReport`` and raises when it
cannot post.

The message holds call kinds, times, signal names and a scrub level. It never holds another part
of a call ``detail``, a pulse value, words from a webcast or a webcast address.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from importlib import metadata
from pathlib import Path

from django.core.management.base import CommandError, CommandParser
from django.utils.module_loading import import_string

from launch_liftoff import conf
from launch_liftoff.engine.actions import Action, Call, EndWatch
from launch_liftoff.engine.decider import Decider
from launch_liftoff.engine.eventlog import EngineParts, EventLogError, read_events, replay_calls
from launch_liftoff.engine.pulses import Event
from launch_liftoff.models import CallKind, LiftoffCall, LiftoffDetection

DISTRIBUTION = "django-launch-liftoff"
RUN_PATH = "/d/sln-liftoff-run?var-run="  # the host's dashboard of one run, after ``link_base``
MATCH_WINDOW_S = 120.0  # a replay call and a live call of one kind further apart are two calls
MAX_LINES = 12  # call lines per part: a host channel cuts a long message from the end
_RESULT_KINDS = (CallKind.LIFTOFF, CallKind.SCRUB)  # the calls that end a watch
_OPEN_END = "none: the events end with the watch open"


# --- What a report holds -------------------------------------------------------------------------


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


# --- The analysis against the live run -----------------------------------------------------------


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
    return next((call for call in calls if call.kind in _RESULT_KINDS), None)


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


# --- The replay of the events --------------------------------------------------------------------


def _replay_call(call: Call) -> ReplayCall:
    level = call.detail.get("level") if call.kind == CallKind.SCRUB else None
    level = level if level in LiftoffCall.Level.values else ""
    return ReplayCall(call.kind, call.at, tuple(call.signals), level)


class WatchedDecider:
    """A decider for ``replay_calls`` that also keeps what a report needs. It passes each event on
    and gives back the actions as they are, so it changes nothing."""

    def __init__(self, decider: Decider):
        self._decider = decider
        self._end: str | None = None

    def feed(self, event: Event) -> list[Action]:
        actions = self._decider.feed(event)
        for action in actions:
            if isinstance(action, EndWatch) and self._end is None:
                self._end = action.reason
        return actions

    @property
    def calls(self) -> tuple[ReplayCall, ...]:
        return tuple(_replay_call(call) for call in self._decider.calls)

    @property
    def mode(self) -> str:
        return self._decider.mode

    @property
    def dropped_count(self) -> int:
        return self._decider.dropped_count

    @property
    def end_reason(self) -> str:
        """The ``EndWatch`` reason; else the call that brought a final mode; else none."""
        if self._end is not None:
            return self._end
        if not self._decider.done:
            return _OPEN_END
        final = [call.kind for call in self._decider.calls if call.kind in _RESULT_KINDS]
        return final[-1] if final else f"the watch reached {self.mode}"


def read_live_calls(
    path: str, parts: EngineParts, note: Callable[[str], None], *, lenient: bool = False
) -> tuple[ReplayCall, ...]:
    """The calls of ``--live``: its event file through a fresh decider of ``parts``."""
    try:
        result = read_events(path, lenient=lenient)
    except EventLogError as exc:
        raise CommandError(f"--live: {exc}") from exc
    for line in result.notes:
        note(f"--live: {line}")
    watched = WatchedDecider(parts.decider())
    try:
        for _ in replay_calls(result.events, watched):
            pass
    except Exception as exc:  # a tree's own error text could hold a pulse value
        raise CommandError(f"--live: a decision tree failed: {type(exc).__name__}") from exc
    return watched.calls


# --- The live run in the database ----------------------------------------------------------------


@dataclass(frozen=True)
class LiveRun:
    """What is known of the live run. ``calls`` is None when they are not known: its row was not
    read, or the row does not hold the calls of the whole run (see ``_stored_calls``)."""

    detection_id: int | None = None
    launch_key: str | None = None
    attempt: int | None = None
    calls: tuple[ReplayCall, ...] | None = None


def _stored_calls(
    row: LiftoffDetection, note: Callable[[str], None]
) -> tuple[ReplayCall, ...] | None:
    """The live calls that ``row`` holds. None, with a note, when they are not the calls of the
    whole run: the run has not ended, or it ended with a call that was not stored."""
    unknown = f"the stored calls are not known: detection {row.pk}"
    if row.state == LiftoffDetection.State.WATCHING:
        note(f"{unknown} is still watching")
        return None
    calls = tuple(
        ReplayCall(c.kind, c.called_at, tuple(c.signals), c.level)
        for c in row.calls_made.filter(live=True).order_by("called_at", "decided_seq")
    )
    with_a_call = (LiftoffDetection.Outcome.LIFTOFF, LiftoffDetection.Outcome.SCRUB)
    if row.outcome in with_a_call and row.outcome not in {call.kind for call in calls}:
        note(f"{unknown} ended with {row.outcome} but has no {row.outcome} call row")
        return None
    return calls


def find_live_run(
    detection_id: int | None, note: Callable[[str], None], event_file: str | None = None
) -> LiveRun:
    """The live run of ``--detection``; with none, of an event file named as the runner names it
    (``<key>-a<attempt>.jsonl``). A database error is noted by its type and never raised."""
    name = Path(event_file).name if event_file else ""
    named = re.fullmatch(r"(?P<key>.+)-a(?P<attempt>\d+)\.jsonl", name)
    key, attempt = (named["key"], int(named["attempt"])) if named else (None, None)
    if detection_id is not None:
        wanted = {"pk": detection_id}
    elif named:
        wanted = {"launch_key": key, "attempt": attempt}
    else:
        return LiveRun()
    try:
        columns = ("launch_key", "attempt", "state", "outcome")
        row = LiftoffDetection.objects.filter(**wanted).only(*columns).first()
        if row is not None:
            return LiveRun(row.pk, row.launch_key, row.attempt, _stored_calls(row, note))
        if detection_id is not None:
            note(f"no detection {detection_id} in the database")
    except Exception as exc:  # the error text could hold a host name or a password
        note(f"the detection was not read from the database: {type(exc).__name__}")
    return LiveRun(detection_id, key, attempt)


# --- The module version --------------------------------------------------------------------------


def _commit() -> str:
    """The short commit of the module: of a Git install, or of its own source checkout. Never
    asks git about a package that sits in another project's repository."""
    direct = metadata.distribution(DISTRIBUTION).read_text("direct_url.json")
    commit = json.loads(direct or "{}").get("vcs_info", {}).get("commit_id", "")
    if commit:
        return commit[:7]
    source = Path(__file__).resolve().parents[1]
    if source.name != "src" or not (source.parent / ".git").exists():
        return ""
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=source.parent,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout.strip()


def module_version() -> str:
    """The installed version, with the short commit when it can be known."""
    try:
        version = metadata.version(DISTRIBUTION)
    except Exception:
        return "unknown"
    try:
        commit = _commit()
    except Exception:
        return version
    return f"{version} (commit {commit})" if commit else version


# --- The commands --------------------------------------------------------------------------------


def build_report(
    *,
    launch: str,
    run: LiveRun,
    watched: WatchedDecider,
    end_reason: str,
    events_read: int,
    live_file_calls: tuple[ReplayCall, ...] | None,
    not_replayed: str = "",
) -> ReplayReport:
    """The report of a replay that ``watched`` saw, against the live ``run``. The calls of the
    ``--live`` file (``live_file_calls``, None with no file) win over the stored ones."""
    return ReplayReport(
        launch=launch,
        attempt=run.attempt,
        detection_id=run.detection_id,
        module_version=module_version(),
        calls=watched.calls,
        final_mode=watched.mode,
        end_reason=end_reason,
        events_read=events_read,
        events_dropped=watched.dropped_count,
        live_calls=run.calls if live_file_calls is None else live_file_calls,
        not_replayed=not_replayed,
    )


def add_post_arguments(parser: CommandParser) -> None:
    parser.add_argument(
        "--post",
        action="store_true",
        help="print one summary of the replay and hand it to the REPLAY_POSTER of the host",
    )
    parser.add_argument(
        "--detection", type=int, help="with --post: the id of the live run that was replayed"
    )
    parser.add_argument(
        "--live",
        help="with --post: an event file of the live run; its calls win over the stored rows",
    )


def finish(report: ReplayReport, write: Callable[[str], object]) -> None:
    """Print the message, then hand the report to the host's poster. A poster that cannot be
    imported or that raises is printed, and never fails the command."""
    write(report.message())
    path = conf.host_only("REPLAY_POSTER")
    if not path:
        write("not posted: no REPLAY_POSTER is set")
        return
    try:
        import_string(path.replace(":", "."))(report)
    except Exception as exc:
        write(f"not posted: {type(exc).__name__}: {exc}")
        return
    write("posted")
