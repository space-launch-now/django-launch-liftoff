"""What the two replay commands share: their base class, and for ``--post`` the arguments, the
report and the hand-over to the host's poster.

``finish`` prints the message of a ``ReplayReport`` and hands the report to the host's poster,
the function that ``LAUNCH_LIFTOFF["REPLAY_POSTER"]`` names. It takes one ``ReplayReport`` and
raises when it cannot post.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from django.core.management.base import BaseCommand, CommandParser
from django.utils.module_loading import import_string

from launch_liftoff import conf
from launch_liftoff.engine.eventlog import EngineParts
from launch_liftoff.replay_report import ReplayCall, ReplayReport
from launch_liftoff.replay_runs import LiveRun, WatchedDecider, read_live_calls
from launch_liftoff.replay_version import module_version


class ReplayCommand(BaseCommand):
    """The base of the replay commands."""

    def _note(self, text: str) -> None:
        self.stderr.write(f"note: {text}")

    def _live_file_calls(
        self, options: dict[str, Any], parts: EngineParts, *, lenient: bool = False
    ) -> tuple[ReplayCall, ...] | None:
        """With ``--post``, the calls of the ``--live`` file; None without ``--post`` or a file.
        A command asks before its replay, so a bad file fails first."""
        if not (options["post"] and options["live"]):
            return None
        return read_live_calls(options["live"], parts, self._note, lenient=lenient)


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
