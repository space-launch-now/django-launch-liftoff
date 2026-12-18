"""Replay an event file through the decider and print each call with its time.

``liftoff_replay_events <file> [--engine package.module:function] [--detail] [--lenient]``

``<file>`` is a file of event JSON lines (one event per line) that the host wrote. The path is
always an argument: the repository holds no event file except hand-written test ones. The events
go to the decider in ``seq`` order, as in the live run, and the decider reads no clock, so the
calls are the live calls. Without ``--post`` nothing here reads or writes the database.

The mode table and the decision trees come from one function, ``default_engine`` below. It
returns ``EngineParts``: the real mode table and trees of the modes runner, so the calls are the
live calls. ``--engine`` names another function that returns ``EngineParts``. A pulse value is
never printed; ``--detail`` also prints the ``detail`` of each call, which a tree writes.

``--post`` also makes one summary of the replay against the live run and hands it to the host's
poster (``launch_liftoff.replay_report``). It reads the live run's row and calls: the row of
``--detection``, or else the row that the file name ``<key>-a<attempt>.jsonl`` names.
"""

from __future__ import annotations

import importlib
import json

from django.core.management.base import BaseCommand, CommandError, CommandParser

from launch_liftoff import replay_report
from launch_liftoff.engine.eventlog import (
    EngineParts,
    EventLogError,
    read_events,
    replay_calls,
)
from launch_liftoff.engine.modes import ModeError
from launch_liftoff.timeutil import iso

__all__ = ["Command", "EngineParts", "default_engine"]


def default_engine() -> EngineParts:
    """The real mode table and decision trees: the ones the modes runner uses live."""
    from launch_liftoff.engine.runner import engine_parts

    return engine_parts()


def _resolve(path: str):
    module_name, _, attr = path.replace(":", ".").rpartition(".")
    if not module_name:
        raise CommandError("--engine must be a dotted path such as package.module:function")
    try:
        return getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as exc:
        raise CommandError(f"Cannot import --engine {path!r}: {exc}") from exc


class Command(BaseCommand):
    help = "Replay an event JSON-lines file through the decider and print each call."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("file", help="path of the event file (JSON lines)")
        parser.add_argument(
            "--engine",
            help="dotted path of a function that returns EngineParts "
            "(default: launch_liftoff's default_engine)",
        )
        parser.add_argument("--detail", action="store_true", help="print each call's detail")
        parser.add_argument(
            "--lenient", action="store_true", help="skip every bad line, not only a cut last line"
        )
        replay_report.add_post_arguments(parser)
        parser.add_argument("--name", help="with --post: the launch name in the summary")

    def handle(self, *args, **options) -> None:
        try:
            result = read_events(options["file"], lenient=options["lenient"])
        except EventLogError as exc:
            raise CommandError(str(exc)) from exc
        for note in result.notes:
            self._note(note)
        engine_fn = _resolve(options["engine"]) if options["engine"] else default_engine
        try:
            parts = engine_fn()
            decider = replay_report.WatchedDecider(parts.decider())
        except ModeError as exc:
            raise CommandError(f"The engine is not usable: {exc}") from exc
        live_file_calls = None
        if options["post"] and options["live"]:  # read first: a bad file fails before any output
            live_file_calls = replay_report.read_live_calls(
                options["live"], parts, self._note, lenient=options["lenient"]
            )

        count = 0
        try:
            for event, call in replay_calls(result.events, decider):
                count += 1
                self.stdout.write(self._line(event.seq, call, options["detail"]))
        except ModeError as exc:  # a tree broke its contract (TreeError)
            raise CommandError(f"The decider stopped: {exc}") from exc
        except Exception as exc:
            # A tree's own error text could hold a pulse value: name only the class.
            raise CommandError(f"A decision tree failed: {type(exc).__name__}") from exc
        self.stderr.write(
            f"{len(result.events)} events, {count} calls, mode {decider.mode}, "
            f"{decider.dropped_count} late events dropped"
        )
        if options["post"]:
            self._post(options, decider, len(result.events), live_file_calls)

    def _post(self, options, decider, events_read: int, live_file_calls) -> None:
        run = replay_report.find_live_run(options["detection"], self._note, options["file"])
        report = replay_report.ReplayReport(
            launch=options["name"] or run.launch_key or "unknown launch",
            attempt=run.attempt,
            detection_id=run.detection_id,
            module_version=replay_report.module_version(),
            calls=decider.calls,
            final_mode=decider.mode,
            end_reason=decider.end_reason,
            events_read=events_read,
            events_dropped=decider.dropped_count,
            live_calls=run.calls if live_file_calls is None else live_file_calls,
        )
        replay_report.finish(report, self.stdout.write)

    def _note(self, text: str) -> None:
        self.stderr.write(f"note: {text}")

    @staticmethod
    def _line(seq: int, call, detail: bool) -> str:
        line = (
            f"{iso(call.at)} {call.kind} signals={','.join(call.signals)} "
            f"from_record={str(call.from_record).lower()} seq={seq}"
        )
        if detail:
            line += " detail=" + json.dumps(call.detail, sort_keys=True, separators=(",", ":"))
        return line
