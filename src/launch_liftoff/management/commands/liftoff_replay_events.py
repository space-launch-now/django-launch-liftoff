"""Replay an event file through the decider and print each call with its time.

``liftoff_replay_events <file> [--engine package.module:function] [--detail] [--lenient]``

``<file>`` is a file of event JSON lines (one event per line) that the host wrote. The path is
always an argument: the repository holds no event file except hand-written test ones. The events
go to the decider in ``seq`` order, as in the live run, and the decider reads no clock, so the
calls are the live calls. Nothing here reads or writes the database.

The mode table and the decision trees come from one function, ``default_engine`` below. It
returns ``EngineParts``. Until the real trees are registered there (the watch runner, U18), the
default has none, so it can make no call; ``--engine`` names another function that returns
``EngineParts``. A pulse value is never printed; ``--detail`` also prints the ``detail`` of each
call, which a tree writes.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Collection
from dataclasses import dataclass

from django.core.management.base import BaseCommand, CommandError, CommandParser

from launch_liftoff.engine.decider import Decider
from launch_liftoff.engine.eventlog import EventLogError, read_events, replay_calls
from launch_liftoff.engine.modes import DEFAULT_ROWS, ModeError
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from launch_liftoff.timeutil import iso

__all__ = ["Command", "EngineParts", "default_engine"]


@dataclass(frozen=True)
class EngineParts:
    """What a decider is made of. The runner and this command build it the same way."""

    table: ModeTable
    trees: TreeRegistry
    params: EngineParams
    keep_latest: Collection[str] = ()

    def decider(self) -> Decider:
        return Decider(self.table, self.trees, self.params, keep_latest=self.keep_latest)


def _no_calls(window, mode, params):
    return []


def default_engine() -> EngineParts:
    """The default mode table and tree registry.

    U18 replaces this body: it registers the real trees (``pre_launch``, ``countdown``,
    ``hold``) and the ``keep_latest`` kinds of the record pulses. Until then each tree here
    returns nothing, so a replay with the default engine prints no call.
    """
    trees = TreeRegistry()
    for row in DEFAULT_ROWS:
        if row.tree is not None:
            trees.register(row.tree, _no_calls)
    return EngineParts(ModeTable(DEFAULT_ROWS, trees), trees, EngineParams())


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

    def handle(self, *args, **options) -> None:
        try:
            result = read_events(options["file"], lenient=options["lenient"])
        except EventLogError as exc:
            raise CommandError(str(exc)) from exc
        for note in result.notes:
            self.stderr.write(f"note: {note}")
        engine_fn = _resolve(options["engine"]) if options["engine"] else default_engine
        try:
            parts = engine_fn()
            decider = parts.decider()
        except ModeError as exc:
            raise CommandError(f"The engine is not usable: {exc}") from exc
        if not options["engine"]:
            self.stderr.write("note: the default engine has no decision trees; no calls can be made")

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

    @staticmethod
    def _line(seq: int, call, detail: bool) -> str:
        line = (
            f"{iso(call.at)} {call.kind} signals={','.join(call.signals)} "
            f"from_record={str(call.from_record).lower()} seq={seq}"
        )
        if detail:
            line += " detail=" + json.dumps(call.detail, sort_keys=True, separators=(",", ":"))
        return line
