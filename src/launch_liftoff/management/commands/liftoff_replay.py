"""Replay a recording through the whole watch path as if it were live.

``liftoff_replay <recording> --net ISO --backend dotted.path``

``<recording>`` is a directory of JPEG frames named by wall time (``20261220T135930Z.jpg``)
and, for the recorded backend, a ``replies.json`` file. There is no default backend: you name
one, so nothing live ever runs by accident. The function
``launch_liftoff.testing.recorded_vision_from_directory`` replays recorded replies; a
backend you write may call a model with your own key.

Strict no look-ahead: the file source reveals only frames up to the simulated now, and the
simulated clock moves only by the watch's own sleeps. ``--transcript FILE`` adds speech: a JSON
list of timed segments (``start_s``, ``end_s``, ``text``, seconds from the first frame). The
watch hears only the segments that end at or before the simulated now. The rows are rolled
back at the end unless you pass ``--keep``. No notifier of the host runs: ``--notify log``
writes the rows, ``--notify live`` also prints each notification.
"""

from __future__ import annotations

import importlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.test.utils import override_settings

from launch_liftoff import conf
from launch_liftoff.models import LiftoffDetection
from launch_liftoff.services import model_price, watch_launch
from launch_liftoff.sources.file import FileFrameSource, load_frames
from launch_liftoff.testing import TranscriptFrameSource, TranscriptTranscriber, load_transcript
from launch_liftoff.types import Deps, LaunchSpec, Notification, StreamRef, Tier, VisionReply


def _when(text: str) -> datetime:
    try:
        value = datetime.fromisoformat(text)
    except ValueError as exc:
        raise CommandError(f"Not an ISO 8601 time: {text!r}") from exc
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _resolve(path: str) -> Any:
    module_name, _, attr = path.replace(":", ".").rpartition(".")
    if not module_name:
        raise CommandError("--backend must be a dotted path such as package.module.name")
    try:
        return getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as exc:
        raise CommandError(f"Cannot import --backend {path!r}: {exc}") from exc


class _Counting:
    """Wrap a backend and count calls, tokens and cost."""

    def __init__(self, inner: Any):
        self.inner = inner
        self.calls = {"fast": 0, "strong": 0}
        self.tokens_in = 0
        self.tokens_out = 0
        self.cost = Decimal(0)

    def ask(
        self,
        image: bytes,
        prompt: str,
        tier: Tier,
        max_tokens: int | None = None,
        thinking: dict[str, Any] | None = None,
    ) -> VisionReply:
        options = {"max_tokens": max_tokens, "thinking": thinking}
        reply = self.inner.ask(image, prompt, tier, **{k: v for k, v in options.items() if v})
        self.calls[tier] += 1
        self.tokens_in += reply.tokens_in
        self.tokens_out += reply.tokens_out
        self.cost += model_price(reply)
        return reply


class Command(BaseCommand):
    help = "Replay a recording through the liftoff watch with a named backend and print the delay."

    def add_arguments(self, parser):
        parser.add_argument("recording", help="A directory of JPEG frames named by wall time.")
        parser.add_argument("--net", required=True, help="NET, ISO 8601 (UTC when no offset).")
        parser.add_argument(
            "--backend",
            required=True,
            help="Dotted path to a vision backend, or to a function that takes the recording "
            "path and returns one, for example "
            "launch_liftoff.testing.recorded_vision_from_directory",
        )
        parser.add_argument(
            "--window-start",
            help="Launch window start (the watch starts from it). Default: NET. "
            "It does not limit a liftoff: that is NET minus 2 to plus 2 minutes.",
        )
        parser.add_argument(
            "--window-end",
            help="Launch window end (the watch stops after it plus the grace). "
            "Default: NET plus one hour. It does not limit a liftoff.",
        )
        parser.add_argument("--start", help="Simulated start time. Default: the first frame.")
        parser.add_argument("--notify", choices=["log", "live"], default="log")
        parser.add_argument("--key", default="replay")
        parser.add_argument("--name", default="Replay")
        parser.add_argument("--kind", choices=["youtube", "x"], default="youtube")
        parser.add_argument(
            "--truth", help="The real first climbing frame (ISO), to print the error."
        )
        parser.add_argument(
            "--transcript",
            help="A JSON transcript (timed segments, seconds from the first frame). The watch "
            "hears each segment only after it ends, as if the speech were live.",
        )
        parser.add_argument("--keep", action="store_true", help="Keep the rows in the database.")

    def handle(self, *args, **options):
        # The override below must win over the admin row, so the row is ignored here.
        with conf.ignore_admin():
            self._replay(options)

    def _replay(self, options):
        directory = Path(options["recording"])
        if not directory.is_dir():
            raise CommandError(f"Not a directory: {directory}")
        frames = load_frames(directory)
        if not frames:
            raise CommandError(f"No JPEG frames in {directory}")
        net = _when(options["net"])
        window_start = _when(options["window_start"]) if options["window_start"] else net
        window_end = (
            _when(options["window_end"]) if options["window_end"] else net + timedelta(hours=1)
        )
        clock_state = {"now": _when(options["start"]) if options["start"] else frames[0].taken_at}

        def clock() -> datetime:
            return clock_state["now"]

        def sleep(seconds: float) -> None:
            clock_state["now"] += timedelta(seconds=seconds)

        backend = _resolve(options["backend"])
        if not hasattr(backend, "ask"):
            backend = backend(directory)
        counting = _Counting(backend)
        notices: list[Notification] = []

        def notifier(notification: Notification) -> None:
            notices.append(notification)
            self.stdout.write(
                f"notification: {notification.kind} {notification.launch_name} "
                f"{notification.lag_note} {notification.detail}".strip()
            )

        ref = StreamRef(kind=options["kind"], url=f"file://{directory.name}")
        spec = LaunchSpec(
            key=options["key"],
            name=options["name"],
            net=net,
            window_start=window_start,
            window_end=window_end,
            open=True,
            streams=(ref,),
        )
        stop_at = window_end + conf.get("GRACE") + timedelta(minutes=5)

        def spec_for() -> LaunchSpec | None:
            return spec if clock_state["now"] <= stop_at else None

        source = FileFrameSource(
            frames,
            clock,
            kind=options["kind"],
            simulate_live=True,
            started_at=net - timedelta(minutes=5),
        )
        transcriber = None
        if options["transcript"]:
            try:
                segments = load_transcript(options["transcript"])
            except (OSError, ValueError, KeyError) as exc:
                raise CommandError(f"Cannot read --transcript: {exc}") from exc
            transcriber = TranscriptTranscriber(segments, frames[0].taken_at, clock)
            source = TranscriptFrameSource(source, clock)
        deps = Deps(
            frame_sources=[source],
            vision=counting,
            clock=clock,
            transcriber=transcriber,
            notifier=notifier,
        )
        override = {
            **(getattr(settings, "LAUNCH_LIFTOFF", None) or {}),
            "ENABLED": True,
            "NOTIFY": options["notify"],
        }
        with override_settings(LAUNCH_LIFTOFF=override), transaction.atomic():
            result = watch_launch(spec_for, deps, clock=clock, sleep=sleep)
            row = LiftoffDetection.objects.filter(launch_key=spec.key).order_by("-attempt").first()
            if not options["keep"]:
                transaction.set_rollback(True)
        self._report(result, row, counting, clock_state["now"], options)

    def _report(self, result, row, counting, finished_at, options) -> None:
        write = self.stdout.write
        confidence = f" ({row.confidence})" if row is not None and row.confidence else ""
        write(f"outcome: {result.outcome}{confidence}")
        write(f"steps: {result.steps}")
        seen = row.event_seen_at if row is not None else None
        ended = row.ended_at if row is not None else None
        if seen is not None:
            write(f"event_seen_at: {seen.isoformat()}")
        if ended is not None:
            write(f"detected_at: {ended.isoformat()}")
        if seen is not None and ended is not None:
            write(f"delay_s: {(ended - seen).total_seconds():.0f}")
        if seen is not None and options["truth"]:
            error = (seen - _when(options["truth"])).total_seconds()
            write(f"first_climb_error_s: {error:.0f}")
        write(
            f"calls: {sum(counting.calls.values())} "
            f"(fast {counting.calls['fast']}, strong {counting.calls['strong']})"
        )
        write(f"tokens_in: {counting.tokens_in}")
        write(f"tokens_out: {counting.tokens_out}")
        write(f"cost_usd: {counting.cost:.6f}")
        if not options["keep"]:
            write("rows rolled back (use --keep to save them)")
