"""Replay a recording through the whole watch path as if it were live.

``liftoff_replay <recording> --net ISO --backend dotted.path``

``<recording>`` is a directory of JPEG frames named by wall time (``20261220T135930Z.jpg``).
There is no default backend: you name one, so nothing live ever runs by accident. A backend you
write may call a model with your own key; the replies of a recording are the backend's business.

The recording goes through the modes runner (``run_modes_watch``): the file feed of
``sources.file`` (a frame is visible only at or before the simulated now), a simulated clock
that only the runner's own sleeps move, and the backend you name. A replay sleeps no real time
and waits for each look to finish, so a slow backend only makes the run longer. The calls print
with their frame time and their seconds from the first frame. ``--events-out FILE`` keeps the
event log for ``liftoff_replay_events``. The rows are rolled back at the end unless you pass
``--keep``; a kept row is marked ``progress.extra["replay"] = true``. By default the notifier is
a stub (nothing is sent or posted); ``--notify live`` prints the notice it would send.
``--notifier dotted.path`` names the host's own notifier (the three forms of ``--backend``): each
notice goes to it with ``replay=True``, and ``NOTIFY`` acts as ``live`` for the run. The replay
reads no speech: a recording is frames only, so the speech witness has no audio to hear. By
default the look witnesses run alone, as before. ``--witnesses all`` adds the clock, text, light
and motion witnesses (see ``REPLAYED_WITNESSES``); they use the backend's replies too, so a
backend that answers by call number needs the default. The
clock, text and wire witnesses poll on a timer; the replay gives each one the simulated clock for
that timer and waits for it, as it waits for a look (see ``_drive``). The light and motion wires
read only the newest seconds of the recording (``_RecentFeed``), as from a live feed.

``--post`` makes one summary of the replay against the live run and hands it to the host's
poster (``launch_liftoff.replay_command``), after the replay's transaction has ended. The live run
is the row of ``--detection``, never a row found by ``--key``: the replay makes its own row.
"""

from __future__ import annotations

import importlib
import inspect
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from django.conf import settings
from django.core.management.base import CommandError
from django.db import transaction
from django.test.utils import override_settings

from launch_liftoff import conf, replay_command, replay_runs
from launch_liftoff.engine.decider import LATE_LIMIT_S
from launch_liftoff.engine.eventlog import EventLogError, read_events, replay_calls
from launch_liftoff.engine.feeds import FrameFeedLike
from launch_liftoff.engine.registry import WitnessFactory
from launch_liftoff.engine.runner import (
    LIGHT,
    MOTION,
    WitnessContext,
    Witnesses,
    default_witnesses,
    engine_parts,
    run_modes_watch,
)
from launch_liftoff.engine.witnesses import clock as clock_witness
from launch_liftoff.engine.witnesses import stream_live as stream_live_witness
from launch_liftoff.engine.witnesses import text as text_witness
from launch_liftoff.engine.witnesses.clock import ClockWitness
from launch_liftoff.engine.witnesses.look import WITNESS as LOOK_NAME
from launch_liftoff.engine.witnesses.look import LookWitness
from launch_liftoff.engine.witnesses.speech import SPEECH
from launch_liftoff.engine.witnesses.text import TextWitness
from launch_liftoff.engine.witnesses.wires import WireWitness, wires_installed
from launch_liftoff.models import LiftoffDetection
from launch_liftoff.replay_report import ReplayCall, ReplayReport
from launch_liftoff.services import model_price
from launch_liftoff.sources.file import FileFrameSource, load_frames
from launch_liftoff.timeutil import iso
from launch_liftoff.types import (
    Deps,
    Frame,
    LaunchSpec,
    Notification,
    StreamRef,
    Tier,
    VisionReply,
)

LOOK_WITNESSES = ("look", "look_slow")
# Every witness a live watch can run (``default_witnesses``): the replay summary names each one
# that did not run.
LIVE_WITNESSES = (
    stream_live_witness.NAME,
    LOOK_NAME,
    "look_slow",
    clock_witness.NAME,
    text_witness.NAME,
    LIGHT,
    MOTION,
    SPEECH,
)
# The witnesses a replay never runs, each with its reason. (The speech witness is not changed
# without an audio replay.)
NEVER_REPLAYED = {
    stream_live_witness.NAME: "a recording has no live stream",
    SPEECH: "a recording has no audio",
}
# The witnesses a replay runs. The clock, text and wire witnesses poll on a timer
# (``stop.wait(every_s)``); ``_drive`` gives them the simulated clock for it.
REPLAYED_WITNESSES = tuple(name for name in LIVE_WITNESSES if name not in NEVER_REPLAYED)
STOP_POLL_S = 0.05  # real seconds between two looks of a sleeping witness at its stop flag
_wall = time.perf_counter  # the real-time clock that times a look; a test replaces it
SETTLE_TIMEOUT_S = 600.0  # real seconds to wait for one look; longer than the claude command's own


def _when(text: str) -> datetime:
    try:
        value = datetime.fromisoformat(text)
    except ValueError as exc:
        raise CommandError(f"Not an ISO 8601 time: {text!r}") from exc
    return value if value.tzinfo else value.replace(tzinfo=UTC)


NEAR_NOW_HOURS = 2  # a replay of a NET this close to the real time can meet a live watch


def _refuse_near_now(net: datetime, options) -> None:
    """A replay of a launch in its live window has no use, and without ``--keep`` its one open
    transaction could block the insert of a real watch of the same key."""
    if options["allow_near_now"]:
        return
    gap = abs((net - datetime.now(UTC)).total_seconds())
    if gap < NEAR_NOW_HOURS * 3600:
        raise CommandError(
            f"--net is within {NEAR_NOW_HOURS} hours of now: a live watch may run for it. "
            "Pass --allow-near-now to replay anyway."
        )


def _resolve(path: str, option: str = "--backend") -> Any:
    module_name, _, attr = path.replace(":", ".").rpartition(".")
    if not module_name:
        raise CommandError(f"{option} must be a dotted path such as package.module.name")
    try:
        return getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as exc:
        raise CommandError(f"Cannot import {option} {path!r}: {exc}") from exc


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
        self._count(tier, reply)
        return reply

    def _count(self, tier: Tier, reply: VisionReply) -> None:
        self.calls[tier] += 1
        self.tokens_in += reply.tokens_in
        self.tokens_out += reply.tokens_out
        self.cost += self._price(reply)

    @staticmethod
    def _price(reply: VisionReply) -> Decimal:
        return model_price(reply)


class _Tally(_Counting):
    """``_Counting`` for a backend that look threads call. It prices no reply, because pricing
    reads settings and a pool thread must not touch the database; the cost is the one the
    runner's meter saved in the row (``cost`` is set after the run). The counters take a lock.

    It also times each call to the backend in real (wall) time. The look that makes the call
    asks for that time (``waited_s``) on the same thread, right after the call, to stamp the
    arrival of its pulse; the simulated clock does not move while a look waits."""

    def __init__(self, inner: Any):
        super().__init__(inner)
        self._lock = threading.Lock()
        self._local = threading.local()

    def ask(self, *args: Any, **kwargs: Any) -> VisionReply:
        started = _wall()
        try:
            return super().ask(*args, **kwargs)
        finally:
            self._local.waited_s = _wall() - started

    def begin_look(self) -> None:
        """Forget the last wait of this thread: a look that makes no call waited 0 s."""
        self._local.waited_s = 0.0

    def waited_s(self) -> float:
        """The real seconds the last backend call on this thread took."""
        return getattr(self._local, "waited_s", 0.0)

    def _count(self, tier: Tier, reply: VisionReply) -> None:
        with self._lock:
            super()._count(tier, reply)

    @staticmethod
    def _price(reply: VisionReply) -> Decimal:
        return Decimal(0)


@dataclass(frozen=True)
class _Recording:
    directory: Path
    frames: list[Frame]
    net: datetime
    window_start: datetime
    window_end: datetime


def _spec(options, rec: _Recording, status: str | None = None) -> LaunchSpec:
    ref = StreamRef(kind=options["kind"], url=f"file://{rec.directory.name}")
    return LaunchSpec(
        key=options["key"],
        name=options["name"],
        net=rec.net,
        window_start=rec.window_start,
        window_end=rec.window_end,
        open=True,
        streams=(ref,),
        status=status,
    )


def _stop_at(rec: _Recording) -> datetime:
    """The simulated time after which the host drops the launch."""
    return rec.window_end + conf.get("GRACE") + timedelta(minutes=5)


def _override(options) -> dict[str, Any]:
    """The settings of a replay: the module on, NOTIFY as asked (``live`` when a notifier is
    named: a notifier that nothing calls would test nothing)."""
    return {
        **(getattr(settings, "LAUNCH_LIFTOFF", None) or {}),
        "ENABLED": True,
        "NOTIFY": "live" if options["notifier"] else options["notify"],
    }


# --- The modes engine: a replay that waits for its looks -------------------------------------


class _SubscribeFeed:
    """A feed that tells ``on_subscribe`` when a witness subscribes. The rest passes through."""

    def __init__(self, inner: FrameFeedLike, on_subscribe: Callable[[], None]):
        self._inner = inner
        self._on_subscribe = on_subscribe

    def latest(self, count: int, step_s: float, *, slack_s: float = 0.0) -> list[Frame]:
        return self._inner.latest(count, step_s, slack_s=slack_s)

    def newest_age_s(self) -> float | None:
        return self._inner.newest_age_s()

    def subscribe(self, callback: Callable[[Frame], None]) -> Callable[[], None]:
        remove = self._inner.subscribe(callback)
        self._on_subscribe()
        return remove


class _RecentFeed:
    """A replay feed that holds only its newest ``keep_s`` seconds, as a live feed holds only its
    newest frames. A wire witness reads each frame that its feed holds, and a file feed holds the
    whole recording: a wire that starts late would pulse all of it at once, and the decider drops
    a pulse that old as late."""

    def __init__(self, inner: FrameFeedLike, clock: Callable[[], datetime], keep_s: float):
        self._inner = inner
        self._clock = clock
        self._keep = timedelta(seconds=keep_s)

    def latest(self, count: int, step_s: float, *, slack_s: float = 0.0) -> list[Frame]:
        oldest = self._clock() - self._keep
        frames = self._inner.latest(count, step_s, slack_s=slack_s)
        return [frame for frame in frames if frame.taken_at >= oldest]


class _Settle:
    """What the replay waits for in real time before it moves the simulated clock.

    A live look runs on a pool thread and may answer late. A replay must not let the clock run
    ahead of an answer, or the result would change from run to run. So the replay waits until
    every started witness has subscribed to its feed and every look it began has ended. The wait
    is in real time and is the only one: the simulated clock never sleeps.
    """

    def __init__(self, timeout_s: float = SETTLE_TIMEOUT_S):
        self._timeout_s = timeout_s
        self._cond = threading.Condition()
        self._unsubscribed: set[object] = set()
        self._looks: dict[object, int] = {}
        self._busy: set[object] = set()  # driven witnesses that are not asleep (see ``_drive``)
        self._asleep: dict[object, datetime] = {}  # driven witness -> the simulated time it wakes

    def expect(self, witness: object) -> None:
        with self._cond:
            self._unsubscribed.add(witness)

    def subscribed(self, witness: object) -> None:
        with self._cond:
            self._unsubscribed.discard(witness)
            self._cond.notify_all()

    def look_begins(self, witness: object) -> None:
        with self._cond:
            self._looks[witness] = self._looks.get(witness, 0) + 1

    def look_ends(self, witness: object) -> None:
        with self._cond:
            self._looks[witness] = max(0, self._looks.get(witness, 0) - 1)
            self._cond.notify_all()

    def forget(self, witness: object) -> None:
        """The witness has stopped: looks it never finished will not finish."""
        with self._cond:
            self._unsubscribed.discard(witness)
            self._looks.pop(witness, None)
            self._busy.discard(witness)
            self._asleep.pop(witness, None)
            self._cond.notify_all()

    def expect_driver(self, witness: object) -> None:
        """A driven witness is about to start: it is busy until its first sleep."""
        with self._cond:
            self._busy.add(witness)

    def sleep_until(
        self, witness: object, until: datetime, now: Callable[[], datetime], stop: threading.Event
    ) -> bool:
        """Put a driven witness to sleep until the simulated time ``until`` (``release_due`` wakes
        it) or until ``stop`` is set. Return whether ``stop`` is set, like ``Event.wait``."""
        with self._cond:
            if until > now() and not stop.is_set():
                self._busy.discard(witness)
                self._asleep[witness] = until
                self._cond.notify_all()
                try:
                    while witness in self._asleep and not stop.is_set():
                        self._cond.wait(STOP_POLL_S)
                finally:
                    if self._asleep.pop(witness, None) is not None:
                        self._busy.add(witness)  # woken by the stop, not by the clock
        return stop.is_set()

    def release_due(self, now: datetime) -> None:
        """Wake the sleeping witnesses that are due at ``now``, one at a time and in a fixed order
        (wake time, then name), and wait for each to read and fall asleep again: the order of
        their pulses and model calls is then the same in each run."""
        while True:
            with self._cond:
                due = [
                    (until, getattr(witness, "name", ""), witness)
                    for witness, until in self._asleep.items()
                    if until <= now
                ]
                if not due:
                    return
                _, _, woken = min(due, key=lambda entry: entry[:2])
                del self._asleep[woken]
                self._busy.add(woken)
                self._cond.notify_all()
            self.wait()

    def wait(self) -> None:
        def quiet() -> bool:
            return not self._unsubscribed and not self._busy and not any(self._looks.values())

        with self._cond:
            if not self._cond.wait_for(quiet, self._timeout_s):
                raise CommandError(
                    f"A look or a witness did not settle in {self._timeout_s:.0f} s (real time)"
                )


def _instrument(witness: LookWitness, settle: _Settle, tally: _Tally | None = None) -> LookWitness:
    """Tell ``settle`` when this look witness subscribes, begins a look and ends one.

    With a ``tally``, the arrival time of each look pulse (``arrived_at``) is the simulated time
    plus the real seconds the backend call took, so the event file shows what a live watch would
    wait. ``frame_at`` and the simulated clock are not touched, so the calls do not change.

    The calls are put on the instance, so any look witness the runner builds is covered, the slow
    one of ``HOLD`` too, whatever its arguments. It uses four private names of ``LookWitness``
    (``_feed``, ``_frames_for``, ``_look_and_release``, ``_now``) and its ``look``; the replay
    tests fail if one is renamed.
    """
    settle.expect(witness)
    witness._feed = _SubscribeFeed(witness._feed, lambda: settle.subscribed(witness))
    frames_for, release, run = witness._frames_for, witness._look_and_release, witness.run

    def counted_frames_for(frame):
        picked = frames_for(frame)
        if picked is not None:
            settle.look_begins(witness)
        return picked

    def counted_release(room, frames, emit, stop) -> None:
        try:
            release(room, frames, emit, stop)
        finally:
            settle.look_ends(witness)

    def run_then_forget(emit, stop) -> None:
        try:
            run(emit, stop)
        finally:
            settle.forget(witness)

    witness._frames_for = counted_frames_for
    witness._look_and_release = counted_release
    witness.run = run_then_forget
    if tally is not None:
        _stamp_after_the_call(witness, "look", tally)
    return witness


def _stamp_after_the_call(witness: Any, method: str, tally: _Tally) -> None:
    """Make ``arrived_at`` the simulated time plus the real seconds that the backend call of
    ``witness.<method>`` took. A call of the method that asks nothing waited 0 s. It needs the
    witness to take ``arrived_at`` from ``_now``, as ``LookWitness`` and ``ClockWitness`` do."""
    now, inner = witness._now, getattr(witness, method)

    def timed(*args, **kwargs):
        tally.begin_look()
        return inner(*args, **kwargs)

    setattr(witness, method, timed)
    witness._now = lambda: now() + timedelta(seconds=tally.waited_s())


class _SimStop:
    """The stop flag a driven witness gets: ``is_set`` is the real one, but ``wait`` sleeps on the
    simulated clock, so a witness that polls with ``stop.wait(every_s)`` polls each ``every_s``
    of simulated time and no real time passes."""

    def __init__(
        self, stop: threading.Event, witness: object, settle: _Settle, clock: Callable[[], datetime]
    ):
        self._stop, self._witness, self._settle, self._clock = stop, witness, settle, clock

    def is_set(self) -> bool:
        return self._stop.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        if timeout is None:
            return self._stop.wait()
        until = self._clock() + timedelta(seconds=timeout)
        return self._settle.sleep_until(self._witness, until, self._clock, self._stop)


def _arrival_after_the_call(witness: ClockWitness | TextWitness, tally: _Tally) -> None:
    """The ``arrived_at`` of each pulse of a clock or text witness is the simulated time plus the
    real seconds its backend call took (as for a look: see ``_instrument``). A read that makes no
    call waited 0 s."""
    if isinstance(witness, ClockWitness):
        _stamp_after_the_call(witness, "step", tally)
        return
    read_once, pulse = witness.read_once, witness._pulse

    def timed_read(emit):
        tally.begin_look()
        return read_once(emit)

    def timed_pulse(*args, **kwargs):
        made = pulse(*args, **kwargs)
        return replace(made, arrived_at=made.arrived_at + timedelta(seconds=tally.waited_s()))

    witness.read_once = timed_read
    witness._pulse = timed_pulse


def _drive(
    witness: ClockWitness | TextWitness | WireWitness,
    settle: _Settle,
    clock: _SimClock,
    tally: _Tally | None = None,
) -> ClockWitness | TextWitness | WireWitness:
    """Run a polling witness on the simulated clock, and make the replay wait for it.

    The clock, text and wire witnesses poll with ``stop.wait(every_s)``. Here that wait is a sleep
    on the simulated clock (``_SimStop``): the clock wakes the witness when its time comes, one
    witness at a time, and waits until it has read and slept again, so a slow model call holds
    the clock as a slow look does. With a ``tally``, a clock or text pulse arrives after the
    real seconds of its call. A wire witness reads no frame older than the decider takes
    (``_RecentFeed``).

    It uses ``run``; for a wire witness ``_feed``; and, for the clock and text witnesses,
    ``step``, ``_now``, ``read_once`` and ``_pulse``. The replay tests fail if one is renamed.
    """
    if isinstance(witness, WireWitness):
        witness._feed = _RecentFeed(witness._feed, clock, LATE_LIMIT_S)
    settle.expect_driver(witness)
    run = witness.run

    def run_on_the_simulated_clock(emit, stop) -> None:
        try:
            run(emit, _SimStop(stop, witness, settle, clock))
        finally:
            settle.forget(witness)

    witness.run = run_on_the_simulated_clock
    if tally is not None and isinstance(witness, ClockWitness | TextWitness):
        _arrival_after_the_call(witness, tally)
    return witness


class _SimClock:
    """The simulated clock. ``sleep`` moves it one second at a time (a longer sleep is several
    steps) and, after each step, shows the new frames to the witnesses and waits for them."""

    def __init__(self, start: datetime, settle: _Settle):
        self.now = start
        self.feeds: list[Any] = []  # FileFeed objects: ``advance()`` shows the frames of now
        self._settle = settle

    def __call__(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        remaining = seconds
        while remaining > 0:
            step = min(1.0, remaining)
            remaining -= step
            self._settle.wait()  # a witness started in the last step must be listening
            self.now += timedelta(seconds=step)
            self._settle.release_due(self.now)
            for feed in self.feeds:
                feed.advance()
            self._settle.wait()


def _replay_witnesses(
    settle: _Settle,
    clock: _SimClock,
    tally: _Tally | None = None,
    names: tuple[str, ...] = REPLAYED_WITNESSES,
):
    """The witness builder of the replay: the runner's own, limited to ``names``, with each look
    witness instrumented and each clock, text or wire witness driven by the simulated clock."""

    def build(ctx: WitnessContext) -> Witnesses:
        built = default_witnesses(ctx)
        feed = built.feed
        if feed is None:
            return built
        feed.advance()  # the frames before now were never delivered: no witness listens yet
        if feed not in clock.feeds:
            clock.feeds.append(feed)

        def instrumented(factory: WitnessFactory) -> WitnessFactory:
            def make():
                witness = factory()
                if isinstance(witness, LookWitness):
                    return _instrument(witness, settle, tally)
                if isinstance(witness, ClockWitness | TextWitness | WireWitness):
                    return _drive(witness, settle, clock, tally)
                return witness

            return make

        factories = {name: instrumented(f) for name, f in built.factories.items() if name in names}
        return Witnesses(factories, feed)

    return build


@contextmanager
def _modes_backend(path: str, directory: Path) -> Iterator[Any]:
    """The backend named on the command line, in one of three forms: a class (made with no
    arguments, for example ``launch_liftoff.backends.claude_cli.ClaudeCliVision``), a function
    that takes the recording path and returns a backend, or a ready object with ``ask``.

    The command closes (``close()``, if the backend has one) what it built: the class and the
    function result, also after an error. It never closes a ready object: the caller owns it."""
    named = _resolve(path)
    built = inspect.isclass(named) or not hasattr(named, "ask")
    backend = (named() if inspect.isclass(named) else named(directory)) if built else named
    try:
        yield backend
    finally:
        close = getattr(backend, "close", None) if built else None
        if callable(close):
            close()


def _takes_no_arguments(named: Any) -> bool:
    """True for a function that needs no argument (a factory of notifiers)."""
    try:
        parameters = inspect.signature(named).parameters.values()
    except (TypeError, ValueError):
        return False
    return all(
        p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in parameters
    )


@contextmanager
def _named_notifier(path: str) -> Iterator[Callable[[Notification], None]]:
    """The notifier named by ``--notifier``, in the three forms of ``--backend``: a class (made
    with no arguments), a function that takes no argument and returns a notifier (called once),
    or a ready callable (a function of one notice, or an object with ``__call__``).

    The command closes (``close()``, if it has one) what it built, also after an error, and
    never a ready callable: the caller owns it."""
    named = _resolve(path, "--notifier")
    if not callable(named):
        raise CommandError(f"--notifier {path!r} is not callable")
    built = inspect.isclass(named) or _takes_no_arguments(named)
    notifier = named() if built else named
    if not callable(notifier):
        raise CommandError(f"--notifier {path!r} made {type(notifier).__name__}, not a callable")
    try:
        yield notifier
    finally:
        close = getattr(notifier, "close", None) if built else None
        if callable(close):
            close()


def _witnesses_run(choice: str) -> tuple[tuple[str, ...], str]:
    """The witnesses that ``--witnesses choice`` runs here, and the words for those it does
    not run, each group with its reason."""
    chosen = REPLAYED_WITNESSES if choice == "all" else LOOK_WITNESSES
    wires = wires_installed()
    run = tuple(name for name in chosen if wires or name not in (LIGHT, MOTION))
    skipped: dict[str, list[str]] = {}
    for name in LIVE_WITNESSES:
        if name in run:
            continue
        if name in NEVER_REPLAYED:
            reason = NEVER_REPLAYED[name]
        elif name in chosen:
            reason = "the wires extra is not installed"
        else:
            reason = f"--witnesses {choice}"
        skipped.setdefault(reason, []).append(name)
    return run, ", ".join(f"{', '.join(names)} ({why})" for why, names in skipped.items())


class Command(replay_command.ReplayCommand):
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
            "It does not limit a liftoff: a call comes near the NET or, with status Go, later "
            "(the late state, see the README).",
        )
        parser.add_argument(
            "--window-end",
            help="Launch window end (the watch stops after it plus the grace). "
            "Default: NET plus one hour. It does not limit a liftoff.",
        )
        parser.add_argument("--start", help="Simulated start time. Default: the first frame.")
        parser.add_argument("--notify", choices=["log", "live"], default="log")
        parser.add_argument(
            "--notifier",
            help="Dotted path to the host's notifier: a class (made with no arguments), a "
            "function with no arguments that returns a notifier, or a ready callable, for "
            "example myhost.notify.make_notifier. Each notice goes to it with replay=True, and "
            "NOTIFY acts as live. A notifier error is printed and the replay goes on.",
        )
        parser.add_argument(
            "--allow-near-now",
            action="store_true",
            help=f"Replay although --net is within {NEAR_NOW_HOURS} hours of the real time.",
        )
        parser.add_argument(
            "--witnesses",
            choices=["all", "look"],
            default="look",
            help="look (default): the look witnesses alone, as before. A recording whose "
            "replies are in call order (replies.json) needs this. all: also the clock, text, "
            "light and motion witnesses on the simulated clock (light and motion need the wires "
            "extra). It costs one clock read each "
            "2 s and one text read each 5 s of simulated time, and those reads use the "
            "backend's replies too (a real backend is paid for them). The stream_live and "
            "speech witnesses never run: a recording has no live stream and no audio.",
        )
        parser.add_argument("--key", default="replay")
        parser.add_argument("--name", default="Replay")
        parser.add_argument("--kind", choices=["youtube", "x"], default="youtube")
        parser.add_argument(
            "--truth", help="The real first climbing frame (ISO), to print the error."
        )
        parser.add_argument("--keep", action="store_true", help="Keep the rows in the database.")
        parser.add_argument(
            "--events-out",
            help="Write the event log to this new file, for liftoff_replay_events.",
        )
        parser.add_argument(
            "--status",
            default="Go for Launch",
            help="The Launch Library status the record holds.",
        )
        replay_command.add_post_arguments(parser)

    def handle(self, *args, **options):
        # The override below must win over the admin row, so the row is ignored here.
        with conf.ignore_admin():
            report = self._replay(options)
        if report is not None:  # outside the blocks above: a rolled-back replay still posts
            replay_command.finish(report, self.stdout.write)

    def _recording(self, options) -> _Recording:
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
        return _Recording(directory, frames, net, window_start, window_end)

    def _report(
        self, result, row, counting, finished_at, options, waited_s: float | None = None
    ) -> None:
        """``waited_s`` is the real seconds the look that made the
        call waited for the backend. It is added to the detection time and to the delay."""
        write = self.stdout.write
        confidence = f" ({row.confidence})" if row is not None and row.confidence else ""
        write(f"outcome: {result.outcome}{confidence}")
        write(f"steps: {result.steps}")
        seen = row.event_seen_at if row is not None else None
        ended = row.ended_at if row is not None else None
        if seen is not None:
            write(f"event_seen_at: {seen.isoformat()}")
        if ended is not None and waited_s is not None:
            ended += timedelta(seconds=waited_s)
        if ended is not None:
            write(f"detected_at: {ended.isoformat()}")
        if seen is not None and ended is not None:
            places = 0 if waited_s is None else 1
            write(f"delay_s: {(ended - seen).total_seconds():.{places}f}")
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

    # --- The replay -----------------------------------------------------------------------

    def _replay(self, options) -> ReplayReport | None:
        """Run the replay. With ``--post``, return its report."""
        rec = self._recording(options)
        _refuse_near_now(rec.net, options)
        out = Path(options["events_out"]) if options["events_out"] else None
        if out is not None and out.exists() and out.stat().st_size > 0:
            raise CommandError(f"--events-out file already holds events: {out}")
        # Before the run: a bad file costs no model call.
        live_file_calls = self._live_file_calls(options, engine_parts())
        with _modes_backend(options["backend"], rec.directory) as named:
            if options["notifier"] is None:
                return self._run_modes(
                    options, rec, out, _Tally(named), self._stub_notifier(), live_file_calls
                )
            with _named_notifier(options["notifier"]) as host_notifier:
                notifier = self._replay_notifier(host_notifier)
                return self._run_modes(options, rec, out, _Tally(named), notifier, live_file_calls)

    def _run_modes(
        self,
        options,
        rec: _Recording,
        out: Path | None,
        backend: _Tally,
        notifier: Callable[[Notification], None],
        live_file_calls: tuple[ReplayCall, ...] | None,
    ) -> ReplayReport | None:
        start = _when(options["start"]) if options["start"] else rec.frames[0].taken_at
        settle = _Settle()
        clock = _SimClock(start, settle)
        spec = _spec(options, rec, options["status"])
        stop_at = _stop_at(rec)

        def spec_for() -> LaunchSpec | None:
            return spec if clock() <= stop_at else None

        source = FileFrameSource(
            rec.frames,
            clock,
            kind=options["kind"],
            simulate_live=True,
            started_at=rec.net - timedelta(minutes=5),
        )
        deps = Deps(
            frame_sources=[source],
            vision=backend,
            clock=clock,
            notifier=notifier,
        )
        override = _override(options)
        if options["notifier"]:
            shown = f"{options['notifier']}, replay=True; NOTIFY=live"
        else:
            shown = f"stub, nothing is sent; NOTIFY={options['notify']}"
        self.stdout.write(f"engine: modes (notifier: {shown})")
        names, skipped = _witnesses_run(options["witnesses"])
        self.stdout.write(f"witnesses replayed: {', '.join(names)} (not {skipped})")
        with tempfile.TemporaryDirectory(prefix="liftoff-replay-") as scratch:
            events_path = out or Path(scratch) / "events.jsonl"
            events_path.parent.mkdir(parents=True, exist_ok=True)
            # With --keep the rows commit as a live watch commits them: nothing waits on the
            # replay and a live watch of the key sees the marked row. Without --keep one outer
            # transaction holds the run so it can roll back.
            outer = transaction.atomic() if not options["keep"] else nullcontext()
            with override_settings(LAUNCH_LIFTOFF=override), outer:
                result = run_modes_watch(
                    spec_for,
                    deps,
                    clock=clock,
                    sleep=clock.sleep,
                    witnesses=_replay_witnesses(settle, clock, backend, names),
                    event_path=events_path,
                    replay=True,
                    # Without --keep the detection row is not committed until the block ends, so the
                    # stored event writer (another thread, another connection) could not see it.
                    # The event file is the record of a replay.
                    store_events=False,
                )
                row = (
                    LiftoffDetection.objects.filter(launch_key=spec.key)
                    .order_by("-attempt")
                    .first()
                )
                if not options["keep"]:
                    transaction.set_rollback(True)
            backend.cost = row.cost_usd if row is not None else Decimal(0)
            waits, replayed, events_read = self._print_calls(
                events_path, rec.frames[0].taken_at, out is not None
            )
        seen = row.event_seen_at if row is not None else None
        self._report(result, row, backend, clock(), options, waited_s=waits.get(seen, 0.0))
        if not options["post"]:
            return None
        live = replay_runs.find_live_run(options["detection"], self._note)
        return replay_command.build_report(
            launch=options["name"],
            run=live,
            watched=replayed,
            end_reason=result.outcome or "none: the run gave no outcome",
            events_read=events_read,
            live_file_calls=live_file_calls,
            not_replayed=skipped,
        )

    def _replay_notifier(
        self, host_notifier: Callable[[Notification], None]
    ) -> Callable[[Notification], None]:
        """The host's notifier for a replay: each notice goes to it with ``replay=True``. An
        error is printed (type and text) and raised again, so the row keeps it in ``notify_error``
        as for a live watch; the claim stops the loop from sending twice, and the replay goes
        on."""

        def notifier(notification: Notification) -> None:
            notice = replace(notification, replay=True)
            self.stdout.write(
                f"notification: {notice.kind} to the host notifier "
                f"(sheet {len(notice.sheet or b'')} bytes, {len(notice.reasons)} reasons)"
            )
            try:
                host_notifier(notice)
            except Exception as exc:
                self.stdout.write(f"notifier error: {type(exc).__name__}: {exc}")
                raise

        return notifier

    def _stub_notifier(self) -> Callable[[Notification], None]:
        def notifier(notification: Notification) -> None:
            self.stdout.write(
                f"notification: {notification.kind} {notification.launch_name} "
                f"{notification.lag_note} {notification.detail}".strip()
            )

        return notifier

    def _print_calls(
        self, path: Path, first_frame: datetime, kept: bool
    ) -> tuple[dict[datetime, float], replay_runs.WatchedDecider, int]:
        """Replay the event file through a fresh decider and print each call with its frame time
        and its seconds from the first frame of the recording. The decider reads no clock, so
        these are the calls of the run. Returns, for each call time, the real seconds the look
        that brought the call waited (its ``arrived_at`` minus its ``frame_at``); the decider
        after the replay; and the number of events read."""
        try:
            events = read_events(path).events
            replayed = replay_runs.WatchedDecider(engine_parts().decider())
            calls = list(replay_calls(events, replayed))
        except EventLogError as exc:
            raise CommandError(f"Cannot read the event log: {exc}") from exc
        except Exception as exc:  # a tree's own error text could hold a pulse value
            raise CommandError(f"A decision tree failed: {type(exc).__name__}") from exc
        waits: dict[datetime, float] = {}
        for event, call in calls:
            pulse = event.pulse
            waits[call.at] = max(0.0, (pulse.arrived_at - pulse.frame_at).total_seconds())
            seconds = (call.at - first_frame).total_seconds()
            self.stdout.write(
                f"call: {call.kind} at {iso(call.at)} ({seconds:+.1f} s in the recording) "
                f"signals={','.join(call.signals)} seq={event.seq}"
            )
        if not calls:
            self.stdout.write("call: none")
        if kept:
            self.stdout.write(f"events: {len(events)} written to {path}")
        return waits, replayed, len(events)
