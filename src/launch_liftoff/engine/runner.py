"""The watch runner of the modes engine (build plan U18).

``run_modes_watch`` joins the parts that earlier units built into one watch for one launch:

* the row, the lease, the stream search and the notice (``persist.WatchRow``);
* the witnesses of the current mode, each on a thread of its own (``witness.WitnessGroup``);
* the record sampler and the ticker (U8), run by the loop thread;
* the intake, the decider and the decision trees (U6, U10, U16, U17, U19 and the ``COUNTDOWN``
  tree);
* the event file (U30), when the host gives a path;
* the stored event log and the stored calls (U32): every event goes to a writer thread that fills
  ``LiftoffWitnessEvent``, and each liftoff, hold and scrub call writes one ``LiftoffCall`` row.

Each second the loop thread reads ``spec_for()``, puts the record pulses and the tick in the
intake, takes every queued event, writes it to the event file and the stored log, feeds it to
the decider and acts on each action. The loop thread is the only thread that touches the
database, except the stored event writer (thread ``liftoff-eventstore``), which closes its
connection when it ends. Every way out of the loop (a result, a stop, an exception) stops all
witnesses and closes the event writers.

A scrub in any mode (Tasks#1862). The first called-off read of the speech witness, in any mode, is
a ``scrub_pending`` call (``trees/scrub.py``): a notice "Scrub called (not confirmed)" with the
heard words, and the watch goes to ``HOLD`` and goes on. A second signal gives the ``scrub`` call;
the count on again gives a ``count_resumed`` call ("Count resumed") and ``COUNTDOWN``. Both new
calls are notes (no ``LiftoffCall`` row) and ride on a hold event row: the notice form is a marker
in ``progress["extra"]["event_notices"]``. While a scrub is open the loop starts the look of
``COUNTDOWN`` in ``HOLD`` beside the slow look (``_wanted``), and a stream that is lost ends
the watch in ``HOLD`` only when the source says the broadcast ended. The loop also asks the speech
witness for a read at once when a witness sees a strange event (``_request_reads``). A watch that
ends because the stream is gone first has the speech witness read the words that no read held
(``_hear_last_words``).

What a call does here (unit U20). ``liftoff`` ends the row with outcome ``liftoff`` and sends the
one notice, with the frame time of the call as the liftoff time. ``scrub`` does the same with
outcome ``scrub`` and the level of the call. ``hold`` writes one event row and sends one hold
notice (a second hold is a second row); leaving ``HOLD`` resolves the open holds. A hold after a
count that ran for less than ``SAME_HOLD_COUNT_RAN_S`` is the same hold: no call and no notice,
and the row of the first one is open again (Tasks#2155). So is a hold less than
``SAME_HOLD_AFTER_LOOK_S`` after a slow look alone opened the count: a yes on old footage while
the clock stands must not give a second notice (Tasks#2175). The watch
goes on after a hold. ``climb_out_of_span`` is logged and never a notice. A mode change starts
and stops witnesses.
A call has no level of its own (U29, D35): each call the runner takes goes into
``progress["extra"]["engine"]["calls"]`` with its kind, its frame time and the state of the light
and motion wires at that time (the newest pulse at or before it: ``true``, ``false``, or ``null``
when the wire never pulsed). The row of a liftoff and of a scrub keeps its level
(``persist.liftoff_level``).
The same pair goes to the columns ``wire_light`` and ``wire_motion`` of the call row (U32). The
``progress`` list stays on purpose: the table holds only the three kinds of ``CallKind``, and the
list also keeps a call of any other kind (the ``wires_blind_exit`` note of the tree), which has no
row, and it is the only record of a call in a run with ``store_events=False``.
``EndWatch`` ends the row with an outcome the module already has (see ``outcome_for_end``).

The truth tracker and the scorer (U33, U34). The loop reads the spec each second anyway, and the
tracker (``truth.py``) turns each change of status or NET into a ``LiftoffTruth`` row. A liftoff
call still ends the row and sends the one notice at once; the watch then stops its witnesses and
writers and goes on reading the spec, and nothing else, while the tail is open (until the In Flight
row, a final status, or ``TRUTH_TAIL_S``). At the end the tracker reads once more and the runner
scores the detection once (``score_detection``, rule ``d37-v1``). A fault of the tracker or the
scorer is logged and changes nothing. A stop ends an open tail early. ``store_events=False``
turns the tracker, the tail and the scorer off with the stored writers: the replay rolls its
database work back.

The stream is searched for only while none is bound (see ``_ensure_stream``): the 30 s probe of
the live check must never stop the loop in the countdown.

The host turns the engine on with ``register_modes_engine()`` and ``watch_launch(...,
engine="modes")``.
"""

from __future__ import annotations

import logging
import re
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Any

from launch_liftoff import conf
from launch_liftoff.engine import hook
from launch_liftoff.engine.actions import Action, Call, EndWatch, EnterMode
from launch_liftoff.engine.commentary import HeardLog
from launch_liftoff.engine.decider import Decider, ModeState, TreeError
from launch_liftoff.engine.eventlog import EngineParts, EventLogError, EventWriter, read_events
from launch_liftoff.engine.evidence import (
    EVIDENCE_WITNESSES,
    HOLD_SHEET_MAX_BYTES,
    Evidence,
    gather,
)
from launch_liftoff.engine.feeds import OK, FrameFeedLike
from launch_liftoff.engine.intake import Intake
from launch_liftoff.engine.modes import COUNTDOWN, DEFAULT_ROWS, ENDED, HOLD, ModeError
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.persist import WatchRow
from launch_liftoff.engine.pulses import Event, Pulse, Sequencer
from launch_liftoff.engine.read_requests import ReadRequester
from launch_liftoff.engine.registry import WitnessFactory, WitnessRegistry
from launch_liftoff.engine.speech_read import HeardWord
from launch_liftoff.engine.spend import SpendMeter, UsageMeter
from launch_liftoff.engine.statuses import IN_FLIGHT, is_in_flight
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from launch_liftoff.engine.trees import countdown, hold, prelaunch, scrub, signals
from launch_liftoff.engine.witness import ERROR_KIND, WitnessGroup
from launch_liftoff.engine.witnesses import clock as clock_witness
from launch_liftoff.engine.witnesses import stream_live as stream_live_witness
from launch_liftoff.engine.witnesses import text as text_witness
from launch_liftoff.engine.witnesses.look import LOOK_ERROR, LOOK_KIND, LookWitness
from launch_liftoff.engine.witnesses.record import RecordSampler
from launch_liftoff.engine.witnesses.speech import SPEECH, ReadTrigger, speech_factory
from launch_liftoff.engine.witnesses.tick import Ticker
from launch_liftoff.engine.witnesses.wires import (
    FPS,
    blind_kind,
    light_factory,
    motion_factory,
    wires_installed,
)
from launch_liftoff.errors import BudgetExceeded, NotLive, StreamError, StreamRefused
from launch_liftoff.language import language_note
from launch_liftoff.mode_changes import (
    ENGINE_WITNESS,
    MODE_CHANGES_KEY,
    MODE_KIND,
    SCRUB_OPEN_KEY,
    append_change,
    is_repeat,
    make_change,
    saved_changes,
)
from launch_liftoff.scorer import score_detection
from launch_liftoff.timeutil import iso, parse_iso, to_utc, utc_or_none
from launch_liftoff.truth import TruthTracker
from launch_liftoff.types import (
    NO_RESULT_OUTCOMES,
    Deps,
    Frame,
    LaunchSpec,
    LiveStream,
    SpokenLanguage,
    WatchResult,
)

__all__ = [
    "CHECKPOINT_EVERY_S",
    "LOOP_STEP_S",
    "SCORE_RULE",
    "TREE_ERRORS_MAX",
    "WitnessContext",
    "Witnesses",
    "default_witnesses",
    "engine_parts",
    "make_runner",
    "outcome_for_end",
    "register_modes_engine",
    "run_modes_watch",
]

logger = logging.getLogger(__name__)

LOOP_STEP_S = 1.0  # the loop wakes once each second (the tick, the record, the queue)
CHECKPOINT_EVERY_S = 15.0  # how often the engine state, the cost and the lease are saved
# Guess: a tree that breaks its contract on this many events in a row ends the watch. One bad
# event stays in the 30 s window, so every feed in that time can raise again (about two events a
# second): the limit must be above that, or a single bad event would end a good watch.
TREE_ERRORS_MAX = 100
TREE_ERROR_OUTCOME = "vision_failed"  # the one existing outcome that says "the detector failed"
# Two holds with the count on for less than this between them are one hold (Tasks#2155): a clock
# set back to a recycle point runs for some seconds and stops again. A guess: "about 20 s".
SAME_HOLD_COUNT_RAN_S = 20.0
# A hold this soon after a slow look alone ended the last one is that hold (Tasks#2175): the look
# may have seen old footage, and the user was told of no resume. A guess: on ``ift2`` the watch
# held again 54 s after such a look. Over it, a new hold is told, also when the look was wrong.
SAME_HOLD_AFTER_LOOK_S = 120.0

CALL_LIFTOFF = countdown.CALL_LIFTOFF
CALL_SCRUB = hold.CALL_SCRUB
CALL_HOLD = signals.CALL_HOLD
CALL_SCRUB_PENDING = scrub.CALL_SCRUB_PENDING
CALL_COUNT_RESUMED = scrub.CALL_COUNT_RESUMED
# The calls that open an event row with a notice of their own (a hold row with a marker).
_NOTICE_CALLS = (CALL_SCRUB_PENDING, CALL_COUNT_RESUMED)
SCRUB_NOT_CONFIRMED = "Scrub called, not confirmed."  # the start of a no-result detail
_FINAL_CALLS = (CALL_LIFTOFF, CALL_SCRUB)  # the calls that end the row and send its notice
IN_FLIGHT_LIMIT_DETAIL = "no liftoff call within the limit after In Flight"
_END_OUTCOMES = {
    "net_moved": "net_moved",
    "stream_ended": "stream_ended",
    "timeout": "timeout",
    "host_closed": "host_closed",
    "window_closed": "window_closed",
}


# U28 (guess G21): a status exit ends the row as ``host_closed`` and the limit after In Flight
# ends it as ``timeout``; no new outcome value.
STATUS_EXIT_OUTCOME = "host_closed"
IN_FLIGHT_LIMIT_OUTCOME = "timeout"
END_LIFTOFF = "liftoff"
END_IN_FLIGHT_LIMIT = "in_flight_limit"
LIGHT, MOTION = countdown.WIRE_NAMES
OPEN_SCRUB_LOOK = "look"  # the look of COUNTDOWN, which HOLD runs while a scrub is open
STORE_CLOSE_S = 5.0  # how long the end of a watch waits for the stored log to drain
SCORE_RULE = "d37-v1"  # the rule version of the scorer (D37)
STREAM_LOST_OUTCOME = "stream_ended"  # the outcome for a stream that ends
DECIDER_NAME = "modes"  # the name of the decider whose calls go to the notifier (T2 ``decider``)
FEEDS_SIGNAL = "feeds:"  # a signal of a call made while a feed was dead or stalled
MODEL_CALLS_KEY = "model_calls"  # ``progress["extra"]["engine"]`` holds the model calls so far
_WIRE_KEEP = (
    240  # pulses kept for each wire: two minutes at two pulses a second, the most one gives
)
# Frames a second of the feed the light and motion wires read: the rate they were tuned at. The
# look keeps its own feed at the look rate (Tasks#1951).
WIRE_FEED_FPS = FPS
_BLIND_KEEP = 20  # blind spans kept for each wire
_FROM_START = datetime.min.replace(tzinfo=UTC)  # a wire blind before its first frame
PULSE_MEMORY_MAX = 600  # pulses kept for the notice of a call: about ten minutes of looks
ALL_FRAMES = 100_000  # ``feed.latest(ALL_FRAMES, 0.0)``: every frame the feed holds
_URL = re.compile(r"\b\w+://\S+")
_LOG_DETAIL_CHARS = 120


def outcome_for_end(reason: str) -> str:
    """The row outcome for the reason of an ``EndWatch``. Only outcomes the module has.

    A status exit (``status_exit:<status>``) gives ``host_closed``. A reason that this table does
    not know ends as ``window_closed`` (a retryable no-result)."""
    if signals.status_of_reason(reason) is not None:
        return STATUS_EXIT_OUTCOME
    return _END_OUTCOMES.get(reason, "window_closed")


# --- The trees and the table ----------------------------------------------------------------


def _same_hold(mode: ModeState, hold_call: Call) -> bool:
    """True when ``hold_call`` is the hold that the watch just left: it came to ``COUNTDOWN``
    from ``HOLD`` less than ``SAME_HOLD_COUNT_RAN_S`` before (``SAME_HOLD_AFTER_LOOK_S`` when a
    slow look alone made that move), and the last thing told of the count was a hold. After a
    ``count_resumed`` notice the next hold is told."""
    if mode.name != COUNTDOWN or mode.came_from != HOLD:
        return False
    limit = SAME_HOLD_AFTER_LOOK_S if mode.came_by == hold.SIGNAL_LOOK else SAME_HOLD_COUNT_RAN_S
    if (hold_call.at - mode.entered_at).total_seconds() >= limit:
        return False
    told = [c.kind for c in mode.calls if c.kind in (CALL_HOLD, CALL_COUNT_RESUMED)]
    return told[-1:] == [CALL_HOLD]


def _hold_rule(window, mode, params):  # noqa: ANN001, ARG001  the shape of a tree
    actions = signals.hold_exit(window, mode)
    if actions and _same_hold(mode, actions[0]):
        return actions[1:]  # the move to HOLD with no call
    return actions


def _hold_tree_with_status_exit(trees: TreeRegistry) -> None:
    """Register the ``HOLD`` tree behind the status exit, without editing ``trees/hold.py``.

    ``hold.register`` fills a scratch registry; its tree is read back and joined."""
    scratch = TreeRegistry()
    hold.register(scratch)
    trees.register(
        hold.TREE_NAME, prelaunch.compose(signals.status_exit, scratch.get(hold.TREE_NAME))
    )


def engine_parts(params: EngineParams | None = None) -> EngineParts:
    """The real mode table, the three trees joined, and the kinds the decider must keep.

    ``PRE_LAUNCH``, ``COUNTDOWN`` and ``HOLD`` try the status exit first (U28, D33): a record
    that says Success, Failure, Partial Failure, TBD or TBC ends the watch before any hold call or
    liftoff in the same run (a hold call for a launch the record has closed is of no use). A Hold
    status is no end status, so it still reaches the hold exit. ``PRE_LAUNCH`` and ``COUNTDOWN``
    then try the hold exit (a hold wins over the time rule and over a liftoff in the same run).
    The live runner and ``liftoff_replay_events`` both build their decider from this one
    function, so a replay gives the live calls.
    """
    params = params or EngineParams()
    trees = TreeRegistry()
    # The scrub notice rule comes before the hold rule: words that call the attempt off are a
    # scrub that is not confirmed, and the first of them gives the call and the move to HOLD.
    prelaunch.register(trees, rules=[signals.status_exit, scrub.pending_rule, _hold_rule])
    trees.register(
        countdown.TREE_NAME,
        prelaunch.compose(
            signals.status_exit, scrub.pending_rule, _hold_rule, countdown.countdown_tree
        ),
    )
    _hold_tree_with_status_exit(trees)
    keep_latest = tuple(
        dict.fromkeys((*prelaunch.KEEP_LATEST, *countdown.KEEP_LATEST_KINDS, *hold.KEEP_LATEST))
    )
    return EngineParts(ModeTable(DEFAULT_ROWS, trees), trees, params, keep_latest)


@dataclass
class _BlindSpan:
    """One time a wire's feed was blind: from ``since`` (frame time of its last frame) until the
    next state pulse (``until``; None while it lasts)."""

    since: datetime
    state: str
    until: datetime | None = None

    def covers(self, when: datetime) -> bool:
        return self.since < when and (self.until is None or when < self.until)


class _WireLog:
    """The ``light`` and ``motion`` pulses the loop has seen, to read the wire state at a call.

    It also keeps when each wire was blind (its feed stalled or ended, Tasks#1960): from the
    ``since`` of the first ``<wire>.blind`` pulse until the next state pulse of that wire."""

    def __init__(self) -> None:
        self._seen: dict[str, deque[Pulse]] = {
            name: deque(maxlen=_WIRE_KEEP) for name in countdown.WIRE_NAMES
        }
        self._blind: dict[str, deque[_BlindSpan]] = {
            name: deque(maxlen=_BLIND_KEEP) for name in countdown.WIRE_NAMES
        }

    def note(self, pulse: Pulse) -> None:
        name = pulse.witness
        if name not in self._seen:
            return
        if pulse.kind == name:
            self._seen[name].append(pulse)
            spans = self._blind[name]
            if spans and spans[-1].until is None:
                spans[-1].until = pulse.frame_at
        elif pulse.kind == blind_kind(name):
            self._open_blind(name, pulse)

    def _open_blind(self, name: str, pulse: Pulse) -> None:
        state = str(pulse.value.get("state") or "stalled")
        spans = self._blind[name]
        if spans and spans[-1].until is None:
            spans[-1].state = state  # already blind: only the state may have changed
            return
        try:
            since = parse_iso(pulse.value["since"]) if pulse.value.get("since") else _FROM_START
        except (TypeError, ValueError):
            since = _FROM_START
        spans.append(_BlindSpan(since, state))

    def blind_now(self) -> dict[str, str]:
        """The wires that are blind now, each with its state (``stalled`` or ``ended``)."""
        return {name: s[-1].state for name, s in self._blind.items() if s and s[-1].until is None}

    def at(self, when: datetime) -> dict[str, bool | None]:
        """For each wire: ``on`` of its newest pulse with a frame time at or before ``when``;
        None when it has none (the witness did not run, or had not pulsed yet) or when its feed
        was blind at ``when`` (it has no pulse since the feed went blind)."""
        state: dict[str, bool | None] = {}
        for name, pulses in self._seen.items():
            newest = countdown.newest_wire_pulse((p for p in pulses if p.frame_at <= when), name)
            blind = any(span.covers(when) for span in self._blind[name])
            state[name] = (
                None if newest is None or blind else newest.value.get(countdown.WIRE_ON_KEY) is True
            )
        return state


# --- The witnesses ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WitnessContext:
    """What a witness builder gets for one stream."""

    stream: LiveStream
    deps: Deps
    params: EngineParams
    meter: SpendMeter
    clock: Callable[[], datetime]
    # Called after each listen with the words the speech witness keeps and the end of the audio
    # it heard (``SpeechWitness``).
    on_heard: Callable[[list[HeardWord], datetime | None], None] | None = None
    # Called with the cause when the audio ended for good (``SpeechWitness``).
    on_audio_end: Callable[[str], None] | None = None
    # Called with the language verdict of the audio when it changes (``SpeechWitness``).
    on_language: Callable[[SpokenLanguage], None] | None = None
    # The hand that asks the speech witness for a read at once (``ReadTrigger``).
    read_trigger: ReadTrigger | None = None


@dataclass(frozen=True)
class Witnesses:
    """Factories by witness name, and the frame feed behind them (None when there is none; the
    runner reads its ``ended`` flag)."""

    factories: Mapping[str, WitnessFactory]
    feed: FrameFeedLike | None = None


WitnessBuilder = Callable[[WitnessContext], Witnesses]


def _charge(meter: SpendMeter) -> Callable[[Any], None]:
    """A reply hook that adds the cost of one model reply to the shared meter."""

    def charge(reply: Any) -> None:
        meter.begin()
        meter.end(reply)

    return charge


def _speech_witness(ctx: WitnessContext) -> WitnessFactory | None:
    """The speech factory, or None (with one warning) when the stream has no audio path or the
    host has no transcriber (the ``whisper`` extra is optional)."""
    audio = getattr(ctx.stream, "audio", None)
    if audio is None:
        logger.warning("the stream has no audio; the speech witness does not run")
        return None
    if ctx.deps.transcriber is None:
        logger.warning("the host has no transcriber; the speech witness does not run")
        return None
    return speech_factory(
        audio,
        ctx.deps.transcriber,
        ctx.deps.vision,
        params=ctx.params,
        now=ctx.clock,
        on_heard=ctx.on_heard,
        on_audio_end=ctx.on_audio_end,
        on_language=ctx.on_language,
        trigger=ctx.read_trigger,
    )


def _log_first_frame(label: str, feed: FrameFeedLike) -> None:
    """Log once, at info level, the time of the first frame of ``feed``: the next live watch then
    shows the offset between the look feed and the wire feed."""
    remove: list[Callable[[], None]] = []

    def seen(frame: Frame) -> None:
        if remove:
            remove.pop()()
            logger.info("first frame of the %s feed at %s", label, iso(frame.taken_at))

    remove.append(feed.subscribe(seen))


def _feed_lost_detail(feed: FrameFeedLike) -> str:
    """Why the look feed ended, for the end reason and so for the NO RESULT notice (Tasks#1956).

    The reader of the feed has already tried to open its ``ffmpeg`` again (``sources/reader.py``);
    a feed that is ``ended`` is one it gave up on, or one that was closed. Its ``health`` holds the
    cause, with no address in it. A feed with no ``health`` (a test double) gives the old text."""
    health = getattr(feed, "health", None)
    reason = health().reason if callable(health) else ""
    return f"the look feed ended: {reason}" if reason else "the frame feed ended"


def _open_wire_feed(open_feed: Callable[..., FrameFeedLike]) -> FrameFeedLike | None:
    """The feed of the light and motion wires, at ``WIRE_FEED_FPS``; None (with one warning)
    when it cannot open. The stream closes it with its other feeds. The watch goes on with the
    looks and the wires send nothing.

    Only the faults ``open_feed`` can raise are caught. A stream error (``StreamError``,
    ``StreamRefused``, ``NotLive``) is logged with its text. An ``OSError`` or a subprocess error
    can carry a media address in its text, so only its type is logged. Anything else is a bug and
    propagates."""
    try:
        feed = open_feed(WIRE_FEED_FPS)
    except (StreamError, StreamRefused, NotLive) as exc:
        logger.warning(
            "the wire feed did not open (%s: %s); the light and motion wires do not run",
            type(exc).__name__,
            str(exc)[:200],
        )
        return None
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(
            "the wire feed did not open (%s); the light and motion wires do not run",
            type(exc).__name__,
        )
        return None
    _log_first_frame("wire", feed)
    return feed


def default_witnesses(ctx: WitnessContext) -> Witnesses:
    """The witnesses of the real engine, built for one stream.

    The look, the slow look of ``HOLD``, the clock, the text witness and the ``light`` and
    ``motion`` wires need a frame feed; the wires also need the optional extra ``wires``. The
    speech witness needs an audio path and a transcriber. A witness the stream or the host
    cannot give is skipped with one warning, and the watch goes on. The ``stream_live`` witness
    needs only the stream's own ``live_check``, so every stream gets it.
    """
    factories: dict[str, WitnessFactory] = {
        stream_live_witness.NAME: stream_live_witness.stream_live_factory(
            ctx.stream.live_check, ctx.params, now=ctx.clock
        )
    }
    feed = None
    open_feed = getattr(ctx.stream, "open_feed", None)
    if open_feed is None:
        logger.warning(
            "the stream has no frame feed; the look, clock and text witnesses do not run"
        )
    else:
        feed = open_feed()
        _log_first_frame("look", feed)
        look = partial(LookWitness, feed, ctx.deps.vision, ctx.meter, ctx.params, now=ctx.clock)
        factories["look"] = look
        factories["look_slow"] = partial(look, slow=True)
        factories[clock_witness.NAME] = clock_witness.clock_factory(
            feed, ctx.deps.vision, ctx.params, on_reply=_charge(ctx.meter), now=ctx.clock
        )
        factories[text_witness.NAME] = text_witness.text_witness_factory(
            feed,
            ctx.deps.vision,
            ctx.params.text_read_every_s,
            clock=ctx.clock,
            on_reply=_charge(ctx.meter),
        )
        if wires_installed():
            wire_feed = _open_wire_feed(open_feed)
            if wire_feed is not None:
                factories[LIGHT] = light_factory(wire_feed, now=ctx.clock)
                factories[MOTION] = motion_factory(wire_feed, now=ctx.clock)
        else:
            logger.warning(
                "the extra 'wires' (numpy, opencv-python-headless) is not installed; "
                "the light and motion wires do not run"
            )
    speech = _speech_witness(ctx)
    if speech is not None:
        factories[SPEECH] = speech
    return Witnesses(factories, feed)


def event_file(
    event_dir: str | Path | None, event_path: str | Path | None, key: str, attempt: int
) -> Path | None:
    """The event file of one attempt: ``<event_dir>/<safe key>-a<attempt>.jsonl``.

    The safe key keeps ``[A-Za-z0-9._-]`` and turns every other character into ``_``, so a key
    never leaves the directory. ``event_dir`` wins over ``event_path`` (a file, for tests). None
    when the host gave neither.
    """
    if event_dir is not None:
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", key) or "launch"
        directory = Path(event_dir)
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{safe}-a{attempt}.jsonl"
    return Path(event_path) if event_path is not None else None


def parse_event_file(path: str | Path) -> tuple[str, int] | None:
    """The safe key and the attempt in a file name that ``event_file`` made
    (``<safe key>-a<attempt>.jsonl``); None for a name of another form."""
    named = re.fullmatch(r"(.+)-a(\d+)\.jsonl", Path(path).name)
    return (named[1], int(named[2])) if named else None


# --- The restart helpers ---------------------------------------------------------------------


def _sequencer_after(last: int) -> Sequencer:
    """A sequencer whose next number is ``last + 1``: the reader refuses a repeated ``seq``."""
    sequencer = Sequencer()
    for _ in range(max(0, last)):
        sequencer.next()
    return sequencer


def _last_seq_in(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        events = read_events(path, lenient=True).events
    except EventLogError:
        return 0
    return events[-1].seq if events else 0


@dataclass(frozen=True)
class _Decided:
    """A call, the ``seq`` of the event that decided it and the clock when the decider gave it."""

    call: Call
    seq: int
    at: datetime


@dataclass(frozen=True)
class _Ending:
    outcome: str
    detail: str
    call: Call | None = None


# The row is done (another process ended it). Ending the watch with this writes nothing and the
# claim sends no second notice.
_ROW_ENDED = _Ending("host_closed", "the row was ended by another process")


@dataclass(frozen=True)
class _Limits:
    max_watch: timedelta
    max_cost: Decimal
    long_delay: timedelta
    grace: timedelta
    vision_errors_max: int


class _ModelCalls:
    """The model calls that the witnesses of one watch have started. Thread-safe: the look pool,
    the clock, the text witness and the speech witness each ask from a thread of their own."""

    def __init__(self, start: int = 0) -> None:
        self._lock = threading.Lock()
        self._count = start

    @property
    def count(self) -> int:
        with self._lock:
            return self._count

    def add(self) -> None:
        with self._lock:
            self._count += 1


class _Counter:
    """A count that the feed's reader thread raises and the loop thread reads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0

    def add(self, _frame: Frame | None = None) -> None:
        with self._lock:
            self._count += 1

    @property
    def count(self) -> int:
        with self._lock:
            return self._count


def _log_text(text: str) -> str:
    """The reason code of an end for a log line: its first word only, no address, clipped.

    A reason is a fixed code (``net_moved``, ``status_exit:<status>``). Any text after the first
    space is dropped, so a stream failure text with an address or a bare video id never reaches
    the log."""
    words = text.split()
    return _URL.sub("<address>", words[0] if words else "")[:_LOG_DETAIL_CHARS]


class _CountedVision:
    """The vision backend of the host, with one count for each ``ask``.

    The count is taken when the call starts, so a call that fails still counts, and so does a
    reply that has no cost (the ``claude`` command backend gives 0 ``tokens_in``). The tokens of
    each reply go to ``usage`` (Tasks#2040); ``record`` never raises and only computes. Every
    witness reads ``deps.vision``, so one wrapper sees them all (Tasks#1919)."""

    def __init__(self, inner: Any, calls: _ModelCalls, usage: UsageMeter | None = None) -> None:
        self._inner = inner
        self._calls = calls
        self._usage = usage

    def ask(self, *args: Any, **kwargs: Any) -> Any:
        self._calls.add()
        reply = self._inner.ask(*args, **kwargs)
        if self._usage is not None:
            self._usage.record(reply)
        return reply

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _saved_model_calls(saved: Mapping[str, Any]) -> int:
    """The count that an earlier run of this watch saved (0 when none, or when it is no count)."""
    raw = saved.get(MODEL_CALLS_KEY)
    return raw if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else 0


def _read_limits() -> _Limits:
    return _Limits(
        max_watch=timedelta(hours=float(conf.get("MAX_WATCH_H"))),
        max_cost=Decimal(str(conf.get("MAX_COST_USD"))),
        long_delay=conf.get("LONG_DELAY"),
        grace=conf.get("GRACE"),
        vision_errors_max=int(conf.get("VISION_ERRORS_MAX")),
    )


# --- The watch -------------------------------------------------------------------------------


class _Watch:
    """The state of one run. Every method runs on the loop thread."""

    def __init__(
        self,
        spec_for: Callable[[], LaunchSpec | None],
        deps: Deps,
        row: WatchRow,
        *,
        clock: Callable[[], datetime],
        sleep: Callable[[float], None],
        stop: Any,
        params: EngineParams,
        parts: EngineParts,
        build_witnesses: WitnessBuilder,
        event_path: Path | None,
        store_events: bool = True,
    ) -> None:
        self._spec_for = spec_for
        self._row = row
        self._clock = clock
        self._sleep = sleep
        self._stop = stop
        self._params = params
        self._build_witnesses = build_witnesses
        self._limits = _read_limits()
        prices = conf.get("PRICES")
        self._meter = SpendMeter(prices, conf.get("MAX_COST_USD"), initial=row.base_cost)
        # The tokens and their cost at list prices. It is no part of the cap (Tasks#2040).
        self._usage = UsageMeter(
            prices,
            defaults=conf.DEFAULTS["PRICES"],
            saved=row.saved_model_usage,
            priced_calls=row.saved_priced_calls,
        )
        saved = row.saved_engine if row.saved_engine.get("name") == hook.MODES else {}
        # The count never goes down: a row with calls in the column and no engine state keeps them.
        self._model_calls = _ModelCalls(max(_saved_model_calls(saved), row.saved_calls))
        vision = _CountedVision(deps.vision, self._model_calls, self._usage)
        self._deps = replace(deps, vision=vision)
        saved_seq = saved.get("seq") if isinstance(saved.get("seq"), int) else 0
        self._table = parts.table
        self._decider = self._make_decider(parts, saved.get("mode"), saved.get(SCRUB_OPEN_KEY))
        path = event_path
        self._store_events = store_events
        last_seq = max(
            saved_seq,
            _last_seq_in(path) if path else 0,
            row.last_stored_seq() if store_events else 0,
        )
        self._sequencer = _sequencer_after(last_seq)
        self._intake = Intake(self._sequencer)
        # A hold before the first checkpoint leaves only the list in the engine dict (no name), so
        # the list is read from the row's engine dict, not from the checked ``saved`` above.
        self._mode_changes = saved_changes(row.saved_engine.get(MODE_CHANGES_KEY))
        self._mode_note_failed = False  # the one warning of a failed mode note was logged
        self._truth = TruthTracker(detection=row.detection) if store_events else None
        self._writer = EventWriter(path).start() if path is not None else None
        self._stored = row.event_writer().start() if store_events else None
        self._registry = WitnessRegistry()
        self._group = WitnessGroup(self._intake, self._registry, now=clock)
        self._sampler = RecordSampler()
        self._ticker = Ticker()
        self._wires = _WireLog()
        self._read_trigger = ReadTrigger()
        self._reads = ReadRequester(params)
        self._audio_end: str | None = None  # why the audio ended for good (a feeds note), or None
        self._broadcast_over = False  # the source said that the broadcast ended
        self._calls: list[dict[str, Any]] = []
        self._memory: deque[Event] = deque(maxlen=PULSE_MEMORY_MAX)  # for the reasons of a call
        self._heard = HeardLog()  # what the speech witness heard, for the commentary of a call
        self._language = SpokenLanguage()  # its verdict on the language of the audio
        self._frames_seen = _Counter()
        self._unsubscribe_frames: Callable[[], None] | None = None
        self._stream: LiveStream | None = None
        self._feed: FrameFeedLike | None = None
        self._next_acquire: datetime | None = None
        self._applied: tuple[str, ...] = ()  # the witnesses the last ``_apply_mode`` wanted
        self._next_checkpoint: datetime | None = None
        self._in_flight_at = self._saved_in_flight(saved)
        self._in_flight_seen_at = self._saved_time(saved, "in_flight_seen_at")
        self._look_errors = 0
        self._tree_errors = 0
        self._tree_messages: set[str] = set()
        self._done_logged = False
        self._is_shut = False
        self._row_lost = False
        self._witnesses_stopped = False

    # -- set up and shut down -------------------------------------------------------------

    @staticmethod
    def _saved_time(saved: Mapping[str, Any], key: str) -> datetime | None:
        """A time that an earlier run of this watch saved (None when missing or not a time)."""
        return utc_or_none(saved.get(key))

    @classmethod
    def _saved_in_flight(cls, saved: Mapping[str, Any]) -> datetime | None:
        """The frame time of the In Flight pulse that an earlier run of this watch saw."""
        return cls._saved_time(saved, "in_flight_at")

    @staticmethod
    def _make_decider(
        parts: EngineParts, saved_mode: object, saved_scrub: object = None
    ) -> Decider:
        def build(start: str | None) -> Decider:
            # A scrub that was open at the last checkpoint stays open (Tasks#1862). Only in HOLD:
            # any other saved mode never holds one. A state with no key, or a damaged one, loads.
            open_scrub = scrub.restored_call(saved_scrub) if start == HOLD else None
            return Decider(
                parts.table,
                parts.trees,
                parts.params,
                keep_latest=parts.keep_latest,
                start_mode=start,
                start_calls=(open_scrub,) if open_scrub is not None else (),
            )

        if isinstance(saved_mode, str):
            try:
                # A restart: the saved mode, an empty window (guess G13: safe, because a liftoff
                # needs two fresh looks).
                return build(saved_mode)
            except ModeError:
                logger.warning(
                    "the saved mode %r is not usable; starting in the start mode", saved_mode
                )
        return build(None)

    def _stop_witnesses(self) -> None:
        if self._witnesses_stopped:
            return
        self._witnesses_stopped = True
        alive = self._group.stop_all()
        if alive:
            logger.warning("witnesses still alive after the stop: %s", ", ".join(alive))

    def _shutdown(self) -> None:
        """Stop the witnesses and close the event writers. The notice of a call goes out between
        the two (see ``_end``), so a slow file or database never delays it."""
        self._stop_witnesses()
        if self._is_shut:
            return
        self._is_shut = True
        if self._unsubscribe_frames is not None:
            self._unsubscribe_frames()
        if self._writer is not None:
            self._writer.close()
        # A database fault of the writer is logged by the writer and never raised here.
        if self._stored is not None:
            self._stored.close(STORE_CLOSE_S)

    # -- the loop -------------------------------------------------------------------------

    def run(self) -> WatchResult:
        steps = 0
        logger.info(
            "watch start: launch %s attempt %d in mode %s",
            self._row.key,
            self._row.attempt,
            self._decider.mode,
        )
        try:
            while True:
                if self._stopping():
                    self._checkpoint(self._clock())
                    return self._row.result(None, steps, stopped=True)
                spec = self._spec_for()
                now = self._clock()
                steps += 1
                self._observe_truth(spec, now)
                ending = self._step(spec, now)
                if ending is not None:
                    if ending.outcome == STREAM_LOST_OUTCOME:
                        ending = self._hear_last_words(ending)
                    return self._end(ending, steps)
                self._sleep(LOOP_STEP_S)
        finally:
            self._shutdown()

    def _stopping(self) -> bool:
        """True when the host has told the watch to stop."""
        return self._stop is not None and self._stop.is_set()

    def _step(self, spec: LaunchSpec | None, now: datetime) -> _Ending | None:
        if self._row_lost:
            return _ROW_ENDED
        if spec is None:
            return _Ending("host_closed", "the host dropped the launch")
        if not spec.open:
            # A host that has no "open" for a launch in flight (it flew) still lets the limit after
            # In Flight run (Tasks#1950): the watch ends by a call or by that limit, not here.
            if not is_in_flight(spec.status):
                return _Ending("host_closed", "the host closed the launch")
        ending = self._check_limits(spec, now)
        if ending is not None:
            return ending
        ending = self._ensure_stream(spec, now)
        if ending is not None:
            return ending
        now = max(now, self._clock())  # the live check may have slept
        self._put_loop_pulses(spec, now)
        self._note_in_flight_record(spec, now)
        if self._row_lost:  # a checkpoint of this step found the row ended: no call is made
            return _ROW_ENDED
        ending = self._decide()
        if ending is not None:
            return ending
        if self._next_checkpoint is None or now >= self._next_checkpoint:
            if self._row.switched_off(spec):
                return _Ending("disabled", "switched off")
            self._checkpoint(now)
        return None

    def _hear_last_words(self, ending: _Ending) -> _Ending:
        """The stream is gone and no timed read will come: the speech witness reads once the words
        that no read held (Tasks#1862), and the decider takes what it finds before the watch ends.
        Words that call the attempt off give the notice "not confirmed"; with the broadcast over
        they give the scrub (the words, then the end of the broadcast)."""
        self._stop_witnesses()
        self._checkpoint(self._clock())  # a fresh lease: the model may take minutes
        if self._row_lost:
            return _ROW_ENDED
        if not self._stopping():  # a child is killed soon after a stop: start no model read
            self._read_trigger.last_read(self._intake.put, self._stopping)
        # Also with nothing left to read: a read that ended just now still has its pulses queued.
        after = self._decide()
        found = after is not None and after.call is not None
        if not found and self._broadcast_over and self._scrub_open():
            # The end of the broadcast came before the words were read: give it to the decider
            # again, after the notice, as the second signal.
            now = self._clock()
            lost = {"status": scrub.STREAM_ENDED_STATUS}
            witness, kind = stream_live_witness.NAME, stream_live_witness.LOST_KIND
            self._intake.put(Pulse(witness, kind, lost, now, now))
            after = self._decide()
            found = after is not None and after.call is not None
        return after if found else ending

    def _end(self, ending: _Ending, steps: int) -> WatchResult:
        now = self._clock()
        self._stop_witnesses()  # the witnesses stop before the notice goes out; the writers after
        logger.info(
            "watch end: launch %s attempt %d outcome %s%s; %d loop steps, %d frames, "
            "%d calls, %d model calls",
            self._row.key,
            self._row.attempt,
            ending.outcome,
            f" (call signals {','.join(ending.call.signals)})" if ending.call else "",
            steps,
            self._frames_seen.count,
            len(self._calls),
            self._model_calls.count,
        )
        # Before the call count is read: a reply between the two then counts as unpriced.
        usage = self._usage.snapshot()
        self._row.finish(
            ending.outcome,
            now,
            detail=self._ending_detail(ending),
            engine=self._engine_state(now, self._end_record(ending, now)),
            cost=self._meter.cost,
            model_calls=self._model_calls.count,
            usage=usage,
            call=ending.call,
            evidence=self._final_evidence(ending),
            wires=self._wires.at(ending.call.at) if ending.call else None,
        )
        self._shutdown()  # the notice is out: close the writers before the tail
        self._close_truth(ending)
        return self._row.result(ending.outcome, steps)

    def _ends_unconfirmed(self, ending: _Ending) -> bool:
        """True for a no-result end, or a NET move, with a scrub called and not confirmed
        (Tasks#1862): its notice must say so and must not read as a quiet end."""
        no_result = ending.outcome in NO_RESULT_OUTCOMES or ending.outcome == "net_moved"
        return ending.call is None and no_result and self._scrub_open()

    def _ending_detail(self, ending: _Ending) -> str:
        """The detail of the end, which the closing notice shows."""
        if not self._ends_unconfirmed(ending):
            return ending.detail
        detail = "The NET moved." if ending.outcome == "net_moved" else ending.detail
        return f"{SCRUB_NOT_CONFIRMED} {detail}".strip()

    # -- the truth tracker and the scorer -----------------------------------------------------

    def _observe_truth(self, spec: LaunchSpec | None, now: datetime) -> None:
        """Hand the spec of this tick to the tracker. It logs its own faults and never raises."""
        if self._truth is not None and spec is not None:
            self._truth.poll(lambda: spec, now)

    def _close_truth(self, ending: _Ending) -> None:
        """After the notice: read on through an open tail, read once more, log the notes, score.

        A tracker or scorer fault is logged and never changes the outcome of the watch."""
        if self._truth is None:
            return
        try:
            if ending.call is not None and ending.call.kind == CALL_LIFTOFF:
                self._truth.start_tail(self._clock())
                self._read_tail(self._truth)
            self._truth.finish(self._spec_for, self._clock())
            for note in self._truth.take_notes():
                logger.info("truth note %s %s", note.kind, note.detail)
        except Exception as exc:
            logger.warning("truth tracker failed at the end: %s", type(exc).__name__)
        try:
            score_detection(self._row.detection, SCORE_RULE, deciders=(DECIDER_NAME,))
        except Exception as exc:
            logger.warning("scoring failed: %s", type(exc).__name__)

    def _read_tail(self, truth: TruthTracker) -> None:
        """Read the spec once each loop step while the tail is open. The witnesses are stopped.
        A stop ends the tail early; the clock and the sleep are the loop's own."""
        while truth.tail_open(self._clock()) and not self._stopping():
            self._sleep(LOOP_STEP_S)
            truth.poll(self._spec_for, self._clock())

    # -- limits and the stream --------------------------------------------------------------

    def _check_limits(self, spec: LaunchSpec, now: datetime) -> _Ending | None:
        lim = self._limits
        if now - self._row.started_at > lim.max_watch:
            return _Ending("timeout", "MAX_WATCH_H reached")
        if self._in_flight_at is not None and (
            now - self._in_flight_at >= timedelta(seconds=self._params.in_flight_limit_s)
        ):
            # D34 (guess G21): no liftoff call this long after In Flight; the record shows "missed".
            return _Ending(IN_FLIGHT_LIMIT_OUTCOME, IN_FLIGHT_LIMIT_DETAIL)
        if self._meter.cost >= lim.max_cost:
            return _Ending("budget", "MAX_COST_USD reached")
        if self._model_calls.count >= self._params.max_model_calls:
            return _Ending(
                "budget",
                f"max_model_calls reached: {self._model_calls.count} of "
                f"{self._params.max_model_calls} model calls",
            )
        net0 = self._row.net0
        if spec.net > net0:
            other_day = to_utc(spec.net).date() != to_utc(net0).date()
            # A move to another day while a scrub is not confirmed is its second signal: the
            # record pulse reaches the decider, which gives the scrub (Tasks#1862). A move on
            # the same day is still a NET move.
            second_signal = other_day and self._scrub_open()
            if not second_signal and (spec.net - net0 > lim.long_delay or other_day):
                return _Ending("net_moved", f"NET moved from {iso(net0)}")
        if now > spec.window_end + lim.grace:
            return _Ending("window_closed", "the window closed with no result")
        if self._feed is not None and getattr(self._feed, "ended", False):
            return _Ending("stream_ended", _feed_lost_detail(self._feed))
        return None

    def _ensure_stream(self, spec: LaunchSpec, now: datetime) -> _Ending | None:
        """Search for a stream, and only while none is bound.

        ``row.acquire`` runs the live check, which sleeps ``PROBE_GAP_S`` (30 s) on this thread.
        Run again near the NET it would stop the tick, the queue and the decider for 30 s, so a
        bound stream is never searched again here. A dead stream shows as ``feed.ended`` (the
        look feed's reader opened its ``ffmpeg`` again a few times first; the end reason holds the
        cause) and as look errors; the periodic live check belongs to the ``stream_live`` witness
        (unit U21, D33), which runs on a thread of its own.
        """
        if self._stream is not None:
            return None
        if self._next_acquire is not None and now < self._next_acquire:
            return None
        found = self._row.acquire(now, spec)
        if found.stream is None:
            self._unbind()
            if found.outcome is not None:
                return _Ending(found.outcome, found.detail)
            self._next_acquire = now + timedelta(seconds=max(1.0, found.wait_s))
            return None
        self._bind(found.stream)
        return None

    def _bind(self, stream: LiveStream) -> None:
        """Use ``stream``: stop the witnesses of the old one, register new factories, start the
        witnesses of the current mode."""
        self._group.stop_all()
        self._audio_end = None  # a new stream has its own audio
        self._broadcast_over = False
        self._language = SpokenLanguage()
        witnesses = self._build_witnesses(
            WitnessContext(
                stream,
                self._deps,
                self._params,
                self._meter,
                self._clock,
                self._heard.set,
                self._note_audio_end,
                self._note_language,
                self._read_trigger,
            )
        )
        for name, factory in witnesses.factories.items():
            self._registry.register(name, factory, replace=True)
        self._stream, self._feed = stream, witnesses.feed
        self._apply_mode()
        if self._unsubscribe_frames is not None:
            self._unsubscribe_frames()
        subscribe = getattr(self._feed, "subscribe", None)
        self._unsubscribe_frames = subscribe(self._frames_seen.add) if subscribe else None
        logger.info(
            "stream bound: launch %s attempt %d, %s stream, witnesses %s",
            self._row.key,
            self._row.attempt,
            self._row.stream_kind or "unknown",
            ",".join(sorted(self._group.running())) or "none",
        )

    def _unbind(self) -> None:
        if self._stream is not None:
            self._group.stop_all()
            self._stream = self._feed = None

    def _wanted(self) -> tuple[str, ...]:
        """The witnesses of the mode now: its row, changed for the late ``PRE_LAUNCH`` and the
        late ``COUNTDOWN`` (``prelaunch.witnesses_for``, Tasks#2022)."""
        mode = self._decider.mode
        wanted = prelaunch.witnesses_for(
            mode,
            self._table.row(mode).witnesses,
            self._decider.window,
            self._params,
            self._decider.entered_at,
        )
        if mode == HOLD and self._scrub_open():
            # A scrub that is not confirmed: the liftoff must not get slower (Tasks#1862). The look
            # of COUNTDOWN runs each second beside the slow look. The slow look stays: past the
            # climb span only its yes opens COUNTDOWN again, as with no scrub.
            wanted = tuple(dict.fromkeys((*wanted, OPEN_SCRUB_LOOK)))
        return wanted

    def _scrub_open(self) -> bool:
        """True while a scrub is called and not confirmed (``scrub.pending`` of the calls)."""
        return scrub.pending(self._decider.calls) is not None

    def _apply_mode(self) -> None:
        """Stop the running witnesses that the mode does not name and start the ones it names.
        In the late ``PRE_LAUNCH`` the slow look runs and the clock does not; in a ``COUNTDOWN``
        entered late with status Go the clock does not run (``_wanted``). Nothing starts once the
        watch is ending. The speech witness reads more often at the ``HOLD`` rate, so its trigger
        is told first (Tasks#2070)."""
        self._set_read_rate(prelaunch.now_of(self._decider.window))
        if self._stream is None or self._witnesses_stopped:
            return
        wanted = self._applied = self._wanted()
        before = set(self._group.running())
        stale = [name for name in before if name not in wanted]
        if stale:
            self._group.stop(stale)
        self._group.start(wanted)
        running = set(self._group.running())
        if running != before:
            logger.info(
                "mode %s: witnesses running %s",
                self._decider.mode,
                ",".join(sorted(running)) or "none",
            )

    # -- pulses and the decider ----------------------------------------------------------------

    def _put_loop_pulses(self, spec: LaunchSpec, now: datetime) -> None:
        for pulse in self._sampler.sample(spec, now):
            self._intake.put(pulse)
            self._note_in_flight(pulse)
        tick = self._ticker.tick(now)
        if tick is not None:
            self._intake.put(tick)

    def _note_in_flight(self, pulse: Pulse) -> None:
        """Start the limit of D34 at the frame time of the first In Flight pulse."""
        if self._in_flight_at is None and signals.in_flight_seen(pulse):
            self._in_flight_at = pulse.frame_at
            self._checkpoint(self._clock())  # saved at once: a restart keeps the time

    def _note_in_flight_record(self, spec: LaunchSpec, now: datetime) -> None:
        """The limit of a watch that saw no In Flight pulse (the first sample is a baseline), for
        a launch the record shows in flight. ``_in_flight_seen_at`` is the time the watch first saw
        the record in flight with no bound stream; the give-up time is this plus
        ``in_flight_limit_s``. The In Flight time is set at the first step with a bound stream (a
        look is possible; the stream search can sleep longer than the limit), or to the give-up
        time when no stream is bound by then, whichever comes first. A stream that binds after the
        first limit therefore gets only the rest of the window: the In Flight time is already the
        give-up time. ``_in_flight_seen_at`` is saved at once and kept over restarts, so repeated
        restarts cannot push the end out. A new attempt row starts with none (Tasks#1952)."""
        if self._in_flight_at is not None or not is_in_flight(spec.status):
            return
        if self._in_flight_seen_at is None:
            self._in_flight_seen_at = now
            self._checkpoint(now)
        give_up = self._in_flight_seen_at + timedelta(seconds=self._params.in_flight_limit_s)
        if self._stream is not None:
            self._in_flight_at = max(now, self._clock())
        elif now >= give_up:
            self._in_flight_at = give_up
        else:
            return
        self._checkpoint(now)

    def _decide(self) -> _Ending | None:
        final: Call | None = None  # the liftoff or scrub call that ends the row
        end: EndWatch | None = None
        changed = False
        noticed = False  # a scrub notice call came: the open state is saved at once
        failure: _Ending | None = None  # a limit or a tree failure; a liftoff call beats it
        called: list[_Decided] = []  # every call of this batch; the wires are read once drained
        for event in self._intake.drain():
            if self._writer is not None:
                self._writer.put(event)
            if self._stored is not None:
                self._stored.put(event)
            self._wires.note(event.pulse)  # also after a call: a wire pulse of the same batch
            self._request_reads(event.pulse)
            if event.pulse.witness in EVIDENCE_WITNESSES:
                self._memory.append(event)
            if final is not None or failure is not None:
                continue  # the watch is ending: the event only goes to the file
            failure = self._account(event)
            if failure is not None:
                continue
            mode = self._decider.mode
            deferred = self._broadcast_ended_in_open_scrub(event.pulse)
            try:
                actions = self._decider.feed(event)
            except Exception as exc:
                failure = self._tree_failed(exc)
                continue
            self._tree_errors = 0
            self._note_mode_changes(mode, actions, event)  # before a hold call sends its notice
            for action in actions:
                if isinstance(action, Call):
                    action = self._with_feeds_note(action)
                    called.append(_Decided(action, event.seq, self._clock()))
                    self._log_call(action)
                    if action.kind in _FINAL_CALLS and final is None:
                        final = action
                    elif action.kind == CALL_HOLD:
                        # In the loop, as before Tasks#1957: the notice goes out at once. The
                        # memory holds every pulse the tree has read, so the evidence has the
                        # signals the call names.
                        self._row.open_hold(
                            action, self._evidence(action), list(self._mode_changes)
                        )
                    elif action.kind in _NOTICE_CALLS:
                        noticed = True
                        # A scrub that is not confirmed, or the count on again: a notice of its
                        # own on a hold row (no new column; a marker gives the form).
                        self._row.open_hold(
                            action,
                            self._evidence(action),
                            list(self._mode_changes),
                            notice=action.kind,
                        )
                elif isinstance(action, EndWatch):
                    end = end or action
                    changed = True
                    logger.info("end of the watch asked: %s", _log_text(action.reason))
                elif isinstance(action, EnterMode):
                    pulse = event.pulse
                    logger.info(
                        "mode %s from %s, cause %s/%s at %s",
                        action.mode,
                        mode,
                        pulse.witness,
                        pulse.kind,
                        iso(pulse.frame_at),
                    )
                    mode = action.mode
                    if action.mode != HOLD:
                        self._row.close_holds(self._clock())
                    elif not any(
                        isinstance(a, Call) and a.kind in (CALL_HOLD, *_NOTICE_CALLS)
                        for a in actions
                    ):
                        self._row.reopen_hold()  # the same hold goes on: no call, no notice
                    changed = True
            if (
                deferred
                and final is None
                and end is None
                and failure is None
                and self._decider.mode == HOLD
            ):
                # The decider gave no scrub for the end of the broadcast: end as before.
                failure = _Ending(STREAM_LOST_OUTCOME, "the stream is not live: ended")
        for decided in called:
            self._note_call(decided)
        if changed:
            self._apply_mode()
            self._checkpoint(self._clock())
        else:
            if self._stream is not None and self._wanted() != self._applied:
                self._apply_mode()  # the late state or an open scrub began or ended
            if noticed:
                self._checkpoint(self._clock())
        if final is not None:
            return _Ending(final.kind, ", ".join(final.signals), final)
        if failure is not None:
            return failure
        if end is not None:
            return _Ending(outcome_for_end(end.reason), end.reason)
        if self._decider.done and not self._done_logged:
            self._done_logged = True
            logger.warning(
                "the decider reached the final mode %s with no liftoff; the watch idles until "
                "the window closes",
                self._decider.mode,
            )
        return None

    def _set_read_rate(self, now: datetime | None) -> None:
        """Tell the trigger whether speech is read at the ``HOLD`` rate
        (``prelaunch.read_at_hold_rate``): the one rate switch (Tasks#2160)."""
        self._read_trigger.set_hold(
            prelaunch.read_at_hold_rate(
                self._decider.window,
                now,
                self._decider.mode,
                self._decider.entered_at,
                self._params,
            )
        )

    def _request_reads(self, pulse: Pulse) -> None:
        """Ask the speech witness for a read at once when another witness sees something strange
        (``ReadRequester``), and keep its read rate in step with the clock."""
        if pulse.kind == "tick":
            self._set_read_rate(pulse.frame_at)
        reason = self._reads.reason(pulse, self._decider.window)
        if reason is not None:
            self._read_trigger.request(reason)

    def _note_mode_changes(self, old: str, actions: list[Action], cause: Event) -> None:
        """Keep each mode change that ``actions`` bring (Tasks#1974), from mode ``old``: on the
        list that the row saves, and as an event in the event file and the table. A hold call
        comes before its move in the list, so this runs first and the hold notice shows the
        move. The event takes the next number and goes to the writers only: it never reaches the
        decider, so it cannot change a call. A replay stores no event but keeps the list.

        This is evidence, never a decision: any error here is logged once for the watch and
        dropped, and the actions go on as if this had done nothing."""
        try:
            self._keep_mode_changes(old, actions, cause.pulse)
        except Exception as exc:
            if not self._mode_note_failed:
                self._mode_note_failed = True
                # The message can hold text of a pulse: log the type only.
                logger.warning(
                    "a mode change could not be kept (%s); the watch goes on", type(exc).__name__
                )

    def _keep_mode_changes(self, old: str, actions: list[Action], pulse: Pulse) -> None:
        for action in actions:
            if not isinstance(action, EnterMode | EndWatch):
                continue
            new = ENDED if isinstance(action, EndWatch) else action.mode
            change = make_change(iso(pulse.frame_at), old, new, pulse.witness, pulse.kind)
            old = new
            # Two moves in a row never share both modes in one watch (each starts where the last
            # ended), so only a resume from an older checkpoint derives a move again: skip it.
            if is_repeat(self._mode_changes, change):
                continue
            append_change(self._mode_changes, change)
            event = self._sequencer.stamp(
                Pulse(ENGINE_WITNESS, MODE_KIND, change, pulse.frame_at, pulse.arrived_at)
            )
            if self._writer is not None:
                self._writer.put(event)
            if self._stored is not None:
                self._stored.put(event)

    def _note_audio_end(self, reason: str) -> None:
        """The speech witness says its audio ended for good (witness thread)."""
        self._audio_end = reason

    def _note_language(self, language: SpokenLanguage) -> None:
        """The speech witness's newest verdict on the language of the audio (witness thread)."""
        self._language = language

    def _dead_feeds(self) -> list[str]:
        """The feeds that are stalled or ended now, each as ``<feed>_<state>``: the look feed,
        the wires (``wires``) and the audio (``audio_ended``). A feed with no ``health`` (a test
        double or a replay) is taken as fine."""
        dead: list[str] = []
        health = getattr(self._feed, "health", None)
        state = health().state if callable(health) else OK
        if state != OK:
            dead.append(f"look_{state}")
        dead += [f"{name}_{state}" for name, state in self._wires.blind_now().items()]
        if self._audio_end is not None:
            dead.append("audio_ended")
        return dead

    def _with_feeds_note(self, call: Call) -> Call:
        """``call`` with one more signal, ``feeds:<list>``, when a feed was dead or stalled when
        it was decided (Tasks#1960). The call row, the notice and the log carry it. The decider has
        already dropped repeats of the call, so the note changes no call key."""
        dead = self._dead_feeds()
        if not dead:
            return call
        return replace(call, signals=(*call.signals, FEEDS_SIGNAL + "+".join(dead)))

    @staticmethod
    def _log_call(call: Call) -> None:
        """One line for each call: its kind, its frame time and the names of its signals."""
        logger.info(
            "call %s at %s signals=%s%s",
            call.kind,
            iso(call.at),
            ",".join(call.signals),
            " (from the record)" if call.from_record else "",
        )

    # -- the evidence of a call ---------------------------------------------------------------

    def _feed_frames(self) -> list[Frame]:
        """Every frame the look feed holds, oldest first (none when there is no feed)."""
        latest = getattr(self._feed, "latest", None)
        return latest(ALL_FRAMES, 0.0) if latest else []

    def _evidence(self, call: Call | None) -> Evidence:
        """The reason lines and the picture of ``call`` (``None``: a no-result end). A fault
        gives no evidence and one warning with the error type: the notice goes out without it."""
        try:
            events = tuple(self._memory)
            frames = self._feed_frames()
            words, ran, heard_to = self._heard.snapshot()
            # A hold's strip goes into ``progress``, which is saved whole every 15 s: a small one.
            small = call is not None and call.kind in (CALL_HOLD, *_NOTICE_CALLS)
            limit = HOLD_SHEET_MAX_BYTES if small else None
            if call is None:
                found = gather(
                    None,
                    None,
                    (),
                    events,
                    frames,
                    words=words,
                    speech_ran=ran,
                    heard_to=heard_to,
                    now=self._clock(),
                    max_bytes=limit,
                )
            else:
                found = gather(
                    call.kind,
                    call.at,
                    call.signals,
                    events,
                    frames,
                    from_record=call.from_record,
                    words=words,
                    speech_ran=ran,
                    heard_to=heard_to,
                    max_bytes=limit,
                )
            note = language_note(found.speech_verdict, self._language)
            if note:
                found = replace(found, speech_note=note)
            logger.info(
                "speech %s at the %s: %s",
                found.speech_verdict or "unknown",
                call.kind if call is not None else "end",
                found.speech_note,
            )
            return found
        except Exception as exc:
            logger.warning("the evidence of a call was not made: %s", type(exc).__name__)
            return Evidence()

    def _final_evidence(self, ending: _Ending) -> Evidence | None:
        """The evidence of the notice that ends the row, or None when the end sends none."""
        if ending.call is not None:
            return self._evidence(ending.call)
        if ending.outcome in NO_RESULT_OUTCOMES or self._ends_unconfirmed(ending):
            return self._evidence(None)
        return None

    def _note_call(
        self, decided: _Decided, *, decider: str = DECIDER_NAME, live: bool = True
    ) -> None:
        """Keep the call with the state of the wires at its frame time (U29, D35), and write its
        row (U32). ``live`` is False for a decider whose calls go to no notifier."""
        call = decided.call
        wires = self._wires.at(call.at)
        self._calls.append({"kind": call.kind, "at": iso(call.at), "wires": wires})
        if not self._store_events:
            return
        self._row.record_call(
            call,
            decider=decider,
            live=live,
            decided_seq=decided.seq,
            decided_at=decided.at,
            wires=wires,
        )

    def _account(self, event: Event) -> _Ending | None:
        """Count the look errors in a row (VISION_ERRORS_MAX) and read the budget error."""
        pulse = event.pulse
        if pulse.kind == LOOK_KIND:
            self._look_errors = 0
        elif pulse.kind == LOOK_ERROR:
            if pulse.value.get("error") == BudgetExceeded.__name__:
                return _Ending("budget", "MAX_COST_USD reached")
            self._look_errors += 1
            if self._look_errors >= self._limits.vision_errors_max:
                return _Ending("vision_failed", "too many look errors in a row")
        elif (
            pulse.witness == stream_live_witness.NAME
            and pulse.kind == stream_live_witness.LOST_KIND
        ):
            over = scrub.broadcast_ended(pulse)
            if over:
                self._broadcast_over = True
            if self._decider.mode == HOLD and (
                not over or self._broadcast_ended_in_open_scrub(pulse)
            ):
                # In HOLD a stream that stalls, replays or is not yet up is no end: the watcher
                # can open it again. Only the source saying that the broadcast ended counts, and
                # with a scrub open the decider takes it as the second signal (``_decide`` ends
                # the watch itself when the decider gives no scrub).
                return None
            return _Ending(
                STREAM_LOST_OUTCOME, f"the stream is not live: {pulse.value.get('status')}"
            )
        elif pulse.kind == ERROR_KIND:
            # Never log the message: it can hold text a model wrote.
            logger.warning("witness %s failed: %s", pulse.witness, pulse.value.get("error"))
        return None

    def _broadcast_ended_in_open_scrub(self, pulse: Pulse) -> bool:
        """True for a ``stream_lost`` pulse with status ``ended`` in ``HOLD`` with a scrub open."""
        return self._decider.mode == HOLD and self._scrub_open() and scrub.broadcast_ended(pulse)

    def _tree_failed(self, exc: Exception) -> _Ending | None:
        """A tree broke its contract (or raised). Log each distinct message once, count, and end
        the watch after ``TREE_ERRORS_MAX`` in a row."""
        self._tree_errors += 1
        # A TreeError message names modes and trees only. Any other exception can carry a pulse
        # value, so only its class is logged.
        message = (
            f"{type(exc).__name__}: {exc}" if isinstance(exc, TreeError) else type(exc).__name__
        )
        if message not in self._tree_messages:
            self._tree_messages.add(message)
            logger.error("decision tree failed: %s", message)
        if self._tree_errors >= TREE_ERRORS_MAX:
            return _Ending(
                TREE_ERROR_OUTCOME,
                f"the decision tree failed {TREE_ERRORS_MAX} times in a row",
            )
        return None

    # -- saving ----------------------------------------------------------------------------

    def _engine_state(self, now: datetime, end: dict[str, Any] | None = None) -> dict[str, Any]:
        state: dict[str, Any] = {
            "name": hook.MODES,
            "mode": self._decider.mode,
            "seq": self._intake.last_seq,
            "at": iso(now),
            MODEL_CALLS_KEY: self._model_calls.count,
        }
        if self._in_flight_at is not None:
            state["in_flight_at"] = iso(self._in_flight_at)
        if self._in_flight_seen_at is not None:
            state["in_flight_seen_at"] = iso(self._in_flight_seen_at)
        open_scrub = scrub.saved_state(scrub.pending(self._decider.calls))
        if open_scrub is not None:
            state[SCRUB_OPEN_KEY] = open_scrub
        if self._calls:
            # Stays beside the ``LiftoffCall`` table: a note of another kind than a ``CallKind``
            # (``wires_blind_exit``) has no row there (see the module docstring).
            state["calls"] = list(self._calls)
        if self._mode_changes:
            state[MODE_CHANGES_KEY] = list(self._mode_changes)
        if end is not None:
            state["end"] = end
        return state

    def _end_record(self, ending: _Ending, now: datetime) -> dict[str, Any] | None:
        """The end of a watch for ``progress["extra"]["engine"]["end"]`` (U28, D33, D34).

        ``reason`` is ``liftoff``, ``status_exit`` or ``in_flight_limit``; ``status`` is the
        status that ended it (None for a liftoff); ``called`` is True when a liftoff was called.
        After a liftoff that came after In Flight, ``in_flight_gap_s`` is the seconds from the
        In Flight pulse to the call (the detector was this slow). Other endings write none.
        """
        called = ending.call is not None and ending.call.kind == CALL_LIFTOFF
        status = signals.status_of_reason(ending.detail)
        if called:
            reason = END_LIFTOFF
        elif status is not None:
            reason = signals.STATUS_EXIT_REASON
        elif ending.detail == IN_FLIGHT_LIMIT_DETAIL:
            reason, status = END_IN_FLIGHT_LIMIT, IN_FLIGHT
        else:
            return None
        record: dict[str, Any] = {
            "reason": reason,
            "status": status,
            "at": iso(now),
            "called": called,
        }
        if called and self._in_flight_at is not None and ending.call.at >= self._in_flight_at:
            record["in_flight_gap_s"] = (ending.call.at - self._in_flight_at).total_seconds()
        return record

    def _checkpoint(self, now: datetime) -> None:
        usage = self._usage.snapshot()  # before the call count, as in ``_end``
        if not self._row.checkpoint(
            now,
            self._engine_state(now),
            self._meter.cost,
            self._model_calls.count,
            usage=usage,
        ):
            self._row_lost = True  # another process ended the row; the next step ends this watch
        self._next_checkpoint = now + timedelta(seconds=CHECKPOINT_EVERY_S)


# --- Entry points ----------------------------------------------------------------------------


def run_modes_watch(
    spec_for: Callable[[], LaunchSpec | None],
    deps: Deps,
    *,
    clock: Callable[[], datetime] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    stop: Any = None,
    params: EngineParams | None = None,
    parts: EngineParts | None = None,
    witnesses: WitnessBuilder = default_witnesses,
    event_dir: str | Path | None = None,
    event_path: str | Path | None = None,
    store_events: bool = True,
    replay: bool = False,
) -> WatchResult:
    """Watch one launch with the modes engine until it ends.

    The first four arguments are the ones ``watch_launch`` hands to a registered engine. ``params``
    sets the numbers of the design; ``parts`` replaces the table and the trees (tests);
    ``witnesses`` builds the witness factories for each stream; ``event_dir`` is a folder for
    the event logs, one file for each launch and attempt (``event_file``); ``event_path`` is one
    file (tests) and loses to ``event_dir``. With neither, no event file is written.
    ``store_events`` False starts no stored event writer and writes no call row, no truth row and
    no score row, and waits for no tail: a run that the caller rolls back (``liftoff_replay``)
    must not write from another thread and connection, nor wait in real time. ``replay`` True
    marks the row as the watch of a recording (``progress.extra["replay"]``): each notice of it
    carries ``replay=True``.

    Returns a ``WatchResult``. ``stopped`` is True when ``stop`` ended the loop: the row is then
    still ``watching`` and its lease runs out. A live lease held by another watch ends the call at
    once with no outcome.
    """
    clock = clock or deps.clock
    params = params or EngineParams()
    spec = spec_for()
    if spec is None:
        return WatchResult(outcome="host_closed", steps=0)
    row = WatchRow(spec, deps, sleep, replay=replay)
    try:
        refused = row.begin(clock())
        if refused is not None:
            return row.result(refused.outcome, 0)
        watch = _Watch(
            spec_for,
            deps,
            row,
            clock=clock,
            sleep=sleep,
            stop=stop,
            params=params,
            parts=parts or engine_parts(params),
            build_witnesses=witnesses,
            event_path=event_file(event_dir, event_path, spec.key, row.attempt),
            store_events=store_events,
        )
        return watch.run()
    finally:
        row.release()


def make_runner(
    *,
    params: EngineParams | None = None,
    witnesses: WitnessBuilder = default_witnesses,
    event_dir: str | Path | None = None,
    store_events: bool = True,
) -> hook.EngineRunner:
    """A runner for ``hook.register_engine("modes", ...)`` with the options bound.

    ``event_dir`` is the hook for the event files: no setting names one today, so the host that
    wants them passes a folder here. Each launch and attempt gets its own file in it.

    ``params`` is the fallback. A ``params`` that ``watch_launch`` passes to the runner (built from
    the settings when the watch starts) wins over it.
    """
    bound_params = params

    def runner(
        spec_for: Callable[[], LaunchSpec | None],
        deps: Deps,
        *,
        clock: Callable[[], datetime],
        sleep: Callable[[float], None],
        stop: Any,
        params: EngineParams | None = None,
    ) -> WatchResult:
        return run_modes_watch(
            spec_for,
            deps,
            clock=clock,
            sleep=sleep,
            stop=stop,
            params=params if params is not None else bound_params,
            witnesses=witnesses,
            event_dir=event_dir,
            store_events=store_events,
        )

    return runner


def register_modes_engine(**options: Any) -> None:
    """Register the runner under ``"modes"`` (the host calls this once, for example in
    ``AppConfig.ready``). ``options`` go to ``make_runner``."""
    hook.register_engine(hook.MODES, make_runner(**options))
