"""The speech witness (build unit U13). No Django import.

It listens to the audio of the stream and puts out two kinds of pulse (witness ``speech``):

- ``countdown``: a count of single seconds was heard, such as "ten, nine, eight" (D19). A
  T-minus phrase never counts.
- ``read``: the strong model's read of the last minute of speech found a ``hold``, a
  ``resumed`` or a ``called_off`` (P31, see ``speech_read``). Speech never calls a liftoff (P5).

A read starts for one of three reasons (Tasks#1862: a scrub can be said in any words, so the phrase
list is a fast path and no gate): a listed phrase in new words; the timer (whatever the words say:
``timed_read_s``, 30 s after the last read, or ``speech_hold_read_s``, 10 s, while the watch is in
``HOLD``, Tasks#2070); or a request from the watch loop through ``ReadTrigger`` when another
witness sees something strange (the clock stops or goes away, a card shows, the record changes,
T-0 passes with no liftoff). Every reason waits for new words: the same transcript gets the same
answer, so a read of words that an earlier read held is skipped. A read is first in line for a
model process (``priority``): it does not wait behind the looks. Each read logs one line with three
times and no words: the end of the newest word it read, its start and the handling of its reply.
Each listen logs one line for each new stretch of speech, also with times and no words
(Tasks#2029): the start and end of the stretch, the start of the listen, the time the clip was got,
the end of the clip and the time the transcriber returned. A word heard before, also one that the
transcriber now corrects, is not new.
When the audio ends, or the watch ends because the stream is gone, no later read will come: the
words that no read has held are read once more (``last_read``).
Each read covers the last ``speech_window_s`` (60 s) and reads start at most 30 s apart (10 s in
``HOLD``) while words come, so the reads leave no gap in the audio.

Each listen asks for the audio since the last listen and an overlap (see ``CLIP_S``). Most of it
is audio that the last listen saw, and the witness stores each stretch of speech once.

It decides nothing. ``read_error`` and ``audio_error`` pulses say that a model read or the
audio step failed; the witness goes on. A witness thread never touches the Django database.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta

from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.engine.registry import WitnessFactory
from launch_liftoff.engine.speech_read import HeardWord, SpeechReader, group_words, token
from launch_liftoff.engine.witness import Emit, Witness
from launch_liftoff.errors import StreamEnded
from launch_liftoff.phrases import speech_triggers
from launch_liftoff.priority import first_in_line
from launch_liftoff.timeutil import iso
from launch_liftoff.types import (
    AudioClip,
    LanguageDetecting,
    Segment,
    SpokenLanguage,
    Transcriber,
    VisionBackend,
)

__all__ = [
    "AUDIO_ERROR_KIND",
    "CLIP_S",
    "COUNTDOWN_KIND",
    "COUNT_GAP_S",
    "COUNT_MAX_START",
    "COUNT_MIN_RUN",
    "MAX_CLIP_S",
    "MIN_LISTEN_S",
    "OVERLAP_S",
    "READ_GAP_S",
    "SPEECH",
    "ReadTrigger",
    "SpeechWitness",
    "find_countdowns",
    "speech_factory",
    "words_from_segments",
]

logger = logging.getLogger(__name__)

SPEECH = "speech"
COUNTDOWN_KIND = "countdown"
AUDIO_ERROR_KIND = "audio_error"

COUNT_MIN_RUN = 3  # D19: three numbers in a row
COUNT_MAX_START = 10  # D19: from ten or less
COUNT_GAP_S = 4.0  # D19: each number within 4 s of the one before
# Guess G5 of the build plan: at most one model read each 10 s.
READ_GAP_S = 10.0
# Each listen asks for the newest audio, ``EngineParams.speech_chunk_s`` after the last listen.
# The clip is the time since the last listen plus OVERLAP_S, and at least CLIP_S, so that most of
# a clip is audio that the last listen saw: the transcriber keeps the words of the windows it has
# finished and gives the model only the new ones (Tasks#1894). A clip as short as the listen
# period would leave the model only a sliver of each clip once the listens drift off the
# transcriber's window grid (Tasks#1946).
CLIP_S = 30.0
# The overlap: at least one transcriber window (``WINDOW_S``), so a window that the last clip cut
# short is whole in this one.
OVERLAP_S = 10.0
# The most that one listen asks for. It must stay under the audio buffer of the stream source
# (``AUDIO_BUFFER_S``). Audio from before it is lost, and a log line says so.
MAX_CLIP_S = 120.0
# The least wait between two listens, whatever ``speech_chunk_s`` says.
MIN_LISTEN_S = 1.0
# A clip that starts this much after the end of the last one means that audio was lost.
_LOST_S = 1.0
# The same word heard again starts within this of the first time.
_REPEAT_S = 0.3
# The pieces of one word that touch, or lie this close, are one word.
_TOUCH_S = 0.1
# Two words of other text are the same word when they overlap by this part of the longer one.
_SAME_SPAN = 0.5

_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}  # fmt: skip
_TIME_UNITS = frozenset(
    {"second", "seconds", "sec", "secs", "minute", "minutes", "min", "mins", "hour", "hours"}
)
_TRIGGERS_IGNORED = frozenset({"liftoff"})  # a liftoff phrase starts no read: P5 drops its answer
# How long ``last_read`` waits for a read in flight. The loop saves a fresh lease of 180 s
# (``store.LEASE_MIN_S``, which the engine may not import) just before, and the new read needs the
# rest of it: so half of the lease at most.
LAST_READ_WAIT_S = 90.0


def _number(text: str) -> int | None:
    if text.isdigit() and len(text) <= 2:
        return int(text)
    return _NUMBERS.get(text)


def find_countdowns(words: Sequence[HeardWord]) -> list[list[tuple[int, HeardWord]]]:
    """The counts in ``words``: runs of at least three numbers, each one less than the one
    before, the first ten or less, each word within 4 s of the one before (D19).

    A number does not count when "minus" comes just before it ("T minus nine minutes", "T-minus
    10") or a unit of time comes just after it ("ten seconds", "nine minutes"). Numbers are
    words ("ten") or digits ("10"). A word that is not a number ends the run. Each run is a list
    of ``(number, word)`` and may be longer than three.
    """
    tokens = [token(w.text) for w in words]
    runs: list[list[tuple[int, HeardWord]]] = []
    run: list[tuple[int, HeardWord]] = []

    def close() -> None:
        if len(run) >= COUNT_MIN_RUN:
            runs.append(list(run))
        run.clear()

    for i, word in enumerate(words):
        number = _number(tokens[i])
        before = tokens[i - 1] if i else ""
        after = tokens[i + 1] if i + 1 < len(tokens) else ""
        if number is None or before.endswith("minus") or after in _TIME_UNITS:
            close()
            continue
        in_row = (
            run
            and number == run[-1][0] - 1
            and (word.start - run[-1][1].start).total_seconds() <= COUNT_GAP_S
        )
        if not in_row:
            close()
            if number > COUNT_MAX_START:
                continue
        run.append((number, word))
    close()
    return runs


def words_from_segments(clip: AudioClip, segments: Sequence[Segment]) -> list[HeardWord]:
    """The words of a transcript as aware times: the clip start plus each offset.

    A segment with word times gives each word its own times. A segment with none gives its
    words spread evenly over the segment. Empty words are dropped.
    """
    words: list[HeardWord] = []
    for seg in segments:
        if seg.words:
            timed = [(w.start_s, w.end_s, w.text) for w in seg.words]
        else:
            parts = seg.text.split()
            step = (seg.end_s - seg.start_s) / len(parts) if parts else 0.0
            timed = [
                (seg.start_s + k * step, seg.start_s + (k + 1) * step, part)
                for k, part in enumerate(parts)
            ]
        for start_s, end_s, text in timed:
            if text.strip():
                words.append(
                    HeardWord(
                        start=clip.started_at + timedelta(seconds=start_s),
                        end=clip.started_at + timedelta(seconds=end_s),
                        text=text.strip(),
                    )
                )
    return words


def _same_word(a: HeardWord, b: HeardWord) -> bool:
    """True when ``b`` is ``a`` heard again, with other times or another end, or its other piece.

    The same text counts when the words start within ``_REPEAT_S`` of each other (the way the
    transcriber drops a repeat; this holds for a word of no length too), or when they overlap or
    touch (a cut word and the whole word; the two pieces of a word that a window edge cut). So two
    spoken copies of one word that touch are one word. Other text counts as a change of the word
    ("to", "two") only when the words overlap by half of each: a long word with short words
    inside it is not the same word.
    """
    overlap = (min(a.end, b.end) - max(a.start, b.start)).total_seconds()
    if token(a.text) == token(b.text):
        return abs((a.start - b.start).total_seconds()) <= _REPEAT_S or overlap >= -_TOUCH_S
    lengths = ((a.end - a.start).total_seconds(), (b.end - b.start).total_seconds())
    return overlap > 0 and overlap >= _SAME_SPAN * max(lengths)


def _never_stopped() -> bool:
    return False


class ReadTrigger:
    """A hand from the watch loop to the speech witness: "read the transcript now".

    The loop thread calls ``request`` when another witness sees something strange. The witness
    attaches its own ``request_read`` while it runs. ``request`` never blocks and never raises: it
    takes a lock for a moment, and the read itself runs on a thread of its own. With no witness
    attached (it does not run, or has not started) a request does nothing.

    ``last_read`` is the other way: at the end of a watch whose stream is gone the loop asks for
    one last read on its own thread, and waits for it. The witness stays attached for it after it
    stops, so the words it keeps can still be read.

    It also carries whether the watch is in ``HOLD`` (``set_hold``, ``hold``), which sets the rate
    of the timed reads. It keeps that with or without a witness, so a new witness has it at once.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._target: Callable[[str], None] | None = None
        self._last: Callable[[Emit, Callable[[], bool]], bool] | None = None
        self._hold = False

    def set_hold(self, hold: bool) -> None:
        with self._lock:
            self._hold = hold

    @property
    def hold(self) -> bool:
        with self._lock:
            return self._hold

    def attach_last_read(self, target: Callable[[Emit, Callable[[], bool]], bool]) -> None:
        with self._lock:
            self._last = target

    def last_read(self, emit: Emit, stopped: Callable[[], bool] = _never_stopped) -> bool:
        """One last read; its pulses go to ``emit``. Blocks for as long as the model takes.
        False when there was nothing to read (``SpeechWitness.last_read``). No new read starts
        when ``stopped()`` is true."""
        with self._lock:
            target = self._last
        if target is None:
            return False
        try:
            return target(emit, stopped)
        except Exception as exc:  # the watch must still end
            logger.warning("the last speech read failed: %s", type(exc).__name__)
            return False

    def attach(self, target: Callable[[str], None] | None) -> None:
        with self._lock:
            self._target = target

    def request(self, reason: str) -> None:
        with self._lock:
            target = self._target
        if target is None:
            return
        try:
            target(reason)
        except Exception as exc:  # a request is a hint: it must never stop the loop
            logger.warning("speech read request failed: %s", type(exc).__name__)


def _spawn(task: Callable[[], None]) -> None:
    thread = threading.Thread(target=task, name="liftoff-speech-read", daemon=True)
    thread.start()


class SpeechWitness(Witness):
    """Listens, hears counts, and starts model reads.

    ``audio(seconds)`` gives the newest audio or None (``LiveStream.audio`` fits). A listen comes
    each ``speech_chunk_s`` seconds (``MIN_LISTEN_S`` at least) and asks for the audio since the
    last listen plus ``OVERLAP_S``, and for ``clip_s`` at least (``CLIP_S``) and ``MAX_CLIP_S`` at
    most. A clip that starts after the end of the last one means lost audio: one log line says
    how much.
    ``transcriber`` turns a clip into segments (``Deps.transcriber`` fits). ``vision`` is the
    model for the read; only its strong tier is used and no picture is sent. ``now`` is the
    clock (inject it in tests). ``spawn`` runs a model read: the default starts a daemon thread
    so a slow model does not stop the listening; a test passes ``lambda task: task()``.
    ``read_gap_s`` is the least time between the starts of two reads. ``timed_read_s`` is the
    longest time between two reads while words come (``EngineParams.speech_timed_read_s``);
    while ``trigger.hold`` is true it is ``EngineParams.speech_hold_read_s`` instead.
    ``trigger`` is the ``ReadTrigger`` that the loop uses to ask for a read at once. ``on_heard``
    is called after each listen that got a clip (also one that heard nothing) with the words the
    witness keeps (a copy, oldest first) and the end of the newest clip heard; the runner keeps
    both for the commentary of a notice. It runs on the witness thread and must not raise (a fault
    is logged and ignored).
    ``on_audio_end`` is called once, with the cause, when the audio source says it ended for good
    (``StreamEnded``); the witness then stops, and logs one INFO line.

    A read starts when new words hold a hold, scrub or resume phrase (``speech_triggers``; a
    liftoff phrase does not start one), when the timer's time has passed since the last read, or
    when the loop asks for one. A reason that comes while a read is in flight, or inside the gap,
    waits and starts the next read when both allow it. No read starts with no word that an
    earlier read has not held.
    """

    name = SPEECH

    def __init__(
        self,
        audio: Callable[[float], AudioClip | None],
        transcriber: Transcriber,
        vision: VisionBackend,
        *,
        params: EngineParams | None = None,
        now: Callable[[], datetime] | None = None,
        spawn: Callable[[Callable[[], None]], object] = _spawn,
        read_gap_s: float = READ_GAP_S,
        timed_read_s: float | None = None,
        trigger: ReadTrigger | None = None,
        clip_s: float = CLIP_S,
        listen_every_s: float | None = None,
        on_heard: Callable[[list[HeardWord], datetime | None], None] | None = None,
        on_audio_end: Callable[[str], None] | None = None,
        on_language: Callable[[SpokenLanguage], None] | None = None,
    ) -> None:
        params = params or EngineParams()
        self._on_heard = on_heard
        self._on_language = on_language
        self._language = SpokenLanguage()  # the newest verdict of the transcriber on this stream
        self._on_audio_end = on_audio_end
        self._audio = audio
        self._transcriber = transcriber
        # The name of this witness's stream for the transcriber, which keeps one run memory per
        # name. A random id is unique in every process, so two witnesses (two streams of one
        # watch, or two watches) never share a name, and a new witness starts a clean run.
        self._stream = uuid.uuid4().hex
        self._now = now or (lambda: datetime.now(UTC))
        self._spawn = spawn
        self._read_gap = timedelta(seconds=read_gap_s)
        self._timed = timedelta(
            seconds=params.speech_timed_read_s if timed_read_s is None else timed_read_s
        )
        self._hold_timed = timedelta(seconds=params.speech_hold_read_s)
        self._trigger = trigger
        self._emit: Emit | None = None
        self._started_at: datetime | None = None  # the first listen: the first timed read waits
        self._read_upto: datetime | None = None  # the newest word that the last read held
        self._clip_s = clip_s
        self._listen_every_s = (
            max(MIN_LISTEN_S, params.speech_chunk_s) if listen_every_s is None else listen_every_s
        )
        self._last_listen: datetime | None = None
        self._last_end: datetime | None = None  # the end of the newest clip
        self._keep = timedelta(seconds=params.speech_window_s)
        self._reader = SpeechReader(vision, window_s=params.speech_window_s, clock=self._now)
        self._lock = threading.Lock()
        self._read_done = threading.Condition(self._lock)  # told when a read is no more in flight
        self._words: list[HeardWord] = []
        self._counted: list[HeardWord] = []  # the numbers of each count that was seen
        self._pending = False
        self._in_flight = False
        self._made_last_read = False
        self._last_read_at: datetime | None = None

    def run(self, emit: Emit, stop: threading.Event) -> None:
        self._emit = emit
        if self._trigger is not None:
            self._trigger.attach(self.request_read)
            self._trigger.attach_last_read(self.last_read)
        try:
            while not stop.is_set():
                try:
                    self.step(emit)
                except StreamEnded as exc:
                    self._audio_ended(str(exc))
                    if not stop.is_set():
                        self.last_read(emit, stop.is_set)
                    return
                stop.wait(self._listen_every_s)
        finally:
            if self._trigger is not None:
                self._trigger.attach(None)
            self._emit = None

    def request_read(self, reason: str) -> None:
        """Ask for a read now (the watch loop calls it, through ``ReadTrigger``, when another
        witness sees something strange). The read starts when it is due: no read in flight, the
        gap passed, new words held. A request that is not due yet waits for the next listen."""
        logger.info("speech read requested: %s", reason[:40])
        emit = self._emit
        if emit is None:
            with self._lock:
                self._pending = True
            return
        self._start_read_if_due(emit, self._now(), triggered=True)

    def _audio_ended(self, reason: str) -> None:
        """The audio ended for good: log it once, and tell the host so a notice can say it."""
        logger.info("the audio ended; the speech witness stops listening: %s", reason[:200])
        if self._on_audio_end is None:
            return
        try:
            self._on_audio_end(reason)
        except Exception as exc:  # a note for a notice must never fail the witness
            logger.warning("speech on_audio_end failed: %s", type(exc).__name__)

    def step(self, emit: Emit) -> None:
        """One listen: fetch audio, hear counts, start a read when one is due.

        Raises ``StreamEnded`` when the audio source says so. Any other failure of the audio
        or the transcriber gives one ``audio_error`` pulse.
        """
        listened_at = self._now()
        if self._started_at is None:
            self._started_at = listened_at
        try:
            clip = self._audio(self._clip_length(listened_at))
            got_at = self._now()
            heard = (
                words_from_segments(clip, self._transcriber.transcribe(clip, stream=self._stream))
                if clip
                else []
            )
            transcribed_at = self._now()
            first: list[HeardWord] = []
            new = self._remember(heard, first)
        except StreamEnded:
            raise
        except Exception as exc:
            logger.warning("speech listen failed: %s", type(exc).__name__)
            at = self._now()
            emit(
                Pulse(
                    witness=SPEECH,
                    kind=AUDIO_ERROR_KIND,
                    value={"error": type(exc).__name__, "message": str(exc)[:200]},
                    frame_at=at,
                    arrived_at=at,
                )
            )
            return
        if clip:  # a listen that failed, or heard nothing, leaves the state of the last good one
            self._note_good_listen(listened_at, clip)
            self._log_heard(first, listened_at, got_at, clip, transcribed_at)
            self._tell_heard()
            self._tell_language()
        now = self._now()
        self._emit_countdowns(emit, now)
        kinds = speech_triggers(" ".join(w.text for w in new)) - _TRIGGERS_IGNORED
        self._start_read_if_due(emit, now, triggered=bool(kinds))

    def _log_heard(
        self,
        first: Sequence[HeardWord],
        listened_at: datetime,
        got_at: datetime,
        clip: AudioClip,
        transcribed_at: datetime,
    ) -> None:
        """One line for each stretch of words heard for the first time: times only, no word."""
        for line in group_words(sorted(first, key=lambda w: w.start)):
            logger.info(
                "speech heard: audio %s to %s, listen started %s, clip got %s, clip end %s, "
                "transcriber returned %s",
                iso(line[0].start),
                iso(line[-1].end),
                iso(listened_at),
                iso(got_at),
                iso(clip.started_at + timedelta(seconds=clip.duration_s)),
                iso(transcribed_at),
            )

    def _tell_heard(self) -> None:
        if self._on_heard is None:
            return
        with self._lock:
            words = list(self._words)
        try:
            self._on_heard(words, self._last_end)
        except Exception as exc:  # the commentary of a notice must never stop the listening
            logger.warning("speech on_heard failed: %s", type(exc).__name__)

    def _tell_language(self) -> None:
        """Ask the transcriber for the language verdict of this stream and pass a change on.
        A transcriber without ``spoken_language`` gives ``unknown``, silently."""
        if not isinstance(self._transcriber, LanguageDetecting):
            return
        try:
            verdict = self._transcriber.spoken_language(self._stream)
            if not isinstance(verdict, SpokenLanguage) or verdict == self._language:
                return
            self._language = verdict
            if self._on_language is not None:
                self._on_language(verdict)
        except Exception as exc:  # a note for a notice must never stop the listening
            logger.warning("speech language verdict failed: %s", type(exc).__name__)

    def _clip_length(self, now: datetime) -> float:
        """Seconds to ask for: the time since the last good listen plus the overlap, in limits."""
        since = 0.0 if self._last_listen is None else (now - self._last_listen).total_seconds()
        return min(MAX_CLIP_S, max(self._clip_s, since + OVERLAP_S))

    def _note_good_listen(self, listened_at: datetime, clip: AudioClip) -> None:
        """Change the state after a clip was transcribed, and log audio that no clip held.

        A clip that starts after the end of the newest one means that the audio between them
        was not heard. It is exact when the times of the clips are: a skip of the audio that the
        buffer does not see (under 3 s, ``AUDIO_SKIP_MIN_S``) moves them without a gap.
        """
        if self._last_end is not None:
            lost_s = (clip.started_at - self._last_end).total_seconds()
            if lost_s > _LOST_S:
                logger.warning("speech lost %.0f s of audio between two listens", lost_s)
        end = clip.started_at + timedelta(seconds=clip.duration_s)
        self._last_end = end if self._last_end is None else max(end, self._last_end)
        self._last_listen = listened_at

    def _remember(
        self, heard: list[HeardWord], first: list[HeardWord] | None = None
    ) -> list[HeardWord]:
        """Store the words that an earlier clip did not give. Return them, and add to ``first``
        those heard for the first time (not a change of a stored word).

        The transcriber gives a word of a window that the clip cuts short with its end at the cut
        and gives it again, with its true end, when the window is whole; a model may also change
        a word ("to", then "two"). So a heard word that is the same word as a stored one
        (``_same_word``) takes its place with the two spans joined, and counts as new only when
        its text differs. Any other word is new, whatever its time, unless it is older than
        the words that the witness keeps. The times of the clips follow the samples (see
        ``_PcmBuffer``), so a word does not come again with a shifted time.
        """
        with self._lock:
            latest = max((w.end for w in [*self._words, *heard]), default=None)
            new: list[HeardWord] = []
            for word in heard:
                if latest is not None and word.end < latest - self._keep:
                    continue
                at = next((i for i, old in enumerate(self._words) if _same_word(old, word)), None)
                if at is None:
                    new.append(word)
                    self._words.append(word)
                    if first is not None:
                        first.append(word)
                    continue
                old = self._words[at]
                if token(old.text) != token(word.text):
                    new.append(word)
                self._words[at] = HeardWord(
                    min(old.start, word.start), max(old.end, word.end), word.text
                )
            if self._words:
                cutoff = max(w.end for w in self._words) - self._keep
                self._words = [w for w in self._words if w.end >= cutoff]
                self._words.sort(key=lambda w: w.start)  # the readers need time order
        return new

    def _emit_countdowns(self, emit: Emit, now: datetime) -> None:
        with self._lock:
            words = list(self._words)
            newest = max((w.end for w in words), default=None)
            if newest is not None:  # forget the counts that have left the words kept
                self._counted = [w for w in self._counted if w.end >= newest - self._keep]
        for run in find_countdowns(words):
            third = run[COUNT_MIN_RUN - 1][1]
            known = any(_same_word(done, third) for done in self._counted)
            unseen = [w for _, w in run if not any(_same_word(d, w) for d in self._counted)]
            self._counted.extend(unseen)  # every number: a later part of the count is not a new one
            if known:
                continue  # one spoken count gives one pulse, whatever a repeat does to its times
            heard = run[:COUNT_MIN_RUN]
            emit(
                Pulse(
                    witness=SPEECH,
                    kind=COUNTDOWN_KIND,
                    value={
                        "numbers": [n for n, _ in heard],
                        "quote": " ".join(w.text for _, w in heard),
                    },
                    frame_at=third.start,
                    arrived_at=now,
                )
            )

    def _timer_due(self, now: datetime) -> bool:
        """True when the time of the timer has passed since the last read (or the first listen):
        ``timed_read_s``, or ``speech_hold_read_s`` in ``HOLD``."""
        since = self._last_read_at or self._started_at
        hold = self._trigger is not None and self._trigger.hold
        timed = self._hold_timed if hold else self._timed
        return since is not None and now - since >= timed

    def _start_read_if_due(self, emit: Emit, now: datetime, *, triggered: bool) -> None:
        with self._lock:
            self._pending = self._pending or triggered
            due = (
                (self._pending or self._timer_due(now))
                and self._has_unread_words()
                and not self._in_flight
                and (self._last_read_at is None or now - self._last_read_at >= self._read_gap)
            )
            if not due:
                return
            words = self._take_words(now)
        try:
            self._spawn(lambda: self._read(emit, words, now))
        except Exception:
            self._read_ended()
            raise

    def last_read(self, emit: Emit, stopped: Callable[[], bool] = _never_stopped) -> bool:
        """Read, on the calling thread, the words that no read has held: the audio or the watch
        has ended and no later read will come. The gap, the timer and the triggers do not count.
        A read in flight is waited for first, so its pulses are out when this returns. True when
        a read was waited for or made, now or by an earlier ``last_read``: its pulses may not
        be taken yet. No new read starts when ``stopped()`` is true after the wait."""
        with self._read_done:
            waited = self._in_flight
            if not self._read_done.wait_for(lambda: not self._in_flight, LAST_READ_WAIT_S):
                return waited
            if stopped() or not self._has_unread_words():
                return waited or self._made_last_read
            self._made_last_read = True
            now = self._now()
            words = self._take_words(now)
        self._read(emit, words, now)
        return True

    def _has_unread_words(self) -> bool:
        """True when a word is newer than every word the last read held. Under ``_lock``."""
        newest = max((w.end for w in self._words), default=None)
        return newest is not None and (self._read_upto is None or newest > self._read_upto)

    def _take_words(self, now: datetime) -> list[HeardWord]:
        """Mark a read that starts now and give its words. Under ``_lock``."""
        self._pending = False
        self._in_flight = True
        self._last_read_at = now
        self._read_upto = max(w.end for w in self._words)
        return list(self._words)

    def _read(self, emit: Emit, words: list[HeardWord], now: datetime) -> None:
        try:
            try:
                with first_in_line():
                    pulses = self._reader.read(words, now)
            finally:  # a read that fails is logged too
                self._log_read(words, now)
            for pulse in pulses:
                emit(pulse)
        finally:
            self._read_ended()

    def _log_read(self, words: list[HeardWord], started: datetime) -> None:
        """One line for each read: times only, no word and no model text."""
        logger.info(
            "speech read: newest word %s, started %s, reply handled %s",
            iso(max(w.end for w in words)),
            iso(started),
            iso(self._now()),
        )

    def _read_ended(self) -> None:
        with self._read_done:
            self._in_flight = False
            self._read_done.notify_all()


def speech_factory(
    audio: Callable[[float], AudioClip | None],
    transcriber: Transcriber,
    vision: VisionBackend,
    **kwargs,
) -> WitnessFactory:
    """A zero-argument factory for ``WitnessRegistry.register(SPEECH, ...)``.

    ``kwargs`` go to ``SpeechWitness``. Each call builds a new witness with empty buffers.
    """
    return lambda: SpeechWitness(audio, transcriber, vision, **kwargs)
