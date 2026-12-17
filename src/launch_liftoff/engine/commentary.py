"""What the commentary said around a call, and whether the audio agrees with it (Tasks#1957).
No Django import, no model call, no wait.

The speech witness hands each listen's words to a ``HeardLog`` (``SpeechWitness(on_heard=...)``).
At a call, ``judge`` reads that log and the speech pulses the loop kept. It uses what has been
heard up to that moment and never waits for a transcription still running: speech that arrives
after the notice went out changes nothing (no second notice).

The verdict reuses the phrase lists of ``phrases.speech_triggers`` (the pre-filter of the speech
witness) and the ``read`` and ``countdown`` pulses of the witness. There is no second phrase list.

* ``agrees``: the audio gave the same event near the call (liftoff words for a liftoff, hold
  words or a hold read for a hold, scrub words or a called-off read for a scrub), and nothing
  newer says another event.
* ``disagrees``: it gave another event near the call (hold or scrub words near a liftoff, unless
  a later resume or count cancels them; liftoff or scrub words, or a count that runs on
  ``COUNT_AFTER_MARGIN_S`` past the call, during a hold; liftoff or resume words or the same count
  for a scrub). For a notice with no call, any hold, scrub or liftoff words in the last 90 s.
* ``silent``: the speech witness listened and heard nothing that bears on the call.
* ``not_run``: it never finished a listen (no audio path, no transcriber, a recording with no
  sound, or the witness was not started).
* ``""``: a row with no such data.

The window for contrary words is ``WINDOW_BEFORE_S`` before to ``WINDOW_AFTER_S`` after the frame
of the call; agreeing words count only from ``AGREE_BEFORE_S`` before it (see the constant).
Audio and frames are two time lines (the live run measured 0.4 to 1.6 s between them),
and a commentator speaks before the first visible movement (ignition calls, "hold, hold, hold")
or just after it, by a few seconds; a window of seconds, not one second, keeps the verdict from
swinging on that offset. The after side only holds what was heard before the notice.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from launch_liftoff.engine.pulses import Event, said_at
from launch_liftoff.engine.speech_read import HeardWord, group_words
from launch_liftoff.engine.trees import countdown, hold, signals
from launch_liftoff.engine.witnesses.speech import AUDIO_ERROR_KIND, COUNTDOWN_KIND
from launch_liftoff.phrases import speech_triggers
from launch_liftoff.timeutil import to_utc

__all__ = [
    "AGREES",
    "DISAGREES",
    "HEARD_BACK_S",
    "HEARD_CHARS",
    "HEARD_LINES",
    "NOT_RUN",
    "SILENT",
    "AGREE_BEFORE_S",
    "WINDOW_AFTER_S",
    "WINDOW_BEFORE_S",
    "Commentary",
    "HeardLog",
    "judge",
]

AGREES = "agrees"
DISAGREES = "disagrees"
SILENT = "silent"
NOT_RUN = "not_run"

HEARD_LINES = 6  # lines of commentary in a notice
HEARD_CHARS = 160  # characters in one line
HEARD_BACK_S = 90.0  # no line older than this before the call
WINDOW_BEFORE_S = 15.0  # contrary words count from this far before the frame of the call
WINDOW_AFTER_S = 10.0
# Agreeing words count from this far before the frame, a shorter reach than the contrary words.
# The phrase lists match a word like "liftoff" in any sentence ("ten seconds to liftoff, we are
# go"), so early talk must not agree. Commentators say the word ahead of the event only by a
# moment, and the audio time line runs later than the frame line, so the real words land after
# the frame of the call, not long before it.
AGREE_BEFORE_S = 6.0
_KEEP_S = 150.0  # the log keeps this much speech behind the newest word
_SILENT_LOOKBACK_S = 60.0
COUNT = "count"  # the kind of a ``countdown`` pulse of the speech witness (a spoken count)

# A spoken count after a hold or a scrub call disagrees only when it reaches this far past the
# frame of the call. Audio time and frame time are two time lines that are not aligned: until
# Tasks#1949 lands, an audio time can sit up to about 4 s later than the frame time of the same
# moment (3.7 s measured on 2026-12-14), so the count that stopped the clock can be heard to run on
# for that long.
COUNT_AFTER_MARGIN_S = 5.0

# What each call expects to hear.
_EXPECTED = {countdown.CALL_LIFTOFF: "liftoff", signals.CALL_HOLD: "hold", hold.CALL_SCRUB: "scrub"}
_NO_CALL_EVENTS = frozenset({"liftoff", "hold", "scrub"})
# The ``read`` flags of the speech witness, as the kinds of ``speech_triggers``.
_READ_KINDS = (
    (signals.SPEECH_HOLD_KEY, "hold"),
    (hold.SPEECH_CALLED_OFF_KEY, "scrub"),
    (hold.SPEECH_RESUMED_KEY, "resume"),
)


@dataclass(frozen=True)
class Commentary:
    """The commentary of a notice: the lines heard, the verdict and its one-line reason."""

    heard: tuple[str, ...] = ()
    verdict: str = ""
    note: str = ""


class HeardLog:
    """The words the speech witness has heard, kept for the notice of a call.

    ``set`` runs on the witness thread (``SpeechWitness(on_heard=log.set)``), ``snapshot`` on the
    loop thread. The words are the ones in a listen's snapshot over the older ones that it no
    longer holds; the log keeps ``_KEEP_S`` seconds behind the newest word. Memory: a few hundred
    short words.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._words: list[HeardWord] = []
        self._listens = 0

    def set(self, words: Sequence[HeardWord]) -> None:
        with self._lock:
            self._listens += 1
            if words:
                first = min(w.start for w in words)
                older = [w for w in self._words if w.end < first]
                merged = sorted([*older, *words], key=lambda w: w.start)
                cutoff = max(w.end for w in merged) - timedelta(seconds=_KEEP_S)
                self._words = [w for w in merged if w.end >= cutoff]

    def snapshot(self) -> tuple[list[HeardWord], bool]:
        """The words so far, and whether the witness finished a listen (it ran)."""
        with self._lock:
            return list(self._words), self._listens > 0


def _clock(at: datetime) -> str:
    return f"{to_utc(at):%H:%M:%S}"


def _lines(words: Sequence[HeardWord]) -> list[tuple[datetime, str]]:
    """The stretches of speech as ``(start, text)``, oldest first."""
    return [(line[0].start, " ".join(w.text for w in line)) for line in group_words(words)]


def _heard_lines(lines: Sequence[tuple[datetime, str]]) -> tuple[str, ...]:
    out = []
    for start, text in lines[-HEARD_LINES:]:
        text = " ".join(text.split())
        if len(text) > HEARD_CHARS - 12:
            text = text[: HEARD_CHARS - 15].rstrip() + "..."
        out.append(f'{_clock(start)} "{text}"')
    return tuple(out)


def _hits(
    lines: Sequence[tuple[datetime, str]], events: Sequence[Event], at: datetime
) -> list[tuple[datetime, str]]:
    """The kinds of speech in the window around ``at`` as ``(time, kind)``, oldest first: the
    phrases of each line, the ``read`` pulses of the speech witness and its ``countdown``
    pulses (kind ``COUNT``)."""
    lo, hi = at - timedelta(seconds=WINDOW_BEFORE_S), at + timedelta(seconds=WINDOW_AFTER_S)
    found = [
        (start, kind)
        for start, text in lines
        if lo <= start <= hi
        for kind in sorted(speech_triggers(text))
    ]
    for event in events:
        pulse = event.pulse
        if pulse.witness != signals.SPEECH_WITNESS or not lo <= said_at(pulse) <= hi:
            continue
        if pulse.kind == signals.SPEECH_READ_KIND:
            found += [(said_at(pulse), kind) for key, kind in _READ_KINDS if pulse.value.get(key)]
        elif pulse.kind == COUNTDOWN_KIND:
            found.append((pulse.frame_at, COUNT))
    return sorted(found)


def _contrary_hits(
    call_kind: str, hits: Sequence[tuple[datetime, str]], at: datetime
) -> list[tuple[datetime, str]]:
    """The hits that say another event than the call.

    * liftoff: hold or scrub words, unless a later resume or a later spoken count cancels them
      (the count went on after the hold);
    * hold: liftoff or scrub words, or a spoken count that goes on to ``COUNT_AFTER_MARGIN_S``
      after the frame of the call;
    * scrub: liftoff or resume words, or the same late count.
    """
    if call_kind == countdown.CALL_LIFTOFF:
        return [
            (t, k)
            for t, k in hits
            if k in ("hold", "scrub")
            and not any(later > t and other in ("resume", COUNT) for later, other in hits)
        ]
    late = at + timedelta(seconds=COUNT_AFTER_MARGIN_S)
    kinds = {signals.CALL_HOLD: ("liftoff", "scrub"), hold.CALL_SCRUB: ("liftoff", "resume")}
    return [(t, k) for t, k in hits if k in kinds.get(call_kind, ()) or (k == COUNT and t >= late)]


def _offset(when: datetime, at: datetime) -> str:
    seconds = (when - at).total_seconds()
    if abs(seconds) < 1:
        return "at the frame of the call"
    return f"{abs(seconds):.0f} s {'after' if seconds > 0 else 'before'} the frame of the call"


def _words_of(kind: str) -> str:
    return "a spoken count" if kind == COUNT else f"{kind} words"


def judge(
    call_kind: str | None,
    at: datetime | None,
    words: Sequence[HeardWord],
    events: Sequence[Event],
    *,
    ran: bool,
) -> Commentary:
    """The commentary of one call (``call_kind`` and ``at`` None: a notice with no call).

    ``ran`` is True when the speech witness finished a listen. A speech pulse in ``events`` also
    shows that it ran."""
    speech = [e for e in events if e.pulse.witness == signals.SPEECH_WITNESS]
    # An ``audio_error`` pulse says a listen failed: it is no proof that the witness listened.
    heard_pulses = [e for e in speech if e.pulse.kind != AUDIO_ERROR_KIND]
    if not (ran or words or heard_pulses):
        failed = len(speech) > len(heard_pulses)
        return Commentary(
            (),
            NOT_RUN,
            "the speech witness's listen failed (an audio error)"
            if failed
            else "the speech witness did not listen (no audio, no transcriber, or a recording "
            "with no sound)",
        )
    anchor = at or max((w.end for w in words), default=None)
    if anchor is None:
        return Commentary((), SILENT, f"no speech in the last {_SILENT_LOOKBACK_S:.0f} s")
    back = anchor - timedelta(seconds=HEARD_BACK_S)
    forward = anchor + timedelta(seconds=WINDOW_AFTER_S if at else 0)
    nearby = [w for w in words if w.end >= back and w.start <= forward]
    lines = _lines(nearby)
    heard = _heard_lines(lines)
    if call_kind is None:
        return _judge_no_call(heard, lines, anchor)
    hits = _hits(lines, heard_pulses, anchor)
    expected = _EXPECTED.get(call_kind)
    agree_from = anchor - timedelta(seconds=AGREE_BEFORE_S)
    same = [(t, k) for t, k in hits if k == expected and t >= agree_from]
    other = _contrary_hits(call_kind, hits, anchor)
    if same and (not other or same[-1][0] >= other[-1][0]):
        when, kind = min(same, key=lambda h: abs((h[0] - anchor).total_seconds()))
        return Commentary(heard, AGREES, f"heard {_words_of(kind)} {_offset(when, anchor)}")
    if other:
        when, kind = other[-1]
        return Commentary(
            heard,
            DISAGREES,
            f"heard {_words_of(kind)} {_offset(when, anchor)}, not {expected} words",
        )
    return Commentary(heard, SILENT, _silent_note(lines, anchor, expected))


def _silent_note(lines: Sequence[tuple[datetime, str]], at: datetime, expected: str | None) -> str:
    recent = [s for s, _ in lines if s >= at - timedelta(seconds=_SILENT_LOOKBACK_S)]
    if not recent:
        return f"no speech in the last {_SILENT_LOOKBACK_S:.0f} s"
    about = f"with {expected} words" if expected else "about an event"
    return f"heard {len(recent)} lines in the last {_SILENT_LOOKBACK_S:.0f} s, none {about}"


def _judge_no_call(
    heard: tuple[str, ...], lines: Sequence[tuple[datetime, str]], anchor: datetime
) -> Commentary:
    """A notice with no call: speech that names an event disagrees with the missing call."""
    named = [
        (start, kind)
        for start, text in lines
        for kind in sorted(speech_triggers(text) & _NO_CALL_EVENTS)
    ]
    if named:
        when, kind = named[-1]
        return Commentary(
            heard,
            DISAGREES,
            f"heard {kind} words at {_clock(when)} but the watch made no call",
        )
    return Commentary(heard, SILENT, _silent_note(lines, anchor, None))
