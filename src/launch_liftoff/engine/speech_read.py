"""The model read of the speech witness (build unit U13). No Django import, no thread.

``SpeechReader.read`` asks the strong model about the last minute of speech, with the existing
``transcript_prompt`` and no picture. It gives one ``read`` pulse for each call the model
makes (``hold``, ``resumed``, ``called_off``), each timed at the words of its quote (P31) and
not at the time of the read. ``lifted_off`` is dropped: speech takes no part in a liftoff call
(P5). A model that fails, or a reply that cannot be read, gives one ``read_error`` pulse.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.parse import parse_speech_call
from launch_liftoff.prompts import transcript_prompt
from launch_liftoff.timeutil import iso
from launch_liftoff.types import SpeechCall, VisionBackend

__all__ = [
    "READ_ERROR_KIND",
    "READ_KIND",
    "WITNESS",
    "HeardWord",
    "SpeechReader",
    "find_quote",
    "group_words",
    "token",
    "transcript_lines",
]

WITNESS = "speech"
READ_KIND = "read"
READ_ERROR_KIND = "read_error"

_MESSAGE_LIMIT = 200
# A new line of the transcript starts after this much silence, or after this many words.
_LINE_GAP_S = 1.0
_LINE_WORDS = 30
# The quote may be a little different from the words (a comma, a case); try its first words.
_QUOTE_HEAD = 4
# The same call quoted again in a later read (the window is a minute, a read each 10 s).
_SAME_CALL_S = 2.0


@dataclass(frozen=True)
class HeardWord:
    """One spoken word with its start and end as aware times (the clip start plus its offset)."""

    start: datetime
    end: datetime
    text: str


def token(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def group_words(words: Sequence[HeardWord]) -> list[list[HeardWord]]:
    """The words as stretches of speech, oldest first. A stretch ends at a pause of a second or
    more, or after 30 words."""
    lines: list[list[HeardWord]] = []
    for word in words:
        if (
            lines
            and len(lines[-1]) < _LINE_WORDS
            and (word.start - lines[-1][-1].end).total_seconds() < _LINE_GAP_S
        ):
            lines[-1].append(word)
        else:
            lines.append([word])
    return lines


def transcript_lines(words: Sequence[HeardWord], now: datetime) -> str:
    """One line for each stretch of speech, oldest first: ``[12 s ago] And liftoff.``

    A line ends at a pause of a second or more, or after 30 words (``group_words``); the number
    is how long ago its last word ended, as ``transcript_prompt`` asks.
    """
    return "\n".join(
        f"[{max(0.0, (now - line[-1].end).total_seconds()):.0f} s ago] "
        + " ".join(w.text for w in line)
        for line in group_words(words)
    )


def find_quote(words: Sequence[HeardWord], quote: str) -> datetime | None:
    """The start of the newest run of words that spells ``quote``, or None.

    Case, punctuation and spaces do not count. When the whole quote is not found, its first
    four words are tried.
    """
    heard = [(i, token(w.text)) for i, w in enumerate(words)]
    heard = [(i, t) for i, t in heard if t]
    wanted = [t for t in (token(part) for part in quote.split()) if t]
    for length in dict.fromkeys((len(wanted), min(_QUOTE_HEAD, len(wanted)))):
        if length == 0:
            return None
        head = wanted[:length]
        for start in range(len(heard) - length, -1, -1):
            if [t for _, t in heard[start : start + length]] == head:
                return words[heard[start][0]].start
    return None


class SpeechReader:
    """Reads the last ``window_s`` seconds of speech with the strong model.

    Not thread-safe, and the witness runs one read at a time. It keeps the calls it has
    already reported, so the same words quoted by the next read give no second pulse.
    """

    def __init__(self, vision: VisionBackend, window_s: float = 60.0) -> None:
        self._vision = vision
        self._window = timedelta(seconds=window_s)
        self._reported: dict[tuple[str, str], tuple[datetime, datetime]] = {}

    def read(self, words: Sequence[HeardWord], now: datetime) -> list[Pulse]:
        """One read. ``now`` is the time of the read, an aware time.

        Returns one ``read`` pulse for each call the model makes, or one ``read_error``
        pulse, or nothing (no words in the window, or the model made no call). A ``read``
        pulse has ``frame_at`` at the words of the quote and ``arrived_at`` at ``now``. Its
        value holds ``hold``, ``resumed`` and ``called_off`` (exactly one is true), ``quote``,
        ``read_at`` (``now``) and ``placed`` (false when the quote was not found in the words,
        and then ``frame_at`` is ``now``).
        """
        window = [w for w in words if w.end >= now - self._window]
        if not window:
            return []
        try:
            reply = self._vision.ask(
                b"", transcript_prompt(transcript_lines(window, now)), "strong"
            )
            call = parse_speech_call(reply.text, at=now)
        except Exception as exc:
            return [self._error(exc, now)]
        return self._pulses(call, window, now)

    def _pulses(self, call: SpeechCall, window: Sequence[HeardWord], now: datetime) -> list[Pulse]:
        # ``call.lifted_off`` is dropped on purpose (P5).
        calls = (
            ("hold", call.hold, call.hold_quote),
            ("resumed", call.resumed, call.resumed_quote),
            ("called_off", call.called_off, call.quote),
        )
        pulses = []
        for name, flag, quote in calls:
            if not flag:
                continue
            said = find_quote(window, quote)
            at = said or now
            if self._seen(name, quote, at, now, placed=said is not None):
                continue
            self._reported[(name, quote)] = (at, now)
            value = {"hold": False, "resumed": False, "called_off": False}
            value[name] = True
            value.update(quote=quote, read_at=iso(now), placed=said is not None)
            pulses.append(
                Pulse(witness=WITNESS, kind=READ_KIND, value=value, frame_at=at, arrived_at=now)
            )
        return pulses

    def _seen(self, name: str, quote: str, at: datetime, now: datetime, *, placed: bool) -> bool:
        """True when an earlier read gave this call: the same words, or (not found) the same
        quote within the window."""
        before = self._reported.get((name, quote))
        if before is None:
            return False
        said, read = before
        if placed:
            return abs((at - said).total_seconds()) < _SAME_CALL_S
        return now - read < self._window

    @staticmethod
    def _error(exc: Exception, now: datetime) -> Pulse:
        return Pulse(
            witness=WITNESS,
            kind=READ_ERROR_KIND,
            value={"error": type(exc).__name__, "message": str(exc)[:_MESSAGE_LIMIT]},
            frame_at=now,
            arrived_at=now,
        )
