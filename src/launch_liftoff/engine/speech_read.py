"""The model read of the speech witness (build unit U13). No Django import, no thread.

``SpeechReader.read`` asks the strong model about the last minute of speech, with the existing
``transcript_prompt`` and no picture. It gives one ``read`` pulse for each call the model
makes (``hold``, ``resumed``, ``called_off``). The time of the words of its quote (P31) is
``quote_start`` in the value (``pulses.said_at``). The pulse itself is stamped when the reply is
handled: the decider drops an event that is more than 30 s behind the newest one, and a timed read
quotes words that are older than that (Tasks#1862). ``lifted_off`` is dropped: speech takes no
part in a liftoff call (P5). A model that fails, or a reply that cannot be read, gives one
``read_error`` pulse.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from launch_liftoff.engine.pulses import QUOTE_END_KEY, QUOTE_START_KEY, Pulse
from launch_liftoff.parse import parse_speech_call
from launch_liftoff.prompts import transcript_prompt
from launch_liftoff.timeutil import iso
from launch_liftoff.types import SpeechCall, VisionBackend

__all__ = [
    "READ_ERROR_KIND",
    "READ_KIND",
    "WITNESS",
    "HeardWord",
    "QuoteSpan",
    "SpeechReader",
    "find_quote",
    "find_quote_span",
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


@dataclass(frozen=True)
class QuoteSpan:
    """Where a quote stands in the words: its first word starts at ``start``, its last word ends at
    ``end``, and the stretch of speech that holds it (``group_words``) ends at ``line_end``."""

    start: datetime
    end: datetime
    line_end: datetime


def _find_run(words: Sequence[HeardWord], quote: str) -> tuple[int, int] | None:
    """The index of the first and of the last word of the newest run that spells ``quote``."""
    heard = [(i, token(w.text)) for i, w in enumerate(words)]
    heard = [(i, t) for i, t in heard if t]
    wanted = [t for t in (token(part) for part in quote.split()) if t]
    for length in dict.fromkeys((len(wanted), min(_QUOTE_HEAD, len(wanted)))):
        if length == 0:
            return None
        head = wanted[:length]
        for start in range(len(heard) - length, -1, -1):
            if [t for _, t in heard[start : start + length]] == head:
                return heard[start][0], heard[start + length - 1][0]
    return None


def find_quote(words: Sequence[HeardWord], quote: str) -> datetime | None:
    """The start of the newest run of words that spells ``quote``, or None.

    Case, punctuation and spaces do not count. When the whole quote is not found, its first
    four words are tried.
    """
    run = _find_run(words, quote)
    return None if run is None else words[run[0]].start


def find_quote_span(words: Sequence[HeardWord], quote: str) -> QuoteSpan | None:
    """The same run as ``find_quote``, with its end and the end of its stretch of speech."""
    run = _find_run(words, quote)
    if run is None:
        return None
    last = words[run[1]]
    line_end = next(
        (line[-1].end for line in group_words(words) if any(w is last for w in line)), last.end
    )
    return QuoteSpan(words[run[0]].start, last.end, max(line_end, last.end))


class SpeechReader:
    """Reads the last ``window_s`` seconds of speech with the strong model.

    Not thread-safe, and the witness runs one read at a time. It keeps the calls it has
    already reported, so the same words quoted by the next read give no second pulse.
    """

    def __init__(
        self,
        vision: VisionBackend,
        window_s: float = 60.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._vision = vision
        self._clock = clock  # the time a reply is handled; None: the time of the read
        self._window = timedelta(seconds=window_s)
        # Each call reported: its name, its quote, where its words stood (None when the quote was
        # not found) and when the read gave it. A later read of the same sentence gives no pulse.
        self._reported: list[tuple[str, str, QuoteSpan | None, datetime]] = []

    def read(self, words: Sequence[HeardWord], now: datetime) -> list[Pulse]:
        """One read. ``now`` is the time the read starts, an aware time.

        Returns one ``read`` pulse for each call the model makes, or one ``read_error``
        pulse, or nothing (no words in the window, or the model made no call). Each pulse has
        ``frame_at`` and ``arrived_at`` at the time the reply is handled (``clock``). The value
        of a ``read`` pulse holds ``hold``, ``resumed`` and ``called_off`` (exactly one is
        true), ``quote``, ``quote_start`` (when the words of the quote started), ``read_at``
        (``now``) and ``placed`` (false when the quote was not found in the words, and then
        ``quote_start`` is ``now``).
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
            return [self._error(exc, self._handled(now))]
        return self._pulses(call, window, now, self._handled(now))

    def _handled(self, now: datetime) -> datetime:
        return now if self._clock is None else max(now, self._clock())

    def _pulses(
        self, call: SpeechCall, window: Sequence[HeardWord], now: datetime, handled: datetime
    ) -> list[Pulse]:
        # ``call.lifted_off`` is dropped on purpose (P5).
        calls = (
            ("hold", call.hold, call.hold_quote),
            ("resumed", call.resumed, call.resumed_quote),
            ("called_off", call.called_off, call.quote),
        )
        pulses = []
        self._reported = [r for r in self._reported if now - r[3] < self._window]
        for name, flag, quote in calls:
            if not flag:
                continue
            span = find_quote_span(window, quote)
            at = span.start if span is not None else now
            if self._seen(name, quote, span, now):
                continue
            self._reported.append((name, quote, span, now))
            value = {"hold": False, "resumed": False, "called_off": False}
            value[name] = True
            value.update(quote=quote, read_at=iso(now), placed=span is not None)
            value[QUOTE_START_KEY] = iso(at)
            if span is not None:
                value[QUOTE_END_KEY] = iso(span.line_end)
            pulses.append(
                Pulse(
                    witness=WITNESS,
                    kind=READ_KIND,
                    value=value,
                    frame_at=handled,
                    arrived_at=handled,
                )
            )
        return pulses

    def _seen(self, name: str, quote: str, span: QuoteSpan | None, now: datetime) -> bool:
        """True when an earlier read gave this call: the same words (any quote that starts within
        ``_SAME_CALL_S`` of the earlier one, or inside its words), or (not found) the same quote
        within the window."""
        for before_name, before_quote, before, read in self._reported:
            if before_name != name:
                continue
            if span is None:
                if before_quote == quote and now - read < self._window:
                    return True
            elif before is not None and (
                abs((span.start - before.start).total_seconds()) < _SAME_CALL_S
                or (span.start < before.end and before.start < span.end)
            ):
                return True
        return False

    @staticmethod
    def _error(exc: Exception, now: datetime) -> Pulse:
        return Pulse(
            witness=WITNESS,
            kind=READ_ERROR_KIND,
            value={"error": type(exc).__name__, "message": str(exc)[:_MESSAGE_LIMIT]},
            frame_at=now,
            arrived_at=now,
        )
