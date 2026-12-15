"""A ``Transcriber`` on faster-whisper that gives each word its time (build plan unit U9).

The speech witness hands it the clip of ``stream.audio(seconds)``: 16 kHz mono
16-bit WAV bytes. It cuts the clip into overlapping windows, asks the model for word times in
each window and moves the times to the start of the clip. The times in the answer count from the
start of the clip, as the ``Transcriber`` protocol says; the caller adds ``clip.started_at``.

Each window gives only the words in its own zone: the part of it that is at least a margin
(``(window_s - step_s) / 2``, 2.5 s) from both of its edges. The zones of the windows meet
without a gap and without an overlap, so each stretch of the stream belongs to one window that
heard it with context on both sides, and a word that an edge cuts in two is never used: the
window that holds it whole gives it (Tasks#1948). The words of a zone that start after the end of
the word before it from an earlier window are pieces of that word and are dropped.

The transcriber remembers the windows it has done (Tasks#1894). The speech witness asks for
more audio than one step (``CLIP_S`` at least, and the time since its last listen plus
``OVERLAP_S``), so most of each clip is audio that an earlier call saw: a later call keeps the
words of the finished windows and gives the model only the windows that reach new audio. The
window grid is fixed at the first clip, so a window holds the same audio in every call. A clip
shorter than one window that starts after a grid point would give the model only the part after
the next grid point, so the caller must not ask for clips of the length of its listen period
(Tasks#1946). A window that the clip cuts short is done again at the next call: its words, up
to the end of the clip, come at once (the newest words wait for no later window), with their
end at the cut, and again with their true end when the window is whole. The caller treats two
words that hold the same time as one word.

The model gets a float32 numpy array (PCM / 32768) and never a file, so ``av`` does not run
(faster-whisper 1.2.1 calls ``av.open(..., metadata_errors=...)``, which ``av`` 19 refuses).

The model comes from a factory and loads at the first call, so a test loads no weights and the
host's process starts fast. The call to faster-whisper was checked against its 1.1.1 source
(``WhisperModel.__init__`` and ``transcribe`` in ``faster_whisper/transcribe.py``).
"""

from __future__ import annotations

import io
import logging
import math
import re
import threading
import wave
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator
from datetime import datetime, timedelta
from typing import Any, NamedTuple

from launch_liftoff.errors import LiftoffError
from launch_liftoff.language import LanguageTracker
from launch_liftoff.types import AudioClip, Segment, SpokenLanguage, Word

logger = logging.getLogger(__name__)

__all__ = ["FasterWhisperTranscriber", "default_model_factory"]

# Guess G8 of the build plan (ops/plans/2026-12-12-liftoff-detector-build.md, unit U9): 10 s
# windows each 5 s, because the Tasks#1864 test split a countdown across 5 s chunks. Each window
# gives the words of its middle 5 s (Tasks#1948). Keep them arguments until a recorded count
# shows better numbers.
WINDOW_S = 10.0
STEP_S = 5.0
# Tasks#1894: the fastest size that heard the count on 9 of 10 recorded launches, paced at real
# speed on a CPU (``tiny``: 10 of 10, a step takes 0.8 s on average; ``small`` took 4.7 s and
# heard 9 of 10, ``base`` 1.6 s and 10 of 10). Pass ``size=`` for another.
DEFAULT_SIZE = "tiny"
# The same word from two windows (same text, starts within this gap) counts once. A zone seam
# rarely needs it: it stays as a guard for a window that hears a word twice.
DEDUPE_S = 0.3
# The run memories kept at once, one for each stream. The least recently used goes first, so a
# process that runs for days does not grow without end; a stream that comes back starts clean.
MAX_STREAMS = 8

# faster-whisper reads a numpy array as 16 kHz mono; it cannot resample an array.
MODEL_RATE = 16000
# A kept word that ends this long before a clip starts can no longer match a repeat.
_KEEP_BEFORE_S = 1.0
_EPS = 1e-6
# Language detection (Tasks#1973), one cheap pass of the model apart from the transcription (which
# stays forced to English). A stream gets a pass at most each ``DETECT_EVERY_S`` of its audio
# time, on the newest ``DETECT_AUDIO_S`` of the clip, and only when the voice filter keeps at
# least ``DETECT_MIN_SPEECH_S`` of that audio. The rule that turns passes into a verdict is in
# ``launch_liftoff.language`` (``LANGUAGE_PASSES``, ``LANGUAGE_MIN_PROBABILITY``).
DETECT_EVERY_S = 60.0
DETECT_AUDIO_S = 30.0
DETECT_MIN_SPEECH_S = 5.0

# A clip that starts this much after the end of the last one is not a continuation of it.
_GAP_S = 0.5
# The audio that must be in both clips for the second to continue the first.
_PROBE_S = 1.0

ModelFactory = Callable[[], Any]


def default_model_factory(size: str = DEFAULT_SIZE, compute_type: str = "int8") -> Any:
    """Load the real model: CPU, ``tiny`` and int8 by default. This downloads the weights."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise LiftoffError(
            "faster-whisper is not installed: install django-launch-liftoff[whisper]"
        ) from exc
    return WhisperModel(size, device="cpu", compute_type=compute_type)


class _RunMemory:
    """What earlier calls did, in seconds from ``anchor`` (the start of the first clip)."""

    def __init__(self) -> None:
        self.anchor: datetime | None = None
        self.last_offset = 0.0  # where the newest clip started
        self.next_window = 0  # index of the first window not done: it starts at index * step
        self.covered_to = 0.0  # the end of the newest whole window
        self.done: list[Segment] = []  # the segments of the finished windows
        self._prev = b""  # the PCM of the newest clip, to check that the next one continues it
        # The language of the stream. A new run (``start_clip``) does not clear them: the
        # passes that came before still count for this stream.
        self.language = LanguageTracker()
        self.detected_to: datetime | None = None  # the audio time of the newest detection pass

    def start_clip(self, started_at: datetime, pcm: bytes) -> float:
        """Seconds from the anchor to the clip start.

        A new run starts when time goes back, and when the clip overlaps the last one but its
        first second is not in it: the audio then comes from another stream.
        """
        offset = 0.0 if self.anchor is None else (started_at - self.anchor).total_seconds()
        if (
            self.anchor is None
            or offset < self.last_offset - _EPS
            or not self._continues(offset, pcm)
        ):
            self.anchor, offset = started_at, 0.0
            self.last_offset, self.next_window, self.covered_to, self.done = 0.0, 0, 0.0, []
        self.done = [s for s in self.done if s.end_s >= offset - _KEEP_BEFORE_S]
        return offset

    def finish_window(self, index: int, end_s: float, segments: list[Segment]) -> None:
        self.done.extend(segments)
        self.next_window = index + 1
        self.covered_to = end_s

    def end_clip(self, offset: float, pcm: bytes) -> None:
        self.last_offset = offset
        self._prev = pcm

    def _continues(self, offset: float, pcm: bytes) -> bool:
        """False when the clip is not a continuation of the last one.

        That is so when it starts after the end of the last one (the head of the clip would fall
        between two grid points and go unheard: a new run starts at the clip), and when it
        overlaps the last one in time but does not hold its audio.

        One transcriber may serve several streams (``Deps.transcriber`` is shared). Wall time
        alone cannot tell them apart, so the first second of the clip must be found in the last
        clip's samples. A clip with less than a second of overlap has nothing to check.
        """
        previous_s = len(self._prev) / 2 / MODEL_RATE
        if offset > self.last_offset + previous_s + _GAP_S:
            return False
        if offset + _PROBE_S > self.last_offset + previous_s:
            return True
        probe = pcm[: int(_PROBE_S * MODEL_RATE) * 2]
        at = self._prev.find(probe)
        while at >= 0 and at % 2:  # a match must start on a sample
            at = self._prev.find(probe, at + 1)
        return at >= 0


class FasterWhisperTranscriber:
    """Turn a WAV clip into timed segments, with the word times in ``Segment.words``."""

    def __init__(
        self,
        model_factory: ModelFactory | None = None,
        *,
        size: str = DEFAULT_SIZE,
        compute_type: str = "int8",
        language: str | None = "en",
        window_s: float = WINDOW_S,
        step_s: float = STEP_S,
        dedupe_s: float = DEDUPE_S,
        max_streams: int = MAX_STREAMS,
        detect_every_s: float = DETECT_EVERY_S,
        voice_filter: VoiceFilter | None = None,
    ):
        if window_s <= 0 or step_s <= 0:
            raise ValueError("window_s and step_s must be above 0")
        self._factory = model_factory or (lambda: default_model_factory(size, compute_type))
        self._language = language  # "en": the phrase lists are English; None: the model picks
        self._window_s = window_s
        self._step_s = step_s
        # Each window gives the words of its middle ``step_s``: ``margin`` s from each edge. Windows
        # that do not overlap have no edge to keep away from.
        self._margin = max(0.0, (window_s - step_s) / 2)
        self._dedupe_s = dedupe_s
        self._max_streams = max(1, max_streams)
        self._detect_every = timedelta(seconds=detect_every_s)
        self._voice_filter = voice_filter or _silero_speech
        self._model: Any = None
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._run_memory: OrderedDict[Hashable, _RunMemory] = OrderedDict()  # least recent first

    def transcribe(self, clip: AudioClip, *, stream: Hashable = None) -> list[Segment]:
        """The segments of ``clip``, timed from the start of the clip.

        ``stream`` names the stream that the clip comes from. The run memory is kept for each
        name, so one transcriber can serve several streams and the words of one never touch the
        memory of another. Calls without a name share one memory.

        A call transcribes only the windows that an earlier call did not finish. A window
        counts as finished when the clip holds all of it; the last window of a clip that stops
        short of the window length is transcribed again by the next call. A clip that starts
        before the one of the last call starts a new run: the memory is cleared.
        """
        pcm, rate = _read_wav(clip)
        if not pcm:
            return []
        if rate != MODEL_RATE:
            raise LiftoffError(f"the transcriber needs {MODEL_RATE} Hz audio, not {rate} Hz")
        model = self._load()
        with self._state_lock:
            memory = self._memory_for(stream)
            offset = memory.start_clip(clip.started_at, pcm)
            kept = [w for seg in memory.done for w in seg.words or ()]  # for the repeat check
            fresh: list[Segment] = []  # segments of the windows of this call
            expected = memory.next_window  # the window that follows the last one that was done
            for window in _windows(
                pcm,
                rate,
                self._window_s,
                self._step_s,
                offset=offset,
                first=memory.next_window,
                covered=memory.covered_to,
            ):
                zone = self._zone(window, expected)
                expected = window.index + 1
                final, tail = self._window_segments(
                    self._run(model, window.pcm, rate), window, zone, kept
                )
                if window.whole:  # a whole window is final; the others are tentative
                    memory.finish_window(window.index, window.start_s + self._window_s, final)
                    fresh = tail
                else:
                    fresh = [*final, *tail]
            memory.end_clip(offset, pcm)
            result = _from_clip([*memory.done, *fresh], offset)
            self._detect_language(model, memory, clip, pcm)
            return result

    def spoken_language(self, stream: Hashable = None) -> SpokenLanguage:
        """The newest language verdict of ``stream``: ``unknown`` for a stream not seen yet."""
        with self._state_lock:
            memory = self._run_memory.get(stream)
            return memory.language.verdict() if memory else SpokenLanguage()

    def _detect_language(self, model: Any, memory: _RunMemory, clip: AudioClip, pcm: bytes) -> None:
        """One detection pass on the newest audio of the clip, when one is due and the voice
        filter finds speech in it. A fault gives no pass: the transcription is not affected."""
        end = clip.started_at + timedelta(seconds=len(pcm) / 2 / MODEL_RATE)
        last = memory.detected_to
        if last is not None and last <= end < last + self._detect_every:
            return
        try:
            tail = pcm[-round(DETECT_AUDIO_S * MODEL_RATE) * 2 :]
            speech = self._voice_filter(_float_audio(tail))
            if len(speech) < DETECT_MIN_SPEECH_S * MODEL_RATE:
                return
            memory.detected_to = end
            code, probability, *_ = model.detect_language(audio=speech, vad_filter=False)
            memory.language.observe(str(code), float(probability))
        except Exception as exc:
            logger.warning("language detection failed: %s", type(exc).__name__)

    def _memory_for(self, stream: Hashable) -> _RunMemory:
        """The run memory of ``stream``; the least recently used one goes past ``max_streams``."""
        memory = self._run_memory.pop(stream, None) or _RunMemory()
        self._run_memory[stream] = memory  # now the newest
        while len(self._run_memory) > self._max_streams:
            self._run_memory.popitem(last=False)
        return memory

    def _window_segments(
        self,
        model_segments: list[Any],
        window: _Window,
        zone: tuple[float, float],
        kept: list[Word],
    ) -> tuple[list[Segment], list[Segment]]:
        """The segments that ``window`` gives, as ``(final, tail)``: the words of its zone, and the
        words after the zone (only the newest window has them).

        A word that an earlier window
        gave, or that is the rest of one, is dropped. The zone words join ``kept``.
        """
        zone_from, zone_to = zone
        earlier = list(kept)  # a word repeats only a word of an earlier window
        final: list[Segment] = []
        tail: list[Segment] = []
        for seg in model_segments:
            inside: list[Word] = []
            after: list[Word] = []
            for word in _words(seg, window.start_s):
                if word.start_s < zone_from - _EPS or self._repeats(word, earlier):
                    continue
                if _is_piece(word, earlier):
                    continue
                if word.start_s < zone_to - _EPS:
                    inside.append(word)
                elif window.last:
                    after.append(word)
            final += [_segment(inside)] if inside else []
            tail += [_segment(after)] if after else []
            kept.extend(inside)
        return final, tail

    def _zone(self, window: _Window, expected: int) -> tuple[float, float]:
        """The part of ``window`` that gives its words, in seconds from the anchor.

        The zones of two windows that follow each other meet at one point. The first window of a
        run has no audio before it, so its zone starts at its start; so does a window that the
        last call did not lead up to (the clip started after the window before it).
        """
        open_left = window.index == 0 or window.index != expected
        start = window.start_s if open_left else window.start_s + self._margin
        return start, window.start_s + self._window_s - self._margin

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                try:
                    self._model = self._factory()
                except LiftoffError:
                    raise
                except Exception as exc:
                    raise LiftoffError(f"could not load the speech model: {exc}") from exc
            return self._model

    def _run(self, model: Any, pcm: bytes, rate: int) -> list[Any]:
        audio = _float_audio(pcm)
        try:
            # The result is lazy: the work happens while the list is built.
            segments, _info = model.transcribe(
                audio,
                language=self._language,
                vad_filter=True,
                word_timestamps=True,
            )
            return list(segments)
        except Exception as exc:
            raise LiftoffError(f"could not transcribe the clip: {exc}") from exc

    def _repeats(self, word: Word, earlier: list[Word]) -> bool:
        key = _normal(word.text)
        return any(
            _normal(w.text) == key and abs(w.start_s - word.start_s) <= self._dedupe_s
            for w in earlier
        )


VoiceFilter = Callable[[Any], Any]


def _silero_speech(audio: Any) -> Any:
    """The parts of ``audio`` that the voice filter of faster-whisper keeps, joined (empty when
    it finds none). This is the filter that ``transcribe(vad_filter=True)`` uses."""
    from faster_whisper.vad import collect_chunks, get_speech_timestamps

    chunks, _meta = collect_chunks(audio, get_speech_timestamps(audio))
    return chunks[0] if len(chunks) == 1 else _join(chunks)


def _join(chunks: list[Any]) -> Any:
    import numpy as np

    return np.concatenate(chunks)


def _read_wav(clip: AudioClip) -> tuple[bytes, int]:
    """Return the PCM bytes and the sample rate of a mono 16-bit WAV clip."""
    if clip.encoding != "wav":
        raise LiftoffError(f"the transcriber needs a wav clip, not {clip.encoding!r}")
    if not clip.data:
        return b"", clip.sample_rate
    try:
        with wave.open(io.BytesIO(clip.data), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                raise LiftoffError("the transcriber needs mono 16-bit wav audio")
            return wav.readframes(wav.getnframes()), wav.getframerate()
    except (wave.Error, EOFError) as exc:
        raise LiftoffError(f"the clip is not readable wav audio: {exc}") from exc


def _float_audio(pcm: bytes) -> Any:
    """16-bit little-endian PCM as float32 samples in [-1, 1), the array faster-whisper reads.

    numpy comes with the ``whisper`` extra, so it loads here and not at the top of the module.
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise LiftoffError(
            "numpy is not installed: install django-launch-liftoff[whisper]"
        ) from exc
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / np.float32(32768.0)


class _Window(NamedTuple):
    index: int
    start_s: float  # from the anchor
    pcm: bytes
    whole: bool  # the clip holds all of the window
    last: bool  # the clip ends in this window: it gives the newest words, to the end of the clip


def _windows(
    pcm: bytes,
    rate: int,
    window_s: float,
    step_s: float,
    *,
    offset: float,
    first: int,
    covered: float,
) -> Iterator[_Window]:
    """Yield the windows that overlap the clip.

    Window ``index`` starts ``index * step_s`` seconds after the anchor. The clip starts
    ``offset`` seconds after the anchor. The windows begin at index ``first`` (or the first one
    inside the clip) and end with the window that reaches the end of the clip. ``whole`` is
    False for a window that the clip cuts short; such a window is skipped when the clip holds
    no audio past ``covered``, the end of the newest whole window. The start second counts from
    the anchor.
    """
    total = len(pcm) // 2
    size = round(window_s * rate)
    index = max(first, math.ceil((offset - _EPS) / step_s))
    while True:
        start_s = index * step_s
        begin = max(0, round((start_s - offset) * rate))
        if begin >= total:
            return
        end = min(total, begin + size)
        whole = end - begin == size
        if not whole and offset + end / rate <= covered + _EPS:
            return  # a cut window with nothing new in it
        yield _Window(index, start_s, pcm[begin * 2 : end * 2], whole, last=end >= total)
        if end >= total:
            return
        index += 1


def _is_piece(word: Word, earlier: list[Word]) -> bool:
    """True when ``word`` is the rest of a word of an earlier window.

    An earlier window gave a word that starts before this one and still lasts past its middle,
    and the text of the one is part of the text of the other ("ty" of "seventy"): this window
    heard the same speech as two words, or its cut falls inside the word. A word with other text
    ("three", then "two") or the same text ("hold", then "hold") is a word of its own, whatever
    the times say: a stretched end must not take away a repeat or a count word.
    """
    middle = (word.start_s + word.end_s) / 2
    text = _normal(word.text)
    return any(
        w.start_s <= word.start_s + _EPS
        and w.end_s > middle + _EPS
        and text != _normal(w.text)
        and (text in _normal(w.text) or _normal(w.text) in text)
        for w in earlier
    )


def _from_clip(segments: list[Segment], offset: float) -> list[Segment]:
    """The segments that lie in the clip, with times from its start, in order."""
    out: list[Segment] = []
    for seg in segments:
        words = [
            Word(_t(w.start_s - offset), _t(w.end_s - offset), w.text)
            for w in seg.words or ()
            if w.start_s >= offset - _EPS
        ]
        if words:
            out.append(_segment(words))
    return sorted(out, key=lambda s: (s.start_s, s.end_s))


def _words(seg: Any, offset: float) -> list[Word]:
    """The words of one model segment, timed from the start of the clip.

    A segment without word times counts as one word that spans the segment.
    """
    raw = [(w.start, w.end, w.word) for w in seg.words or ()] or [(seg.start, seg.end, seg.text)]
    return [
        Word(_t(offset + start), _t(offset + end), text.strip())
        for start, end, text in raw
        if text.strip()
    ]


def _segment(words: list[Word]) -> Segment:
    return Segment(
        start_s=words[0].start_s,
        end_s=words[-1].end_s,
        text=" ".join(w.text for w in words),
        words=tuple(words),
    )


def _t(seconds: float) -> float:
    return round(seconds, 3)


def _normal(text: str) -> str:
    return re.sub(r"[^\w]", "", text.lower())
