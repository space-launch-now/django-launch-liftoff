"""A ``Transcriber`` on faster-whisper that gives each word its time (build plan unit U9).

The old engine and the new one both hand it the clip of ``stream.audio(seconds)``: 16 kHz mono
16-bit WAV bytes. It cuts the clip into overlapping windows, so that a word at the edge of
one window sits whole in the next, asks the model for word times in each window, moves the
times to the start of the clip, and drops a word that an earlier window gave. The times in the
answer count from the start of the clip, as the ``Transcriber`` protocol says; the caller adds
``clip.started_at``.

The transcriber remembers the windows it has done (Tasks#1894). The speech witness asks for
more audio than one step (``CLIP_S`` at least, and the time since its last listen plus
``OVERLAP_S``), so most of each clip is audio that an earlier call saw: a later call keeps the
words of the finished windows and gives the model only the windows that reach new audio. The
window grid is fixed at the first clip, so a window holds the same audio in every call. A clip
shorter than one window that starts after a grid point would give the model only the part after
the next grid point, so the caller must not ask for clips of the length of its listen period
(Tasks#1946). A window that the clip cuts short is done again at the next call: its words come
with their end at the cut, and again with their true end when the window is whole. The caller
treats two words that hold the same time as one word.

The model gets a float32 numpy array (PCM / 32768) and never a file, so ``av`` does not run
(faster-whisper 1.2.1 calls ``av.open(..., metadata_errors=...)``, which ``av`` 19 refuses).

The model comes from a factory and loads at the first call, so a test loads no weights and the
host's process starts fast. The call to faster-whisper was checked against its 1.1.1 source
(``WhisperModel.__init__`` and ``transcribe`` in ``faster_whisper/transcribe.py``).
"""

from __future__ import annotations

import io
import math
import re
import threading
import wave
from collections.abc import Callable, Iterator
from datetime import datetime
from typing import Any

from launch_liftoff.errors import LiftoffError
from launch_liftoff.types import AudioClip, Segment, Word

__all__ = ["FasterWhisperTranscriber", "default_model_factory"]

# Guess G8 of the build plan (ops/plans/2026-12-12-liftoff-detector-build.md, unit U9): 10 s
# windows each 5 s, because the Tasks#1864 test split a countdown across 5 s chunks. Keep them
# arguments until a recorded count shows better numbers.
WINDOW_S = 10.0
STEP_S = 5.0
# Tasks#1894: the fastest size that heard the count on 9 of 10 recorded launches, paced at real
# speed on a CPU (``tiny``: 10 of 10, a step takes 0.8 s on average; ``small`` took 4.7 s and
# heard 9 of 10, ``base`` 1.6 s and 10 of 10). Pass ``size=`` for another.
DEFAULT_SIZE = "tiny"
# The same word from two windows (same text, starts within this gap) counts once.
DEDUPE_S = 0.3

# faster-whisper reads a numpy array as 16 kHz mono; it cannot resample an array.
MODEL_RATE = 16000
# A kept word that ends this long before a clip starts can no longer match a repeat.
_KEEP_BEFORE_S = 1.0
_EPS = 1e-6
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
    ):
        if window_s <= 0 or step_s <= 0:
            raise ValueError("window_s and step_s must be above 0")
        self._factory = model_factory or (lambda: default_model_factory(size, compute_type))
        self._language = language  # "en": the phrase lists are English; None: the model picks
        self._window_s = window_s
        self._step_s = step_s
        self._dedupe_s = dedupe_s
        self._model: Any = None
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._run_memory = _RunMemory()

    def transcribe(self, clip: AudioClip) -> list[Segment]:
        """The segments of ``clip``, timed from the start of the clip.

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
            memory = self._run_memory
            offset = memory.start_clip(clip.started_at, pcm)
            kept = [w for seg in memory.done for w in seg.words or ()]  # for the repeat check
            fresh: list[Segment] = []  # segments of the windows of this call
            for index, start_s, chunk, whole in _windows(
                pcm,
                rate,
                self._window_s,
                self._step_s,
                offset=offset,
                first=memory.next_window,
                covered=memory.covered_to,
            ):
                earlier = list(kept)  # a word repeats only a word of an earlier window
                for seg in self._run(model, chunk, rate):
                    words = [w for w in _words(seg, start_s) if not self._repeats(w, earlier)]
                    if words:
                        kept.extend(words)
                        fresh.append(_segment(words))
                if whole:  # a whole window is final; the others are tentative
                    memory.finish_window(index, start_s + self._window_s, fresh)
                    fresh = []
            memory.end_clip(offset, pcm)
            return _from_clip([*memory.done, *fresh], offset)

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


def _windows(
    pcm: bytes,
    rate: int,
    window_s: float,
    step_s: float,
    *,
    offset: float,
    first: int,
    covered: float,
) -> Iterator[tuple[int, float, bytes, bool]]:
    """Yield ``(index, start second, PCM bytes, whole)`` for windows that overlap.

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
        yield index, start_s, pcm[begin * 2 : end * 2], whole
        if end >= total:
            return
        index += 1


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
