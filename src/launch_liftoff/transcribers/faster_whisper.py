"""A ``Transcriber`` on faster-whisper that gives each word its time (build plan unit U9).

The old engine and the new one both hand it the clip of ``stream.audio(seconds)``: 16 kHz mono
16-bit WAV bytes. It cuts the clip into overlapping windows, so that a word at the edge of
one window sits whole in the next, asks the model for word times in each window, moves the
times to the start of the clip, and drops a word that an earlier window gave. The times in the
answer count from the start of the clip, as the ``Transcriber`` protocol says; the caller adds
``clip.started_at``.

The model comes from a factory and loads at the first call, so a test loads no weights and the
host's process starts fast. The call to faster-whisper was checked against its 1.1.1 source
(``WhisperModel.__init__`` and ``transcribe`` in ``faster_whisper/transcribe.py``).
"""

from __future__ import annotations

import io
import re
import threading
import wave
from collections.abc import Callable
from typing import Any

from launch_liftoff.errors import LiftoffError
from launch_liftoff.types import AudioClip, Segment, Word

__all__ = ["FasterWhisperTranscriber", "default_model_factory"]

# Guess G8 of the build plan (ops/plans/2026-12-12-liftoff-detector-build.md, unit U9): 10 s
# windows each 5 s, because the Tasks#1864 test split a countdown across 5 s chunks. Keep them
# arguments until a recorded count shows better numbers.
WINDOW_S = 10.0
STEP_S = 5.0
# The same word from two windows (same text, starts within this gap) counts once.
DEDUPE_S = 0.3

ModelFactory = Callable[[], Any]


def default_model_factory(size: str = "small", compute_type: str = "int8") -> Any:
    """Load the real model: CPU, ``small`` and int8 by default. This downloads the weights."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise LiftoffError(
            "faster-whisper is not installed: install django-launch-liftoff[whisper]"
        ) from exc
    return WhisperModel(size, device="cpu", compute_type=compute_type)


class FasterWhisperTranscriber:
    """Turn a WAV clip into timed segments, with the word times in ``Segment.words``."""

    def __init__(
        self,
        model_factory: ModelFactory | None = None,
        *,
        size: str = "small",
        compute_type: str = "int8",
        language: str | None = None,
        window_s: float = WINDOW_S,
        step_s: float = STEP_S,
        dedupe_s: float = DEDUPE_S,
    ):
        if window_s <= 0 or step_s <= 0:
            raise ValueError("window_s and step_s must be above 0")
        self._factory = model_factory or (lambda: default_model_factory(size, compute_type))
        self._language = language  # None: the model picks the language for each window
        self._window_s = window_s
        self._step_s = step_s
        self._dedupe_s = dedupe_s
        self._model: Any = None
        self._lock = threading.Lock()

    def transcribe(self, clip: AudioClip) -> list[Segment]:
        pcm, rate = _read_wav(clip)
        if not pcm:
            return []
        model = self._load()
        kept: list[Word] = []  # every word kept so far, for the repeat check
        segments: list[Segment] = []
        for offset, chunk in _windows(pcm, rate, self._window_s, self._step_s):
            earlier = list(kept)  # a word repeats only a word of an earlier window
            for seg in self._run(model, chunk, rate):
                words = [w for w in _words(seg, offset) if not self._repeats(w, earlier)]
                if words:
                    kept.extend(words)
                    segments.append(_segment(words))
        return sorted(segments, key=lambda s: (s.start_s, s.end_s))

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
        try:
            # The result is lazy: the work happens while the list is built.
            segments, _info = model.transcribe(
                _wav_file(pcm, rate),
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


def _wav_file(pcm: bytes, rate: int) -> io.BytesIO:
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    out.seek(0)
    return out


def _windows(pcm: bytes, rate: int, window_s: float, step_s: float):
    """Yield ``(start second, PCM bytes)`` for windows that overlap, up to the end of the clip."""
    total = len(pcm) // 2
    start_s = 0.0
    while True:
        first = round(start_s * rate)
        last = min(total, first + round(window_s * rate))
        yield start_s, pcm[first * 2 : last * 2]
        if last >= total:
            return
        start_s += step_s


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
