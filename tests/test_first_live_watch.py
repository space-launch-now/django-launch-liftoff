"""Tests that pin the two faults of the first live watch (Tasks#1944).

The data is made up: no recording, no event file, no model call. They use the real classes with
fakes. The ``xfail`` test of the frame fault must start to pass when that is fixed (strict).

* A frame leaves the ffmpeg pipe late and in a bunch (the reader waits for 64 KiB), so the
  look witness gets a bunch of frames with one time and makes one look for the whole bunch.
* The speech transcriber, with clips of 5 s, heard only the end of each clip. The witness now
  asks for the newest 30 s each ``speech_chunk_s`` (Tasks#1946).
"""

import array
import dataclasses
import io
import os
import subprocess
import sys
import threading
import time
import types
import wave
from datetime import UTC, datetime, timedelta

import pytest

from launch_liftoff.engine.witnesses.speech import SpeechWitness
from launch_liftoff.sources.ytdlp import _JpegCutter, _pump
from launch_liftoff.testing import RecordedVision
from launch_liftoff.transcribers import FasterWhisperTranscriber
from launch_liftoff.types import AudioClip, Frame
from tests.engine.builders import BASE
from tests.engine.test_look import Running, Spy, frame, frame_in_tile
from tests.test_transcribers import RATE, FakeModel, wav_clip

# --- The frame reader holds frames until it has 64 KiB ----------------------------------------


def _fake_jpeg(size: int) -> bytes:
    """Bytes that the cutter reads as one JPEG: start marker, filler, end marker."""
    return b"\xff\xd8" + b"\x00" * (size - 4) + b"\xff\xd9"


def test_the_ffmpeg_pipe_is_a_buffered_reader():
    """``Popen(stdout=PIPE)`` gives a ``BufferedReader``: ``read(65536)`` waits for 65536 bytes
    (or the end of the stream), not for the first bytes that come. That is the reader of
    ``_pump``, which ``YtDlpStream._start`` runs on the ffmpeg pipe."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"], stdout=subprocess.PIPE)  # noqa: S603
    try:
        assert isinstance(proc.stdout, io.BufferedReader)
    finally:
        proc.communicate()


@pytest.mark.xfail(
    strict=True,
    reason="Tasks#1944: _pump reads 65536 bytes at a time from a buffered pipe, so a frame of "
    "20 KB reaches the feed 3 frames late, in a bunch with the frames that follow it",
)
def test_a_frame_reaches_the_feed_when_ffmpeg_writes_it():
    """Frames of 20 KB written one each 50 ms (a 640 px picture at one frame a second, in short
    time). Each frame should reach ``on_frame`` within 40 ms of its write."""
    count, size, gap_s = 10, 20_000, 0.05
    read_fd, write_fd = os.pipe()
    written: list[float] = []
    delivered: list[float] = []

    def write() -> None:
        with os.fdopen(write_fd, "wb") as sink:
            for _ in range(count):
                written.append(time.monotonic())
                sink.write(_fake_jpeg(size))
                sink.flush()
                time.sleep(gap_s)

    writer = threading.Thread(target=write, daemon=True)
    cutter = _JpegCutter(
        lambda: datetime.now(UTC), lambda _frame: delivered.append(time.monotonic())
    )
    writer.start()
    with os.fdopen(read_fd, "rb") as stream:
        _pump(stream, cutter.feed)
    writer.join(5)
    assert len(delivered) == count
    late = [round(d - w, 3) for w, d in zip(written, delivered, strict=True)]
    assert max(late) < 0.04, f"seconds from the write to the feed, per frame: {late}"


# --- The look witness makes one look for each bunch of frames ---------------------------------


def _bunch(index: int, at_s: float, size: int) -> list[Frame]:
    """``size`` frames that left the pipe together: times 0.3 ms apart, as in the live log."""
    jpeg = frame(index).jpeg
    return [
        Frame(jpeg=jpeg, taken_at=BASE + timedelta(seconds=at_s, microseconds=300 * i))
        for i in range(size)
    ]


def test_the_look_pace_follows_the_bunches_not_look_every_s():
    """20 frames, 10 bunches of 2, a bunch each 2.2 s: 10 looks, 2.2 s apart. The same 20 frames
    spread 1.1 s apart give 20 looks. The pool of 4 is never full: the feed sets the pace."""
    bunched = [f for b in range(10) for f in _bunch(b % 10, b * 2.2, 2)]
    with Running(Spy()) as run:
        run.push(*bunched)
        looks = run.events(10)
    times = sorted(e.pulse.frame_at for e in looks)
    gaps = [round((b - a).total_seconds(), 1) for a, b in zip(times, times[1:], strict=False)]
    assert gaps == [2.2] * 9

    even = [
        Frame(jpeg=frame(i % 10).jpeg, taken_at=BASE + timedelta(seconds=1.1 * i))
        for i in range(20)
    ]
    with Running(Spy()) as run:
        assert len(run.push_in_chunks(even)) == 20


def test_a_bunch_after_a_long_gap_gives_a_look_of_one_frame():
    """Bunches at 0, 2.2 and 4.4 s, then ten frames at 14 s. The look of 14 s finds no frame
    1 s older (they all have one time, the older bunches are over 8 s old), so tiles 1 to 3 of
    its picture are black. The look of 4.4 s, 2.2 s after the one before, has older tiles."""
    spy = Spy()
    bunches = [_bunch(0, 0.0, 3), _bunch(1, 2.2, 3), _bunch(2, 4.4, 3), _bunch(3, 14.0, 10)]
    with Running(spy) as run:
        run.push(*[f for b in bunches for f in b])
        run.events(4)
    by_newest = {c["newest"]: c["image"] for c in spy.calls}
    assert [frame_in_tile(by_newest[3], n) for n in (1, 2, 3, 4)] == [None, None, None, 3]
    assert frame_in_tile(by_newest[2], 3) is not None


# --- The transcriber hears only the tail of a 5 s clip ----------------------------------------


def _clips(count: int, spacing_s: float):
    first = wav_clip(5.0)
    return [
        dataclasses.replace(first, started_at=first.started_at + timedelta(seconds=spacing_s * k))
        for k in range(count)
    ]


def test_a_clip_that_starts_after_a_grid_point_gives_the_model_only_its_tail():
    """Clips of 5 s each 5.8 s (``speech_chunk_s`` 5 and a listen each 5 s plus the work). The
    window grid has a step of 5 s and starts at the first clip. A window starts at a grid point,
    so the part of a clip before its first grid point is never sent to the model."""
    model = FakeModel([])
    transcriber = FasterWhisperTranscriber(lambda: model)
    for clip in _clips(7, 5.8):
        transcriber.transcribe(clip)
    assert [round(s, 1) for s, _ in model.calls] == [5.0, 0.8, 1.6, 2.4, 3.2, 4.0, 4.8]


class _Stream:
    """The audio of a live stream: ``audio(seconds)`` gives the newest ``seconds`` up to now.

    Sample value ``n + 1`` fills the whole second ``n`` of the stream, so a fake model can tell
    which seconds of the stream a window holds.
    """

    def __init__(self):
        self.now_s = 0.0
        self.asked: list[float] = []

    def clock(self) -> datetime:
        return BASE + timedelta(seconds=self.now_s)

    def audio(self, seconds: float):
        self.asked.append(seconds)
        length = min(seconds, self.now_s)
        first = round((self.now_s - length) * RATE)
        last = round(self.now_s * RATE)
        pcm = array.array("h", (i // RATE + 1 for i in range(first, last)))
        out = io.BytesIO()
        with wave.open(out, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(RATE)
            wav.writeframes(pcm.tobytes())
        return AudioClip(
            data=out.getvalue(),
            started_at=self.clock() - timedelta(seconds=length),
            duration_s=length,
            sample_rate=RATE,
            encoding="wav",
        )


class _SecondsModel:
    """A fake model: one word ``w<n>`` for each whole second ``n`` of the stream in a window."""

    def __init__(self):
        self.heard_s = 0.0

    def transcribe(self, audio, **_kwargs):
        self.heard_s += len(audio) / RATE
        labels = [int(round(v * 32768)) - 1 for v in audio]
        words = [
            types.SimpleNamespace(start=at + 0.2, end=at + 0.7, word=f" w{n}", probability=0.9)
            for n in sorted(set(labels))
            if labels.count(n) == RATE
            for at in [labels.index(n) / RATE]
        ]
        segment = [
            types.SimpleNamespace(start=w.start, end=w.end, text=w.word, words=[w]) for w in words
        ]
        return iter(segment), types.SimpleNamespace(language="en")


def _listen(steps: int, every_s: float):
    """A speech witness on the fake stream and the fake model, ``steps`` listens ``every_s`` apart.

    ``every_s`` is the listen period of the live watch: 5 s plus the work."""
    stream, model = _Stream(), _SecondsModel()
    witness = SpeechWitness(
        stream.audio,
        FasterWhisperTranscriber(lambda: model),
        RecordedVision([]),
        now=stream.clock,
    )
    for k in range(steps):
        stream.now_s = 5.0 + every_s * k
        witness.step(lambda _pulse: None)
    return witness, stream, model


def test_the_model_hears_most_of_the_audio_of_5_second_clips():
    witness, stream, model = _listen(14, 5.005)
    span_s = stream.now_s
    assert model.heard_s >= 0.8 * span_s, f"{model.heard_s:.2f} s of {span_s:.2f} s reached it"


def test_the_witness_asks_for_the_newest_30_seconds_at_each_listen():
    _, stream, _ = _listen(3, 5.0)
    assert stream.asked == [30.0, 30.0, 30.0]


def test_no_word_reaches_the_engine_twice_when_windows_overlap():
    witness, stream, model = _listen(9, 5.8)  # 52 s: inside the 60 s the witness remembers
    texts = [w.text for w in witness._words]
    assert len(texts) == len(set(texts)), texts
    assert model.heard_s > stream.now_s  # the windows did overlap: the model heard seconds twice
    assert len(texts) >= 0.9 * (stream.now_s - 10.0)  # all but the cut window at the end
