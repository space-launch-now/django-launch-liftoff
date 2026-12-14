"""Tests that pin the two faults of the first live watch (Tasks#1944).

The data is made up: no recording, no event file, no model call. They use the real classes with
fakes. The two ``xfail`` tests show a fault and must start to pass when it is fixed (strict).

* A frame leaves the ffmpeg pipe late and in a bunch (the reader waits for 64 KiB), so the look
  witness gets a bunch of frames with one time and makes one look for the whole bunch.
* The speech transcriber, with clips of 5 s (``speech_chunk_s``), hears only the end of each clip.
"""

import dataclasses
import io
import os
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest

from launch_liftoff.sources.ytdlp import _JpegCutter, _pump
from launch_liftoff.transcribers import FasterWhisperTranscriber
from launch_liftoff.types import Frame
from tests.engine.builders import BASE
from tests.engine.test_look import Running, Spy, frame, frame_in_tile
from tests.test_transcribers import FakeModel, wav_clip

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


@pytest.mark.xfail(
    strict=True,
    reason="Tasks#1944: clips of 5 s on a grid of 5 s leave most of the audio unheard, and a "
    "listen each 5.005 s locks on a window of 0.005 s that grows by 5 ms a clip",
)
def test_the_model_hears_most_of_the_audio_of_5_second_clips():
    clips = _clips(14, 5.005)
    model = FakeModel([])
    transcriber = FasterWhisperTranscriber(lambda: model)
    for clip in clips:
        transcriber.transcribe(clip)
    heard_s = sum(seconds for seconds, _ in model.calls)
    span_s = 5.005 * 13 + 5.0
    assert heard_s >= 0.8 * span_s, f"{heard_s:.2f} s of {span_s:.2f} s reached the model"
