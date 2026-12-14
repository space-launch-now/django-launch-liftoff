"""The frame feed: live (fake ffmpeg bytes) and replay (simulated clock). No process starts."""

import io
import json
import subprocess
import threading
from datetime import timedelta
from types import SimpleNamespace

import pytest

from launch_liftoff.engine.feeds import (
    ENDED,
    OK,
    FeedHealth,
    FrameFeed,
    FrameFeedLike,
    pick_spaced,
)
from launch_liftoff.errors import StreamError
from launch_liftoff.sources.file import FileFrameSource
from launch_liftoff.sources.ytdlp import YtDlpFrameSource
from launch_liftoff.testing import stub_frame, stub_jpeg
from launch_liftoff.types import StreamRef
from tests.scenario import NET

WAIT_S = 5.0


class Gate(io.BytesIO):
    """A pipe that gives its bytes only after ``open_gate`` and then ends."""

    def __init__(self, data: bytes):
        super().__init__(data)
        self.gate = threading.Event()

    def read(self, size=-1):
        self.gate.wait(WAIT_S)
        return super().read(size)

    def read1(self, size=-1):  # the reader of ``_pump`` calls ``read1``
        self.gate.wait(WAIT_S)
        return super().read1(size)


class FakeProc:
    def __init__(self, data: bytes):
        self.stdout = Gate(data)
        self.stderr = io.BytesIO()
        self.terminated = False

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True
        self.stdout.gate.set()  # a real pipe gives EOF when its process ends

    def wait(self, timeout=None):
        return 0


class TickClock:
    """Each call is one second later than the last: a frame leaves the pipe each second."""

    def __init__(self):
        self.now = NET

    def __call__(self):
        self.now += timedelta(seconds=1)
        return self.now


def ytdlp_stream(procs, clock=None):
    started = []

    def popen(args, **kw):
        started.append(list(args))
        return procs.pop(0)

    runner = lambda args, timeout: SimpleNamespace(  # noqa: E731
        returncode=0,
        stderr="",
        stdout=json.dumps({"live_status": "is_live", "url": "https://media.invalid/s.m3u8"}),
    )
    source = YtDlpFrameSource("youtube", runner=runner, popen=popen, clock=clock, supervise=False)
    return source.open(StreamRef("youtube", "https://example.invalid/watch")), started


# --- live feed ---------------------------------------------------------------------------


def test_latest_returns_four_frames_one_second_apart_oldest_first():
    jpegs = [stub_jpeg(str(i)) for i in range(8)]
    proc = FakeProc(b"".join(jpegs))
    stream, _ = ytdlp_stream([proc], TickClock())
    feed = stream.open_feed(1.0)
    proc.stdout.gate.set()
    stream._threads[0].join(WAIT_S)
    frames = feed.latest(4, 1.0)
    assert [f.jpeg for f in frames] == jpegs[4:]
    times = [f.taken_at for f in frames]
    assert times == sorted(times)
    assert all((b - a).total_seconds() >= 1.0 for a, b in zip(times, times[1:], strict=False))


def test_latest_skips_frames_closer_than_the_step():
    jpegs = [stub_jpeg(str(i)) for i in range(7)]
    proc = FakeProc(b"".join(jpegs))
    stream, _ = ytdlp_stream([proc], TickClock())
    feed = stream.open_feed(1.0)
    proc.stdout.gate.set()
    stream._threads[0].join(WAIT_S)
    frames = feed.latest(3, 3.0)
    assert [f.jpeg for f in frames] == [jpegs[0], jpegs[3], jpegs[6]]
    assert len(feed.latest(10, 1.0)) == 7
    assert feed.latest(0, 1.0) == []


def test_the_ffmpeg_command_holds_the_rate_and_no_process_starts():
    procs = [FakeProc(b""), FakeProc(b"")]
    stream, started = ytdlp_stream(procs)
    stream.open_feed(1.0)
    stream.open_feed(5.0)
    assert len(started) == 2
    assert all(cmd[0] == "ffmpeg" for cmd in started)
    assert "fps=1,scale=640:-2" in started[0]
    assert "fps=5,scale=640:-2" in started[1]
    assert not any("fps=1/5" in a for cmd in started for a in cmd)
    banned = ("cookie", "proxy", "login", "header", "agent")
    assert not [a for cmd in started for a in cmd if a.startswith("-") and a.lstrip("-") in banned]
    stream.close()


def test_the_same_rate_gives_the_same_feed_and_one_process():
    stream, started = ytdlp_stream([FakeProc(b"")])
    assert stream.open_feed(1.0) is stream.open_feed(1.0)
    assert len(started) == 1
    with pytest.raises(StreamError):
        stream.open_feed(0)
    stream.close()


def test_a_subscriber_is_called_on_the_reader_thread_for_each_frame():
    jpegs = [stub_jpeg(str(i)) for i in range(3)]
    proc = FakeProc(b"".join(jpegs))
    stream, _ = ytdlp_stream([proc], TickClock())
    feed = stream.open_feed(1.0)
    seen, threads, done = [], set(), threading.Event()

    def on_frame(frame):
        seen.append(frame.jpeg)
        threads.add(threading.current_thread())
        if len(seen) == 3:
            done.set()

    feed.subscribe(on_frame)
    proc.stdout.gate.set()
    assert done.wait(WAIT_S)
    assert seen == jpegs
    assert threads == {stream._threads[0]}
    assert threading.current_thread() not in threads


def test_a_failing_subscriber_does_not_stop_the_reader_and_can_be_removed():
    jpegs = [stub_jpeg(str(i)) for i in range(3)]
    proc = FakeProc(b"".join(jpegs))
    stream, _ = ytdlp_stream([proc], TickClock())
    feed = stream.open_feed(1.0)
    calls = []

    def bad(frame):
        calls.append(frame)
        raise RuntimeError("witness bug")

    feed.subscribe(bad)
    removed = []
    feed.subscribe(removed.append)()  # subscribe, then remove at once
    proc.stdout.gate.set()
    stream._threads[0].join(WAIT_S)
    assert len(calls) == 3 and removed == []
    assert len(feed.latest(3, 1.0)) == 3


def test_newest_age_is_none_before_the_first_frame_then_counts_from_the_frame():
    clock = TickClock()
    feed = FrameFeed(clock)
    assert feed.newest_age_s() is None
    feed.push(stub_frame(NET))
    assert feed.newest_age_s() == pytest.approx(1.0)  # the clock moved on one second
    assert feed.newest_age_s() == pytest.approx(2.0)


def test_the_buffer_is_measured_in_seconds():
    feed = FrameFeed(keep_s=10.0)
    for s in range(0, 31):
        feed.push(stub_frame(NET + timedelta(seconds=s)))
    kept = feed.latest(100, 0.0)
    assert kept[0].taken_at == NET + timedelta(seconds=20)
    assert kept[-1].taken_at == NET + timedelta(seconds=30)


def test_close_ends_the_process_the_thread_and_the_feed():
    proc = FakeProc(b"")
    stream, _ = ytdlp_stream([proc])
    feed = stream.open_feed(1.0)
    thread = stream._threads[0]
    calls = []
    feed.subscribe(calls.append)
    assert thread.is_alive()
    stream.close()
    assert proc.terminated
    assert not thread.is_alive()
    assert feed.ended
    feed.push(stub_frame(NET))
    assert calls == [] and feed.latest(1, 1.0) == []


def test_a_pipe_that_closes_is_noticed_but_the_feed_ends_only_when_the_reader_gives_up():
    procs = [FakeProc(b"") for _ in range(4)]
    first = procs[0]
    stream, _ = ytdlp_stream(procs)
    feed = stream.open_feed(1.0)
    reader = stream._readers["feed-1"]
    assert not feed.ended and feed.health().state == "ok"
    first.stdout.gate.set()  # the pipe closes (the process poll still says "running")
    stream._threads[0].join(WAIT_S)
    reader.check()
    assert not feed.ended  # an ended ffmpeg is opened again, the feed goes on
    assert feed.health().state == "stalled" and first.terminated
    stream.close()
    assert feed.ended and feed.health().reason == "closed"


def test_finish_keeps_its_first_reason_and_a_later_health_does_not_undo_it():
    feed = FrameFeed(lambda: NET)
    feed.finish("ffmpeg exit 1")
    feed.finish()
    feed.set_health(FeedHealth(OK))
    assert feed.ended and feed.health() == FeedHealth(ENDED, NET, "ffmpeg exit 1")


def test_both_feeds_fit_the_protocol():
    clock = lambda: NET  # noqa: E731
    assert isinstance(FrameFeed(clock), FrameFeedLike)
    stream = FileFrameSource([stub_frame(NET)], clock).open(StreamRef("youtube", "u"))
    assert isinstance(stream.open_feed(1.0), FrameFeedLike)


def test_pick_spaced_on_an_empty_list():
    assert pick_spaced([], 3, 1.0) == []


# --- replay feed -------------------------------------------------------------------------


def file_feed(clock, fps=1.0, seconds=60):
    frames = [stub_frame(NET + timedelta(seconds=s)) for s in range(seconds)]
    source = FileFrameSource(frames, lambda: clock["t"], simulate_live=True)
    return source.open(StreamRef("youtube", "u")).open_feed(fps)


def test_the_file_feed_never_returns_a_frame_newer_than_the_simulated_clock():
    clock = {"t": NET - timedelta(seconds=1)}
    feed = file_feed(clock)
    assert feed.latest(4, 1.0) == [] and feed.newest_age_s() is None
    for s in (0, 3, 3.5, 10, 59, 600):
        clock["t"] = NET + timedelta(seconds=s)
        shown = feed.latest(100, 0.0)
        assert all(f.taken_at <= clock["t"] for f in shown)
        assert feed.newest_age_s() >= 0


def test_the_file_feed_gives_the_newest_four_one_second_apart():
    clock = {"t": NET + timedelta(seconds=10.5)}
    feed = file_feed(clock)
    frames = feed.latest(4, 1.0)
    assert [f.taken_at for f in frames] == [NET + timedelta(seconds=s) for s in (7, 8, 9, 10)]
    assert feed.newest_age_s() == pytest.approx(0.5)


def test_the_file_feed_thins_a_fast_recording_to_the_rate():
    clock = {"t": NET + timedelta(seconds=10)}
    frames = [stub_frame(NET + timedelta(seconds=s / 5)) for s in range(50)]
    stream = FileFrameSource(frames, lambda: clock["t"]).open(StreamRef("youtube", "u"))
    assert len(stream.open_feed(1.0).latest(100, 0.0)) == 10
    assert len(stream.open_feed(5.0).latest(100, 0.0)) == 50


def test_the_file_feed_tells_subscribers_only_what_became_visible():
    clock = {"t": NET + timedelta(seconds=2)}
    feed = file_feed(clock)
    seen = []
    unsubscribe = feed.subscribe(lambda f: seen.append(f.taken_at))
    assert feed.advance() == 3
    clock["t"] = NET + timedelta(seconds=4)
    assert feed.advance() == 2
    assert seen == [NET + timedelta(seconds=s) for s in range(5)]
    assert feed.advance() == 0
    unsubscribe()
    clock["t"] = NET + timedelta(seconds=8)
    feed.advance()
    assert len(seen) == 5


def test_the_old_frames_path_is_unchanged_beside_a_feed():
    jpegs = [stub_jpeg(str(i)) for i in range(4)]
    video, feed_proc = FakeProc(b"".join(jpegs)), FakeProc(b"")
    stream, started = ytdlp_stream([video, feed_proc])
    stream.live_check()
    video.stdout.gate.set()
    assert len(stream.frames(3, 0.0)) == 3
    stream.open_feed(1.0)
    assert "fps=1/5,scale=640:-2" in started[0]
    assert "fps=1,scale=640:-2" in started[1]
    stream.close()


def test_a_failing_file_subscriber_does_not_skip_frames_or_other_subscribers():
    clock = {"t": NET + timedelta(seconds=2)}
    feed = file_feed(clock)
    seen = []

    def bad(frame):
        raise RuntimeError("witness bug")

    feed.subscribe(bad)
    feed.subscribe(lambda f: seen.append(f.taken_at))
    assert feed.advance() == 3
    assert len(seen) == 3


def test_a_file_stream_gives_the_same_feed_for_the_same_rate():
    stream = FileFrameSource([stub_frame(NET)], lambda: NET).open(StreamRef("youtube", "u"))
    assert stream.open_feed(1.0) is stream.open_feed(1.0)
    assert stream.open_feed(5.0) is not stream.open_feed(1.0)


def jittered_frames():
    gaps = (0.97, 1.03, 0.98, 1.02)
    times = [NET]
    for gap in (1.0, *gaps, 1.0):
        times.append(times[-1] + timedelta(seconds=gap))
    return [stub_frame(t) for t in times]


def test_slack_keeps_four_jittered_frames_in_a_row_and_strict_does_not():
    frames = jittered_frames()
    picked = pick_spaced(frames, 4, 1.0, slack_s=0.1)
    assert picked == frames[-4:]
    assert (picked[-1].taken_at - picked[0].taken_at).total_seconds() == pytest.approx(3.0, abs=0.1)
    strict = pick_spaced(frames, 4, 1.0)
    span = (strict[-1].taken_at - strict[0].taken_at).total_seconds()
    assert strict != frames[-4:] and span > 3.5
    assert pick_spaced(frames, 4, 1.0, slack_s=0.0) == strict


def test_both_feeds_take_the_slack():
    frames = jittered_frames()
    live = FrameFeed(keep_s=60.0)
    for frame in frames:
        live.push(frame)
    assert live.latest(4, 1.0, slack_s=0.1) == frames[-4:]
    clock = {"t": frames[-1].taken_at}
    replay = FileFrameSource(frames, lambda: clock["t"]).open(StreamRef("youtube", "u"))
    feed = replay.open_feed(2.0)  # keeps every recorded frame
    assert feed.latest(4, 1.0, slack_s=0.1) == frames[-4:]
    assert feed.latest(4, 1.0) != frames[-4:]


class StubbornProc(FakeProc):
    """Ignores terminate(); only kill() ends it."""

    def __init__(self):
        super().__init__(b"")
        self.killed = False

    def terminate(self):
        self.terminated = True

    def poll(self):
        return 0 if self.killed else None

    def kill(self):
        self.killed = True
        self.stdout.gate.set()

    def wait(self, timeout=None):
        if not self.killed:
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        return -9


def test_close_kills_a_process_that_ignores_terminate():
    proc = StubbornProc()
    stream, _ = ytdlp_stream([proc])
    stream.open_feed(1.0)
    stream.close()
    assert proc.terminated and proc.killed


def test_close_does_not_kill_a_process_that_already_stopped():
    proc = FakeProc(b"")
    proc.poll = lambda: 0
    proc.kill = lambda: pytest.fail("kill on a stopped process")
    stream, _ = ytdlp_stream([proc])
    stream.open_feed(1.0)
    stream.close()
