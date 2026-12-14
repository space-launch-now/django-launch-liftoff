"""The live check, the file source and the yt-dlp source. No process starts, no network."""

import io
import json
import subprocess
import sys
import time
import wave
from datetime import timedelta
from types import SimpleNamespace

import pytest

from launch_liftoff.errors import NotLive, StreamEnded, StreamError, StreamRefused
from launch_liftoff.live_check import check_live, classify
from launch_liftoff.sources.file import (
    FileFrameSource,
    frame_filename,
    load_frames,
    parse_frame_time,
)
from launch_liftoff.sources.reader import STDERR_TAIL_BYTES
from launch_liftoff.sources.reader import read_some as _read_some
from launch_liftoff.sources.ytdlp import (
    YtDlpFrameSource,
    _JpegCutter,
    classify_error,
    live_check_from_info,
    media_url,
)
from launch_liftoff.testing import FakeStream, stub_frame, stub_jpeg
from launch_liftoff.types import LiveCheck, StreamRef
from tests.scenario import NET, Rig, timeline

SPEC = Rig(timeline()).spec()
START = NET - timedelta(hours=1)


def live(**over) -> LiveCheck:
    fields = {"live": True, "status": "live", "started_at": START, "newest_frame_age_s": 2.0}
    fields.update(over)
    return LiveCheck(**fields)


# --- classify and check_live ----------------------------------------


def test_classify_applies_the_start_time_and_frame_age_tests():
    now = NET - timedelta(minutes=5)
    assert classify(live(), SPEC, now, max_frame_age=90).live is True
    old = classify(live(started_at=NET - timedelta(hours=13)), SPEC, now, max_frame_age=90)
    assert (old.live, old.status) == (False, "replay")
    late = classify(live(started_at=NET + timedelta(hours=2)), SPEC, now, max_frame_age=90)
    assert late.status == "replay"
    stalled = classify(live(newest_frame_age_s=91.0), SPEC, now, max_frame_age=90)
    assert (stalled.live, stalled.status) == (False, "stalled")
    assert classify(live(newest_frame_age_s=90.0), SPEC, now, max_frame_age=90).live is True
    assert classify(live(started_at=None), SPEC, now, max_frame_age=90).status == "replay"
    assert classify(LiveCheck(live=False), SPEC, now, max_frame_age=90).status == "replay"


def test_an_upcoming_stream_is_upcoming_before_net_and_a_replay_at_net():
    up = LiveCheck(live=False, status="upcoming")
    assert classify(up, SPEC, NET - timedelta(seconds=1), max_frame_age=90).status == "upcoming"
    assert classify(up, SPEC, NET, max_frame_age=90).status == "replay"


def probe(stream, **kw):
    now = {"t": NET - timedelta(minutes=5)}
    return check_live(
        stream,
        SPEC,
        clock=lambda: now["t"],
        sleep=lambda s: now.update(t=now["t"] + timedelta(seconds=s)),
        max_frame_age=90,
        **kw,
    )


def test_two_probes_30_seconds_apart_must_advance_30_seconds():
    ok = FakeStream(live_checks=[live(position_s=100.0), live(position_s=130.0)])
    assert probe(ok).live is True
    close_enough = FakeStream(live_checks=[live(position_s=100.0), live(position_s=134.0)])
    assert probe(close_enough).live is True
    for second in (100.0, 160.0, 120.0):  # paused, a recording that runs fast, too slow
        bad = FakeStream(live_checks=[live(position_s=100.0), live(position_s=second)])
        with pytest.raises(NotLive):
            probe(bad)


def test_check_live_maps_ended_replay_stalled_and_passes_a_refusal_through():
    with pytest.raises(StreamEnded):
        probe(FakeStream(live_checks=[LiveCheck(live=False, status="ended")]))
    with pytest.raises(NotLive):
        probe(FakeStream(live_checks=[LiveCheck(live=False, status="replay")]))
    with pytest.raises(NotLive):
        probe(FakeStream(live_checks=[live(newest_frame_age_s=500.0)]))
    with pytest.raises(StreamRefused):
        probe(FakeStream(live_checks=[StreamRefused("no", site="x", reason="403")]))
    up = probe(FakeStream(live_checks=[LiveCheck(live=False, status="upcoming")]))
    assert (up.live, up.status) == (False, "upcoming")


# --- FileFrameSource ------------------------------------------------


def test_file_names_carry_the_wall_time():
    t = NET + timedelta(seconds=5, milliseconds=500)
    name = frame_filename(t)
    assert name == "20261220T140005.5Z.jpg"
    assert parse_frame_time(name) == t
    assert parse_frame_time("20261220T140000Z.jpg") == NET
    with pytest.raises(StreamError):
        parse_frame_time("frame-1.jpg")


def test_a_directory_of_jpegs_is_read_in_time_order(tmp_path):
    for s in (10, 0, 5):
        (tmp_path / frame_filename(NET + timedelta(seconds=s))).write_bytes(stub_jpeg(str(s)))
    frames = load_frames(tmp_path)
    assert [f.taken_at for f in frames] == [NET + timedelta(seconds=s) for s in (0, 5, 10)]


def test_the_file_source_never_reveals_a_frame_after_now():
    clock = {"t": NET + timedelta(seconds=12)}
    frames = [stub_frame(NET + timedelta(seconds=s)) for s in range(0, 60, 5)]
    source = FileFrameSource(frames, lambda: clock["t"], simulate_live=True)
    stream = source.open(StreamRef("youtube", "u"))
    shown = stream.frames(9, 5.0)
    assert [f.taken_at for f in shown] == [NET + timedelta(seconds=s) for s in (0, 5, 10)]
    clock["t"] = NET + timedelta(seconds=31)
    shown = stream.frames(3, 5.0)
    assert shown[-1].taken_at == NET + timedelta(seconds=30)
    assert all(f.taken_at <= clock["t"] for f in shown)
    clock["t"] = NET - timedelta(seconds=1)
    with pytest.raises(StreamError):
        stream.frames(1, 5.0)
    clock["t"] = NET + timedelta(minutes=5)
    with pytest.raises(StreamEnded):
        stream.frames(1, 5.0)
    assert stream.audio(10) is None


def test_the_file_source_is_live_only_when_it_simulates_it():
    frames = [stub_frame(NET + timedelta(seconds=s)) for s in range(0, 60, 5)]
    clock = lambda: NET + timedelta(seconds=20)  # noqa: E731
    cold = FileFrameSource(frames, clock).open(StreamRef("youtube", "u"))
    assert (cold.live_check().live, cold.live_check().status) == (False, "replay")
    hot = FileFrameSource(frames, clock, simulate_live=True).open(StreamRef("youtube", "u"))
    check = hot.live_check()
    assert check.live is True and check.position_s == 20.0 and check.newest_frame_age_s == 0.0


# --- yt-dlp ---------------------------------------------------------------


class Runner:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def __call__(self, args, timeout):
        self.calls.append((list(args), timeout))
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


def result(stdout="", stderr="", returncode=0):
    return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode)


def info(**over):
    data = {
        "live_status": "is_live",
        "is_live": True,
        "release_timestamp": int(START.timestamp()),
        "url": "https://media.invalid/stream.m3u8",
    }
    data.update(over)
    return result(json.dumps(data))


def stream_for(runner, popen=None, kind="youtube", clock=None):
    source = YtDlpFrameSource(
        kind, runner=runner, popen=popen, sleep=lambda s: None, clock=clock, supervise=False
    )
    return source.open(StreamRef(kind, "https://example.invalid/watch"))


def test_ytdlp_reads_the_live_status_and_start_time():
    runner = Runner(info())
    check = stream_for(runner).live_check()
    assert (check.live, check.status, check.started_at) == (True, "live", START)
    args, timeout = runner.calls[0]
    assert args[:2] == ["yt-dlp", "-J"] and args[-1] == "https://example.invalid/watch"
    assert timeout > 0


@pytest.mark.parametrize(
    ("data", "status"),
    [
        ({"live_status": "is_upcoming", "is_live": False}, "upcoming"),
        ({"live_status": "was_live", "is_live": False}, "ended"),
        ({"live_status": "post_live", "is_live": False}, "ended"),
        ({"live_status": "not_live", "is_live": False}, "replay"),
    ],
)
def test_ytdlp_maps_live_status_values(data, status):
    check = live_check_from_info(data)
    assert (check.live, check.status) == (False, status)


@pytest.mark.parametrize(
    ("stderr", "status"),
    [
        ("ERROR: [youtube] abc: This live event will begin in 2 hours.", "upcoming"),
        ("ERROR: Premieres in 3 hours", "upcoming"),
        ("ERROR: [youtube] abc: This video is_upcoming", "upcoming"),
        ("ERROR: this stream was live and is over", "ended"),
        ("ERROR: live_status post_live", "ended"),
    ],
)
def test_ytdlp_maps_error_text_to_the_statuses(stderr, status):
    check = stream_for(Runner(result(stderr=stderr, returncode=1))).live_check()
    assert (check.live, check.status) == (False, status)


@pytest.mark.parametrize(
    "stderr",
    [
        "ERROR: unable to download: HTTP Error 403: Forbidden",
        "ERROR: HTTP Error 429: Too Many Requests",
        "ERROR: [youtube] abc: Sign in to confirm you're not a bot",
        "ERROR: Sign in to confirm you\u2019re not a bot. Use --cookies-from-browser",
        "ERROR: captcha required",
        "ERROR: Login required",
    ],
)
def test_ytdlp_maps_a_refusal_to_stream_refused_with_site_and_reason(stderr):
    with pytest.raises(StreamRefused) as caught:
        stream_for(Runner(result(stderr=stderr, returncode=1)), kind="x").live_check()
    assert caught.value.site == "x"
    assert caught.value.reason


def test_other_failures_are_stream_errors():
    assert isinstance(classify_error("ERROR: unsupported URL", "youtube"), StreamError)
    with pytest.raises(StreamError):
        stream_for(Runner(result(stderr="ERROR: unsupported URL", returncode=1))).live_check()
    with pytest.raises(StreamError):
        stream_for(Runner(result(stdout="not json"))).live_check()


def test_ytdlp_never_uses_a_cookie_proxy_login_header_or_user_agent_option():
    runner = Runner(info())
    popen_args = []

    def popen(args, **kw):
        popen_args.append(list(args))
        return FakeProc(b"")

    stream = stream_for(runner, popen)
    stream.live_check()
    stream._start_video()
    stream._start_audio()
    banned = ("cookie", "proxy", "user", "pass", "login", "header", "agent", "referer", "netrc")
    every_arg = [a for call in [*(c[0] for c in runner.calls), *popen_args] for a in call]
    assert every_arg
    assert not [a for a in every_arg if any(b in a.lower() for b in banned if a.startswith("-"))]


def test_a_source_only_opens_its_own_site():
    source = YtDlpFrameSource("youtube", runner=Runner(info()), supervise=False)
    with pytest.raises(NotLive):
        source.open(StreamRef("x", "https://x.com/i/broadcasts/1"))


def test_media_url_picks_a_format_up_to_720p():
    assert media_url({"url": "u"}) == "u"
    formats = [
        {"url": "a", "height": 1080, "vcodec": "avc1"},
        {"url": "b", "height": 720, "vcodec": "avc1"},
        {"url": "c", "height": 360, "vcodec": "avc1"},
        {"url": "d", "vcodec": "none"},
    ]
    assert media_url({"formats": formats}) == "b"
    with pytest.raises(StreamError):
        media_url({"formats": []})


class FakeProc:
    def __init__(self, data: bytes, *, exit_code=None, stderr=b""):
        self.stdout = io.BytesIO(data)
        self.stderr = io.BytesIO(stderr)
        self._exit = exit_code
        self.terminated = False

    def poll(self):
        return self._exit

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0 if self._exit is None else self._exit


def test_frames_come_from_the_rolling_buffer_the_ffmpeg_pipe_fills():
    jpegs = [stub_jpeg(str(i)) for i in range(4)]
    proc = FakeProc(b"".join(jpegs))
    started = []

    def popen(args, **kw):
        started.append(list(args))
        return proc

    stream = stream_for(Runner(info()), popen)
    stream.live_check()
    frames = stream.frames(3, 0.0)
    assert len(started) == 1 and started[0][0] == "ffmpeg"
    assert [f.jpeg for f in frames] == jpegs[1:]
    assert stream.frames(1, 5.0)[0].jpeg == jpegs[3]
    assert len(started) == 1  # one process, reused
    stream.close()
    assert proc.terminated


def test_a_refusal_from_ffmpeg_is_stream_refused():
    proc = FakeProc(b"", exit_code=1, stderr=b"Server returned 403 Forbidden (access denied)")

    stream = stream_for(Runner(info()), lambda args, **kw: proc)
    stream.live_check()
    with pytest.raises(StreamRefused):
        stream.frames(1, 5.0)


def test_audio_is_the_tail_of_the_pcm_buffer_as_wav():
    pcm = b"\x01\x00" * 16000 * 4  # 4 seconds of 16 kHz mono
    procs = {}

    def popen(args, **kw):
        proc = FakeProc(pcm if "s16le" in args else b"")
        procs["audio" if "s16le" in args else "video"] = proc
        return proc

    now = {"t": 0.0}  # the clock moves 1 s at each call: the time of the audio settles
    stream = stream_for(Runner(info()), popen, clock=lambda: START + timedelta(seconds=now["t"]))
    stream.live_check()
    deadline = 0
    clip = None
    while clip is None and deadline < 200:
        now["t"] += 1.0
        clip = stream.audio(2.0)
        deadline += 1
    assert clip is not None
    assert clip.duration_s == pytest.approx(2.0, abs=0.05)
    with wave.open(io.BytesIO(clip.data)) as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getnframes()) == (1, 16000, 32000)


# --- A real child process: the pipe read returns what is there, stderr cannot block ----------


def _child(script: str):
    """A ``popen`` fake that ignores the ffmpeg arguments and runs a small Python child with
    the same pipes ``YtDlpStream`` asks for."""

    def popen(args, **kw):
        return subprocess.Popen([sys.executable, "-u", "-c", script], **kw)  # noqa: S603

    return popen


def _wait_for(check, seconds=10.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.02)
    return None


def test_audio_reaches_the_buffer_when_the_child_writes_it_not_after_64_kib():
    """4000 bytes are far under 64 KiB, and the child writes no more. The old read waited for
    the rest; the audio must be there at once."""
    script = (
        "import sys,time; sys.stdout.buffer.write(b'\\x01\\x00'*2000); "
        "sys.stdout.flush(); time.sleep(60)"
    )
    stream = stream_for(Runner(info()), _child(script))
    stream.live_check()
    try:
        clip = _wait_for(lambda: stream.audio(0.1))
        assert clip is not None
    finally:
        stream.close()


def test_a_child_that_floods_stderr_is_not_blocked_by_it():
    """1 MiB on stderr (far over any pipe buffer) before the first frame. Nobody reading stderr
    would stop the child there and no frame would come."""
    script = (
        "import sys; sys.stderr.write('x'*(1<<20)); sys.stderr.flush(); "
        "sys.stdout.buffer.write(b'\\xff\\xd8abc\\xff\\xd9'); sys.stdout.flush()"
    )
    stream = stream_for(Runner(info()), _child(script))
    stream.live_check()
    try:
        feed = stream.open_feed(1.0)
        assert _wait_for(lambda: feed.latest(1, 0.0)) is not None
    finally:
        stream.close()


def test_only_a_bounded_tail_of_stderr_is_kept_and_it_still_classifies_a_refusal():
    script = (
        "import sys; sys.stderr.write('x'*(1<<20) + 'Server returned 403 Forbidden'); "
        "sys.stderr.flush(); sys.exit(1)"
    )
    stream = stream_for(Runner(info()), _child(script))
    stream.live_check()
    try:
        with pytest.raises(StreamRefused):
            stream.frames(1, 5.0)
        tails = [t.text() for t in stream._stderr.values()]
        assert all(len(t) <= STDERR_TAIL_BYTES for t in tails) and "403 Forbidden" in tails[0]
    finally:
        stream.close()


def test_close_leaves_no_live_stderr_drain_thread():
    script = "import sys,time; sys.stderr.write('warn'); sys.stderr.flush(); time.sleep(60)"
    stream = stream_for(Runner(info()), _child(script))
    stream.live_check()
    stream.open_feed(1.0)
    drains = [t.thread for t in stream._stderr.values()]
    assert drains
    stream.close()
    assert not any(thread.is_alive() for thread in drains)


def test_read_some_falls_back_to_read_for_a_stream_without_read1():
    class Bare:
        def read(self, size):
            return b"abc"

    assert _read_some(Bare()) == b"abc"


# --- The JPEG cutter finds frames wherever the pipe splits the bytes -----------------------


def _stream_of_three_frames() -> tuple[bytes, list[bytes]]:
    frames = [b"\xff\xd8" + bytes([i]) * 5 + b"\xff\xd9" for i in (1, 2, 3)]
    junk = [b"\xff", b"\x00\xff", b""]  # bytes between frames, one ending on 0xFF
    data = b"".join(j + f for j, f in zip(junk, frames, strict=True))
    return data, frames


def _cut(chunks: list[bytes]) -> list[bytes]:
    out: list[bytes] = []
    cutter = _JpegCutter(lambda: NET, lambda frame: out.append(frame.jpeg))
    for chunk in chunks:
        cutter.feed(chunk)
    return out


def test_the_cutter_gives_the_same_frames_at_every_split_of_the_bytes():
    data, frames = _stream_of_three_frames()
    assert _cut([data]) == frames
    for at in range(1, len(data)):
        assert _cut([data[:at], data[at:]]) == frames, f"split at byte {at}"
    assert _cut([data[i : i + 1] for i in range(len(data))]) == frames
