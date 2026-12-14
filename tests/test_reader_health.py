"""A dead or stalled ``ffmpeg`` is noticed, logged, reaped and opened again (Tasks#1956).

The three readers of a stream (the feed at 1 fps, the feed at 5 fps and the audio) each have an
``ffmpeg``. A fake process, a fake pipe and a fake clock stand in for them: ``check`` is called by
hand (``supervise=False``), so no real second passes and no ``ffmpeg`` starts. The numbers are made
up to the shape that live runs gave (TLS errors, stalls of 20 to 33 s that healed themselves).
"""

from __future__ import annotations

import json
import logging
import queue
import subprocess
import threading
from datetime import timedelta
from types import SimpleNamespace

import pytest

from launch_liftoff.engine.feeds import ENDED, OK, STALLED
from launch_liftoff.errors import StreamEnded
from launch_liftoff.sources import reader as reader_mod
from launch_liftoff.sources import ytdlp
from launch_liftoff.sources.reader import (
    GOOD_RUN_S,
    RESTART_MAX,
    RESTART_PAUSES_S,
    STALL_RESTART_S,
    scrub,
)
from launch_liftoff.sources.ytdlp import YtDlpFrameSource
from launch_liftoff.types import StreamRef
from tests.scenario import NET
from tests.test_frame_time import LivePipe, jpeg_of

LOGGER = "launch_liftoff.sources.reader"
READERS = [("feed-1", "feed 1 fps"), ("feed-5", "feed 5 fps"), ("audio", "audio")]
# Text a real TLS drop gives, with what must never reach a log: an address, a host, an IP.
TLS_TEXT = (
    "[tls @ 0x5581] IO error: End of file\n"
    "[https @ 0x5582] Opening 'https://cdn.example.invalid/live/x.m3u8?sig=abc' for reading\n"
    "connect to 203.0.113.7:443 failed"
)
SECRETS = ("example.invalid", "203.0.113", "sig=abc", "x.m3u8")
PCM_SECOND = b"\x01\x00" * ytdlp.AUDIO_RATE  # one second of audio


class ErrPipe:
    """The stderr of a fake process: its text, then the end."""

    def __init__(self) -> None:
        self._chunks: queue.Queue[bytes] = queue.Queue()

    def read1(self, size: int = -1) -> bytes:
        return self._chunks.get()

    read = read1

    def put(self, data: bytes) -> None:
        self._chunks.put(data)


class Proc:
    """A fake ``ffmpeg``: alive until ``die``. ``reaped`` is True once ``poll`` or ``wait`` has
    given its exit code, which is what ``waitpid`` does to a real zombie."""

    def __init__(self, clock: dict[str, float]) -> None:
        self.pipe, self.err = LivePipe(clock), ErrPipe()
        self.stdout, self.stderr = self.pipe, self.err
        self.code: int | None = None
        self.reaped = False
        self.calls: list[str] = []

    def poll(self):
        if self.code is not None:
            self.reaped = True
        return self.code

    def die(self, code: int, text: str = "") -> None:
        self.code = code
        if text:
            self.err.put(text.encode())
        self.err.put(b"")
        self.pipe.end()

    def terminate(self) -> None:
        self.calls.append("terminate")
        self.die(-15)

    def kill(self) -> None:
        self.calls.append("kill")
        self.die(-9)

    def wait(self, timeout=None):
        self.calls.append("wait")
        if self.code is None:
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        self.reaped = True
        return self.code


class Rig:
    """One stream with the three readers started, and a clock the test sets."""

    def __init__(self, *, supervise: bool = False) -> None:
        self.clock = {"s": 0.0}
        self.procs: list[Proc] = []
        self.argv: list[list[str]] = []
        self.ytdlp_calls = 0
        self.sent = {"feed-1": 0, "feed-5": 0, "audio": 0}

        def runner(args, timeout):
            self.ytdlp_calls += 1
            url = f"https://media.invalid/v{self.ytdlp_calls}.m3u8"
            info = {"live_status": "is_live", "url": url}
            return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(info))

        def popen(args, **kw):
            self.argv.append(list(args))
            proc = Proc(self.clock)
            self.procs.append(proc)
            return proc

        source = YtDlpFrameSource(
            "youtube",
            runner=runner,
            popen=popen,
            clock=lambda: NET + timedelta(seconds=self.clock["s"]),
            supervise=supervise,
        )
        self.stream = source.open(StreamRef("youtube", "https://example.invalid/watch"))
        self.feeds = {1.0: self.stream.open_feed(1.0), 5.0: self.stream.open_feed(5.0)}
        self.stream.audio(5.0)  # starts the audio reader
        self.settle()

    def reader(self, name: str):
        return self.stream._readers[name]

    def proc(self, name: str) -> Proc:
        return self.reader(name).child.proc

    def at(self, seconds: float) -> None:
        self.clock["s"] = seconds

    def check(self, name: str) -> None:
        self.reader(name).check()

    def unit(self, name: str, at: float, proc: Proc | None = None) -> None:
        """One frame (a feed) or one second of audio from the current process of ``name``."""
        proc = proc or self.proc(name)
        data = PCM_SECOND if name == "audio" else jpeg_of(self.sent[name])
        self.sent[name] += 1
        proc.pipe.send(data, at)
        proc.pipe.settle()

    def settle(self) -> None:
        for name in self.sent:
            self.proc(name).pipe.settle()

    def live_procs(self) -> list[Proc]:
        return [p for p in self.procs if p.code is None]

    def close(self) -> None:
        self.stream.close()


@pytest.fixture
def rig():
    made: list[Rig] = []

    def make(**kw) -> Rig:
        made.append(Rig(**kw))
        return made[-1]

    yield make
    for item in made:
        item.close()


def lines(caplog, level: int) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == level]


def assert_no_secret(caplog) -> None:
    for record in caplog.records:
        text = record.getMessage()
        assert not [s for s in SECRETS if s in text], text


# --- the process ends --------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "label"), READERS)
def test_an_ended_ffmpeg_is_logged_reaped_and_opened_again(rig, caplog, name, label):
    r = rig()
    caplog.set_level(logging.INFO, logger=LOGGER)
    r.unit(name, 1.0)
    first = r.proc(name)
    first.die(1, TLS_TEXT)
    r.at(3.0)
    r.check(name)

    assert first.reaped  # reaped when it was noticed, not at close
    warnings = lines(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert warnings[0].startswith(f"{label} ended: ffmpeg exit 1:")
    assert "IO error: End of file" in warnings[0]
    assert f"opening it again in {RESTART_PAUSES_S[0]:.0f} s" in warnings[0]
    assert_no_secret(caplog)
    health = r.reader(name).health()
    assert (health.state, health.since) == (STALLED, NET + timedelta(seconds=1))

    r.at(4.0)  # inside the pause: nothing starts
    r.check(name)
    assert len(r.procs) == 3
    r.at(5.0)
    r.check(name)
    assert len(r.procs) == 4
    assert r.argv[-1][r.argv[-1].index("-i") + 1] == "https://media.invalid/v1.m3u8"
    assert r.ytdlp_calls == 1  # the same address first: no new yt-dlp call

    r.unit(name, 7.0)
    r.check(name)
    assert lines(caplog, logging.INFO)[-1] == f"{label} recovered after 6 s"
    assert r.reader(name).health().state == OK
    assert len(r.live_procs()) == 3  # one ffmpeg for each reader, none of them doubled
    assert len(r.stream._threads) == 3  # the pump thread of the dead process is out of the list


@pytest.mark.parametrize(("name", "label"), READERS)
def test_a_stall_is_logged_once_and_its_end_once_and_nothing_else_changes(rig, caplog, name, label):
    r = rig()
    caplog.set_level(logging.INFO, logger=LOGGER)
    r.unit(name, 1.0)
    proc = r.proc(name)

    r.at(10.0)  # 9 s since the last unit: a double group, normal
    r.check(name)
    assert not lines(caplog, logging.WARNING)

    r.at(17.0)  # 16 s: over the stall limit
    r.check(name)
    r.at(20.0)
    r.check(name)  # a second look does not say it again
    assert lines(caplog, logging.WARNING) == [f"{label} stalled: no new data for 16 s"]
    health = r.reader(name).health()
    assert (health.state, health.since) == (STALLED, NET + timedelta(seconds=1))

    r.unit(name, 34.0)  # ffmpeg reconnected by itself
    r.check(name)
    assert lines(caplog, logging.INFO) == [f"{label} recovered after 33 s"]
    assert r.reader(name).health().state == OK
    assert r.proc(name) is proc and len(r.procs) == 3  # no restart for a stall that heals
    assert proc.calls == []


@pytest.mark.parametrize(("name", "label"), READERS)
def test_a_process_that_gives_no_unit_after_its_start_is_a_stall_only_after_the_longer_limit(
    rig, caplog, name, label
):
    r = rig()
    caplog.set_level(logging.INFO, logger=LOGGER)
    r.at(20.0)  # the first frames take up to about 13 s: 20 s of silence is not yet a stall
    r.check(name)
    assert not lines(caplog, logging.WARNING)
    r.at(31.0)
    r.check(name)
    assert lines(caplog, logging.WARNING) == [f"{label} stalled: no new data for 31 s"]
    assert r.reader(name).health().since == NET  # since the open: there was no unit


@pytest.mark.parametrize(("name", "label"), READERS)
def test_a_stall_that_lasts_stops_the_process_reaps_it_and_opens_it_again(rig, caplog, name, label):
    r = rig()
    caplog.set_level(logging.INFO, logger=LOGGER)
    r.unit(name, 1.0)
    stuck = r.proc(name)
    r.at(1.0 + STALL_RESTART_S - 1)
    r.check(name)
    assert stuck.calls == []  # under the limit ffmpeg is left to heal itself
    r.at(1.0 + STALL_RESTART_S + 0.5)
    r.check(name)
    assert stuck.calls == ["terminate", "wait"] and stuck.reaped
    warnings = lines(caplog, logging.WARNING)
    assert warnings[-1].startswith(f"{label} ended: no data for 46 s, ffmpeg stopped (exit -15)")
    r.at(1.0 + STALL_RESTART_S + 3.0)
    r.check(name)
    assert len(r.procs) == 4 and r.proc(name) is not stuck
    assert len(r.live_procs()) == 3


# --- the tries ---------------------------------------------------------------------------------


def test_the_tries_are_capped_paused_and_use_a_new_address_from_the_second_on(rig, caplog):
    r = rig()
    caplog.set_level(logging.INFO, logger=LOGGER)
    name = "feed-1"
    r.proc(name).die(1, TLS_TEXT)
    now = 0.0
    pauses = []
    for attempt in range(RESTART_MAX):
        r.at(now)
        r.check(name)  # notices the end
        pause = RESTART_PAUSES_S[attempt]
        pauses.append(pause)
        r.at(now + pause - 0.5)
        r.check(name)
        assert len(r.procs) == 3 + attempt  # not before the pause is over
        r.at(now + pause)
        r.check(name)
        assert len(r.procs) == 4 + attempt
        now += pause
        r.proc(name).die(1, TLS_TEXT)  # the new process dies at once as well
    r.at(now)
    r.check(name)

    assert pauses == list(RESTART_PAUSES_S)
    health = r.reader(name).health()
    assert health.state == ENDED
    assert f"gave up after {RESTART_MAX} tries to open it again" in health.reason
    assert "End of file" in health.reason
    feed = r.feeds[1.0]
    assert feed.ended and feed.health().reason == health.reason
    urls = [a[a.index("-i") + 1] for a in r.argv if "fps=1,scale=640:-2" in a]
    # the first process and try 1 use one address; tries 2 to 5 ask yt-dlp again each time
    assert urls == ["https://media.invalid/v1.m3u8"] + [
        f"https://media.invalid/v{n}.m3u8" for n in (1, *range(2, RESTART_MAX + 1))
    ]
    assert len(r.live_procs()) == 2  # the other two readers; the dead feed has none
    assert len(lines(caplog, logging.WARNING)) == RESTART_MAX + 1
    assert_no_secret(caplog)
    r.at(now + 100)
    r.check(name)
    assert len(r.procs) == 3 + RESTART_MAX  # nothing starts after the end


def test_a_process_that_ran_a_minute_gives_the_tries_back(rig):
    r = rig()
    name = "audio"
    now = 0.0
    for _ in range(RESTART_MAX + 2):  # more drops than the cap, each after a good run
        r.at(now)
        r.proc(name).die(1, TLS_TEXT)
        r.check(name)
        now += RESTART_PAUSES_S[0]  # always try 1: the count went back
        r.at(now)
        r.check(name)  # the new process
        r.unit(name, now + 1.0)
        r.check(name)
        r.unit(name, now + GOOD_RUN_S + 1.0)  # units for a minute from the open
        r.check(name)
        now += GOOD_RUN_S + 40.0
    assert r.reader(name).health().state == OK
    assert r.ytdlp_calls == 1  # every try used the first address


def test_a_feed_that_gives_a_unit_and_dies_again_and_again_gives_up_after_the_tries(rig, caplog):
    r = rig()
    caplog.set_level(logging.INFO, logger=LOGGER)
    name = "feed-1"
    now = 0.0
    r.unit(name, now)
    for attempt in range(RESTART_MAX):
        r.proc(name).die(1, TLS_TEXT)
        r.at(now)
        r.check(name)  # the end
        now += RESTART_PAUSES_S[attempt]
        r.at(now)
        r.check(name)  # the new process
        r.unit(name, now + 1.0)  # one frame, then it dies: a recovery that is not a good run
        r.check(name)
    r.proc(name).die(1, TLS_TEXT)
    r.check(name)
    assert r.reader(name).health().state == ENDED
    assert len(r.procs) == 3 + RESTART_MAX  # one open for each try: never more
    assert "gave up after" in r.reader(name).health().reason
    r.at(now + 1000)
    r.check(name)
    assert len(r.procs) == 3 + RESTART_MAX


def test_a_refusal_in_the_stderr_is_never_tried_again(rig, caplog):
    r = rig()
    caplog.set_level(logging.INFO, logger=LOGGER)
    r.proc("feed-5").die(8, "Server returned 403 Forbidden (access denied)")
    r.check("feed-5")
    health = r.reader("feed-5").health()
    assert health.state == ENDED and "refused by the site, not tried again" in health.reason
    assert len(r.procs) == 3 and r.ytdlp_calls == 1  # no process, no yt-dlp call
    assert r.feeds[5.0].ended


def test_a_try_that_fails_to_start_is_one_more_end(rig, caplog):
    r = rig()
    caplog.set_level(logging.INFO, logger=LOGGER)
    stream = r.stream

    def failing(args, **kw):
        raise OSError("cannot run /usr/bin/ffmpeg for https://cdn.example.invalid/x")

    stream._popen = failing
    r.proc("audio").die(1, TLS_TEXT)
    r.check("audio")
    r.at(2.0)
    r.check("audio")  # try 1 raises OSError
    line = lines(caplog, logging.WARNING)[-1]
    assert "opening it again failed: OSError" in line
    assert_no_secret(caplog)
    assert r.reader("audio").health().state == STALLED


# --- what the readers say ---------------------------------------------------------------------


def test_audio_gives_no_clip_while_it_is_stalled_or_reopening_and_raises_when_it_ended(rig):
    r = rig()
    for second in range(4):
        r.unit("audio", float(second))
    r.at(8.0)
    first = r.stream.audio(5.0)
    assert first is not None and first.duration_s <= 5.0  # healthy: a clip

    r.at(30.0)  # 26 s of silence: stalled
    r.check("audio")
    assert r.reader("audio").health().state == STALLED
    assert r.stream.audio(5.0) is None  # never the old clip as new speech

    r.proc("audio").die(1, TLS_TEXT)
    r.check("audio")
    assert r.stream.audio(5.0) is None  # ended, opening again

    r.at(32.0)
    r.check("audio")
    for second in range(3):
        r.unit("audio", 33.0 + second)
    r.check("audio")
    r.at(40.0)
    clip = r.stream.audio(5.0)
    assert clip is not None
    assert clip.duration_s <= 3.0 + 1e-6  # only the new run: no sample of the old one again
    assert r.stream._pcm.runs == 2

    for _ in range(RESTART_MAX + 1):  # now every new process dies at once, until it gives up
        if r.reader("audio").child is not None:
            r.proc("audio").die(1, TLS_TEXT)
        r.check("audio")
        r.at(r.clock["s"] + 40.0)
        r.check("audio")
    assert r.reader("audio").health().state == ENDED
    with pytest.raises(StreamEnded, match="the audio ended"):
        r.stream.audio(5.0)


def test_the_frame_times_of_a_feed_keep_rising_across_a_new_process_and_start_a_new_run(rig):
    r = rig()
    name = "feed-1"
    stamps = []
    r.feeds[1.0].subscribe(lambda f: stamps.append(f.taken_at))
    for i in range(6):
        r.unit(name, float(i))
    r.proc(name).die(1, TLS_TEXT)
    r.at(8.0)
    r.check(name)
    r.at(10.0)
    r.check(name)
    for i in range(6):  # a start-up burst of the new process
        r.unit(name, 15.0 + i * 0.01)
    assert len(stamps) == 12
    assert stamps == sorted(stamps) and len(set(stamps)) == 12
    assert [s for s in stamps if s <= stamps[5]] == stamps[:6]


def test_a_half_frame_of_the_dead_process_is_not_glued_to_the_new_one(rig):
    r = rig()
    name = "feed-5"
    seen = []
    r.feeds[5.0].subscribe(lambda f: seen.append(f.jpeg))
    r.proc(name).pipe.send(b"\xff\xd8half a frame", 1.0)
    r.proc(name).pipe.settle()
    r.proc(name).die(1, TLS_TEXT)
    r.at(2.0)
    r.check(name)
    r.at(4.0)
    r.check(name)
    r.unit(name, 5.0)
    assert seen == [jpeg_of(0)]


def test_close_leaves_no_process_and_no_thread_after_new_processes(rig):
    r = rig()
    r.proc("feed-1").die(1, TLS_TEXT)
    r.check("feed-1")
    r.at(2.0)
    r.check("feed-1")
    threads = list(r.stream._threads)
    procs = list(r.procs)
    r.stream.close()
    assert all(p.code is not None for p in procs)
    assert not [t for t in threads if t.is_alive()]
    assert not r.stream._procs and not r.stream._readers and not r.stream._threads
    r.at(100.0)
    assert len(r.procs) == 4  # nothing starts after close


def test_a_supervisor_thread_sees_an_end_at_once_and_stops_with_the_stream(rig, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    noticed = threading.Event()

    class Tell(logging.Handler):
        def emit(self, record):
            if "ended" in record.getMessage():
                noticed.set()

    handler = Tell()
    logging.getLogger(LOGGER).addHandler(handler)
    try:
        r = rig(supervise=True)
        thread = r.reader("audio").thread
        assert thread is not None and thread.is_alive()
        r.proc("audio").die(1, TLS_TEXT)
        assert noticed.wait(5.0)  # the end of the pipe wakes it: no wait for the tick
        r.stream.close()
        assert not thread.is_alive()
    finally:
        logging.getLogger(LOGGER).removeHandler(handler)
    assert_no_secret(caplog)


# --- the text of a line ------------------------------------------------------------------------


def test_scrub_removes_every_address_and_keeps_the_cause():
    text = scrub(TLS_TEXT)
    assert "IO error: End of file" in text
    assert text.count("<address>") == 2
    assert not [s for s in SECRETS if s in text]
    assert "\n" not in text


def test_scrub_keeps_only_the_last_characters():
    assert len(scrub("x" * 1000)) == reader_mod.STDERR_SHOWN


# --- the time line of a feed that was opened again ---------------------------------------------


def test_a_stamper_starts_a_new_run_at_the_first_frame_after_a_new_process():
    now = {"s": 0.0}
    stamper = ytdlp._FrameStamper(1.0, lambda: NET + timedelta(seconds=now["s"]))
    for second in range(6):  # a steady feed: one frame a second, settled and frozen
        now["s"] = float(second)
        stamper()
    assert stamper._time.runs == 1
    stamper.new_run()
    now["s"] = 100.0  # the new process delivers its first frame 94 s later
    stamp = stamper()
    assert stamper._time.runs == 2
    assert stamp >= NET + timedelta(seconds=99)  # on the new run, not 1 s after the old line
    now["s"] = 101.0
    assert stamper() > stamp


# --- fixes of the code review ------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Server returned 401 Unauthorized (authorization failed)",
        "Server returned 403 Forbidden (access denied)",
        "Server returned 429 Too Many Requests",
        "Server returned 4XX Client Error, but not one of 40{0,1,3,4}",  # a 410 comes as this
        "Server returned 400 Bad Request",
        "HTTP Error 410: Gone",
        "HTTP error 429",
    ],
)
def test_any_http_4xx_but_404_is_a_refusal_and_is_never_tried_again(rig, text):
    r = rig()
    r.proc("feed-1").die(1, f"[https @ 0x1] {text}")
    r.check("feed-1")
    health = r.reader("feed-1").health()
    assert health.state == ENDED and "refused by the site" in health.reason
    assert len(r.procs) == 3


@pytest.mark.parametrize(
    "text",
    [
        "Server returned 404 Not Found",
        "HTTP Error 404: Not Found",
        "HTTP Error 408: Request Timeout",
    ],
)
def test_a_404_is_not_a_refusal_a_live_segment_can_be_gone_for_a_moment(rig, text):
    r = rig()
    r.proc("feed-1").die(1, f"[https @ 0x1] {text}")
    r.check("feed-1")
    assert r.reader("feed-1").health().state == STALLED  # opening it again
    r.at(RESTART_PAUSES_S[0])
    r.check("feed-1")
    assert len(r.procs) == 4


def test_scrub_removes_ipv6_a_host_with_its_path_and_query_and_a_video_id():
    text = scrub(
        "connect to 2001:db8:4001:81d::200e failed; [2001:db8::1]:443 refused; "
        "GET host.example.invalid/videoplayback?expire=1&sig=SECRET failed; "
        "[youtube] AbCdEfGhIjK: Downloading webpage; at 12:30:15 done; "
        "2001:db8:0:0:0:0:0:7 end"
    )
    for leak in ("2001", "db8", "videoplayback", "SECRET", "AbCdEfGhIjK", "host.example"):
        assert leak not in text, text
    assert "12:30:15" in text  # a time is no address
    assert "[youtube] <id>: Downloading webpage" in text


def test_a_fault_of_the_open_that_the_list_does_not_name_is_one_more_lost_try(rig, caplog):
    r = rig()
    caplog.set_level(logging.INFO, logger=LOGGER)

    def broken(args, **kw):
        raise TypeError("bug with https://cdn.example.invalid/x in its text")

    r.stream._popen = broken
    r.proc("feed-5").die(1, TLS_TEXT)
    r.check("feed-5")
    now = 0.0
    for attempt in range(RESTART_MAX):  # each try raises; none may leave the reader stuck
        now += RESTART_PAUSES_S[attempt]
        r.at(now)
        r.check("feed-5")
    health = r.reader("feed-5").health()
    assert health.state == ENDED and "gave up after" in health.reason
    assert any("opening it again failed: TypeError" in m for m in lines(caplog, logging.WARNING))
    assert_no_secret(caplog)
    assert r.feeds[5.0].ended


def test_the_audio_run_after_a_new_process_starts_at_its_first_chunk_not_at_its_open():
    now = {"s": 0.0}
    pcm = ytdlp._PcmBuffer(clock=lambda: NET + timedelta(seconds=now["s"]))
    for second in range(4):
        now["s"] = float(second)
        pcm.feed(PCM_SECOND)
    now["s"] = 10.0
    pcm.reopen()  # the new ffmpeg starts at second 10 ...
    now["s"] = 11.0
    assert pcm.tail(5.0) == (b"", None)  # nothing until it gives audio
    now["s"] = 23.0  # ... and its first audio comes 13 s later
    pcm.feed(PCM_SECOND)
    now["s"] = 24.0
    pcm.feed(PCM_SECOND)
    now["s"] = 30.0
    data, started = pcm.tail(5.0)
    assert data and pcm.runs == 2
    assert started >= NET + timedelta(seconds=22)  # not stamped at the open, 12 s early


def test_close_before_a_try_starts_no_ffmpeg(rig):
    r = rig()
    reader = r.reader("feed-1")
    reader.halt()
    reader._open(first=False)
    assert len(r.procs) == 3


def test_a_yt_dlp_call_for_a_new_address_does_not_hold_the_address_lock_and_serves_both_readers():
    started, release = threading.Event(), threading.Event()
    calls = []

    def runner(args, timeout):
        calls.append(1)
        started.set()
        assert release.wait(5.0)
        info = {"live_status": "is_live", "url": f"https://media.invalid/n{len(calls)}.m3u8"}
        return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(info))

    source = YtDlpFrameSource("youtube", runner=runner, supervise=False)
    stream = source.open(StreamRef("youtube", "https://example.invalid/watch"))
    stream._url = "https://media.invalid/old.m3u8"
    results = []
    # Both ask for a new address after the same failed one.
    failed = stream._url
    threads = [
        threading.Thread(target=lambda: results.append(stream._new_media_url(failed)))
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    assert started.wait(5.0)
    assert stream._url_lock.acquire(timeout=1.0)  # not held during the call
    stream._url_lock.release()
    release.set()
    for t in threads:
        t.join(5.0)
    assert len(calls) == 1 and results == ["https://media.invalid/n1.m3u8"] * 2


def test_a_bare_query_and_an_ipv6_zone_are_scrubbed():
    text = scrub("GET ?expire=1&sig=SECRET failed; peer fe80::1%eth0 gone; [fe80::2%en1]:443 down")
    for leak in ("SECRET", "expire", "eth0", "en1", "fe80"):
        assert leak not in text, text


def test_a_fault_while_an_end_is_handled_still_ends_in_a_next_try_never_a_stuck_reader(rig):
    r = rig()
    reader = r.reader("feed-1")
    real = r.stream._unregister
    boom = {"left": 1}

    def failing(name, child):
        if boom["left"]:
            boom["left"] -= 1
            raise RuntimeError("bug with https://cdn.example.invalid/x")
        real(name, child)

    reader._retire = lambda child: failing("feed-1", child)
    r.proc("feed-1").die(1, TLS_TEXT)
    r.check("feed-1")
    assert reader.child is None and reader._retry_at is not None  # a next try is due
    assert reader.health().state == STALLED
    r.at(RESTART_PAUSES_S[0])
    r.check("feed-1")
    assert reader.child is not None  # opened again
