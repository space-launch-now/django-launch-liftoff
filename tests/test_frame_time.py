"""The time of a live frame is its picture time, not the time it left the pipe (Tasks#1953).

Live video reaches ffmpeg one segment at a time. The tests here feed the real ``YtDlpStream``
(``open_feed``, the cutter, the stamper, ``FrameFeed``) through a fake pipe with the arrival shape
that a live stream gave: groups of 25 frames (5 fps) or 5 frames (1 fps) each 5 s, a start-up of
22 frames and then 50 frames 1.2 s later. A frame arrives when the test says, and the clock of the
stream is that time: no sleep, no process, no network, no recorded frame. The numbers are made up
to the measured shape.
"""

from __future__ import annotations

import io
import json
import queue
import random
import subprocess
import threading
import time
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest

from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.spend import SpendMeter
from launch_liftoff.engine.witnesses.look import LookWitness
from launch_liftoff.engine.witnesses.wires import PULSE_EVERY_S, LightWitness
from launch_liftoff.sources import ytdlp
from launch_liftoff.sources.file import FileFrameSource
from launch_liftoff.sources.runtime import RunTime
from launch_liftoff.sources.ytdlp import YtDlpFrameSource
from launch_liftoff.testing import stub_frame
from launch_liftoff.types import StreamRef
from tests.scenario import NET

WAIT_S = 5.0
SEGMENT_S = 5.0
SPREAD_S = 0.0066  # the median gap between two frames of one group, as measured
MICRO = 1e-6


class LivePipe:
    """The stdout of a fake ffmpeg. ``send`` waits until the reader thread has finished the
    chunk before and asks for the next, then sets the clock and hands over the bytes: so the
    reader reads the clock after the test set it, and the test never races the reader."""

    def __init__(self, clock: dict[str, float]) -> None:
        self._clock = clock
        self._chunks: queue.Queue[bytes] = queue.Queue()
        self._asked = threading.Semaphore(0)

    def read1(self, size: int = -1) -> bytes:
        self._asked.release()
        return self._chunks.get()

    read = read1

    def send(self, data: bytes, at: float) -> None:
        assert self._asked.acquire(timeout=WAIT_S), "the reader thread did not ask for data"
        self._clock["s"] = at
        self._chunks.put(data)

    def settle(self) -> None:
        """Return when the reader has handled every chunk sent so far."""
        assert self._asked.acquire(timeout=WAIT_S), "the reader thread did not finish"
        self._asked.release()

    def end(self) -> None:
        self._chunks.put(b"")


class FakeProc:
    def __init__(self, pipe: LivePipe) -> None:
        self.stdout, self.stderr = pipe, io.BytesIO()
        self.pipe, self.ended = pipe, False

    def poll(self):
        return 0 if self.ended else None

    def terminate(self):
        self.ended = True
        self.pipe.end()

    def kill(self):
        self.terminate()

    def wait(self, timeout=None):
        return 0


def jpeg_of(index: int) -> bytes:
    """A tiny JPEG-shaped blob (SOI, digits, EOI): the cutter needs no picture."""
    return b"\xff\xd8" + f"{index:08d}".encode() + b"\xff\xd9"


class Live:
    """One ``YtDlpStream`` with a feed for each rate in ``rates``, and a log of what arrived."""

    def __init__(self, *rates: float) -> None:
        self.clock = {"s": 0.0}
        self.pipes = {rate: LivePipe(self.clock) for rate in rates}
        procs = [FakeProc(self.pipes[rate]) for rate in rates]
        self.procs = list(procs)

        def runner(args, timeout):
            info = {"live_status": "is_live", "url": "https://media.invalid/s.m3u8"}
            return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(info))

        source = YtDlpFrameSource(
            "youtube",
            runner=runner,
            popen=lambda args, **kw: procs.pop(0),
            clock=lambda: NET + timedelta(seconds=self.clock["s"]),
        )
        self.stream = source.open(StreamRef("youtube", "https://example.invalid/watch"))
        self.feeds = {rate: self.stream.open_feed(rate) for rate in rates}
        self.sent = {rate: 0 for rate in rates}
        self.log: dict[float, list[tuple[float, float]]] = {rate: [] for rate in rates}
        for rate, feed in self.feeds.items():
            feed.subscribe(self._logger(rate))

    def _logger(self, rate: float):
        def on_frame(frame):
            self.log[rate].append((self.clock["s"], (frame.taken_at - NET).total_seconds()))

        return on_frame

    def group(self, rate: float, at: float, count: int, spread: float = SPREAD_S) -> None:
        """``count`` frames of the feed ``rate`` that leave the pipe from wall second ``at``."""
        for i in range(count):
            self.pipes[rate].send(jpeg_of(self.sent[rate]), at + i * spread)
            self.sent[rate] += 1
        self.settle()  # the clock is shared: no other feed may read it before this group is done

    def settle(self) -> None:
        for pipe in self.pipes.values():
            pipe.settle()

    def stamps(self, rate: float = 5.0) -> list[float]:
        self.settle()
        return [stamp for _, stamp in self.log[rate]]

    def arrivals(self, rate: float = 5.0) -> list[float]:
        self.settle()
        return [at for at, _ in self.log[rate]]

    def close(self) -> None:
        self.stream.close()


@pytest.fixture
def live():
    made: list[Live] = []

    def make(*rates: float) -> Live:
        made.append(Live(*rates))
        return made[-1]

    yield make
    for item in made:
        item.close()


def arrival_times(rate: float, groups: int, gap: float = 5.07) -> list[float]:
    """The wall second of each frame of the measured start-up (22 frames, then 50 frames 1.2 s
    later, at 5 fps; the same seconds of video at 1 fps are 4 and 10 frames) and then a group of
    5 s of video each ``gap`` seconds, frames 6.6 ms apart."""
    times: list[float] = []
    for at, seconds in [(0.0, 4.4), (1.2, 10.0)] + [
        (6.2 + k * gap, SEGMENT_S) for k in range(groups)
    ]:
        times += [at + i * SPREAD_S for i in range(round(seconds * rate))]
    return times


def measured(live: Live, rate: float, groups: int, gap: float = 5.07) -> None:
    for at in arrival_times(rate, groups, gap):
        live.group(rate, at, 1, 0.0)


def settled_run_time(stamps: list[float], rate: float) -> float:
    """The run time of the settled run: the stamp of frame ``n`` minus ``n / rate``, taken from
    the last frame."""
    return stamps[-1] - (len(stamps) - 1) / rate


# --- Hard point 1 and 2: the frames of a group are 1/fps apart, the times only rise -----------


@pytest.mark.parametrize("rate", [5.0, 1.0])
def test_after_the_start_up_the_frames_of_a_group_are_one_frame_period_apart(live, rate):
    item = live(rate)
    measured(item, rate, groups=40)
    stamps = item.stamps(rate)
    run_time = settled_run_time(stamps, rate)
    settled = round(20 * rate)  # past the start-up burst and the first settle time
    gaps = [b - a for a, b in zip(stamps[settled:], stamps[settled + 1 :], strict=False)]
    assert gaps and all(abs(g - 1 / rate) < 2 * MICRO for g in gaps), max(gaps)
    assert all(
        abs(s - (run_time + n / rate)) < 2 * MICRO for n, s in enumerate(stamps[settled:], settled)
    )


@pytest.mark.parametrize("rate", [5.0, 1.0])
def test_a_feed_never_goes_back_and_a_stamp_is_never_after_its_arrival(live, rate):
    item = live(rate)
    measured(item, rate, groups=30)
    stamps, arrivals = item.stamps(rate), item.arrivals(rate)
    assert all(b > a for a, b in zip(stamps, stamps[1:], strict=False))  # strictly rising
    # (A guard: the arrival stamps of before hold it too.) A frame left the pipe after its
    # picture: no stamp is later than its arrival. (After the run
    # time froze, a later and lower guess can leave a stamp within the spread of the arrival
    # delay of its arrival; the measured shapes here stay under it.)
    assert all(s <= a + 2 * MICRO for s, a in zip(stamps, arrivals, strict=True))


@pytest.mark.parametrize("rate", [5.0, 1.0])
def test_the_start_up_error_is_at_most_the_burst_and_never_early(live, rate):
    """Frames go out at once, so those before the run time has settled get the least guess so
    far: never earlier than the settled time, and late by at most the start-up burst (14.4 s of
    video in the measured start-up)."""
    item = live(rate)
    measured(item, rate, groups=30)
    stamps = item.stamps(rate)
    run_time = settled_run_time(stamps, rate)
    errors = [s - (run_time + n / rate) for n, s in enumerate(stamps)]
    assert min(errors) > -2 * MICRO
    assert 0 < max(errors) <= 14.4 + 0.1
    assert all(e < 2 * MICRO for e in errors[round(20 * rate) :])  # nothing is left after settling


def test_a_delivered_frame_never_changes_its_time(live):
    """The feed holds the frame objects that the subscribers saw: the times are the same."""
    item = live(5.0)
    measured(item, 5.0, groups=12)
    stamps = item.stamps(5.0)
    held = item.feeds[5.0].latest(10_000, 0.0)
    assert [(f.taken_at - NET).total_seconds() for f in held] == stamps[-len(held) :]


def test_a_group_each_five_seconds_is_not_a_stall_for_twenty_minutes(live):
    """300 groups, each 0 to 1 s late (gaps of 4 to 6 s, five seconds on average): one run, so
    the times never jump and stay within a group of the wall clock."""
    item = live(5.0)
    rng = random.Random(7)
    item.group(5.0, 0.0, 22)
    item.group(5.0, 1.2, 50)
    for k in range(300):
        item.group(5.0, 6.2 + SEGMENT_S * k + rng.uniform(0.0, 1.0), 25)
    stamps, arrivals = item.stamps(), item.arrivals()
    settled = 200
    gaps = {round(b - a, 5) for a, b in zip(stamps[settled:], stamps[settled + 1 :], strict=False)}
    assert gaps == {0.2}, gaps
    # A stamp is at most the spread of the delay (1 s) ahead of its arrival, once the run time is
    # frozen, and at most one group behind.
    behind = [a - s for a, s in zip(arrivals[settled:], stamps[settled:], strict=True)]
    assert -1.0 <= min(behind) and max(behind) <= 6.5, (min(behind), max(behind))


# --- Hard point 3: a stall that catches up keeps the run, a skip starts one new run ----------


def stalled(live, mode: str, stall_s: float = 40.0, gap: float = SEGMENT_S):
    """Groups each ``gap`` s for 100 s, then none for ``stall_s``, then ``hold`` (the groups held
    back arrive faster than real time, one each 0.5 s) or ``skip`` (the stream goes on from the
    live edge: they never arrive), and then groups each ``gap`` s again."""
    item = live(5.0)
    for at in arrival_times(5.0, 19, gap):
        item.group(5.0, at, 1, 0.0)
    end = 6.2 + 18 * gap + gap  # the nominal arrival of the group after the last one
    stall_end = end + stall_s
    previous = None
    for k in range(22):
        at = end + gap * k
        if at < stall_end:
            if mode == "skip":
                continue
            at = stall_end
        if previous is not None and at < previous + 0.5:
            at = previous + 0.5
        item.group(5.0, at, 25)
        previous = at
    return item


def jumps(stamps: list[float], after: int = 100) -> list[tuple[int, float]]:
    return [
        (n + 1, b - a)
        for n, (a, b) in enumerate(zip(stamps, stamps[1:], strict=False))
        if n >= after and b - a > 0.25
    ]


def test_a_stall_with_a_fast_catch_up_keeps_one_run(live):
    item = stalled(live, "hold")
    stamps, arrivals = item.stamps(), item.arrivals()
    assert jumps(stamps) == []  # one run: every gap is 1/fps (or one burst microsecond)
    behind = [a - s for a, s in zip(arrivals[-50:], stamps[-50:], strict=True)]
    assert 0.0 <= min(behind) and max(behind) <= 6.5  # back on the wall clock after the catch-up


def test_a_skip_starts_one_new_run_and_the_stamps_do_not_go_back(live):
    item = stalled(live, "skip")
    stamps, arrivals = item.stamps(), item.arrivals()
    assert all(b > a for a, b in zip(stamps, stamps[1:], strict=False))
    assert len(jumps(stamps)) == 1  # one new run, one jump (the skipped time)
    ((at, size),) = jumps(stamps)
    assert 30.0 <= size <= 50.0  # about the 40 s that were skipped
    behind = [a - s for a, s in zip(arrivals[-50:], stamps[-50:], strict=True)]
    assert 0.0 <= min(behind) and max(behind) <= 6.5
    # The frames between the end of the stall and the new run are on the old time line: early by
    # the length of the stall, for AUDIO_SETTLE_S and one group at most.
    old_line = [a - s for a, s in zip(arrivals[100:at], stamps[100:at], strict=True)]
    late_part = [lag for lag in old_line if lag > ytdlp.AUDIO_MAX_LAG_S]
    assert late_part and len(late_part) <= round(5 * (ytdlp.AUDIO_SETTLE_S + 2 * SEGMENT_S))
    assert max(old_line) <= 40.0 + 2 * SEGMENT_S + 2.0


# --- Hard point 5: two feeds on one stream stamp the same picture alike ----------------------


def two_feeds(live, delay_a, delay_b):
    """A 1 fps feed and a 5 fps feed of the same stream: the segment ``k`` ends at ``5k + 5`` and
    reaches each feed ``delay`` seconds later (a different delay in each feed). Frame ``j`` of
    the 1 fps feed and frame ``5j`` of the 5 fps feed show the same picture."""
    item = live(1.0, 5.0)
    for k in range(60):
        end = SEGMENT_S * (k + 1)
        item.group(1.0, end + delay_a(k), 5)
        item.group(5.0, end + delay_b(k), 25)
    return item


def feed_differences(item: Live, after_s: float = 20.0) -> list[float]:
    slow, fast = item.stamps(1.0), item.stamps(5.0)
    return [slow[j] - fast[5 * j] for j in range(round(after_s), len(slow))]


def test_the_same_picture_gets_nearly_the_same_time_in_a_1_fps_and_a_5_fps_feed(live):
    """Each feed's run time is fixed once (the delay of its first group, to 0.16 s for the frames
    of that group), so the difference between the two feeds is one constant for the whole run:
    at most the delay spread, 1 s here, plus 0.16 s. The arrival stamps gave a difference that
    changed at each group, as each feed's group came early or late."""
    rng = random.Random(3)
    item = two_feeds(live, lambda k: rng.uniform(0, 1.0), lambda k: rng.uniform(0, 1.0))
    diffs = feed_differences(item)
    assert max(diffs) - min(diffs) < 2 * MICRO  # one constant, not a new value at each group
    assert abs(diffs[0]) <= 1.0 + 0.16 + 0.01


def test_one_feed_that_always_arrives_first_is_a_constant_difference_not_a_group(live):
    item = two_feeds(live, lambda k: 0.0, lambda k: 1.0)
    diffs = feed_differences(item)
    assert max(diffs) - min(diffs) < 2 * MICRO
    assert 1.0 <= -diffs[0] <= 1.0 + 0.16 + 0.01


# --- Hard point 4: the readers of frame time ---------------------------------------------------


def test_latest_gives_frames_one_step_apart_with_the_measured_group_shape(live):
    """feeds.py ``latest`` and ``pick_spaced``: after each group of a 1 fps feed, a look for four
    frames 1 s apart gets four pictures 1 s apart, not one from each of the last four groups."""
    item = live(1.0)
    measured(item, 1.0, groups=12)
    for k in range(12, 16):
        item.group(1.0, 6.2 + k * 5.07, 5)
        item.settle()
        frames = item.feeds[1.0].latest(4, 1.0, slack_s=0.1)
        times = [(f.taken_at - NET).total_seconds() for f in frames]
        assert len(times) == 4
        assert [round(b - a, 3) for a, b in zip(times, times[1:], strict=False)] == [1.0, 1.0, 1.0]


def test_the_age_of_the_newest_frame_is_about_one_group_right_after_the_first_frame_of_it(live):
    """feeds.py ``newest_age_s``: the newest frame is the oldest of its group while the group
    comes in (5 to 6 s old), and about one frame old when the group is in. No code reads it
    today (``rg newest_age_s src`` finds only its definitions): a limit on it must exceed a
    group."""
    item = live(5.0)
    measured(item, 5.0, groups=12)
    feed = item.feeds[5.0]
    at = 6.2 + 12 * 5.07
    item.group(5.0, at, 1, 0.0)
    item.settle()
    assert 4.5 <= feed.newest_age_s() <= 6.5
    item.group(5.0, at + SPREAD_S, 24, SPREAD_S)
    item.settle()
    assert feed.newest_age_s() <= 1.2  # a frame period and the 0.07 s a group of drift


def test_the_look_witness_makes_a_look_each_second_of_picture_time_with_frames_one_second_apart(
    live,
):
    item = live(1.0)
    witness = LookWitness(
        item.feeds[1.0], object(), SpendMeter({}, Decimal("1")), EngineParams(), now=lambda: NET
    )
    looks: list[list[float]] = []

    def on_frame(frame):
        picked = witness._frames_for(frame)
        looks.append([(f.taken_at - NET).total_seconds() for f in picked] if picked else [])

    item.feeds[1.0].subscribe(on_frame)
    measured(item, 1.0, groups=40)
    item.settle()
    made = [look for look in looks[40:] if look]
    assert len(made) >= 150  # a look each second of picture time: 5 looks for each group
    assert all(len(look) == 4 for look in made)
    steps = [b - a for look in made for a, b in zip(look, look[1:], strict=False)]
    assert all(abs(step - 1.0) <= 0.001 for step in steps)


class CountingDetector:
    """A wire detector that fires on the frame with the number ``fire_at`` and counts the rest."""

    def __init__(self, fire_at: int) -> None:
        self.fire_at, self.seen = fire_at, 0

    def update(self, jpeg: bytes) -> bool:
        self.seen += 1
        return int(jpeg[2:10]) == self.fire_at


def test_the_real_wire_witness_reads_the_picture_times_and_holds_in_frame_time(live):
    """``wires.py`` (read only): a 5 fps feed polled every 0.2 s of wall time, as ``run`` does.
    Every pulse has the picture time of a frame, the pulses are at least ``PULSE_EVERY_S`` of
    frame time apart, and the wire that fired on a frame is on for exactly ``hold_s`` of frame
    time after it, also for frames of one group. The witness gives one pulse for each step, so a
    group gives one or two pulses, not one a second."""
    item = live(5.0)
    groups = 12
    fire_at = 22 + 50 + 25 * 6 + 19  # the 20th frame of the sixth group after the start-up
    witness = LightWitness(item.feeds[5.0], CountingDetector(fire_at), now=lambda: NET)
    arrivals = arrival_times(5.0, groups)
    events = [(t, "frame") for t in arrivals] + [(0.2 * i, "poll") for i in range(1, 400)]
    pulses = []
    for at, kind in sorted(events, key=lambda e: e[0]):
        if kind == "frame":
            item.group(5.0, at, 1, 0.0)
        else:
            item.settle()
            pulse = witness.step()
            if pulse is not None:
                pulses.append(pulse)
    stamps = item.stamps(5.0)
    times = [(p.frame_at - NET).total_seconds() for p in pulses]
    assert all(any(abs(t - s) < MICRO for s in stamps) for t in times)
    assert all(b - a >= PULSE_EVERY_S - MICRO for a, b in zip(times, times[1:], strict=False))
    assert groups <= len(pulses) <= 2 * groups + 2
    fired = stamps[fire_at]
    assert any(p.value["on"] for p in pulses)
    for pulse, t in zip(pulses, times, strict=True):
        assert pulse.value["on"] == (0 <= t - fired < witness.hold_s)


# --- Hard point 6: a replay keeps its times exactly ---------------------------------------------


def test_a_replay_from_files_keeps_the_times_the_frames_are_named_with():
    named = [stub_frame(NET + timedelta(seconds=0.2 * i)) for i in range(50)]
    now = {"t": NET + timedelta(seconds=20)}
    stream = FileFrameSource(named, lambda: now["t"], simulate_live=True).open(
        StreamRef("youtube", "file")
    )
    feed = stream.open_feed(5.0)
    shown = feed.latest(50, 0.0)
    assert [f.taken_at for f in shown] == [f.taken_at for f in named]
    assert shown == named


def test_the_file_source_does_not_use_the_live_time_rule():
    from launch_liftoff.sources import file

    assert "runtime" not in vars(file) and "ytdlp" not in vars(file)


# --- Hard point 7: close() reaps and does not wait for every thread ----------------------------


class StubbornPipe:
    """A pipe that ends only when its process has been killed (the process ignores terminate)."""

    def __init__(self) -> None:
        self.dead = threading.Event()

    def read1(self, size: int = -1) -> bytes:
        self.dead.wait(30)
        return b""

    read = read1


class StubbornProc:
    """A process that ignores ``terminate``, records what is done to it, and is reaped only by a
    ``wait`` after the kill."""

    def __init__(self) -> None:
        self.pipe = StubbornPipe()
        self.stdout, self.stderr = self.pipe, StubbornPipe()
        self.calls: list[str] = []
        self.reaped = False

    def poll(self):
        return 0 if self.pipe.dead.is_set() else None

    def terminate(self):
        self.calls.append("terminate")

    def kill(self):
        self.calls.append("kill")
        self.pipe.dead.set()
        self.stderr.dead.set()

    def wait(self, timeout=None):
        self.calls.append("wait")
        if not self.pipe.dead.wait(timeout):
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        self.reaped = True
        return -9


def stubborn_stream(count: int):
    procs = [StubbornProc() for _ in range(count)]
    runner = lambda args, timeout: SimpleNamespace(  # noqa: E731
        returncode=0, stderr="", stdout=json.dumps({"live_status": "is_live", "url": "u"})
    )
    source = YtDlpFrameSource("youtube", runner=runner, popen=lambda a, **kw: procs.pop(0))
    stream = source.open(StreamRef("youtube", "https://example.invalid/watch"))
    spawned = list(procs)
    for rate in (1.0, 5.0)[:count]:
        stream.open_feed(rate)
    return stream, spawned


def test_close_kills_the_process_that_ignores_terminate_and_waits_for_it():
    stream, procs = stubborn_stream(2)
    started = time.monotonic()
    stream.close()
    took = time.monotonic() - started
    assert all(p.reaped for p in procs), [p.calls for p in procs]
    assert all(p.calls.index("kill") < len(p.calls) - 1 and p.calls[-1] == "wait" for p in procs)
    # All the processes share one wait, and the threads end at once when the pipes close: not
    # a second for each process and each thread (4 s for two feeds before).
    assert took < 2.5, took
    assert not any(t.is_alive() for t in stream._threads)


def test_close_does_not_wait_when_the_processes_end_at_once(live):
    item = live(1.0, 5.0)
    started = time.monotonic()
    item.close()
    assert time.monotonic() - started < 0.5
    assert all(p.ended for p in item.procs)
    assert not any(t.is_alive() for t in item.stream._threads)


# --- RunTime: the rule alone ------------------------------------------------------------------


def run_time(rate: float = 1.0) -> RunTime:
    return RunTime(rate, max_lag_s=15.0, settle_s=10.0, first_settle_s=2.0)


def at(seconds: float):
    return NET + timedelta(seconds=seconds)


def test_run_time_counts_units_from_the_least_guess_and_freezes_when_settled():
    rule = run_time(1.0)
    assert rule.observe(1, at(10.0)) is False  # a unit at 10 s: its time is 9 s
    assert rule.time_at(0) == at(9.0)
    rule.observe(5, at(11.0))  # four units in a second: the guess falls to 6 s
    assert rule.time_at(0) == at(6.0)
    rule.observe(6, at(12.0))  # real time: no change
    assert rule.time_at(0) == at(6.0) and not rule.settled(at(12.5))
    assert rule.settled(at(13.0))
    rule.freeze()
    rule.observe(40, at(14.0))  # a frozen run time never moves down
    assert rule.time_at(0) == at(6.0) and rule.settled(at(14.0))


def test_run_time_says_a_new_run_is_due_only_after_the_lag_stays_over_the_limit():
    rule = run_time(1.0)
    rule.observe(1, at(0.0))
    rule.freeze()
    assert rule.observe(2, at(40.0)) is False  # a lag of 39 s: wait to see a catch-up
    assert rule.observe(3, at(45.0)) is False  # still 5 s to wait
    assert rule.observe(4, at(50.0)) is True
    rule.start_run(3, 4, at(50.0))
    assert rule.runs == 2 and rule.time_at(3) == at(49.0) and not rule.frozen
