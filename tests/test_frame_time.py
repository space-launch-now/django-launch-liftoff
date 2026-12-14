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
        self.calls: list[str] = []

    def poll(self):
        return 0 if self.ended else None

    def terminate(self):
        self.calls.append("terminate")
        self.ended = True
        self.pipe.end()

    def kill(self):
        self.calls.append("kill")
        self.terminate()

    def wait(self, timeout=None):
        self.calls.append("wait")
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
            supervise=False,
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
    # A gap is 1/fps; it is 0.95/fps for the few frames of a slew (the line was a little ahead).
    assert gaps and all(0.95 / rate - 2 * MICRO <= g <= 1 / rate + 2 * MICRO for g in gaps)
    exact = round(60 * rate)  # after that the line has converged: no slew is left
    assert all(abs(g - 1 / rate) < 2 * MICRO for g in gaps[exact - settled :]), max(gaps)
    assert all(
        abs(s - (run_time + n / rate)) < 2 * MICRO for n, s in enumerate(stamps[exact:], exact)
    )


@pytest.mark.parametrize("rate", [5.0, 1.0])
def test_a_feed_never_goes_back_and_no_stamp_is_after_its_arrival_in_the_start_up_shape(live, rate):
    """A guard for the measured start-up shape only (the arrival stamps of before hold it too);
    the saw-tooth is in ``test_a_frozen_line_that_is_ahead_slews_down...``."""
    item = live(rate)
    measured(item, rate, groups=30)
    stamps, arrivals = item.stamps(rate), item.arrivals(rate)
    assert all(b > a for a, b in zip(stamps, stamps[1:], strict=False))  # strictly rising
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
    assert all(e < 2 * MICRO for e in errors[round(60 * rate) :])  # nothing is left after settling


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
    gaps = [b - a for a, b in zip(stamps[100:], stamps[101:], strict=False)]
    # The line slews down (0.19 s steps) each time a group is faster than all before: at most the
    # 1 s of the delay spread in all, and then it stays at 0.2 s.
    assert min(gaps) >= 0.19 - 2 * MICRO and max(gaps) <= 0.2 + 2 * MICRO
    assert sum(0.2 - g for g in gaps) <= 1.0
    assert all(abs(g - 0.2) < 2 * MICRO for g in gaps[-500:])
    # After the first minutes no stamp is after its arrival by more than one slew step, and the
    # newest of a group is at most one group behind.
    settled = 1000
    behind = [a - s for a, s in zip(arrivals[settled:], stamps[settled:], strict=True)]
    assert -0.01 - 2 * MICRO <= min(behind) and max(behind) <= 6.5, (min(behind), max(behind))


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


# --- The saw-tooth of the lag, slow and fast streams, a skip in the middle of a group ---------

TOOTH = 75  # segments in one saw-tooth: the lag rises 0.8 s a minute for 6 minutes (0.0667 s a
# segment), then two segments arrive together (a group of 50 frames at 5 fps) and it drops 4.9 s


def sawtooth_groups(segments: int, first: int = 0, nudge: float = 0.0) -> list[tuple[float, int]]:
    """``(wall second, segments)`` for ``segments`` segments of the measured saw-tooth, starting
    at position ``first`` of the tooth (0 is the low point of the lag, 72 the high point)."""
    out: list[tuple[float, int]] = []
    for s in range(segments):
        j = (s + first) % TOOTH
        if j == TOOTH - 2:
            continue  # this segment comes together with the next one
        out.append((SEGMENT_S * s + 6.2 + (0.8 / 12) * j, 2 if j == TOOTH - 1 else 1))
        if j == TOOTH - 1:
            out[-1] = (SEGMENT_S * s + 6.2 + nudge, 2)
    return out


def play(
    item: Live, rate: float, groups: list[tuple[float, int]], spread: float = SPREAD_S
) -> None:
    for at, segments in groups:
        item.group(rate, at, round(segments * SEGMENT_S * rate), spread)


def late_by(item: Live, rate: float) -> list[float]:
    """Stamp minus arrival of each frame: positive when a frame is stamped after it arrived."""
    stamps, arrivals = item.stamps(rate), item.arrivals(rate)
    return [s - a for s, a in zip(stamps, arrivals, strict=True)]


def moved_down(stamps: list[float], rate: float, after: int) -> float:
    """How far the line moved down in all: what the steps lack of 1/rate."""
    return sum(
        1 / rate - (b - a) for a, b in zip(stamps[after:], stamps[after + 1 :], strict=False)
    )


def assert_not_below_target(item: Live) -> float:
    """No stamp is below the target line: the least guess so far, as the rule counts it (the
    arrival minus the frames counted so far over the rate), plus the frame's own place. Returns
    the least distance to it."""
    stamps, arrivals = item.stamps(), item.arrivals()
    low, least = float("inf"), float("inf")
    for n, (stamp, arrival) in enumerate(zip(stamps, arrivals, strict=True)):
        low = min(low, arrival - (n + 1) / 5.0)
        least = min(least, stamp - (low + n / 5.0))
        assert stamp >= low + n / 5.0 - 2 * MICRO, n
    return least


@pytest.mark.parametrize("nudge", [0.0, 0.0037, 0.0071, 0.0113])
@pytest.mark.parametrize("spread", [0.0066, 0.0071, 0.0113])
def test_the_slew_never_pays_more_than_the_debt(live, nudge, spread):
    """The last step of a payment is capped at what is left. Without the cap the line dips below
    the target by the rest of a step (up to 0.01 s at 5 fps) unless the debt is a whole number of
    steps, which ``nudge`` (the double group arrives a little later) makes unlikely."""
    item = live(5.0)
    play(item, 5.0, sawtooth_groups(3 * TOOTH, 72, nudge), spread)
    assert assert_not_below_target(item) >= -2 * MICRO


@pytest.mark.parametrize("first", [0, 72], ids=["from_the_low_point", "from_the_high_point"])
def test_a_frozen_line_that_is_ahead_pays_its_debt_at_once_and_is_never_ahead_again(live, first):
    """Seven teeth (44 minutes) at 5 fps, in one run. From the high point the run froze 4.8 s late:
    the first double group puts its stamps up to 4.2 s after their arrival (once), and the line
    pays that debt down to the least guess seen, at ``FRAME_SLEW`` of a frame for every frame,
    also the frames that are not ahead: 4.2 / 0.05 = 84 s of video. From the second tooth on no
    frame is after its arrival by more than one slew step. From the low point the line is never
    ahead."""
    item = live(5.0)
    play(item, 5.0, sawtooth_groups(7 * TOOTH, first))
    stamps, ahead = item.stamps(), late_by(item, 5.0)
    gaps = [b - a for a, b in zip(stamps[100:], stamps[101:], strict=False)]
    assert all(b > a for a, b in zip(stamps, stamps[1:], strict=False))
    assert min(gaps) >= (1 - ytdlp.FRAME_SLEW) / 5.0 - 2 * MICRO  # the smallest gap: 0.19 s
    assert max(gaps) <= 0.2 + 2 * MICRO  # the largest gap: 0.2 s
    assert jumps(stamps) == []  # one run
    assert_not_below_target(item)
    tooth = TOOTH * 25
    worst = [max(ahead[k * tooth : (k + 1) * tooth]) for k in range(7)]
    total = moved_down(stamps, 5.0, 100)
    if first == 0:
        assert max(worst) <= 0.0 and total < 0.5  # never ahead: nothing to follow
        return
    assert 3.0 < worst[0] < 5.5 and 4.0 < total < 5.5  # the full error once: the saw-tooth
    assert max(worst[1:]) <= ytdlp.FRAME_SLEW / 5.0 + 2 * MICRO, worst
    # The time to pay: from the first frame that is ahead to the last short gap it is the debt
    # over the slew, in frames, and one group.
    first_ahead = next(n for n, x in enumerate(ahead) if n >= 100 and x > 0)
    paying = [n for n, g in enumerate(gaps, 100) if g < 0.2 - 1e-4]
    assert paying[-1] - first_ahead <= worst[0] / (ytdlp.FRAME_SLEW / 5.0) + 25
    assert total == pytest.approx(worst[0], abs=0.2)  # it paid the debt and no more


@pytest.mark.parametrize("first", [0, 72], ids=["from_the_low_point", "from_the_high_point"])
def test_a_look_gets_frames_one_second_apart_while_a_1_fps_line_slews(live, first):
    """The slew makes the step 0.95 s at 1 fps. A look for 4 frames 1.0 s apart (its slack is
    ``FRAME_SLACK_S``) still gets 4 frames: 0.95 s apart while the line slews, 1.0 s after."""
    item = live(1.0)
    witness = LookWitness(
        item.feeds[1.0], object(), SpendMeter({}, Decimal("1")), EngineParams(), now=lambda: NET
    )
    looks: list[list[float]] = []

    def on_frame(frame):
        picked = witness._frames_for(frame)
        looks.append([(f.taken_at - NET).total_seconds() for f in picked] if picked else [])

    item.feeds[1.0].subscribe(on_frame)
    play(item, 1.0, sawtooth_groups(3 * TOOTH, first))
    item.settle()
    made = [look for look in looks[20:] if look]
    steps = [b - a for look in made for a, b in zip(look, look[1:], strict=False)]
    assert len(made) > 0.9 * len(looks[20:]) and all(len(look) == 4 for look in made)
    assert all(0.95 - 2 * MICRO <= step <= 1.0 + 2 * MICRO for step in steps)
    assert (min(steps) < 0.96) == (first == 72)  # a slew happened only from the high point
    if first == 72:  # a long slew: 4.2 s of debt at 0.05 s a frame is 84 frames of 0.95 s
        assert sum(step < 0.96 for step in steps) >= 60


@pytest.mark.parametrize(
    "e", [-0.01, -0.001, 0.001, 0.01], ids=["fast1", "fast01", "slow01", "slow1"]
)
def test_a_stream_that_runs_fast_or_slow_over_twenty_minutes_stays_in_one_run(live, e):
    """Groups each 5 s x (1 + e) for 20 minutes. A fast stream (the lag falls 0.05 s a group at
    1 %) is followed down by the slew (5 % of a frame, more than the 1 % of the stream), so
    after the first minute no frame is after its arrival by more than one slew step. A slow
    stream lets the lag grow
    (12 s at 1 % after 20 minutes: under the limit of 15 s): one run, every gap 1/fps."""
    item = live(5.0)
    for k in range(240):
        item.group(5.0, 6.2 + SEGMENT_S * (1 + e) * k, 25)
    stamps, ahead = item.stamps(), late_by(item, 5.0)
    gaps = [b - a for a, b in zip(stamps[100:], stamps[101:], strict=False)]
    assert jumps(stamps) == [] and min(gaps) >= 0.19 - 2 * MICRO and max(gaps) <= 0.2 + 2 * MICRO
    assert max(ahead[300:]) <= ytdlp.FRAME_SLEW / 5.0 + 2 * MICRO
    if e < 0:  # the line follows the lag down (5 % of a frame is more than 1 % of the stream)
        assert min(gaps) < 0.2 - 1e-4
        assert moved_down(stamps, 5.0, 100) == pytest.approx(-e * 5.0 * 235, rel=0.15)
    else:
        assert all(abs(g - 0.2) < 2 * MICRO for g in gaps)  # nothing to follow down


def test_a_stream_that_truly_runs_slow_gets_one_new_run_and_a_forward_jump(live):
    """The fallback (no upward slew): 1 % slow reaches the 15 s limit after about 25 minutes. When
    the lag has stayed over it for ``RUN_SETTLE_S`` without shrinking, one new run starts and the
    times jump forward by about the limit."""
    item = live(5.0)
    for k in range(480):  # 40 minutes
        item.group(5.0, 6.2 + SEGMENT_S * 1.01 * k, 25)
    stamps = item.stamps()
    ((at, size),) = jumps(stamps)
    assert ytdlp.RUN_MAX_LAG_S - 1.0 <= size <= ytdlp.RUN_MAX_LAG_S + ytdlp.RUN_SETTLE_S
    assert all(b > a for a, b in zip(stamps, stamps[1:], strict=False))


def skipped_in_a_group(phase: float):
    """Even frames for 60 s, then a skip of 40 s and groups of 25 frames each 5.1 s (the lag rises
    0.1 s a group, so the settle time ends at the first frame of a group), the first at
    ``100 + phase``: the stamps."""
    now = {"s": 0.0}
    stamper = ytdlp._FrameStamper(5.0, lambda: NET + timedelta(seconds=now["s"]))
    stamps = []
    times = [0.2 * i for i in range(300)]
    for k in range(14):
        times += [100.0 + phase + 5.1 * k + SPREAD_S * i for i in range(25)]
    for t in times:
        now["s"] = t
        stamps.append((stamper() - NET).total_seconds())
    return stamps


def test_a_new_run_that_starts_in_the_middle_of_a_group_collapses_the_rest_of_it_by_one_group():
    """The bound: the frames of the group after the start of the new run are stamped like a burst
    (almost one time, late by up to the group, 5 s); the frames of the next group are exact."""
    worst = 0.0
    for phase in [0.2 * i for i in range(25)]:
        stamps = skipped_in_a_group(phase)
        ((at, _),) = jumps(stamps, after=250)
        run_time = stamps[-1] - (len(stamps) - 1) * 0.2
        errors = [s - (run_time + n * 0.2) for n, s in enumerate(stamps) if n >= at]
        assert all(b > a for a, b in zip(stamps, stamps[1:], strict=False))
        assert max(errors) <= SEGMENT_S + 0.2, (phase, max(errors))  # at most one group
        assert all(e < 2 * MICRO + 0.0 for e in errors[round(SEGMENT_S * 5) * 2 :])  # exact then
        worst = max(worst, max(errors))
    assert worst > 1.0  # a skip can end in the middle of a group: the case is real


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
    # Each line slews down to the least delay it sees, so the difference changes only while a
    # line moves; in the last groups of the run both lines have converged: one constant.
    last = diffs[-30:]
    assert max(last) - min(last) < 0.05  # the late minimum of one delay may still move a line
    assert max(abs(d) for d in diffs) <= 1.0 + 0.16 + 0.01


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


def test_the_real_wire_witness_pulses_each_second_of_picture_time_and_holds_in_frame_time(live):
    """``wires.py`` (read only, with ``pulses()`` of PR #52): a 5 fps feed polled every 0.2 s of
    wall time, as ``run`` does. Every pulse has the picture time of a frame. After the start-up
    the pulses are exactly ``PULSE_EVERY_S`` of frame time apart, a group of 25 frames gives 5
    pulses, and a fire adds one pulse at its frame (the cadence counts from it). The wire that
    fired on a frame is on for exactly ``hold_s`` of frame time after it."""
    item = live(5.0)
    groups = 16
    fire_at = 22 + 50 + 25 * 12 + 19  # the 20th frame of the twelfth group after the start-up
    witness = LightWitness(item.feeds[5.0], CountingDetector(fire_at), now=lambda: NET)
    arrivals = arrival_times(5.0, groups)
    events = [(t, "frame") for t in arrivals] + [(0.2 * i, "poll") for i in range(1, 600)]
    pulses = []
    for at, kind in sorted(events, key=lambda e: e[0]):
        if kind == "frame":
            item.group(5.0, at, 1, 0.0)
        else:
            item.settle()
            pulses += witness.pulses()
    stamps = item.stamps(5.0)
    fired = stamps[fire_at]
    times = [(p.frame_at - NET).total_seconds() for p in pulses]
    assert all(any(abs(t - s) < MICRO for s in stamps) for t in times)
    after = [t for t in times if t >= stamps[300]]  # past the start-up and any slew
    gaps = [b - a for a, b in zip(after, after[1:], strict=False)]
    odd = [(a, b) for a, b in zip(after, after[1:], strict=False) if abs(b - a - 1.0) > 2 * MICRO]
    assert all(abs(b - fired) < MICRO for _, b in odd) and len(odd) == 1, odd  # the fire pulse
    assert len(after) >= (len(stamps) - 300) / 5 - 2 and max(gaps) <= PULSE_EVERY_S + 2 * MICRO
    assert any(abs(t - fired) < MICRO for t in times)
    for pulse, t in zip(pulses, times, strict=True):
        assert pulse.value["on"] == (0 <= t - fired < witness.hold_s)


def test_the_wire_pulses_while_the_line_pays_its_debt_are_1_14_s_apart_and_a_fire_adds_one(live):
    """``wires.py`` (read only) during a paying slew (5 fps, from the high point of the tooth):
    a frame is 0.19 s after the one before, so 5 frames are 0.95 s and a pulse needs 6: 1.14 s
    in frame time. Outside the slew the gaps are 1.0 s. A fire inside the slew gives its extra
    pulse, on, at its frame."""
    item = live(5.0)
    groups = sawtooth_groups(2 * TOOTH, 72)
    times = [at + i * SPREAD_S for at, n in groups for i in range(round(n * SEGMENT_S * 5))]
    fire_at = 300  # inside the slew (frames 100 to 530)
    witness = LightWitness(item.feeds[5.0], CountingDetector(fire_at), now=lambda: NET)
    events = [(t, "frame") for t in times] + [(0.2 * i, "poll") for i in range(1, 2200)]
    pulses = []
    for at, kind in sorted(events, key=lambda e: e[0]):
        if kind == "frame":
            item.group(5.0, at, 1, 0.0)
        else:
            item.settle()
            pulses += witness.pulses()
    stamps = item.stamps(5.0)
    fired = stamps[fire_at]
    times_p = [(p.frame_at - NET).total_seconds() for p in pulses]
    assert any(abs(t - fired) < MICRO for t in times_p)
    during = [
        (a, b) for a, b in zip(times_p, times_p[1:], strict=False) if stamps[150] < a < stamps[450]
    ]
    gaps = [b - a for a, b in during if abs(b - fired) > MICRO and abs(a - fired) > MICRO]
    assert gaps and all(abs(g - 6 * 0.19) < 2 * MICRO for g in gaps), sorted(set(gaps))
    outside = [b - a for a, b in zip(times_p, times_p[1:], strict=False) if a > stamps[700]]
    assert all(abs(g - 1.0) < 2 * MICRO for g in outside)
    on = {round(t, 3): p.value["on"] for p, t in zip(pulses, times_p, strict=True)}
    assert on[round(fired, 3)] is True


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


class FakeMonotonic:
    """The clock of ``close``: it moves only when a process waits, so no test reads real time."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class StubbornProc:
    """A process that ignores ``terminate`` and ends only after ``kill``. ``wait`` is a wait on
    the fake clock: it records its timeout and moves the clock by it when the process is alive."""

    def __init__(self, clock: FakeMonotonic) -> None:
        self.clock = clock
        self.pipe = StubbornPipe()
        self.stdout, self.stderr = self.pipe, StubbornPipe()
        self.calls: list[str] = []
        self.timeouts: list[float] = []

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
        self.timeouts.append(timeout)
        if not self.pipe.dead.is_set():
            self.clock.now += timeout
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        return -9


def stubborn_stream(count: int, clock: FakeMonotonic):
    procs = [StubbornProc(clock) for _ in range(count)]
    runner = lambda args, timeout: SimpleNamespace(  # noqa: E731
        returncode=0, stderr="", stdout=json.dumps({"live_status": "is_live", "url": "u"})
    )
    source = YtDlpFrameSource(
        "youtube", runner=runner, popen=lambda a, **kw: procs.pop(0), supervise=False
    )
    stream = source.open(StreamRef("youtube", "https://example.invalid/watch"))
    spawned = list(procs)
    for rate in (1.0, 5.0)[:count]:
        stream.open_feed(rate)
    return stream, spawned


def test_close_kills_the_process_that_ignores_terminate_and_waits_for_it(monkeypatch):
    clock = FakeMonotonic()
    monkeypatch.setattr(ytdlp, "_now", clock)
    stream, procs = stubborn_stream(2, clock)
    stream.close()
    for proc in procs:  # terminate, a wait that times out, kill, then a wait that reaps it
        assert proc.calls == ["terminate", "wait", "kill", "wait"], proc.calls
    # All the processes share one wait after terminate, and one after kill (fake seconds).
    first = [proc.timeouts[0] for proc in procs]
    assert sum(first) <= ytdlp.CLOSE_WAIT_S + 1e-9, first
    assert all(proc.timeouts[1] <= ytdlp.CLOSE_WAIT_S for proc in procs)
    assert not any(t.is_alive() for t in stream._threads)


def test_close_does_not_kill_and_waits_once_when_the_processes_end_at_once(live):
    item = live(1.0, 5.0)
    item.close()
    assert [proc.calls for proc in item.procs] == [["terminate", "wait"]] * 2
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


def test_run_time_pays_a_debt_to_the_least_guess_in_slew_steps_and_a_new_run_restarts_it():
    rule = RunTime(1.0, max_lag_s=15.0, settle_s=10.0, first_settle_s=2.0, slew=0.05)
    rule.observe(1, at(10.0))
    rule.freeze()  # the line is at 9 s
    rule.observe(21, at(10.97))  # 20 units in 0.97 s: the least guess is -10.03 s, debt 19.03 s
    assert rule.time_at(0) == at(9.0 - 0.05 * 20)  # one slew step for each of the 20 units
    rule.observe(22, at(12.0))  # a unit that is not ahead on its own still pays one step
    assert rule.time_at(0) == at(9.0 - 0.05 * 21)
    assert rule.moved_s == pytest.approx(1.05)
    for position in range(23, 400):  # the debt is paid in full and not more
        rule.observe(position, at(12.0 + position - 22))
        assert rule.time_at(0) >= at(-10.03)  # never below the target: the cap of the last step
    assert rule.time_at(0) == at(-10.03) and rule.moved_s == pytest.approx(19.03)
    rule.start_run(400, 401, at(500.0))
    rule.observe(402, at(501.0))  # the minimum restarted: nothing is owed in the new run
    assert rule.time_at(400) == at(499.0)
    zero = RunTime(1.0, max_lag_s=15.0, settle_s=10.0, first_settle_s=2.0)  # audio: slew 0
    zero.observe(1, at(10.0))
    zero.freeze()
    zero.observe(21, at(11.0))
    assert zero.time_at(0) == at(9.0) and zero.moved_s == 0.0
