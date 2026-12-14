"""The light and motion wires read their own 5-frames-a-second feed (Tasks#1951).

The look witness keeps the feed at the look rate. The wires were tuned at 5 frames a second
(``wires.FPS``); a feed at 1 frame a second made both say "off" in the first live watch. Made-up
frames only: no process starts, no network, no recorded picture.
"""

import logging
import subprocess
from datetime import timedelta

import pytest

from launch_liftoff.engine.feeds import STALLED, FeedHealth, FrameFeed
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.runner import WIRE_FEED_FPS, WitnessContext, default_witnesses
from launch_liftoff.engine.spend import SpendMeter
from launch_liftoff.engine.witnesses import wires
from launch_liftoff.engine.witnesses.wires import LightWitness, MotionWitness
from launch_liftoff.errors import NotLive, StreamError, StreamRefused
from launch_liftoff.sources.file import FileFrameSource
from launch_liftoff.testing import stub_frame
from launch_liftoff.types import Deps, Frame, StreamRef
from tests.engine.test_feeds import FakeProc, TickClock, ytdlp_stream
from tests.engine.test_wires import (
    STEP,
    Scripted,
    jpeg,
    needs_wires,
    push,
    scene,
    with_patch,
)
from tests.helpers import NET, at

REF = StreamRef(kind="youtube", url="https://example.invalid/live")


class SpyStream:
    """A file stream that notes each ``open_feed`` rate, and can refuse one."""

    def __init__(self, inner, refuse=None, error=None):
        self._inner = inner
        self.rates = []
        self._refuse = refuse
        self._error = error or StreamError("ffmpeg did not start")

    def open_feed(self, fps=1.0):
        self.rates.append(fps)
        if fps == self._refuse:
            raise self._error
        return self._inner.open_feed(fps)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def context(stream, clock=lambda: NET):
    return WitnessContext(
        stream, Deps([], object(), clock), EngineParams(), SpendMeter({}, 1), clock
    )


def file_stream(frames, clock):
    return FileFrameSource(frames, clock).open(REF)


def quiet_frames(seconds=10, per_second=5):
    return [stub_frame(at(i / per_second - seconds)) for i in range(seconds * per_second)]


def test_the_wires_get_their_own_feed_at_five_frames_and_the_look_keeps_its_own():
    spy = SpyStream(file_stream(quiet_frames(), lambda: NET))
    built = default_witnesses(context(spy))
    assert spy.rates == [1.0, wires.FPS]  # the wires' own tuned rate, 5
    look_feed = built.feed
    light, motion = built.factories["light"](), built.factories["motion"]()
    wire_feed = spy._inner.open_feed(WIRE_FEED_FPS)
    assert light._feed is wire_feed and motion._feed is wire_feed
    assert wire_feed is not look_feed
    assert built.factories["look"]()._feed is look_feed  # the look is unchanged
    assert len(wire_feed.latest(1000, 0.0)) == 5 * len(look_feed.latest(1000, 0.0))


SECRET = "https://media.invalid/secret.m3u8"


@pytest.mark.parametrize(
    "error",
    [StreamError("ffmpeg did not start"), StreamRefused("blocked"), NotLive("not live")],
)
def test_a_wire_feed_the_stream_refuses_leaves_the_looks_and_logs_its_text(caplog, error):
    spy = SpyStream(file_stream(quiet_frames(), lambda: NET), refuse=WIRE_FEED_FPS, error=error)
    with caplog.at_level(logging.WARNING):
        built = default_witnesses(context(spy))
    assert {"light", "motion"}.isdisjoint(built.factories)
    assert {"look", "look_slow", "clock", "text"} <= set(built.factories)
    assert built.feed is not None
    lines = [r.getMessage() for r in caplog.records if "wire feed" in r.getMessage()]
    assert len(lines) == 1
    assert type(error).__name__ in lines[0] and str(error) in lines[0]


@pytest.mark.parametrize(
    "error",
    [OSError(SECRET), subprocess.CalledProcessError(1, ["ffmpeg", "-i", SECRET])],
)
def test_a_wire_feed_that_fails_in_the_system_logs_only_the_error_type(caplog, error):
    spy = SpyStream(file_stream(quiet_frames(), lambda: NET), refuse=WIRE_FEED_FPS, error=error)
    with caplog.at_level(logging.WARNING):
        built = default_witnesses(context(spy))
    assert {"light", "motion"}.isdisjoint(built.factories)
    assert "look" in built.factories
    lines = [r.getMessage() for r in caplog.records if "wire feed" in r.getMessage()]
    assert len(lines) == 1
    assert type(error).__name__ in lines[0]
    assert "secret" not in lines[0] and "media.invalid" not in lines[0]


def test_any_other_fault_of_the_wire_feed_is_a_bug_and_propagates():
    spy = SpyStream(
        file_stream(quiet_frames(), lambda: NET), refuse=WIRE_FEED_FPS, error=ValueError("bug")
    )
    with pytest.raises(ValueError, match="bug"):
        default_witnesses(context(spy))


def test_each_feed_logs_the_time_of_its_first_frame_once(caplog):
    clock = {"t": at(-20)}
    frames = quiet_frames(seconds=10)
    stream = file_stream(frames, lambda: clock["t"])
    built = default_witnesses(context(stream, lambda: clock["t"]))
    with caplog.at_level(logging.INFO, logger="launch_liftoff.engine.runner"):
        for feed in (stream.open_feed(1.0), stream.open_feed(WIRE_FEED_FPS)):
            clock["t"] = at(0)
            feed.advance()
            clock["t"] = at(0) + timedelta(seconds=1)
            feed.advance()
    assert built.feed is stream.open_feed(1.0)
    lines = [r.getMessage() for r in caplog.records if "first frame" in r.getMessage()]
    assert len(lines) == 2
    assert sum("look feed" in m for m in lines) == 1 and sum("wire feed" in m for m in lines) == 1


def test_the_look_feed_failing_to_open_is_not_hidden():
    spy = SpyStream(file_stream(quiet_frames(), lambda: NET), refuse=1.0)
    with pytest.raises(StreamError):
        default_witnesses(context(spy))


class Ticks:
    """A stop flag with no clock: each ``wait`` is one poll, and ``stop_at`` polls end the run."""

    def __init__(self, stop_at, set_during_wait=False):
        self.polls, self._stop_at, self._during = 0, stop_at, set_during_wait
        self._set = False

    def is_set(self):
        return self._set

    def wait(self, timeout=None):
        self.polls += 1
        if self.polls >= self._stop_at:
            self._set = True


def test_a_wire_feed_that_ends_early_logs_once_and_sends_one_blind_pulse_and_no_state_pulse(caplog):
    feed = FrameFeed()
    feed.finish()
    out, ticks = [], Ticks(stop_at=4)
    with caplog.at_level(logging.WARNING):
        LightWitness(feed, now=lambda: at(0)).run(out.append, ticks)
    # No state pulse (no frame came); one blind pulse (the fake clock never moves, so the pace of
    # one a second lets only the first through). Tasks#1960: a dead feed is told, not silent.
    assert [(p.kind, p.value["state"]) for p in out] == [("light.blind", "ended")]
    assert ticks.polls == 4
    assert len([r for r in caplog.records if "wire feed" in r.getMessage()]) == 1


def test_a_feed_closed_just_before_the_stop_does_not_warn(caplog):
    feed = FrameFeed()
    ticks = Ticks(stop_at=1)  # the first wait sets the stop; the feed ends in the same moment
    feed.finish()
    with caplog.at_level(logging.WARNING):
        LightWitness(feed, now=lambda: at(0)).run([].append, ticks)
    assert not [r for r in caplog.records if "wire feed" in r.getMessage()]


def test_a_burst_of_frames_between_two_polls_is_stepped_once_each_in_order():
    class Counting:
        def __init__(self):
            self.seen = []

        def update(self, jpeg):
            self.seen.append(int(jpeg))
            return False

    feed, detector = FrameFeed(), Counting()
    witness = LightWitness(feed, detector, now=lambda: at(0))
    for i in range(3):
        feed.push(Frame(str(i).encode(), at(i * STEP)))
    witness.step()
    for i in range(3, 63):  # 60 frames arrive before the next poll
        feed.push(Frame(str(i).encode(), at(i * STEP)))
    witness.step()
    witness.step()  # a poll with nothing new reads nothing again
    assert detector.seen == list(range(63))


def test_the_watch_opens_one_more_ffmpeg_at_five_frames_and_close_leaves_nothing():
    procs = [FakeProc(b""), FakeProc(b"")]
    stream, started = ytdlp_stream(procs, TickClock())
    default_witnesses(context(stream))
    assert len(started) == 2
    assert "fps=1,scale=640:-2" in started[0]
    assert f"fps={WIRE_FEED_FPS},scale=640:-2" in started[1]
    threads = list(stream._threads)
    assert len(threads) == 2
    stream.close()
    assert not [t for t in threads if t.is_alive()]
    assert not stream._procs and not stream._feeds


def test_close_ends_both_feeds_and_stops_both_processes():
    look, wire = FakeProc(b""), FakeProc(b"")
    stream, _ = ytdlp_stream([look, wire], TickClock())
    built = default_witnesses(context(stream))
    wire_feed = stream._feeds[WIRE_FEED_FPS]
    stream.close()
    assert look.terminated and wire.terminated
    assert built.feed.ended and wire_feed.ended


# --- a replay: the wires turn on at 5 frames a second and stay off at 1 -------------------------


def ignition_frames():
    """40 s of a steady dark scene, then a bright patch that grows for 2.4 s (12 frames), then the
    scene again. Five frames a second, made up in code."""
    base = scene()
    pictures = [base] * 200 + [with_patch(base, k) for k in range(12)] + [base] * 40
    return [Frame(jpeg(p), at(i * STEP)) for i, p in enumerate(pictures)]


def step_through(witness, clock, until_s):
    """Move the simulated clock in steps of 0.2 s and step the witness. Return its pulses."""
    pulses, tick = [], 0
    while tick * STEP <= until_s:
        clock["t"] = at(tick * STEP)
        pulse = witness.step()
        if pulse is not None:
            pulses.append(pulse)
        tick += 1
    return pulses


@needs_wires
def test_a_replay_turns_the_light_on_at_five_frames_and_not_at_one():
    frames = ignition_frames()
    clock = {"t": at(0)}
    stream = file_stream(frames, lambda: clock["t"])
    built = default_witnesses(context(stream, lambda: clock["t"]))
    wired = step_through(built.factories["light"](), clock, 50.0)
    assert any(p.value["on"] for p in wired)
    first_on = min(p.frame_at for p in wired if p.value["on"])
    assert at(40.0) <= first_on <= at(43.0)  # the ignition starts at 40.0 s

    clock2 = {"t": at(0)}
    thin = file_stream(frames, lambda: clock2["t"]).open_feed(1.0)  # the old wiring
    old = step_through(LightWitness(thin, now=lambda: at(0)), clock2, 50.0)
    assert not any(p.value["on"] for p in old)


def test_a_group_of_frames_gives_the_same_pulses_as_the_same_frames_one_by_one():
    fire_on = {7, 8, 31, 32, 33, 60}  # frames 0..79: 16 s at 5 a second

    def pulses_by(arrival):
        feed = FrameFeed()
        witness = LightWitness(feed, Scripted(fire_on), now=lambda: at(0))
        out = []
        for start in range(0, 80, arrival):
            for i in range(start, start + arrival):
                feed.push(Frame(b"", at(i * STEP)))
            out.extend(witness.pulses())
        return [(p.frame_at, p.value["on"]) for p in out]

    one_by_one, in_groups, in_one = pulses_by(1), pulses_by(20), pulses_by(80)
    assert in_groups == one_by_one and in_one == one_by_one
    times = [t for t, _ in in_one]
    # A pulse each 1.0 s of frame time, and one at once on each frame where the wire fires while
    # the last pulse said off (frames 7, 31 and 60); a fire inside the hold adds no pulse.
    for fire in (7, 31, 60):
        assert at(fire * STEP) in times
    assert at(8 * STEP) not in times and at(32 * STEP) not in times
    cadence_gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:], strict=False)]
    assert all(gap > 0 for gap in cadence_gaps)
    assert any(on for _, on in one_by_one) and not all(on for _, on in one_by_one)


def test_run_emits_every_pulse_of_a_group_read_in_one_poll():
    feed = FrameFeed()
    for i in range(25):
        feed.push(Frame(b"", at(i * STEP)))
    out = []
    LightWitness(feed, Scripted({3}), now=lambda: at(0)).run(out.append, Ticks(stop_at=1))
    # frame 0, the fire at frame 3 (0.6 s), then 1.0 s apart from it
    assert [p.frame_at for p in out] == [at(0), at(0.6), at(1.6), at(2.6), at(3.6), at(4.6)]
    assert [p.value["on"] for p in out] == [False, True, True, True, False, False]


def burst_pulses(frame_times, fire_on, every=1.0):
    feed = FrameFeed()
    witness = LightWitness(feed, Scripted(fire_on), now=lambda: at(0))
    for t in frame_times:
        feed.push(Frame(b"", t))
    return [(p.frame_at, p.value["on"]) for p in witness.pulses()]


def test_a_fire_inside_a_group_with_close_stamps_is_reported_at_its_frame():
    """Today's live shape: 25 frames stamped 6.6 ms apart, a group each 5 s."""
    times = [at(5.0 * g + 0.0066 * i) for g in range(2) for i in range(25)]
    got = burst_pulses(times, fire_on={10})
    assert (times[10], True) in got  # the fire is reported at its own frame
    first_next = next(p for p in got if p[0] >= at(5.0))
    assert first_next == (times[25], False)  # 5 s later the hold (3 s) is over
    assert [on for _, on in got] == [False, True, False]


def test_a_fire_at_five_frames_a_second_gives_an_on_pulse_then_one_a_second_to_the_hold_end():
    times = [at(i * STEP) for i in range(40)]  # 8 s
    got = burst_pulses(times, fire_on={12})  # fires at 2.4 s, in the middle of a second
    assert got == [
        (at(0.0), False),
        (at(1.0), False),
        (at(2.0), False),
        (at(2.4), True),  # at the firing frame
        (at(3.4), True),  # 1.0 s later
        (at(4.4), True),  # 2.0 s later
        (at(5.4), False),  # 3.0 s: the hold is over
        (at(6.4), False),
        (at(7.4), False),
    ]
    assert sum(on for _, on in got) == 3  # three on pulses for one fire


def test_ten_fires_in_a_row_give_one_extra_pulse_not_ten():
    times = [at(i * STEP) for i in range(40)]
    got = burst_pulses(times, fire_on=set(range(11, 21)))  # fires from 2.2 s to 4.0 s
    in_burst = [t for t, _ in got if at(11 * STEP) <= t <= at(20 * STEP)]
    assert in_burst == [at(11 * STEP), at(16 * STEP)]  # the fire, then the cadence: not 10
    assert [(t, on) for t, on in got if t >= at(11 * STEP)] == [
        (at(i * STEP), i < 36) for i in (11, 16, 21, 26, 31, 36)
    ]  # the hold renews at each fire: on until 3.0 s after the last one (4.0 s)


# --- a blind wire (Tasks#1960) -----------------------------------------------------------------


class Moving:
    """A clock that a test moves by hand."""

    def __init__(self):
        self.now = at(0)

    def __call__(self):
        return self.now


def stalled(feed, since=0):
    feed.set_health(FeedHealth(STALLED, at(since), "no frame"))


def test_a_stalled_feed_gives_a_blind_pulse_with_the_time_of_the_last_frame():
    # Mutation: ``_feed_state`` returns None for a stalled feed: no blind pulse.
    clock, feed = Moving(), FrameFeed()
    witness = LightWitness(feed, Scripted([]), now=clock)
    push(feed, 0)
    push(feed, 3)
    assert witness.blind_pulse() is None  # a feed that is fine gives none
    witness.pulses()
    stalled(feed)
    clock.now = at(40)
    blind = witness.blind_pulse()
    assert (blind.witness, blind.kind) == ("light", "light.blind")
    assert blind.value == {"state": "stalled", "since": at(3 * STEP).isoformat()}
    assert blind.frame_at == at(40)  # the wall time, like a tick: it stays in the window


def test_a_blind_pulse_comes_at_once_then_each_ten_seconds_and_stops_when_the_feed_is_fine():
    # Mutation: the pace is ``pulse_every_s`` (1 s) again: the 1 s call gives a pulse.
    clock, feed = Moving(), FrameFeed()
    witness = LightWitness(feed, Scripted([]), now=clock)
    stalled(feed)
    assert witness.blind_pulse() is not None
    for later in (0.5, 1.0, 9.9):
        clock.now = at(later)
        assert witness.blind_pulse() is None
    clock.now = at(10.0)
    assert witness.blind_pulse() is not None
    feed.set_health(FeedHealth())  # the reader has frames again
    clock.now = at(25)
    assert witness.blind_pulse() is None


def test_a_change_from_stalled_to_ended_pulses_at_once():
    # Mutation: the state is not compared (only the time): the second call gives nothing.
    clock, feed = Moving(), FrameFeed()
    witness = LightWitness(feed, Scripted([]), now=clock)
    stalled(feed)
    assert witness.blind_pulse().value["state"] == "stalled"
    clock.now = at(1)
    feed.finish("gave up")
    assert witness.blind_pulse().value["state"] == "ended"


def test_the_worst_case_is_one_blind_pulse_each_ten_seconds_for_each_wire():
    clock, feed = Moving(), FrameFeed()
    witness = LightWitness(feed, Scripted([]), now=clock)
    stalled(feed)
    count = 0
    for tenth in range(0, 3600 * 10):  # an hour of polls, 0.1 s apart
        clock.now = at(tenth / 10)
        count += witness.blind_pulse() is not None
    assert count == 360


def test_a_wire_that_saw_no_frame_says_since_null():
    feed = FrameFeed()
    stalled(feed)
    blind = MotionWitness(feed, Scripted([]), now=lambda: at(0)).blind_pulse()
    assert blind.kind == "motion.blind" and blind.value["since"] is None


def test_a_feed_with_no_health_and_no_end_is_never_blind():
    # A replay feed has neither ``health`` nor ``ended``: the wires of a replay never go blind.
    class Bare:
        def latest(self, count, step_s, *, slack_s=0.0):
            return []

        def newest_age_s(self):
            return None

        def subscribe(self, callback):
            return lambda: None

    assert LightWitness(Bare(), Scripted([]), now=lambda: at(0)).blind_pulse() is None
