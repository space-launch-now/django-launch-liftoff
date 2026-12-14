"""The light and motion wires read their own 5-frames-a-second feed (Tasks#1951).

The look witness keeps the feed at the look rate. The wires were tuned at 5 frames a second
(``wires.FPS``); a feed at 1 frame a second made both say "off" in the first live watch. Made-up
frames only: no process starts, no network, no recorded picture.
"""

import logging
import threading

import pytest

from launch_liftoff.engine.feeds import FrameFeed
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.runner import WIRE_FEED_FPS, WitnessContext, default_witnesses
from launch_liftoff.engine.spend import SpendMeter
from launch_liftoff.engine.witnesses import wires
from launch_liftoff.engine.witnesses.wires import LightWitness
from launch_liftoff.errors import StreamError
from launch_liftoff.sources.file import FileFrameSource
from launch_liftoff.testing import stub_frame
from launch_liftoff.types import Deps, Frame, StreamRef
from tests.engine.test_feeds import FakeProc, TickClock, ytdlp_stream
from tests.engine.test_wires import (
    STEP,
    jpeg,
    needs_wires,
    scene,
    with_patch,
)
from tests.helpers import NET, at

REF = StreamRef(kind="youtube", url="https://example.invalid/live")


class SpyStream:
    """A file stream that notes each ``open_feed`` rate, and can refuse one."""

    def __init__(self, inner, refuse=None):
        self._inner = inner
        self.rates = []
        self._refuse = refuse

    def open_feed(self, fps=1.0):
        self.rates.append(fps)
        if fps == self._refuse:
            raise StreamError("ffmpeg did not start")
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


def test_the_wire_rate_is_the_rate_the_wires_were_tuned_at():
    assert WIRE_FEED_FPS == wires.FPS == 5


def test_the_wires_get_their_own_feed_at_five_frames_and_the_look_keeps_its_own():
    spy = SpyStream(file_stream(quiet_frames(), lambda: NET))
    built = default_witnesses(context(spy))
    assert spy.rates == [1.0, WIRE_FEED_FPS]
    look_feed = built.feed
    light, motion = built.factories["light"](), built.factories["motion"]()
    wire_feed = spy._inner.open_feed(WIRE_FEED_FPS)
    assert light._feed is wire_feed and motion._feed is wire_feed
    assert wire_feed is not look_feed
    assert built.factories["look"]()._feed is look_feed  # the look is unchanged
    assert len(wire_feed.latest(1000, 0.0)) == 5 * len(look_feed.latest(1000, 0.0))


def test_a_wire_feed_that_will_not_open_leaves_the_looks_and_logs_once(caplog):
    spy = SpyStream(file_stream(quiet_frames(), lambda: NET), refuse=WIRE_FEED_FPS)
    with caplog.at_level(logging.WARNING):
        built = default_witnesses(context(spy))
    assert {"light", "motion"}.isdisjoint(built.factories)
    assert {"look", "look_slow", "clock", "text"} <= set(built.factories)
    assert built.feed is not None
    lines = [r for r in caplog.records if "wire feed" in r.getMessage()]
    assert len(lines) == 1
    assert "example.invalid" not in lines[0].getMessage()  # no address in the log line


def test_the_look_feed_failing_to_open_is_not_hidden():
    spy = SpyStream(file_stream(quiet_frames(), lambda: NET), refuse=1.0)
    with pytest.raises(StreamError):
        default_witnesses(context(spy))


def test_a_wire_feed_that_ends_early_logs_once_and_the_wires_send_nothing(caplog):
    feed = FrameFeed()
    witness = LightWitness(feed, now=lambda: at(0))
    out, stop = [], threading.Event()
    feed.finish()
    with caplog.at_level(logging.WARNING):
        thread = threading.Thread(target=witness.run, args=(out.append, stop), daemon=True)
        thread.start()
        thread.join(0.7)  # several polls of 0.2 s
        stop.set()
        thread.join(5.0)
    assert not thread.is_alive()
    assert out == []
    assert len([r for r in caplog.records if "wire feed" in r.getMessage()]) == 1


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
