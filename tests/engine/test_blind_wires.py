"""A wire feed that stalls and comes back, through the real runner, trees and table (Tasks#1960).

The wire witnesses are the real ``LightWitness`` and ``MotionWitness`` over a real ``FrameFeed``;
only the detector (nothing fires) and the clock are made up. The runner's own sleeps move a
simulated clock, and each sleep pumps frames into the feed, so no real time passes.
"""

from __future__ import annotations

import pytest

from launch_liftoff.engine.feeds import STALLED, FeedHealth, FrameFeed
from launch_liftoff.engine.runner import WitnessContext, Witnesses
from launch_liftoff.engine.witness import Witness
from launch_liftoff.engine.witnesses.wires import LightWitness, MotionWitness
from launch_liftoff.models import LiftoffCall
from launch_liftoff.types import Frame
from tests.engine.test_runner import Harness, sec

pytestmark = pytest.mark.django_db

STEP = 0.2  # seconds between two frames: the feed of the wires runs at 5 a second


@pytest.fixture(autouse=True)
def live(liftoff_settings):
    return liftoff_settings


class Quiet:
    """A detector that never fires."""

    def update(self, jpeg):
        return False


class WireFeedHarness(Harness):
    """Real wire witnesses over one feed. From ``stall_at`` to ``back_at`` (offsets from the NET)
    the feed says ``stalled`` and no frame comes; ``back_at=None`` means for good. ``steps`` is
    the number of runner sleeps."""

    def __init__(self, start_s, *, stall_at, back_at, steps):
        super().__init__(start_s, stop_after=steps)
        self.feed = FrameFeed()
        self.stall_at, self.back_at = stall_at, back_at
        self._next_frame = 0
        self.pumps = []

    def stalled_at(self, offset):
        return offset >= self.stall_at and (self.back_at is None or offset < self.back_at)

    def witnesses(self, ctx: WitnessContext) -> Witnesses:
        found = super().witnesses(ctx)
        harness = self

        def make(kind):
            class Real(Pump, kind):
                pass

            def build():
                witness = Real(harness.feed, Quiet(), now=harness.clock)
                harness.pumps.append(witness)
                harness.instances.append(witness)
                return witness

            return build

        return Witnesses(
            {**found.factories, "light": make(LightWitness), "motion": make(MotionWitness)}
        )

    def sleep(self, seconds):
        offset = (self.now - sec(0)).total_seconds() + seconds
        if self.stalled_at(offset):
            self.feed.set_health(FeedHealth(STALLED, self.now, "no frame"))
        else:
            self.feed.set_health(FeedHealth())
            while self._next_frame * STEP <= offset:
                self.feed.push(Frame(b"", sec(self._next_frame * STEP - 200)))
                self._next_frame += 1
        super().sleep(seconds)

    def mode(self):
        return self.row().progress["extra"]["engine"]["mode"]


class Pump(Witness):
    """Makes a wire witness run on the loop thread: ``run`` keeps the emit, ``pump`` reads."""

    def run(self, emit, stop):  # noqa: D102
        import threading

        self._emit_to, self.stop_event = emit, stop
        self.ready = threading.Event()
        self.ready.set()
        stop.wait(5.0)

    def pump(self, now):
        ready = getattr(self, "ready", None)
        if ready is None or not ready.wait(1.0) or self.stop_event.is_set():
            return
        for pulse in self.pulses():
            self._emit_to(pulse)
        blind = self.blind_pulse()
        if blind is not None:
            self._emit_to(blind)


def test_a_wire_feed_that_comes_back_lets_the_deadline_run_again():
    # Stalled from 30 s before the NET to 100 s after it; the deadline (NET + 120 s) then closes
    # COUNTDOWN a few seconds after the first state pulse. Mutation: ``_note_recovery`` does not
    # clear the blind pulse state, or the tree never reads a state pulse as newer: still COUNTDOWN.
    harness = WireFeedHarness(-60, stall_at=-30, back_at=100, steps=200)

    harness.run()

    assert harness.mode() == "PRE_LAUNCH"


def test_a_wire_feed_that_never_comes_back_holds_countdown_open_past_the_deadline():
    # Stalled for good: 20 s after the plain deadline (NET + 120 s) COUNTDOWN is still open.
    # Mutation: no blind pulse is made (``blind_pulse`` returns None): PRE_LAUNCH at 121 s.
    harness = WireFeedHarness(-60, stall_at=-30, back_at=None, steps=200)

    harness.run()

    assert harness.mode() == "COUNTDOWN"


def test_a_wire_feed_that_never_comes_back_is_left_after_the_extra_time_with_a_note():
    # 10 s past the cap (NET + 120 + 300 s). Mutation: the cap is dropped (``_wire_exit`` never
    # returns ``blind``): still COUNTDOWN.
    harness = WireFeedHarness(-60, stall_at=-30, back_at=None, steps=490)

    harness.run()

    assert harness.mode() == "PRE_LAUNCH"
    assert [c["kind"] for c in harness.calls_seen()] == ["wires_blind_exit"]
    # the note has no ``LiftoffCall`` row: the progress list is its only record
    assert not LiftoffCall.objects.exists()


def calls_seen(self):
    return self.row().progress["extra"]["engine"]["calls"]


WireFeedHarness.calls_seen = calls_seen


def test_the_first_frame_after_a_recovery_gives_a_state_pulse_at_once():
    # The last state pulse is 0.2 s before the stall; without the reset the cadence (1 s of frame
    # time) holds the next pulse back. Mutation: ``_note_recovery`` leaves ``_pulsed_at`` alone.
    feed = FrameFeed()
    witness = LightWitness(feed, Quiet(), now=lambda: sec(0))
    for i in range(6):
        feed.push(Frame(b"", sec(i * 0.2)))
    assert witness.pulses()  # the pulses of the first second
    feed.set_health(FeedHealth(STALLED, sec(1), "no frame"))
    witness.pulses()
    assert witness.blind_pulse() is not None
    feed.set_health(FeedHealth())
    feed.push(Frame(b"", sec(1.2)))  # 0.2 s after the last pulse
    pulses = witness.pulses()
    assert [p.kind for p in pulses] == ["light"]
