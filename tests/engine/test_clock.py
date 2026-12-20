"""The clock witness (build unit U12).

Every reply is hand-written and every picture is made in code. No model call, no network, no
sleep: the witness reads the frame time, never the wall clock, and the tests pass a fake ``now``.
"""

import json
import threading

import pytest

from launch_liftoff.engine.feeds import FrameFeed
from launch_liftoff.engine.intake import Intake
from launch_liftoff.engine.modes import HOLD
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Sequencer, to_json
from launch_liftoff.engine.registry import WitnessRegistry
from launch_liftoff.engine.witness import WitnessGroup
from launch_liftoff.engine.witnesses.clock import (
    ERROR_KIND,
    MOVING,
    NAME,
    NO_CLOCK,
    STOPPED,
    ClockTracker,
    ClockWitness,
    clock_factory,
)
from launch_liftoff.errors import VisionError
from launch_liftoff.prompts import fast_frame_prompt
from launch_liftoff.testing import RecordedVision, stub_frame, tiles_reply
from launch_liftoff.timeutil import iso
from launch_liftoff.types import ClockReading, TileReading, VisionReply
from tests.engine.test_hold import feed_more, in_hold, speech
from tests.helpers import at

WAIT = 5.0


def reply(clock_text):
    """The JSON a fast model gives for one frame; ``clock_text`` is a string or None."""
    clock = ClockReading(0, clock_text) if clock_text else None
    return tiles_reply([TileReading(taken_at=at(0), state="pad", clock=clock)])


class Rig:
    """A feed, a scripted model and a witness. ``read`` pushes a frame and runs one step.

    ``still_s`` is 3 s here, so that a test of the states needs few reads. A test of the stop
    times passes the real 30 s.
    """

    def __init__(self, replies=(), **kwargs):
        kwargs.setdefault("still_s", 3.0)
        self.feed = FrameFeed()
        self.vision = RecordedVision(list(replies), tokens_in=0, tokens_out=0)
        self.arrived = at(1000)
        self.witness = ClockWitness(self.feed, self.vision, now=lambda: self.arrived, **kwargs)

    def queue(self, reply_or_error):
        self.vision._by_order.append(reply_or_error)  # the one place that knows the list

    def read(self, sec, text):
        """Push a frame at ``sec``, queue the reply for ``text``, run one step."""
        self.queue(reply(text))
        self.feed.push(stub_frame(at(sec)))
        return self.witness.step()


def states(pulses):
    return [p.kind for p in pulses if p is not None]


def read_clocks(rig, sec, *clocks):
    """Like ``Rig.read`` for a frame with several clocks, each a ``(text, kind)`` pair."""
    entries = [{"text": text, "kind": kind} for text, kind in clocks]
    rig.queue(json.dumps({"tiles": [{"tile": 1, "state": "pad", "clocks": entries}]}))
    rig.feed.push(stub_frame(at(sec)))
    return rig.witness.step()


# --- several clocks on one screen --------------------------------------------------------


def test_a_stopped_countdown_stays_stopped_beside_moving_clocks():
    rig = Rig()
    rig.read(0, "T-00:00:28")
    assert rig.read(4, "T-00:00:28").kind == STOPPED
    out = [
        read_clocks(
            rig,
            sec,
            (f"T-00:{sec:02d}:00", "planned_t0"),
            (f"+12:00:{sec:02d}", "wall"),
            ("T-00:00:28", "countdown"),
        )
        for sec in (6, 8, 10, 12, 14)
    ]
    assert out == [None] * 5


@pytest.mark.parametrize(
    "clocks",
    [
        [("+12:00:05", "wall")],
        [("T-00:10:00", "planned_t0")],
        [("T-00:00:28", "other"), ("+12:00:05", "wall")],
        [("T-00:00:28", "countdown"), ("T-00:10:00", "countdown")],
    ],
    ids=["wall only", "planned T-0 only", "none is a countdown", "two countdowns"],
)
def test_no_clear_countdown_gives_no_clock(clocks):
    rig = Rig()
    assert read_clocks(rig, 0, *clocks).kind == NO_CLOCK
    assert read_clocks(rig, 2, *clocks).kind == NO_CLOCK


# --- the states --------------------------------------------------------------------------


def test_a_clock_that_counts_down_gives_moving_each_read():
    rig = Rig()
    out = [rig.read(sec, f"T-00:00:{30 - sec:02d}") for sec in (0, 2, 4, 6, 8)]
    assert states(out) == [MOVING] * 5
    assert [p.frame_at for p in out] == [at(s) for s in (0, 2, 4, 6, 8)]
    assert all(p.witness == NAME == "clock" for p in out)


def test_the_same_text_for_three_seconds_gives_one_stopped_then_moving_when_it_runs_again():
    rig = Rig()
    out = [rig.read(sec, text) for sec, text in [(0, "T-00:00:28"), (2, "T-00:00:28")]]
    assert states(out) == [MOVING, MOVING]  # 2 s of the same text is not enough
    stopped = rig.read(4, "T-00:00:28")  # 4 s since the text first showed
    assert stopped.kind == STOPPED
    assert stopped.frame_at == at(4)
    # The text goes on standing: one stopped pulse, then nothing.
    assert rig.read(6, "T-00:00:28") is None
    assert rig.read(8, "T-00:00:28") is None
    # One new text is not yet a running clock; the second change is.
    assert rig.read(10, "T-00:00:27") is None
    assert rig.read(12, "T-00:00:25").kind == MOVING


def test_stopped_comes_at_exactly_three_seconds_not_before():
    rig = Rig()
    assert rig.read(0, "T-00:00:28").kind == MOVING
    assert rig.read(2.9, "T-00:00:28").kind == MOVING
    assert rig.read(3.0, "T-00:00:28").kind == STOPPED


def test_the_same_text_for_under_three_seconds_stays_moving():
    rig = Rig()
    out = [rig.read(0, "T-00:00:28"), rig.read(2, "T-00:00:28")]
    assert states(out) == [MOVING, MOVING]
    # A change before 3 s starts the count again.
    assert rig.read(3.5, "T-00:00:27").kind == MOVING
    assert rig.read(5.5, "T-00:00:27").kind == MOVING
    assert rig.read(6.5, "T-00:00:27").kind == STOPPED


def test_no_clock_text_gives_no_clock_each_read():
    rig = Rig()
    out = [rig.read(sec, None) for sec in (0, 2, 4, 6)]
    assert states(out) == [NO_CLOCK] * 4  # never "stopped", however long it lasts


def test_text_that_is_not_a_clock_gives_no_clock():
    rig = Rig()
    assert rig.read(0, "LAUNCH SOON").kind == NO_CLOCK


def test_the_same_text_after_a_short_gap_goes_on_counting_the_still_time():
    rig = Rig()
    assert rig.read(0, "T-00:00:28").kind == MOVING
    assert rig.read(1, None).kind == NO_CLOCK
    assert rig.read(2, "T-00:00:28").kind == MOVING
    assert rig.read(3, "T-00:00:28").kind == STOPPED


def test_a_gap_within_gap_s_counts_to_the_still_time():
    rig = Rig()
    assert rig.read(0, "T-00:00:28").kind == MOVING
    assert rig.read(2, None).kind == NO_CLOCK
    assert rig.read(4, "T-00:00:28").kind == STOPPED


def test_a_stopped_clock_with_the_same_text_after_a_gap_says_nothing():
    # No "moving" (the hold tree reads it as a resume) and no second "stopped" (a newer hold).
    rig = Rig()
    rig.read(0, "T-00:00:28")
    assert rig.read(4, "T-00:00:28").kind == STOPPED
    assert rig.read(6, None).kind == NO_CLOCK
    assert rig.read(8, None).kind == NO_CLOCK
    assert rig.read(10, "T-00:00:28") is None
    assert rig.read(20, "T-00:00:28") is None


def test_a_new_text_after_a_gap_is_a_restart():
    rig = Rig()
    rig.read(0, "T-00:00:28")
    assert rig.read(4, "T-00:00:28").kind == STOPPED
    rig.read(6, None)
    assert rig.read(8, "T-00:00:27") is None
    rig.read(10, None)
    moved = rig.read(12, "T-00:00:23")
    assert (moved.kind, moved.value) == (MOVING, {"restarted_at": iso(at(8))})


def test_a_countdown_that_is_set_back_and_stands_is_no_restart():
    # A recycle: a new text that stands still. "moving" here would end the hold, and the next
    # "stopped" would send a second hold notice for the same hold.
    rig = Rig()
    rig.read(0, "T-00:00:28")
    assert rig.read(4, "T-00:00:28").kind == STOPPED
    assert [rig.read(sec, "T-00:15:00") for sec in (6, 8, 10, 12, 20)] == [None] * 5
    # It starts later: the restart is the first change from the text that stood.
    assert rig.read(22, "T-00:14:58") is None
    moved = rig.read(24, "T-00:14:56")
    assert (moved.kind, moved.value) == (MOVING, {"restarted_at": iso(at(22))})


def test_one_wrong_read_of_a_stopped_countdown_is_no_restart():
    rig = Rig()
    rig.read(0, "T-00:00:28")
    assert rig.read(4, "T-00:00:28").kind == STOPPED
    assert rig.read(6, "T-00:00:23") is None
    assert rig.read(8, "T-00:00:28") is None
    # The wrong read is forgotten: a later new text is again a first change.
    assert rig.read(10, "T-00:00:27") is None
    assert rig.read(12, "T-00:00:28") is None


def test_the_clock_counting_up_after_liftoff_is_moving():
    rig = Rig()
    assert states([rig.read(0, "T+00:00:01"), rig.read(2, "T+00:00:03")]) == [MOVING, MOVING]


def test_moving_after_a_stop_gives_the_time_of_the_restart_on_each_later_read():
    # Tasks#1862: the HOLD tree must know when the count started again, and the decider keeps a
    # "moving" pulse for 30 s only.
    rig = Rig()
    assert rig.read(0, "T-00:00:28").value == {}
    assert rig.read(4, "T-00:00:28").kind == STOPPED
    restart = {"restarted_at": iso(at(6))}
    assert rig.read(6, "T-00:00:27") is None
    assert rig.read(8, "T-00:00:25").value == restart
    assert rig.read(10, None).value == {}  # no clock: nothing to say about it
    assert rig.read(12, "T-00:00:21").value == restart


# --- no clock value in any pulse ---------------------------------------------------------


def test_no_pulse_holds_a_clock_value():
    rig = Rig(replies=())
    texts = ["T-00:00:28", "T-00:00:28", "T-00:00:28", "T-00:00:27", "T-00:00:25", None, "bad"]
    out = [rig.read(2 * i, text) for i, text in enumerate(texts)]
    pulses = [p for p in out if p is not None]
    assert STOPPED in states(pulses) and NO_CLOCK in states(pulses)
    sequencer = Sequencer()
    for p in pulses:
        assert set(p.value) <= {"restarted_at"}  # a time, never a clock value
        line = to_json(sequencer.stamp(p))
        assert "T-00" not in line and "T+00" not in line


# --- how it reads ------------------------------------------------------------------------


def test_it_asks_the_fast_tier_with_the_fast_frame_prompt():
    rig = Rig()
    rig.read(0, "T-00:00:28")
    (call,) = rig.vision.calls
    assert call["tier"] == "fast"
    assert call["prompt"] == fast_frame_prompt()


def test_arrived_at_comes_from_the_injected_clock():
    rig = Rig()
    p = rig.read(0, "T-00:00:28")
    assert p.arrived_at == at(1000)
    assert p.frame_at == at(0)


def test_no_frame_gives_no_pulse_and_no_model_call():
    rig = Rig()
    assert rig.witness.step() is None
    assert rig.vision.calls == []


def test_the_same_frame_is_not_read_twice():
    # A stalled feed must not look like a stopped clock.
    rig = Rig()
    assert rig.read(0, "T-00:00:28").kind == MOVING
    assert rig.witness.step() is None
    assert len(rig.vision.calls) == 1


def test_it_reads_the_newest_frame():
    rig = Rig()
    rig.feed.push(stub_frame(at(0)))
    rig.feed.push(stub_frame(at(1)))
    rig.queue(reply("T-00:00:28"))
    p = rig.witness.step()
    assert p.frame_at == at(1)


# --- errors ------------------------------------------------------------------------------


def test_a_model_error_gives_a_clock_error_pulse_and_keeps_the_state():
    rig = Rig()
    rig.read(0, "T-00:00:28")
    rig.queue(VisionError("api down"))
    rig.feed.push(stub_frame(at(2)))
    p = rig.witness.step()
    assert p.kind == ERROR_KIND == "clock_error"
    assert p.value == {"error": "VisionError"}
    assert rig.read(4, "T-00:00:28").kind == STOPPED  # the run of the same text goes on


def test_a_reply_that_is_not_json_gives_a_clock_error_pulse():
    rig = Rig()
    rig.queue("I cannot see a clock")
    rig.feed.push(stub_frame(at(0)))
    p = rig.witness.step()
    assert p.kind == ERROR_KIND
    assert p.value == {"error": "VisionError"}


def test_a_bug_in_the_witness_is_not_swallowed():
    rig = Rig(on_reply=lambda reply: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        rig.read(0, "T-00:00:28")


# --- cost --------------------------------------------------------------------------------


def test_the_cost_of_each_read_reaches_the_spend_callback():
    seen = []
    vision = RecordedVision([("{}", 10, 2), (reply("T-00:00:28"), 1200, 60)])
    feed = FrameFeed()
    witness = ClockWitness(feed, vision, on_reply=seen.append, now=lambda: at(0))
    feed.push(stub_frame(at(0)))
    assert witness.step().kind == ERROR_KIND  # a reply that did not parse still cost money
    feed.push(stub_frame(at(2)))
    assert witness.step().kind == MOVING
    assert [(r.tokens_in, r.tokens_out) for r in seen] == [(10, 2), (1200, 60)]
    assert all(isinstance(r, VisionReply) for r in seen)


def test_a_failed_call_costs_nothing_and_does_not_reach_the_callback():
    seen = []
    vision = RecordedVision([VisionError("down")])
    feed = FrameFeed()
    witness = ClockWitness(feed, vision, on_reply=seen.append, now=lambda: at(0))
    feed.push(stub_frame(at(0)))
    assert witness.step().kind == ERROR_KIND
    assert seen == []


# --- false stops (Tasks#2152) ------------------------------------------------------------


def test_the_same_text_after_a_long_gap_starts_the_still_time_again():
    # A camera counter read once, 36 s of no clock, read once more: that clock did not stand.
    rig = Rig(still_s=30.0)
    assert rig.read(0, "T-00:00:28").kind == MOVING
    assert states([rig.read(sec, None) for sec in (2, 12, 22, 34)]) == [NO_CLOCK] * 4
    assert rig.read(36, "T-00:00:28").kind == MOVING
    # The count starts from 36: the reads are 8 s apart, inside the gap.
    assert [rig.read(sec, "T-00:00:28") for sec in (44, 52, 60, 65.9)] == [None] * 4
    assert rig.read(66, "T-00:00:28").kind == STOPPED


@pytest.mark.parametrize(("second_read", "state"), [(10.0, STOPPED), (10.1, MOVING)])
def test_a_gap_of_gap_s_still_counts_and_a_longer_one_does_not(second_read, state):
    tracker = ClockTracker(still_s=10.0, gap_s=10.0)
    assert tracker.observe("T-00:00:10", at(0)) == MOVING
    assert tracker.observe("T-00:00:10", at(second_read)) == state


def test_the_still_time_after_a_restart_counts_from_the_restart():
    rig = Rig(still_s=30.0)
    rig.read(0, "T-00:00:28")
    assert [rig.read(sec, "T-00:00:28") for sec in (8, 16, 24)] == [None] * 3
    assert rig.read(30, "T-00:00:28").kind == STOPPED
    assert rig.read(50, "T-00:00:27") is None
    assert rig.read(52, "T-00:00:25").kind == MOVING
    assert [rig.read(sec, "T-00:00:25") for sec in (60, 68, 76)] == [None] * 3
    assert rig.read(82, "T-00:00:25").kind == STOPPED


def test_a_frozen_overlay_that_then_jumps_down_gives_no_stop():
    # The webcast overlay stood for 25 s while the count went on, then showed the right time.
    rig = Rig(still_s=EngineParams.clock_still_s)  # the default is the fix
    out = [rig.read(0, "T-00:02:00"), rig.read(2, "T-00:01:58")]
    out += [rig.read(sec, "T-00:01:56") for sec in (*range(4, 29, 2), 29)]
    out.append(rig.read(31, "T-00:01:30"))
    assert STOPPED not in states(out)
    assert out[-1].kind == MOVING


def test_a_standing_clock_says_moving_then_nothing_then_one_stopped():
    rig = Rig(still_s=30.0)
    assert [rig.read(sec, "T-00:00:28").kind for sec in (0, 2, 2.9)] == [MOVING] * 3
    assert [rig.read(sec, "T-00:00:28") for sec in (3.0, 4, 12, 20, 28, 29.9)] == [None] * 6
    assert rig.read(30, "T-00:00:28").kind == STOPPED
    assert rig.read(32, "T-00:00:28") is None


def test_no_moving_pulse_comes_from_a_clock_that_stands_longer_than_moving_s():
    # The HOLD tree ends a hold after a run of "moving" pulses (``hold_clock_run_s``).
    rig = Rig(still_s=30.0)
    pulses = [rig.read(sec, "T-00:00:28") for sec in range(0, 61, 2)]
    assert [(p.kind, p.frame_at) for p in pulses if p is not None] == [
        (MOVING, at(0)),
        (MOVING, at(2)),
        (STOPPED, at(30)),
    ]


def test_a_stopped_clock_under_a_spoken_hold_does_not_resume_it():
    rig = Rig(still_s=30.0)
    decider = in_hold(speech(10, hold=True))
    pulses = []
    for sec in range(10, 71, 2):
        rig.arrived = at(sec)
        pulses.append(rig.read(sec, "T-00:00:28"))
    assert feed_more(decider, *[p for p in pulses if p is not None]) == []
    assert decider.mode == HOLD
    assert states(pulses) == [MOVING, MOVING, STOPPED]


# --- the tracker, alone ------------------------------------------------------------------


def test_the_tracker_returns_the_state_for_each_read():
    tracker = ClockTracker(still_s=3.0)
    assert tracker.observe("T-00:00:10", at(0)) == MOVING
    assert tracker.observe("T-00:00:10", at(3)) == STOPPED
    assert tracker.observe("T-00:00:10", at(4)) is None
    assert tracker.observe(None, at(5)) == NO_CLOCK
    assert tracker.observe("T-00:00:10", at(6)) is None
    assert tracker.observe("T-00:00:09", at(7)) is None
    assert tracker.observe("T-00:00:07", at(9)) == MOVING
    assert tracker.restarted_at == at(7)


@pytest.mark.parametrize("name", ["still_s", "moving_s", "gap_s"])
def test_the_tracker_refuses_a_zero_time(name):
    with pytest.raises(ValueError, match=name):
        ClockTracker(**{"still_s": 3.0, name: 0})


# --- the thread --------------------------------------------------------------------------


def test_the_params_set_the_read_period_and_the_clock_times():
    params = EngineParams(
        clock_read_every_s=7.0, clock_still_s=50.0, clock_moving_s=5.0, clock_gap_s=40.0
    )
    feed = FrameFeed()
    vision = RecordedVision([reply("T-00:00:28")] * 4)
    witness = clock_factory(feed, vision, params)()
    assert (witness.every_s, witness.still_s) == (7.0, 50.0)
    assert (witness.moving_s, witness.gap_s) == (5.0, 40.0)
    out = []
    for sec in (0, 4, 34, 50):
        feed.push(stub_frame(at(sec)))
        out.append(witness.step())
    # 4 s is under moving_s, the gap of 30 s is under gap_s, and 50 s is still_s.
    assert [p and p.kind for p in out] == [MOVING, MOVING, None, STOPPED]


def test_the_default_clock_times():
    witness = ClockWitness(FrameFeed(), RecordedVision([]))
    assert (witness.every_s, witness.still_s) == (2.0, 30.0)
    assert (witness.moving_s, witness.gap_s) == (3.0, 10.0)


def test_a_slow_read_period_widens_the_gap_so_a_clock_can_still_stop():
    # reads 15 s apart are further apart than clock_gap_s (10 s)
    rig = Rig(every_s=15.0, still_s=30.0)
    out = [rig.read(sec, "T-00:00:28") for sec in (0, 15, 30)]
    assert states(out) == [MOVING, STOPPED]


def test_the_witness_runs_in_a_group_and_stops_at_once():
    feed = FrameFeed()
    feed.push(stub_frame(at(0)))
    vision = RecordedVision([reply("T-00:00:28")])
    registry = WitnessRegistry()
    registry.register(NAME, clock_factory(feed, vision, EngineParams(clock_read_every_s=60.0)))
    intake = Intake()
    group = WitnessGroup(intake, registry)
    assert group.start(NAME) == [NAME]
    event = intake.get(timeout=WAIT)
    assert event is not None and event.pulse.kind == MOVING
    # It now waits 60 s for the next read; the stop must not wait for that.
    assert group.stop_all() == []
    assert group.running() == ()


def test_run_waits_with_the_stop_event_and_never_sleeps(monkeypatch):
    import time

    def no_sleep(_seconds):
        raise AssertionError("the witness must wait with stop.wait, not time.sleep")

    monkeypatch.setattr(time, "sleep", no_sleep)
    feed = FrameFeed()
    feed.push(stub_frame(at(0)))
    witness = ClockWitness(feed, RecordedVision([reply("T-00:00:28")]), every_s=60.0)
    out, stop = [], threading.Event()
    thread = threading.Thread(target=witness.run, args=(out.append, stop), daemon=True)
    thread.start()
    deadline = WAIT
    while not out and deadline > 0:
        stop.wait(0.01)
        deadline -= 0.01
    stop.set()
    thread.join(WAIT)
    assert not thread.is_alive()
    assert [p.kind for p in out] == [MOVING]


def test_run_emits_nothing_when_the_stop_comes_during_a_read():
    """A read that ends after ``stop`` is set (a slow model call) gives no pulse: the group then
    has no late ``emit`` to log as "still alive after the stop"."""
    feed = FrameFeed()
    feed.push(stub_frame(at(0)))
    stop = threading.Event()

    class StoppingVision(RecordedVision):
        def ask(self, *args, **kwargs):
            stop.set()  # the stop arrives while the call runs
            return super().ask(*args, **kwargs)

    witness = ClockWitness(feed, StoppingVision([reply("T-00:00:28")]), every_s=60.0)
    out = []
    witness.run(out.append, stop)
    assert out == []
