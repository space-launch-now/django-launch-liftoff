"""The slow look in HOLD (build plan U23; design P24, D36, P34, P6, P4; guess G20).

The rate is tested on the real ``LookWitness`` with a fake backend (no model call, no network;
the pictures are solid colours made in code). The exit is tested through a real ``Decider``, the
real table and the real trees of ``PRE_LAUNCH``, ``COUNTDOWN`` (with the hold exit in front) and
``HOLD``.
"""

from __future__ import annotations

import threading
from datetime import timedelta
from decimal import Decimal

import pytest

from launch_liftoff.engine.actions import Call, EnterMode
from launch_liftoff.engine.decider import Decider, ModeState
from launch_liftoff.engine.modes import (
    COUNTDOWN,
    DEFAULT_ROWS,
    HOLD,
    LIFTOFF_CONFIRMED,
    PRE_LAUNCH,
)
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Sequencer
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from launch_liftoff.engine.trees import countdown, hold, prelaunch
from launch_liftoff.engine.trees.signals import hold_exit
from launch_liftoff.engine.witnesses.look import SLOW_KEY, LookWitness
from launch_liftoff.testing import stub_jpeg
from launch_liftoff.types import Frame, VisionReply
from tests.engine.builders import BASE, pulse
from tests.engine.test_look import Running
from tests.helpers import at

# -- the rate of the look witness -------------------------------------------------------------

YES = '{"climbing": true, "confidence": 0.9, "why": "rising"}'


class Counting:
    """A backend that counts its calls and always answers yes. It never reads the picture."""

    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def ask(self, image, prompt, tier, max_tokens=None, thinking=None):
        with self._lock:
            self.calls += 1
        return VisionReply(YES, 1000, 100, "claude-sonnet-5-5")


def frames(count, step_s=1.0):
    jpeg = stub_jpeg(colour=(30, 60, 90), size=(64, 36))
    return [Frame(jpeg=jpeg, taken_at=BASE + timedelta(seconds=step_s * i)) for i in range(count)]


class SlowRunning(Running):
    """The harness of the look tests, with a witness built by ``build(feed, backend, meter)``."""

    def __init__(self, backend, build):
        super().__init__(backend)
        self.witness = build(self.feed, backend, self.meter)
        self.thread = threading.Thread(
            target=self.witness.run, args=(self.intake.put, self.stop), daemon=True
        )


def pulse_times(run, count):
    return sorted((e.pulse.frame_at - BASE).total_seconds() for e in run.events(count))


def test_the_new_number_defaults_to_10_seconds():
    assert EngineParams().hold_look_every_s == 10.0  # D36


@pytest.mark.parametrize("bad", [0, -1, None, "10", True, float("nan")])
def test_a_bad_hold_look_rate_is_refused(bad):
    with pytest.raises(ValueError, match="hold_look_every_s"):
        EngineParams(hold_look_every_s=bad)


def slow_witness(params=None):
    return lambda feed, backend, meter: LookWitness(feed, backend, meter, params, slow=True)


def test_the_hold_look_runs_10_seconds_apart_never_each_second():
    backend = Counting()
    with SlowRunning(backend, slow_witness()) as run:
        run.push(*frames(35))
        assert pulse_times(run, 4) == [0.0, 10.0, 20.0, 30.0]
    assert backend.calls == 4


def test_the_hold_look_follows_the_number_of_the_params():
    backend = Counting()
    params = EngineParams(hold_look_every_s=5.0)
    with SlowRunning(backend, slow_witness(params)) as run:
        run.push(*frames(16))
        assert pulse_times(run, 4) == [0.0, 5.0, 10.0, 15.0]


def test_the_default_witness_still_looks_each_second_and_does_not_mark_its_pulses():
    backend = Counting()
    with SlowRunning(backend, lambda f, b, m: LookWitness(f, b, m)) as run:
        run.push(*frames(4))
        events = run.events(4)
    assert sorted((e.pulse.frame_at - BASE).total_seconds() for e in events) == [0, 1, 2, 3]
    assert all("slow" not in e.pulse.value for e in events)


def test_the_slow_witness_marks_each_look_pulse_slow():
    backend = Counting()
    with SlowRunning(backend, slow_witness()) as run:
        run.push(*frames(11))
        events = run.events(2)
    assert all(e.pulse.value["slow"] is True and e.pulse.value["yes"] is True for e in events)
    assert all(e.pulse.witness == "look" and e.pulse.kind == "look" for e in events)


def test_the_slow_key_names_agree_between_the_witness_and_the_tree():
    assert SLOW_KEY == hold.LOOK_SLOW_KEY == "slow"


def test_the_cost_of_each_slow_look_reaches_the_spend_meter():
    backend = Counting()
    with SlowRunning(backend, slow_witness()) as run:
        run.push(*frames(35))
        pulse_times(run, 4)
        # 1000 tokens in at 2.00 and 100 out at 10.00 per million = $0.003 a look.
        assert run.meter.cost == Decimal("0.012") == 4 * Decimal("0.003")


# -- the exit of HOLD -------------------------------------------------------------------------

PARAMS = EngineParams()


def hold_rule(window, mode, params):
    return hold_exit(window, mode)


def make_decider(start=PRE_LAUNCH):
    """The real table and the real trees; the hold exit stands in front of PRE_LAUNCH and
    COUNTDOWN, as the runner will wire it."""
    trees = TreeRegistry()
    trees.register("pre_launch", prelaunch.compose(hold_rule, prelaunch.time_rule))
    trees.register("countdown", prelaunch.compose(hold_rule, countdown.countdown_tree))
    hold.register(trees)
    keep = (*prelaunch.KEEP_LATEST, *countdown.KEEP_LATEST_KINDS, *hold.KEEP_LATEST)
    table = ModeTable(DEFAULT_ROWS, trees, start=start)
    return Decider(table, trees, PARAMS, keep_latest=keep)


def feed(decider, *pulses, first_seq=1):
    sequencer = Sequencer()
    for _ in range(first_seq - 1):
        sequencer.next()
    actions = []
    for item in pulses:
        actions.extend(decider.feed(sequencer.stamp(item)))
    return actions


def baseline():
    value = {"status": "Go for Launch", "net": BASE.isoformat(), "open": True}
    return pulse("record", "record.baseline", value, at(-300))


def tick(sec):
    return pulse("tick", "tick", {"second": int(sec)}, at(sec))


def stopped(sec):
    return pulse("clock", "stopped", {}, at(sec))


def look(sec, yes):
    """A look of COUNTDOWN (each second)."""
    return pulse("look", "look", {"yes": yes, "confidence": 0.9, "why": ""}, at(sec))


def slow(sec, yes):
    """A look of the slow witness of HOLD."""
    value = {"yes": yes, "confidence": 0.9, "why": "", "slow": True}
    return pulse("look", "look", value, at(sec))


def in_hold(decider=None):
    """A decider that went PRE_LAUNCH -> COUNTDOWN (tick at -25) -> HOLD (clock stopped at -20,
    and then off the screen: a slow yes counts only when the clock does not stand)."""
    decider = decider or make_decider()
    actions = feed(decider, baseline(), tick(-25), stopped(-20))
    assert decider.mode == HOLD
    assert actions == [EnterMode(COUNTDOWN), Call("hold", at(-20), ("clock",)), EnterMode(HOLD)]
    assert feed(decider, pulse("clock", "no_clock", {}, at(-19.5)), first_seq=50) == []
    return decider


def liftoff_calls(decider):
    return [c for c in decider.calls if c.kind == countdown.CALL_LIFTOFF]


def test_a_yes_look_in_hold_gives_countdown_and_no_call():
    decider = in_hold()
    assert feed(decider, slow(-10, True), first_seq=100) == [EnterMode(COUNTDOWN)]
    assert decider.mode == COUNTDOWN
    assert liftoff_calls(decider) == []
    assert [c.kind for c in decider.calls] == ["hold"]


def test_a_no_look_in_hold_changes_nothing():
    decider = in_hold()
    assert feed(decider, slow(-10, False), slow(0, False), first_seq=100) == []
    assert decider.mode == HOLD


def test_an_unreadable_look_changes_nothing():
    decider = in_hold()
    assert feed(decider, slow(-10, None), first_seq=100) == []
    assert decider.mode == HOLD


def test_the_yes_look_exit_is_the_tree_and_no_call_comes_from_hold():
    window = tuple(feed_events(slow(5, True)))
    assert hold.hold_tree(window, ModeState(HOLD, at(0)), PARAMS) == [EnterMode(COUNTDOWN)]


def feed_events(*pulses):
    sequencer = Sequencer()
    return [sequencer.stamp(p) for p in pulses]


def test_a_yes_look_older_than_the_entry_into_hold_does_not_end_the_hold():
    window = tuple(feed_events(slow(5, True)))
    assert hold.hold_tree(window, ModeState(HOLD, at(10)), PARAMS) == []


def test_a_yes_look_at_the_frame_of_the_entry_does_not_end_the_hold():
    window = tuple(feed_events(slow(10, True)))
    assert hold.hold_tree(window, ModeState(HOLD, at(10)), PARAMS) == []


def test_a_late_yes_look_from_before_the_hold_arrives_after_the_hold_began():
    # COUNTDOWN at -25, the clock stops at -20: HOLD. A slow look stamped -27 (a reply 7 s late)
    # comes after the entry. It is older than the entry, so it does not end the hold.
    decider = in_hold()
    assert feed(decider, slow(-27, True), first_seq=100) == []
    assert decider.mode == HOLD
    assert feed(decider, slow(-19, True), first_seq=200) == [EnterMode(COUNTDOWN)]


def test_a_fast_yes_look_in_hold_does_not_end_the_hold():
    # Only the slow witness runs in HOLD; a look without its mark is not an exit.
    decider = in_hold()
    assert feed(decider, look(-10, True), first_seq=100) == []
    assert decider.mode == HOLD


def test_the_exits_of_hold_still_win_when_they_come_first():
    decider = in_hold()
    # Tasks#1862: the first called-off read is a notice; a second sentence is the scrub, and it
    # comes before the slow yes, so it wins.
    first = pulse("speech", "read", {"called_off": True, "quote": "words"}, at(-12))
    second = pulse("speech", "read", {"called_off": True, "quote": "words"}, at(-8))
    actions = feed(decider, first, second, slow(-5, True), first_seq=100)
    assert [a.kind for a in actions if hasattr(a, "kind")] == ["scrub_pending", "scrub"]
    assert [type(a).__name__ for a in actions] == ["Call", "Call", "EnterMode"]
    assert decider.mode == "SCRUBBED"


def test_a_clock_moving_exit_and_a_slow_look_in_one_second_give_one_move():
    decider = in_hold()
    moving = pulse("clock", "moving", {}, at(-10))
    assert feed(decider, moving, slow(-10 + 0.5, True), first_seq=100) == [EnterMode(COUNTDOWN)]
    assert decider.mode == COUNTDOWN


# -- the loop risk: HOLD -> COUNTDOWN -> HOLD ---------------------------------------------------


def test_a_hold_then_a_slow_yes_then_fast_yes_looks_give_one_liftoff_call_and_no_error():
    decider = in_hold()
    # The old `stopped` clock of -20 is still in the window; COUNTDOWN must not read it again.
    # The COUNTDOWN tree (U15, unchanged) pairs yes looks at most 1.5 look steps apart, so the
    # slow yes pairs with the first fast yes after it: the call comes at -9, not -8.
    assert feed(decider, slow(-10, True), first_seq=100) == [EnterMode(COUNTDOWN)]
    assert stopped(-20).frame_at in {e.pulse.frame_at for e in decider.window}
    first = feed(decider, look(-9, True), first_seq=200)
    second = feed(decider, look(-8, True), first_seq=300)
    calls = [a for a in first + second if isinstance(a, Call)]
    assert len(calls) == 1 and calls[0].kind == countdown.CALL_LIFTOFF
    assert decider.mode == LIFTOFF_CONFIRMED
    assert len(liftoff_calls(decider)) == 1
    assert [c.kind for c in decider.calls] == ["hold", "liftoff"]


def test_a_slow_yes_then_a_no_gives_no_call():
    decider = in_hold()
    feed(decider, slow(-10, True), first_seq=100)
    assert feed(decider, look(-9, False), look(-8, False), first_seq=200) == []
    assert decider.mode == COUNTDOWN
    assert liftoff_calls(decider) == []


def test_a_slow_yes_with_no_more_yes_leaves_countdown_by_its_own_rule_with_no_error():
    # A long hold: the slow yes comes 130 s after the NET. COUNTDOWN counts its 2 minutes from
    # the entry (D17, P16), so the exit comes at +250 s: back to PRE_LAUNCH, no loop, no error.
    decider = in_hold()
    feed(decider, tick(130), slow(130, True), first_seq=100)
    assert decider.mode == COUNTDOWN
    assert feed(decider, tick(200), first_seq=200) == []
    assert decider.mode == COUNTDOWN
    assert feed(decider, tick(251), first_seq=300) == [EnterMode(PRE_LAUNCH)]
    assert decider.mode == PRE_LAUNCH
    assert [c.kind for c in decider.calls] == ["hold"]


def test_the_old_hold_signal_does_not_send_countdown_back_to_hold_on_later_events():
    decider = in_hold()
    feed(decider, slow(-10, True), first_seq=100)
    for i, sec in enumerate((-9.5, -9, -8.5)):
        assert feed(decider, look(sec, False), first_seq=200 + i) == []
    assert decider.mode == COUNTDOWN
    assert [c.kind for c in decider.calls] == ["hold"]


def test_a_new_hold_signal_after_the_slow_yes_holds_again_with_a_second_hold_call():
    decider = in_hold()
    feed(decider, slow(-10, True), first_seq=100)
    actions = feed(decider, stopped(15), first_seq=200)  # the count ran for 25 s
    assert [type(a).__name__ for a in actions] == ["Call", "EnterMode"]
    assert decider.mode == HOLD
    assert [c.kind for c in decider.calls] == ["hold", "hold"]
