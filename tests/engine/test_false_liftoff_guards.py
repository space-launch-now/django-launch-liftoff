"""Two weak yes looks must not make a liftoff call (Tasks#2176).

The guards of the ``COUNTDOWN`` tree: a look with fewer than ``look_frames`` frames does not
count, and before the NET two yes looks need a wire that is on or a third yes. The shape of the
first test is the false call of a live watch: two no looks at 0.60 (the first with one frame), two
yes looks at 0.55 and 0.60, both wires off, the second yes 28 s before the NET. It holds no
name, no picture and no reply of a real launch.
"""

from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.engine.trees.signals import LOOK_FRAMES_KEY
from tests.engine.builders import pulse
from tests.engine.test_countdown import (
    baseline,
    feed_all,
    liftoff_calls,
    make_decider,
    notes,
    tick,
)
from tests.helpers import at

FULL = EngineParams().look_frames


def seen(sec, yes, confidence, frames=FULL) -> Pulse:
    value = {"yes": yes, "confidence": confidence, "why": "", LOOK_FRAMES_KEY: frames}
    return pulse("look", "look", value, at(sec))


def wire(name, on, sec=-40) -> Pulse:
    return pulse(name, name, {"on": on}, at(sec))


def run(*pulses):
    decider = make_decider()
    feed_all(decider, [baseline(), *pulses])
    return decider


def test_two_weak_yes_looks_28_s_before_the_net_with_both_wires_off_give_no_call():
    decider = run(
        wire("light", False),
        wire("motion", False),
        tick(-31),
        seen(-31, False, 0.60, frames=1),
        seen(-30, False, 0.60, frames=2),
        seen(-29, True, 0.55, frames=3),
        seen(-28, True, 0.60, frames=4),
    )
    assert liftoff_calls(decider) == []
    assert notes(decider) == []


def test_two_yes_looks_before_the_net_with_full_frames_and_no_wire_give_no_call():
    decider = run(seen(-29, True, 0.55), seen(-28, True, 0.60))
    assert liftoff_calls(decider) == []


def test_a_third_yes_before_the_net_gives_the_call_at_the_third_frame_time():
    decider = run(seen(-29, True, 0.9), seen(-28, True, 0.9), seen(-27, True, 0.9))
    (call,) = liftoff_calls(decider)
    assert call.at == at(-27)


def test_a_no_between_the_yes_looks_restarts_the_count_of_the_third_yes():
    decider = run(
        seen(-30, True, 0.9),
        seen(-29, True, 0.9),
        seen(-28, False, 0.9),
        seen(-27, True, 0.9),
        seen(-26, True, 0.9),
    )
    assert liftoff_calls(decider) == []


def test_a_wire_that_is_on_lets_two_yes_looks_call_before_the_net():
    decider = run(wire("light", True), seen(-29, True, 0.8), seen(-28, True, 0.8))
    (call,) = liftoff_calls(decider)
    assert call.at == at(-28)


def test_the_motion_wire_counts_like_the_light_wire():
    decider = run(wire("motion", True), seen(-29, True, 0.8), seen(-28, True, 0.8))
    assert [c.at for c in liftoff_calls(decider)] == [at(-28)]


def test_a_wire_that_went_off_again_does_not_let_two_yes_looks_call_before_the_net():
    decider = run(
        wire("light", True, -40),
        wire("light", False, -35),
        seen(-29, True, 0.8),
        seen(-28, True, 0.8),
    )
    assert liftoff_calls(decider) == []


def test_from_the_net_on_two_yes_looks_call_with_no_wire():
    decider = run(seen(0, True, 0.55), seen(1, True, 0.60))
    (call,) = liftoff_calls(decider)
    assert call.at == at(1)


def test_the_look_before_the_net_and_the_look_after_it_are_a_pair_after_the_net_only():
    # The second yes is at the NET: the guard is for a second yes before it.
    decider = run(seen(-1, True, 0.6), seen(0, True, 0.6))
    assert [c.at for c in liftoff_calls(decider)] == [at(0)]


def test_a_look_with_fewer_frames_than_the_strip_holds_does_not_count():
    decider = run(seen(2, True, 0.9, frames=2), seen(3, True, 0.9, frames=3))
    assert liftoff_calls(decider) == []
    assert notes(decider) == []


def test_the_pair_comes_from_the_first_two_full_looks():
    decider = run(
        seen(1, True, 0.9, frames=1),
        seen(2, True, 0.9, frames=2),
        seen(3, True, 0.9, frames=3),
        seen(4, True, 0.9, frames=4),
        seen(5, True, 0.9, frames=4),
    )
    assert [c.at for c in liftoff_calls(decider)] == [at(5)]


def test_a_short_look_is_not_a_no_either():
    # The short no between two full yes looks does not break their pair.
    decider = run(
        seen(3, True, 0.9, frames=4), seen(3.5, False, 0.9, frames=3), seen(4, True, 0.9, frames=4)
    )
    assert [c.at for c in liftoff_calls(decider)] == [at(4)]


def test_a_look_without_the_frames_key_counts_as_full():
    old = [pulse("look", "look", {"yes": True}, at(sec)) for sec in (2, 3)]
    decider = run(*old)
    assert [c.at for c in liftoff_calls(decider)] == [at(3)]
