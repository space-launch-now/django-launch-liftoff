"""The read requests of the watch loop (Tasks#1862, Tasks#2150). Made-up pulses only."""

from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.read_requests import READ_AFTER_T0, READ_NO_LIFTOFF, ReadRequester
from tests.engine.builders import pulse, script
from tests.helpers import NET, at


def reasons(seconds, params=None):
    """The reason of one tick at each of ``seconds`` after the NET, with their times."""
    requester = ReadRequester(params or EngineParams())
    window = tuple(script(pulse("record", "record.baseline", {"net": NET.isoformat()}, at(-100))))
    out = []
    for sec in seconds:
        reason = requester.reason(pulse("tick", "tick", {}, at(sec)), window)
        if reason is not None:
            out.append((sec, reason))
    return out


def test_after_t0_it_asks_for_a_read_at_the_hold_rate_until_the_climb_span_ends():
    assert reasons(range(-30, 200)) == [
        (sec, READ_NO_LIFTOFF if sec == 20 else READ_AFTER_T0) for sec in range(0, 120, 10)
    ]


def test_the_rate_after_t0_is_the_hold_rate():
    got = reasons(range(0, 40), EngineParams(speech_hold_read_s=15.0))

    assert [sec for sec, _ in got] == [0, 15, 20, 35]


def test_before_t0_and_with_no_net_it_asks_for_nothing():
    assert reasons(range(-200, 0)) == []
    assert ReadRequester(EngineParams()).reason(pulse("tick", "tick", {}, at(5)), ()) is None
