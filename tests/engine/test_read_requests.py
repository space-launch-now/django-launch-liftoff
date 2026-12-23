"""The read requests of the watch loop (Tasks#1862, Tasks#2150). Made-up pulses only."""

from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.read_requests import READ_NO_LIFTOFF, ReadRequester
from launch_liftoff.engine.trees.prelaunch import read_at_hold_rate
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


def test_after_t0_it_asks_for_one_read_for_each_net_and_no_more():
    # The rate of the reads after T-0 is ``hold_rate``, not a request (Tasks#2160).
    assert reasons(range(-30, 200)) == [(20, READ_NO_LIFTOFF)]


def hold_rate_at(seconds, mode="COUNTDOWN", entered_at=None, params=None, status="Go for Launch"):
    """The ``hold_rate`` at each of ``seconds`` after the NET: the seconds where it is true."""
    params = params or EngineParams()
    window = tuple(
        script(
            pulse(
                "record",
                "record.baseline",
                {"net": NET.isoformat(), "status": status},
                at(-1000),
            ),
        )
    )
    return [s for s in seconds if read_at_hold_rate(window, at(s), mode, entered_at, params)]


def test_the_hold_rate_runs_from_t0_to_the_end_of_the_climb_span():
    assert hold_rate_at(range(-30, 200)) == list(range(0, 121))


def test_the_hold_rate_is_on_in_hold_and_off_with_no_tick():
    params = EngineParams()

    assert read_at_hold_rate((), at(-500), "HOLD", None, params) is True
    assert read_at_hold_rate((), None, "COUNTDOWN", None, params) is False


def test_a_countdown_entered_late_with_go_has_the_hold_rate_from_its_entry_to_its_span_end():
    got = hold_rate_at(range(100, 500), entered_at=at(200))

    assert got == [*range(100, 121), *range(200, 321)]


def test_the_late_span_follows_climb_after_s():
    got = hold_rate_at(range(100, 500), entered_at=at(200), params=EngineParams(climb_after_s=60.0))

    assert got == list(range(200, 261))


def test_a_late_entry_in_any_mode_but_countdown_has_no_late_span():
    assert hold_rate_at(range(150, 500), mode="PRE_LAUNCH", entered_at=at(200)) == []


def test_a_late_entry_with_a_status_other_than_go_has_no_late_span():
    assert hold_rate_at(range(150, 500), entered_at=at(200), status="TBC") == []


def test_an_entry_inside_the_span_of_the_net_adds_no_span():
    assert hold_rate_at(range(-30, 500), entered_at=at(60)) == list(range(0, 121))


def test_before_t0_and_with_no_net_it_asks_for_nothing():
    assert reasons(range(-200, 0)) == []
    assert ReadRequester(EngineParams()).reason(pulse("tick", "tick", {}, at(5)), ()) is None
