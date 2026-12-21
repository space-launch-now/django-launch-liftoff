"""EngineParams defaults against the numbers of the design (Tasks#1863, build unit U2).

Each number below is copied from the design text ("Liftoff detector: modes, pulses and deciders"),
with its design tag. A change to a default must change this test on purpose.
"""

from dataclasses import FrozenInstanceError, fields, replace

import pytest

from launch_liftoff.engine.params import EngineParams


def test_defaults_match_the_design():
    p = EngineParams()
    assert p.countdown_opens_s == 30.0  # D13: COUNTDOWN opens when the NET is 30 s away or less
    assert p.net_move_exit_s == 30.0  # D17: a NET moved more than 30 s away leaves COUNTDOWN
    assert p.climb_before_s == 120  # D28: a climb counts from 2 minutes before the NET
    assert p.climb_after_s == 120  # D28: to 2 minutes after the NET
    assert p.watch_start_before_s == 300  # D23: a watch starts when the NET is under 5 minutes away
    assert p.clock_still_s == 30  # P18, Tasks#2152: a clock must stand still 30 s
    assert p.clock_moving_s == 3  # Tasks#2152: "moving" only while the text changed within 3 s
    assert p.clock_gap_s == 10  # Tasks#2152: reads of one text at most 10 s apart
    assert p.look_every_s == 1  # P2: one look each second
    assert p.look_frames == 4  # P2: four frames
    assert p.look_frame_step_s == 1  # P2: 1 s apart
    assert p.speech_window_s == 60  # D18: the last minute of speech
    assert p.clock_read_every_s == 2  # G5 (a guess of the build plan)
    assert p.text_read_every_s == 5  # G5
    assert p.max_looks_in_flight == 4  # G5
    assert p.prelaunch_live_check_every_s == 30  # D31: the live check each 30 s in PRE_LAUNCH
    assert p.speech_chunk_s == 5  # D31: speech in 5 s chunks
    assert p.in_flight_limit_s == 60  # D34: 60 s after In Flight with no liftoff call
    assert p.speech_timed_read_s == 30  # Tasks#1862: a timed speech read each 30 s
    assert p.speech_hold_read_s == 10  # Tasks#2070: in HOLD, each 10 s
    assert p.no_liftoff_read_after_s == 20  # Tasks#1862: a read 20 s after T-0 with no liftoff
    assert p.hold_clock_run_s == 20  # Tasks#2151: a clock that runs 20 s ends a HOLD


def test_every_field_is_pinned_by_the_test_above():
    names = {f.name for f in fields(EngineParams)}
    assert names == {
        "countdown_opens_s",
        "net_move_exit_s",
        "prelaunch_net_move_end_s",
        "climb_before_s",
        "climb_after_s",
        "watch_start_before_s",
        "clock_still_s",
        "clock_moving_s",
        "clock_gap_s",
        "look_every_s",
        "look_frames",
        "look_frame_step_s",
        "hold_look_every_s",
        "speech_window_s",
        "clock_read_every_s",
        "text_read_every_s",
        "max_looks_in_flight",
        "prelaunch_live_check_every_s",
        "speech_chunk_s",
        "in_flight_limit_s",
        "max_model_calls",
        "speech_timed_read_s",
        "speech_hold_read_s",
        "no_liftoff_read_after_s",
        "hold_clock_run_s",
    }


def test_params_are_frozen_and_can_be_replaced():
    p = EngineParams()
    with pytest.raises(FrozenInstanceError):
        p.countdown_opens_s = 10  # type: ignore[misc]
    assert replace(p, countdown_opens_s=10).countdown_opens_s == 10
    assert EngineParams() == p


_COUNTS = ("look_frames", "max_looks_in_flight", "max_model_calls")


@pytest.mark.parametrize("name", [f.name for f in fields(EngineParams)])
@pytest.mark.parametrize("bad", [0, -1, None, "3", True, float("nan")])
def test_a_bad_value_is_refused(name, bad):
    with pytest.raises(ValueError, match=name):
        EngineParams(**{name: bad})


@pytest.mark.parametrize("name", _COUNTS)
def test_a_count_must_be_an_int(name):
    with pytest.raises(ValueError, match=name):
        EngineParams(**{name: 2.5})
    assert getattr(EngineParams(**{name: 2}), name) == 2


def test_a_second_count_may_be_a_fraction_or_an_int():
    assert EngineParams(look_every_s=0.5).look_every_s == 0.5
    assert EngineParams(look_every_s=2).look_every_s == 2


def test_second_defaults_are_floats():
    p = EngineParams()
    for f in fields(p):
        if f.name not in _COUNTS:
            assert isinstance(getattr(p, f.name), float), f.name
