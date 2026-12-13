"""EngineParams defaults against the numbers of the design (Tasks#1863, build unit U2).

Each number below is copied from the design text ("Liftoff detector: modes, pulses and deciders"),
with its design tag. A change to a default must change this test on purpose.
"""

from dataclasses import FrozenInstanceError, fields, replace

import pytest

from launch_liftoff.engine.params import (
    FAILURE,
    GO_FOR_LAUNCH,
    HOLD,
    IN_FLIGHT,
    LAUNCH_STATUSES,
    PARTIAL_FAILURE,
    SUCCESS,
    TBC,
    TBD,
    EngineParams,
    is_go_for_launch,
    launch_status_name,
)


def test_defaults_match_the_design():
    p = EngineParams()
    assert p.countdown_opens_s == 30  # D13: COUNTDOWN opens when the NET is 30 s away or less
    assert p.net_move_exit_s == 30  # D17: a NET moved more than 30 s away leaves COUNTDOWN
    assert p.climb_before_s == 120  # D28: a climb counts from 2 minutes before the NET
    assert p.climb_after_s == 120  # D28: to 2 minutes after the NET
    assert p.watch_start_before_s == 300  # D23: a watch starts when the NET is under 5 minutes away
    assert p.clock_still_s == 3  # P18: a clock must stand still 3 s
    assert p.look_every_s == 1  # P2: one look each second
    assert p.look_frames == 4  # P2: four frames
    assert p.look_frame_step_s == 1  # P2: 1 s apart
    assert p.speech_window_s == 60  # D18: the last minute of speech
    assert p.clock_read_every_s == 2  # G5 (a guess of the build plan)
    assert p.text_read_every_s == 5  # G5
    assert p.looks_in_flight == 4  # G5


def test_every_field_is_pinned_by_the_test_above():
    names = {f.name for f in fields(EngineParams)}
    assert names == {
        "countdown_opens_s",
        "net_move_exit_s",
        "climb_before_s",
        "climb_after_s",
        "watch_start_before_s",
        "clock_still_s",
        "look_every_s",
        "look_frames",
        "look_frame_step_s",
        "speech_window_s",
        "clock_read_every_s",
        "text_read_every_s",
        "looks_in_flight",
    }


def test_params_are_frozen_and_can_be_replaced():
    p = EngineParams()
    with pytest.raises(FrozenInstanceError):
        p.countdown_opens_s = 10  # type: ignore[misc]
    assert replace(p, countdown_opens_s=10).countdown_opens_s == 10
    assert EngineParams() == p


def test_status_names_are_the_eight_the_engine_tests():
    assert LAUNCH_STATUSES == (
        "Go for Launch",
        "TBD",
        "TBC",
        "Hold",
        "In Flight",
        "Success",
        "Failure",
        "Partial Failure",
    )
    assert (GO_FOR_LAUNCH, TBD, TBC, HOLD, IN_FLIGHT, SUCCESS, FAILURE, PARTIAL_FAILURE) == (
        LAUNCH_STATUSES
    )


@pytest.mark.parametrize(
    ("raw", "name"),
    [
        # the abbreviation and the full name of each Launch Library status (ids 1 to 8)
        ("Go", GO_FOR_LAUNCH),
        ("Go for Launch", GO_FOR_LAUNCH),
        ("TBD", TBD),
        ("To Be Determined", TBD),
        ("TBC", TBC),
        ("To Be Confirmed", TBC),
        ("Hold", HOLD),
        ("On Hold", HOLD),
        ("In Flight", IN_FLIGHT),
        ("Launch in Flight", IN_FLIGHT),
        ("Success", SUCCESS),
        ("Launch Successful", SUCCESS),
        ("Failure", FAILURE),
        ("Launch Failure", FAILURE),
        ("Partial Failure", PARTIAL_FAILURE),
        ("Launch was a Partial Failure", PARTIAL_FAILURE),
        ("  go for launch ", GO_FOR_LAUNCH),
        ("HOLD", HOLD),
    ],
)
def test_launch_status_name_reads_both_forms(raw, name):
    assert launch_status_name(raw) == name


@pytest.mark.parametrize("raw", [None, "", "  ", "Payload Deployed", "Scrubbed", "nonsense"])
def test_launch_status_name_is_none_for_other_values(raw):
    assert launch_status_name(raw) is None


def test_is_go_for_launch():
    assert is_go_for_launch("Go")
    assert is_go_for_launch("Go for Launch")
    assert not is_go_for_launch("TBC")
    assert not is_go_for_launch(None)
