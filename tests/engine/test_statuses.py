"""The Launch Library status names the engine tests (build unit U2)."""

import pytest

from launch_liftoff.engine.statuses import (
    FAILURE,
    GO_FOR_LAUNCH,
    HOLD,
    IN_FLIGHT,
    LAUNCH_STATUSES,
    PARTIAL_FAILURE,
    SUCCESS,
    TBC,
    TBD,
    is_go_for_launch,
    launch_status_name,
)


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
