"""The Launch Library status names that the liftoff engine tests."""

from __future__ import annotations

__all__ = [
    "FAILURE",
    "GO_FOR_LAUNCH",
    "HOLD",
    "IN_FLIGHT",
    "LAUNCH_STATUSES",
    "PARTIAL_FAILURE",
    "PAYLOAD_DEPLOYED",
    "STATUS_IDS",
    "SUCCESS",
    "TBC",
    "TBD",
    "is_go_for_launch",
    "is_in_flight",
    "launch_status_name",
]

GO_FOR_LAUNCH = "Go for Launch"
TBD = "TBD"
TBC = "TBC"
HOLD = "Hold"
IN_FLIGHT = "In Flight"
SUCCESS = "Success"
FAILURE = "Failure"
PARTIAL_FAILURE = "Partial Failure"
# Launch Library moves a launch from In Flight to Payload Deployed. It is not one of the eight
# statuses the trees test (``LAUNCH_STATUSES``, ``launch_status_name``); only ``is_in_flight``
# knows it, so the limit after In Flight keeps running through it (Tasks#1952).
PAYLOAD_DEPLOYED = "Payload Deployed"

# The Launch Library status ids, by name. Checked against Terminus: ids 1 to 9 match (Tasks#1916).
# "Payload Deployed" is not an engine status; it is listed by its Launch Library name.
STATUS_IDS: dict[str, int] = {
    GO_FOR_LAUNCH: 1,
    TBD: 2,
    SUCCESS: 3,
    FAILURE: 4,
    HOLD: 5,
    IN_FLIGHT: 6,
    PARTIAL_FAILURE: 7,
    TBC: 8,
    PAYLOAD_DEPLOYED: 9,
}

LAUNCH_STATUSES: tuple[str, ...] = (
    GO_FOR_LAUNCH,
    TBD,
    TBC,
    HOLD,
    IN_FLIGHT,
    SUCCESS,
    FAILURE,
    PARTIAL_FAILURE,
)

# Launch Library gives each status an abbreviation and a full name; the host may pass either.
# Checked in the Terminus source (fixtures and tests): the abbreviations of ids 1 to 8, and the
# full names "Go for Launch", "To Be Determined", "To Be Confirmed", "On Hold", "Launch in Flight"
# and "Launch Successful". NOT found there: "Launch Failure" and "Launch was a Partial Failure"
# (written from memory of Launch Library); the abbreviations "Failure" and "Partial Failure" work
# in any case.
_ALIASES: dict[str, str] = {
    "go": GO_FOR_LAUNCH,
    "to be determined": TBD,
    "to be confirmed": TBC,
    "on hold": HOLD,
    "launch in flight": IN_FLIGHT,
    "launch successful": SUCCESS,
    "launch failure": FAILURE,
    "launch was a partial failure": PARTIAL_FAILURE,
    **{name.lower(): name for name in LAUNCH_STATUSES},
}


def launch_status_name(raw: str | None) -> str | None:
    """Return the engine's name for a Launch Library status.

    Reads the abbreviation or the full name, ignoring case and outer spaces. ``None`` means "not
    one of the eight statuses the engine tests". A real Launch Library status such as "Payload
    Deployed" also gives ``None``, so a caller cannot tell it from an unknown string.
    """
    if not raw:
        return None
    return _ALIASES.get(raw.strip().lower())


def is_go_for_launch(raw: str | None) -> bool:
    return launch_status_name(raw) == GO_FOR_LAUNCH


def is_in_flight(raw: str | None) -> bool:
    """True while the launch has flown but not yet reached an end status: In Flight, or Payload
    Deployed after it. A host that calls such a launch not open still lets its watch run to the
    limit after In Flight."""
    if launch_status_name(raw) == IN_FLIGHT:
        return True
    return bool(raw) and raw.strip().lower() == PAYLOAD_DEPLOYED.lower()
