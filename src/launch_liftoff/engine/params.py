"""The numbers of the liftoff detector design, and the Launch Library status names it tests.

Every default carries its design tag (decisions D, proposals P of "Liftoff detector: modes,
pulses and deciders"; guesses G of the build plan). Nothing here reads Django or a clock.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "FAILURE",
    "GO_FOR_LAUNCH",
    "HOLD",
    "IN_FLIGHT",
    "LAUNCH_STATUSES",
    "PARTIAL_FAILURE",
    "SUCCESS",
    "TBC",
    "TBD",
    "EngineParams",
    "is_go_for_launch",
    "launch_status_name",
]


@dataclass(frozen=True)
class EngineParams:
    """Each number of the design. Seconds unless the name says otherwise."""

    # D13: PRE_LAUNCH to COUNTDOWN when the NET is this far away or less.
    countdown_opens_s: float = 30
    # D17: COUNTDOWN to PRE_LAUNCH when Launch Library moves the NET more than this far away.
    net_move_exit_s: float = 30
    # D28: a climb counts from 2 minutes before the NET to 2 minutes after it.
    climb_before_s: float = 120
    climb_after_s: float = 120
    # D23: a watch starts when the NET is less than 5 minutes away.
    watch_start_before_s: float = 300
    # P18: a clock must stand still this long before the clock witness pulses "stopped".
    clock_still_s: float = 3
    # P2: one look each second, over four frames that are 1 s apart.
    look_every_s: float = 1
    look_frames: int = 4
    look_frame_step_s: float = 1
    # D18: the speech read covers the last minute.
    speech_window_s: float = 60
    # G5 (guesses of the build plan): read rates and the number of looks in flight.
    clock_read_every_s: float = 2
    text_read_every_s: float = 5
    looks_in_flight: int = 4


# The names the engine tests. Launch Library gives each status an abbreviation and a full name
# (Terminus fixture `launch_statuses.json`, `ll_sync/scrub/detect.py`); the host may pass either.
GO_FOR_LAUNCH = "Go for Launch"
TBD = "TBD"
TBC = "TBC"
HOLD = "Hold"
IN_FLIGHT = "In Flight"
SUCCESS = "Success"
FAILURE = "Failure"
PARTIAL_FAILURE = "Partial Failure"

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
    """Return the engine's name for a Launch Library status, or None when it tests no such status.

    Reads the abbreviation or the full name, ignoring case and outer spaces.
    """
    if not raw:
        return None
    return _ALIASES.get(raw.strip().lower())


def is_go_for_launch(raw: str | None) -> bool:
    return launch_status_name(raw) == GO_FOR_LAUNCH
