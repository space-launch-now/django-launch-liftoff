"""The numbers of the liftoff detector design.

Every default carries its design tag (decisions D, proposals P of "Liftoff detector: modes,
pulses and deciders"). Nothing here reads Django or a clock.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from numbers import Real
from typing import Any

__all__ = ["EngineParams"]

# Numbers that have no settings column: ``from_settings`` leaves them at their code default.
_CODE_ONLY = frozenset(
    {
        "max_model_calls",
        "speech_timed_read_s",
        "speech_hold_read_s",
        "no_liftoff_read_after_s",
        "hold_clock_run_s",
        "clock_moving_s",
        "clock_gap_s",
    }
)


@dataclass(frozen=True)
class EngineParams:
    """Each number of the design. Seconds unless the name says otherwise."""

    # D13: PRE_LAUNCH to COUNTDOWN when the NET is this far away or less.
    countdown_opens_s: float = 30.0
    # D17: COUNTDOWN to PRE_LAUNCH when Launch Library moves the NET more than this far away.
    net_move_exit_s: float = 30.0
    # D32: PRE_LAUNCH ends the watch when Launch Library moves the NET more than this far past the
    # tick (5 minutes, as D23); a nearer NET keeps the watch (guess G28: counted from the tick).
    prelaunch_net_move_end_s: float = 300.0
    # D28: a climb counts from 2 minutes before the NET to 2 minutes after it.
    climb_before_s: float = 120.0
    climb_after_s: float = 120.0
    # D23: a watch starts when the NET is less than 5 minutes away.
    watch_start_before_s: float = 300.0
    # P18: a clock must stand still this long before the clock witness pulses "stopped".
    # Measured on replay frames: a frozen webcast overlay stood up to 25 s and then jumped down,
    # while the count never stopped (Tasks#2152).
    clock_still_s: float = 30.0
    # P2: one look each second, over four frames that are 1 s apart.
    look_every_s: float = 1.0
    look_frames: int = 4
    look_frame_step_s: float = 1.0
    # D36 (Caleb: one look each 10 s): the look's rate in HOLD, to catch a climb when the count
    # starts again and nobody says so (P24).
    hold_look_every_s: float = 10.0
    # D18: the speech read covers the last minute.
    speech_window_s: float = 60.0
    # The next three are guess G5 of the build plan,
    # `ops/plans/2026-12-12-liftoff-detector-build.md` in SpaceLaunchNow-Contracts, section 9;
    # not a decision of the design.
    clock_read_every_s: float = 2.0
    text_read_every_s: float = 5.0
    max_looks_in_flight: int = 4
    # D31 (Caleb: "The live check each 30 s, speech in 5 s chunks, the clock each 2 s."): the
    # rates in PRE_LAUNCH. The clock uses ``clock_read_every_s``, which is 2 s too.
    prelaunch_live_check_every_s: float = 30.0
    speech_chunk_s: float = 5.0
    # D34: the loop runs on this long after the record turns to In Flight with no liftoff call.
    in_flight_limit_s: float = 60.0
    # Tasks#1919: a cap on the model calls of one watch, whatever they cost. The `claude`
    # command backend reports no tokens, so ``MAX_COST_USD`` never ends a watch that uses it.
    # The default is a guess: ten normal countdowns, or about 37 minutes of HOLD. HOLD makes at
    # most 54 calls a minute: clock 30, text 12, slow look 6, speech 6. With a scrub open the
    # look runs each second too (60 more), and the cap then holds about 17 minutes. The cap
    # counts the whole watch.
    # It has no settings column (no migration); a host passes its own ``EngineParams``.
    max_model_calls: int = 2000
    # Tasks#1862 (guesses of the design write-up; no settings column): the speech witness reads
    # the transcript each 30 s whatever the words say, so a scrub in words that no phrase list
    # holds is still heard; and when T-0 passes with no liftoff a read starts 20 s after T-0.
    speech_timed_read_s: float = 30.0
    # Tasks#2070 (no settings column): in HOLD the liftoff detector waits for words that change
    # the mode, so the speech witness reads each 10 s while new words come. Its ``READ_GAP_S``
    # (10 s) is the floor: a smaller number here reads no faster.
    speech_hold_read_s: float = 10.0
    no_liftoff_read_after_s: float = 20.0
    # Tasks#2151 (a start value; no settings column): in HOLD a clock that runs this long after
    # the newest hold signal means the count is on again. It must stay under the decider's late
    # limit of 30 s, or the start of the run has left the window.
    hold_clock_run_s: float = 20.0
    # Tasks#2152 (no settings column): the clock witness pulses "moving" only while the text
    # changed within this, and says nothing from here to ``clock_still_s``. The HOLD tree ends a
    # hold after ``hold_clock_run_s`` of "moving" pulses: if a standing clock said "moving" for
    # ``clock_still_s``, a stopped clock would end a spoken hold.
    clock_moving_s: float = 3.0
    # Tasks#2152 (no settings column): the same text counts as standing only while the reads that
    # show it are no more than this far apart. A longer gap starts the count again. The witness
    # widens it to two read periods when ``clock_read_every_s`` is over half of it.
    clock_gap_s: float = 10.0

    @classmethod
    def from_settings(cls, get: Callable[[str], Any]) -> EngineParams:
        """Build the numbers from the module settings, one read each: ``COUNTDOWN_OPENS_S`` fills
        ``countdown_opens_s``. A number in ``_CODE_ONLY`` has no setting and keeps its default.
        ``get`` is ``conf.get``; it is a parameter so that this file reads
        no Django. The result is frozen: a later change of a setting does not reach it."""
        return cls(**{f.name: get(f.name.upper()) for f in fields(cls) if f.name not in _CODE_ONLY})

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if f.type in ("int", int):
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(f"{f.name} must be a positive int, got {value!r}")
            elif isinstance(value, bool) or not isinstance(value, Real) or not value > 0:
                raise ValueError(f"{f.name} must be a positive number, got {value!r}")
