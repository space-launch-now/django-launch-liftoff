"""The mode rows (build plan U7). No Django import.

A mode is one row of data (P11): its witnesses, its decision tree (by name) and its exits. A
later mode such as ``IN_FLIGHT`` is one more row (P12). This file holds no decision rule: the
trees hold them, and the table never imports a tree.

Design tags (D, P) beside each row and exit are from
``ops/plans/2026-12-12-liftoff-detector-modes.md`` in the Contracts repository.
"""

from __future__ import annotations

from dataclasses import dataclass

from launch_liftoff.engine.actions import require_text
from launch_liftoff.errors import LiftoffError

__all__ = [
    "COUNTDOWN",
    "DEFAULT_ROWS",
    "ENDED",
    "HOLD",
    "LIFTOFF_CONFIRMED",
    "PRE_LAUNCH",
    "SCRUBBED",
    "ModeError",
    "ModeExit",
    "ModeRow",
]

# The names are Caleb's (D11, D24).
PRE_LAUNCH = "PRE_LAUNCH"
COUNTDOWN = "COUNTDOWN"
HOLD = "HOLD"
LIFTOFF_CONFIRMED = "LIFTOFF_CONFIRMED"
SCRUBBED = "SCRUBBED"
ENDED = "ENDED"


class ModeError(LiftoffError, ValueError):
    """A bad row, a bad table, an unknown mode or a move the table does not allow."""


@dataclass(frozen=True)
class ModeExit:
    """A move from one mode to ``to``. ``design`` names the tags of the rule (for example D13)."""

    to: str
    design: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_text("exit target", self.to)
        object.__setattr__(self, "design", tuple(self.design))


@dataclass(frozen=True)
class ModeRow:
    """One mode: the witnesses that run in it, its tree (a name), its exits and whether it is final.

    A final mode has no exits and needs no tree. Any other mode needs a tree and may have exits.
    """

    name: str
    witnesses: tuple[str, ...]
    tree: str | None
    exits: tuple[ModeExit, ...]
    final: bool = False

    def __post_init__(self) -> None:
        require_text("mode name", self.name)
        witnesses = tuple(self.witnesses)
        for witness in witnesses:
            require_text(f"{self.name}: witness name", witness)
        if len(set(witnesses)) != len(witnesses):
            raise ModeError(f"{self.name}: a witness is named twice")
        exits = tuple(self.exits)
        if any(exit.to == self.name for exit in exits):
            raise ModeError(f"{self.name}: an exit leads to itself")
        if self.final and exits:
            raise ModeError(f"{self.name}: a final mode has no exits")
        if not self.final and self.tree is None:
            raise ModeError(f"{self.name}: a mode that is not final needs a tree")
        if self.tree is not None:
            require_text(f"{self.name}: tree name", self.tree)
        object.__setattr__(self, "witnesses", witnesses)
        object.__setattr__(self, "exits", exits)


# Tree names are a guess (the design names no tree); the trees register under them.
_ENDED_EXIT = ModeExit(ENDED, ("P30",))  # any mode may end with no call: D22, stream end, limit

DEFAULT_ROWS: tuple[ModeRow, ...] = (
    ModeRow(
        PRE_LAUNCH,
        # P33 (the three pulses), P14 (speech runs here). No look runs here.
        ("stream_live", "speech", "clock"),
        "pre_launch",
        (
            ModeExit(COUNTDOWN, ("D13",)),
            ModeExit(HOLD, ("D26", "P33")),
            _ENDED_EXIT,
        ),
    ),
    ModeRow(
        COUNTDOWN,
        # Section 7.3 pulses: the look each second (P1, P2), light and motion (D8, P17), the
        # clock (D20), speech (P22).
        ("look", "light", "motion", "clock", "speech"),
        "countdown",
        (
            ModeExit(LIFTOFF_CONFIRMED, ("P4",)),
            ModeExit(HOLD, ("D20", "D26", "P19", "P22")),
            ModeExit(PRE_LAUNCH, ("D17", "P15", "P16", "P17")),
            _ENDED_EXIT,
        ),
    ),
    ModeRow(
        HOLD,
        # Section 7.4 pulses: the clock (D21), speech (D18), on-screen text (D18), and the slow
        # look (P24, D36: one look each 10 s; it catches a climb when nobody announces it).
        # Tasks#1862: the live check also runs here, for the broadcast that ends while a scrub is
        # not confirmed (a stream that only stalls is no end, see ``runner._account``).
        ("look_slow", "clock", "speech", "text", "stream_live"),
        "hold",
        (
            ModeExit(SCRUBBED, ("D18", "D24")),
            # Tasks#1862: while a scrub is not confirmed the look runs each second here and a
            # liftoff it sees is called as in COUNTDOWN. No new mode.
            ModeExit(LIFTOFF_CONFIRMED, ("P4",)),
            ModeExit(COUNTDOWN, ("D21", "P23")),
            ModeExit(ENDED, ("D22", "P30")),
        ),
    ),
    # D8: the decider stops every witness, so the three final modes run none (D24).
    ModeRow(LIFTOFF_CONFIRMED, (), None, (), final=True),
    ModeRow(SCRUBBED, (), None, (), final=True),
    ModeRow(ENDED, (), None, (), final=True),
)
