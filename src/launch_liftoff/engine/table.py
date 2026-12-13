"""The mode table and mode switching (build plan U7). No Django import.

``ModeTable`` holds the rows and checks them when it loads. ``TreeRegistry`` is where decision
trees register by name, so the table never imports a tree. ``ModeSwitcher`` moves between rows
and starts and stops witnesses through a two-call protocol; the thread group of unit U6 will fit
it. No decision rule of the design is coded here.
"""

from __future__ import annotations

from collections.abc import Collection, Container, Iterable
from typing import Any, Protocol

from launch_liftoff.engine.actions import Action, Call, EndWatch, EnterMode
from launch_liftoff.engine.modes import ENDED, PRE_LAUNCH, ModeError, ModeRow

__all__ = ["ModeSwitcher", "ModeTable", "TreeRegistry", "WitnessControl"]


class TreeRegistry:
    """Decision trees by name. The table checks a row's tree name against ``in``."""

    def __init__(self) -> None:
        self._trees: dict[str, Any] = {}

    def register(self, name: str, tree: Any = None) -> Any:
        """Register ``tree`` under ``name``. With no tree, return a decorator that does it."""
        if tree is None:
            return lambda func: self.register(name, func)
        if not isinstance(name, str) or not name:
            raise ModeError(f"a tree name must be a non-empty str, got {name!r}")
        if name in self._trees:
            raise ModeError(f"tree {name!r} is registered twice")
        self._trees[name] = tree
        return tree

    def get(self, name: str) -> Any:
        try:
            return self._trees[name]
        except KeyError:
            raise ModeError(f"no tree is registered as {name!r}") from None

    def names(self) -> tuple[str, ...]:
        return tuple(self._trees)

    def __contains__(self, name: object) -> bool:
        return name in self._trees


class ModeTable:
    """The rows, checked at load.

    A load fails with ``ModeError`` for a repeated row name, a tree name that is not in
    ``trees``, an exit to an unknown mode, and a start mode that is unknown or final.
    """

    def __init__(
        self, rows: Iterable[ModeRow], trees: Container[str], start: str = PRE_LAUNCH
    ) -> None:
        self._rows: dict[str, ModeRow] = {}
        for row in rows:
            if row.name in self._rows:
                raise ModeError(f"mode {row.name} is named twice")
            self._rows[row.name] = row
        for row in self._rows.values():
            if row.tree is not None and row.tree not in trees:
                raise ModeError(f"{row.name}: no tree is registered as {row.tree!r}")
            for exit in row.exits:
                if exit.to not in self._rows:
                    raise ModeError(f"{row.name}: exit to unknown mode {exit.to}")
        if start not in self._rows or self._rows[start].final:
            raise ModeError(f"start mode {start!r} is unknown or final")
        self.start = start

    @property
    def rows(self) -> tuple[ModeRow, ...]:
        return tuple(self._rows.values())

    def row(self, name: str) -> ModeRow:
        try:
            return self._rows[name]
        except KeyError:
            raise ModeError(f"unknown mode {name!r}") from None

    def allows(self, source: str, target: str) -> bool:
        """True when ``target`` is an exit of ``source``."""
        return any(exit.to == target for exit in self.row(source).exits)


class WitnessControl(Protocol):
    """What the switcher needs from the thread group: start and stop witnesses by name."""

    def start(self, names: Collection[str]) -> None: ...

    def stop(self, names: Collection[str]) -> None: ...


class ModeSwitcher:
    """The current mode and the witnesses that run in it.

    ``enter`` stops the running witnesses that the new mode does not name and starts the ones
    that it names and that do not run yet, so exactly the witnesses of the new row run after it.
    A witness that both modes name is left alone. If the group raises, ``running`` shows what
    ran when it did, and ``current`` keeps the old mode.
    """

    def __init__(self, table: ModeTable, group: WitnessControl) -> None:
        self._table = table
        self._group = group
        self._current: str | None = None
        self._running: tuple[str, ...] = ()

    @property
    def current(self) -> str | None:
        return self._current

    @property
    def running(self) -> frozenset[str]:
        return frozenset(self._running)

    def enter(self, mode: str) -> None:
        """Enter ``mode``: the start mode first, then only an exit of the current mode."""
        if self._current is None:
            if mode != self._table.start:
                raise ModeError(f"the first mode must be the start mode {self._table.start}")
        elif not self._table.allows(self._current, mode):
            raise ModeError(f"{self._current} has no exit to {mode}")
        wanted = self._table.row(mode).witnesses
        stop = tuple(name for name in self._running if name not in wanted)
        start = tuple(name for name in wanted if name not in self._running)
        if stop:
            self._group.stop(stop)
            self._running = tuple(name for name in self._running if name in wanted)
        if start:
            self._group.start(start)
            self._running = (*self._running, *start)
        self._current = mode

    def apply(self, action: Action) -> str | None:
        """Carry out an action. ``EnterMode`` and ``EndWatch`` move the mode and return the new
        one (``EndWatch`` enters ``ENDED``, P30); a ``Call`` changes no mode and returns None."""
        if isinstance(action, EnterMode):
            self.enter(action.mode)
        elif isinstance(action, EndWatch):
            self.enter(ENDED)
        elif isinstance(action, Call):
            return None
        else:
            raise TypeError(f"not an action: {action!r}")
        return self._current
