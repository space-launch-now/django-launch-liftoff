"""A registry from a witness name to a factory (build plan U6). No Django import.

A factory takes no argument and returns a ``Witness``. The runner builds a factory with
``functools.partial`` or a closure over the feed and the numbers that the witness needs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from launch_liftoff.engine.witness import Witness

__all__ = ["REGISTRY", "WitnessFactory", "WitnessRegistry"]

WitnessFactory = Callable[[], "Witness"]


class WitnessRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, WitnessFactory] = {}

    def register(self, name: str, factory: WitnessFactory, *, replace: bool = False) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError(f"name must be a non-empty str, got {name!r}")
        if name in self._factories and not replace:
            raise ValueError(f"a witness named {name!r} is already registered")
        self._factories[name] = factory

    def get(self, name: str) -> WitnessFactory | None:
        """The factory for ``name``, or None."""
        return self._factories.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(self._factories)


REGISTRY = WitnessRegistry()
