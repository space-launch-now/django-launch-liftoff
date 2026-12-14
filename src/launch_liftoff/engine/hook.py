"""The registry ``watch_launch`` uses to find the engine runner (build plan U3).

``"modes"`` is the only engine. The host registers its runner at start-up
(``register_modes_engine``). Until it does, ``watch_launch`` raises ``LiftoffError``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from datetime import datetime
from typing import Any, Protocol

from launch_liftoff import conf
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.errors import LiftoffError
from launch_liftoff.types import Deps, LaunchSpec, WatchResult

MODES = conf.ONLY_ENGINE


class EngineRunner(Protocol):
    """What a registered runner receives: the arguments ``watch_launch`` got, the clock resolved.

    A runner that also takes a ``params`` keyword gets the ``EngineParams`` that ``watch_launch``
    built from the settings at the start of the watch (see ``run_engine``).
    """

    def __call__(
        self,
        spec_for: Callable[[], LaunchSpec | None],
        deps: Deps,
        *,
        clock: Callable[[], datetime],
        sleep: Callable[[float], None],
        stop: Any,
    ) -> WatchResult: ...


_runners: dict[str, EngineRunner] = {}


def register_engine(name: str, runner: EngineRunner) -> None:
    """Register ``runner`` for ``name`` (only ``"modes"``). A second call replaces the first."""
    if name != MODES:
        raise conf.engine_error(name)
    _runners[name] = runner


def unregister_engine(name: str) -> None:
    """Remove a registered runner. Does nothing when there is none (for tests)."""
    _runners.pop(name, None)


def get_engine(name: str) -> EngineRunner:
    """Return the runner for ``name``; ValueError for an unknown name, LiftoffError if unbuilt."""
    if name != MODES:
        raise conf.engine_error(name)
    try:
        return _runners[name]
    except KeyError:
        raise LiftoffError(
            f"the {name} engine is not built; call register_modes_engine() at start-up"
        ) from None


def run_engine(
    name: str,
    spec_for: Callable[[], LaunchSpec | None],
    deps: Deps,
    *,
    clock: Callable[[], datetime],
    sleep: Callable[[float], None],
    stop: Any,
    params: EngineParams,
) -> WatchResult:
    """Run the runner for ``name``. ``params`` goes along when the runner takes a ``params``
    keyword; a runner that does not take it keeps the numbers it was built with."""
    runner = get_engine(name)
    options: dict[str, Any] = {"clock": clock, "sleep": sleep, "stop": stop}
    if "params" in inspect.signature(runner).parameters:
        options["params"] = params
    return runner(spec_for, deps, **options)
