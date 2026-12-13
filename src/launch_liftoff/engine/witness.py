"""The witness base class and the thread group (build plan U6). No Django import.

A witness only pulses and decides nothing (design D8). Each one runs on its own daemon thread
(P8). **A witness thread never touches the Django database**: the runner's loop thread is the
only one that reads the launch record and writes rows.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime

from launch_liftoff.engine.intake import Intake
from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.engine.registry import REGISTRY, WitnessRegistry

__all__ = ["ERROR_KIND", "Emit", "Witness", "WitnessGroup"]

logger = logging.getLogger(__name__)

ERROR_KIND = "error"
_MESSAGE_LIMIT = 200

Emit = Callable[[Pulse], object]


class Witness:
    """Base class. A subclass sets ``name`` and writes ``run``.

    ``run`` calls ``emit(pulse)`` for each fact and returns when ``stop`` is set. It waits with
    ``stop.wait(seconds)`` and never with ``time.sleep``, so a stop ends it at once. A witness
    that raises gives one ``error`` pulse and its thread ends; the other witnesses go on.
    """

    name: str = ""

    def run(self, emit: Emit, stop: threading.Event) -> None:
        raise NotImplementedError


class _Running:
    def __init__(self, thread: threading.Thread, stop: threading.Event) -> None:
        self.thread = thread
        self.stop = stop


class WitnessGroup:
    """Starts and stops witnesses by name. Every pulse goes to the ``intake``.

    ``stop`` and ``stop_all`` set the stop flags first and then join every thread against one
    shared deadline of ``join_timeout`` seconds. They return the names that did not end in time
    (those threads are daemons and cannot block the end of the process; a later ``stop`` joins
    them again).
    All methods are safe to call from any thread. A name with no factory in the registry is
    skipped and noted in ``skipped``.
    """

    def __init__(
        self,
        intake: Intake,
        registry: WitnessRegistry = REGISTRY,
        join_timeout: float = 0.5,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._intake = intake
        self._registry = registry
        self._join_timeout = join_timeout
        self._now = now or (lambda: datetime.now(UTC))
        self._lock = threading.RLock()
        self._running: dict[str, _Running] = {}
        self._skipped: list[str] = []

    @property
    def skipped(self) -> tuple[str, ...]:
        """The names that had no factory, in the order first asked for."""
        with self._lock:
            return tuple(self._skipped)

    def running(self) -> tuple[str, ...]:
        """The names whose thread is alive."""
        with self._lock:
            return tuple(name for name, item in self._running.items() if item.thread.is_alive())

    def start(self, names: str | Iterable[str]) -> list[str]:
        """Start each named witness. Return the names started by this call.

        A name already running, or with no factory, is not started. A factory that raises gives
        an ``error`` pulse and the other names go on.
        """
        started = []
        for name in _as_names(names):
            # One lock section for the check, the factory, and the registration, so two callers
            # cannot both start one name, and a stop never sees a thread that has not started.
            with self._lock:
                if self._start_one(name):
                    started.append(name)
        return started

    def _start_one(self, name: str) -> bool:
        current = self._running.get(name)
        if current is not None and current.thread.is_alive():
            return False
        factory = self._registry.get(name)
        if factory is None:
            self._note_skipped(name)
            return False
        try:
            witness = factory()
        except Exception as exc:
            self._error_pulse(name, exc)
            return False
        stop = threading.Event()
        thread = threading.Thread(
            target=self._run, args=(name, witness, stop), name=f"liftoff-witness-{name}"
        )
        thread.daemon = True
        thread.start()
        self._running[name] = _Running(thread, stop)
        return True

    def stop(self, names: str | Iterable[str]) -> list[str]:
        """Stop each named witness. Return the names still alive after the time limit."""
        with self._lock:
            chosen = {
                name: self._running[name] for name in _as_names(names) if name in self._running
            }
        return self._stop_items(chosen)

    def stop_all(self) -> list[str]:
        """Stop every witness. Return the names still alive after the time limit."""
        with self._lock:
            chosen = dict(self._running)
        return self._stop_items(chosen)

    def _stop_items(self, chosen: dict[str, _Running]) -> list[str]:
        for item in chosen.values():
            item.stop.set()
        deadline = time.monotonic() + self._join_timeout
        alive = []
        for name, item in chosen.items():
            item.thread.join(max(0.0, deadline - time.monotonic()))
            if item.thread.is_alive():
                alive.append(name)
        with self._lock:
            for name, item in chosen.items():
                if not item.thread.is_alive() and self._running.get(name) is item:
                    del self._running[name]
        return alive

    def _run(self, name: str, witness: Witness, stop: threading.Event) -> None:
        try:
            witness.run(self._intake.put, stop)
        except Exception as exc:
            self._error_pulse(name, exc)

    def _error_pulse(self, name: str, exc: Exception) -> None:
        logger.warning("witness %s failed: %s", name, type(exc).__name__, exc_info=exc)
        at = self._now()
        self._intake.put(
            Pulse(
                witness=name,
                kind=ERROR_KIND,
                value={"error": type(exc).__name__, "message": str(exc)[:_MESSAGE_LIMIT]},
                frame_at=at,
                arrived_at=at,
            )
        )

    def _note_skipped(self, name: str) -> None:
        with self._lock:
            if name in self._skipped:
                return
            self._skipped.append(name)
        logger.warning("no witness factory for %r; skipped", name)


def _as_names(names: str | Iterable[str]) -> list[str]:
    return [names] if isinstance(names, str) else list(names)
