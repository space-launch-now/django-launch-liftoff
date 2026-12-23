"""The strong-look witness (build unit U11, design P1, P2, P7). No Django import.

Each second, on the frame that has just come in, the witness asks the strong model one
question about the four newest frames: is a real rocket climbing away from its pad? It pulses
the answer and decides nothing (two looks in a row that say yes is the decider's rule, not this
witness's). Calls overlap on a pool, so an answer can come late or out of order. Each pulse
carries ``frame_at`` of the newest frame of its look (P7), never the time of the reply.

Pulses (witness ``look``):

- ``look``: ``{"yes": true | false | None, "confidence": float | None, "why": str, "frames": int}``.
  ``yes`` is None when the reply was not readable. ``frames`` is the number of frames in the strip:
  the first looks after the witness starts have fewer than ``look_frames`` (black tiles), and the
  ``COUNTDOWN`` tree does not count them (Tasks#2176). The slow witness of ``HOLD`` adds
  ``"slow": true``.
- ``look_error``: ``{"error": <name>, "message": str}``. ``error`` is ``BudgetExceeded`` once
  the cost cap stops the calls (one pulse, then silence), or the type name of a failed call.

A witness thread never touches the Django database (design 2.5), and this one does not.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

from launch_liftoff.backends.anthropic import FROZEN_LOOK_MAX_TOKENS, FROZEN_LOOK_THINKING
from launch_liftoff.engine.feeds import FrameFeedLike, pick_spaced
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.prompts_look import look_prompt
from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.engine.spend import SpendMeter
from launch_liftoff.engine.strip import build_strip
from launch_liftoff.engine.witness import Emit, Witness
from launch_liftoff.errors import BudgetExceeded, VisionError
from launch_liftoff.parse import extract_json
from launch_liftoff.types import Frame, VisionBackend

__all__ = [
    "FRAME_SLACK_S",
    "LOOK_ERROR",
    "QUEUE_FACTOR",
    "SLOW_KEY",
    "FRAMES_KEY",
    "LOOK_KIND",
    "WITNESS",
    "YES_KEY",
    "LookWitness",
    "read_look",
]

logger = logging.getLogger(__name__)

WITNESS = "look"
LOOK_KIND = "look"
LOOK_ERROR = "look_error"
SLOW_KEY = "slow"  # in the value of a look of the slow witness (U23)
YES_KEY = "yes"  # in the value of every look: true, false or None
FRAMES_KEY = "frames"  # in the value of every look: the frames in its strip (fewer = black tiles)
QUEUE_FACTOR = 4  # looks held in all (running and waiting) = this many times the pool size
FRAME_SLACK_S = 0.1  # a live frame has its picture time: gaps are 1/fps, or 0.95/fps in a slew
_MESSAGE_LIMIT = 200
_WHY_LIMIT = 80
_CLIMBING = re.compile(r'"climbing"\s*:\s*(true|false)')


def read_look(text: str) -> tuple[bool | None, float | None, str]:
    """``(yes, confidence, why)`` of a reply, as the rolling-look test read it.

    The JSON from the first ``{`` to the last ``}`` (a code fence is tolerated); when that fails,
    the word after ``"climbing"``. ``yes`` is None when neither gives a ``true`` or ``false``.
    ``confidence`` is None unless it is a number.
    """
    try:
        data = extract_json(text)
    except VisionError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("climbing"), bool):
        confidence = data.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, int | float):
            confidence = None
        return data["climbing"], confidence, str(data.get("why", ""))[:_WHY_LIMIT]
    found = _CLIMBING.search(text) if isinstance(text, str) else None
    return (found.group(1) == "true" if found else None), None, ""


class LookWitness(Witness):
    """One look for each frame that comes in, at most one each ``look_every_s``.

    ``feed`` is read only through ``subscribe``. The witness keeps the frames it was given, so
    the picture never holds a frame newer than the one that started the look, even when a replay
    feed hands out several frames in one go. ``now`` gives the wall time for ``arrived_at``.

    ``slow`` makes the slow look of ``HOLD`` (U23, P24, D36): one look each
    ``params.hold_look_every_s`` instead of each ``params.look_every_s``, and ``"slow": true`` in
    the value of each ``look`` pulse, so the ``HOLD`` tree can tell it from a look of ``COUNTDOWN``.
    The witness does not know the mode: the runner builds the slow one for ``HOLD`` and the normal
    one for ``COUNTDOWN`` (two registry names) and starts and stops them with the mode.
    """

    name = WITNESS

    def __init__(
        self,
        feed: FrameFeedLike,
        backend: VisionBackend,
        meter: SpendMeter,
        params: EngineParams | None = None,
        now: Callable[[], datetime] | None = None,
        *,
        slow: bool = False,
    ) -> None:
        self._feed = feed
        self._backend = backend
        self._meter = meter
        self._params = params or EngineParams()
        self._now = now or (lambda: datetime.now(UTC))
        self._slow = slow
        self._every_s = self._params.hold_look_every_s if slow else self._params.look_every_s
        self._prompt = look_prompt(self._params.look_frames)
        self._frames: deque[Frame] = deque()
        self._last_look: datetime | None = None
        self._budget_lock = threading.Lock()
        self._budget_reported = False

    def run(self, emit: Emit, stop: threading.Event) -> None:
        pool = ThreadPoolExecutor(
            max_workers=self._params.max_looks_in_flight, thread_name_prefix="liftoff-look"
        )

        room = threading.BoundedSemaphore(self._params.max_looks_in_flight * QUEUE_FACTOR)

        def on_frame(frame: Frame) -> None:
            picked = self._frames_for(frame)
            if picked is None:
                return
            if not room.acquire(blocking=False):
                # A backend that is slower than the pool would grow the queue without limit, and
                # the late looks would cost money on old frames. Drop this look.
                logger.warning("look dropped: the backend is too slow for the pool")
                return
            try:
                pool.submit(self._look_and_release, room, picked, emit, stop)
            except RuntimeError:  # the pool has shut down: the witness is stopping
                room.release()

        unsubscribe = self._feed.subscribe(on_frame)
        try:
            stop.wait()
        finally:
            unsubscribe()
            pool.shutdown(wait=False, cancel_futures=True)

    def _frames_for(self, frame: Frame) -> list[Frame] | None:
        """The frames of the look that ``frame`` starts, or None when it is too soon after the
        last look. Runs on the feed's reader thread, the only caller. The deque holds only the
        frames given so far, so no picked frame is newer than ``frame``."""
        params = self._params
        self._frames.append(frame)
        horizon = params.look_frames * params.look_frame_step_s * 2
        while (frame.taken_at - self._frames[0].taken_at).total_seconds() > horizon:
            self._frames.popleft()
        if (
            self._last_look is not None
            and (frame.taken_at - self._last_look).total_seconds() < self._every_s - FRAME_SLACK_S
        ):
            return None
        self._last_look = frame.taken_at
        return pick_spaced(
            list(self._frames),
            params.look_frames,
            params.look_frame_step_s,
            slack_s=FRAME_SLACK_S,
        )

    def _look_and_release(
        self,
        room: threading.BoundedSemaphore,
        frames: list[Frame],
        emit: Emit,
        stop: threading.Event,
    ) -> None:
        try:
            self._look(frames, emit, stop)
        finally:
            room.release()

    def _look(self, frames: list[Frame], emit: Emit, stop: threading.Event) -> None:
        if stop.is_set():
            return
        pulse = self.look(frames)
        if pulse is not None and not stop.is_set():
            emit(pulse)

    def look(self, frames: list[Frame]) -> Pulse | None:
        """One look at ``frames`` (oldest first), made on the calling thread. Returns the pulse,
        or None when the cap has stopped the calls and its one ``look_error`` is already out."""
        newest = frames[-1].taken_at
        if not self._meter.begin():
            return self._budget_pulse(newest)
        try:
            reply = self._backend.ask(
                build_strip(frames, self._params.look_frames),
                self._prompt,
                "strong",
                max_tokens=FROZEN_LOOK_MAX_TOKENS,
                thinking=FROZEN_LOOK_THINKING,
            )
        except Exception as exc:  # a failed look must not stop the next one
            self._meter.end(None)
            logger.warning("look failed: %s", type(exc).__name__, exc_info=exc)
            return self._pulse(
                LOOK_ERROR,
                {"error": type(exc).__name__, "message": str(exc)[:_MESSAGE_LIMIT]},
                newest,
            )
        self._meter.end(reply)
        yes, confidence, why = read_look(reply.text)
        value: dict[str, Any] = {
            YES_KEY: yes,
            "confidence": confidence,
            "why": why,
            FRAMES_KEY: len(frames),
        }
        if self._slow:
            value[SLOW_KEY] = True
        return self._pulse(LOOK_KIND, value, newest)

    def _budget_pulse(self, newest: datetime) -> Pulse | None:
        with self._budget_lock:
            if self._budget_reported:
                return None
            self._budget_reported = True
        message = f"MAX_COST_USD reached: {self._meter.cost} of {self._meter.max_cost_usd}"
        return self._pulse(
            LOOK_ERROR, {"error": BudgetExceeded.__name__, "message": message}, newest
        )

    def _pulse(self, kind: str, value: dict[str, Any], frame_at: datetime) -> Pulse:
        return Pulse(
            witness=WITNESS, kind=kind, value=value, frame_at=frame_at, arrived_at=self._now()
        )
