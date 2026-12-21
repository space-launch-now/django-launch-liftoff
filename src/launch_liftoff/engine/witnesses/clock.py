"""The clock witness (build unit U12; design D20, D21, P18, P21). No Django import.

Each ``clock_read_every_s`` it reads one frame with the fast tier and pulses a state only:
``moving``, ``stopped`` or ``no_clock``. **The pulse never carries the clock value** (Caleb:
no decision relies on the clock; only whether it moves). The text stays inside the witness.
After a stop, each ``moving`` pulse also holds ``restarted_at``, the frame time at which the
clock started to move again (Tasks#1862).

* ``moving``: the countdown shows and its text changed within ``clock_moving_s`` of frame time.
  Pulsed at each read. From ``clock_moving_s`` to ``clock_still_s`` of the same text there is no
  pulse: the clock may stand, and a run of ``moving`` ends a hold.
* ``stopped``: the same text for at least ``clock_still_s`` (P18). Pulsed once. ``moving`` comes
  again (D21) only when the countdown changes a second time: one new text can be a misread, or a
  countdown that was set back and still stands (a recycle). Neither is a restart, so neither is
  pulsed, and ``restarted_at`` is the frame time of the first of the two changes.
* ``no_clock``: the frame shows no clear countdown (P21). Pulsed at each read. The witness keeps
  the last text over such reads. Before a stop, the same text after them counts from when it
  first showed only when the reads that show it are at most ``clock_gap_s`` apart (or two read
  periods, when that is longer); after a longer gap the count starts again. After a stop, a clock
  that comes back unchanged gives no pulse, however long the gap.

Only the countdown counts. A screen can also show a wall clock or a planned T-0, which move while
the countdown stands. The model lists each clock with its kind (``parse.parse_frame``); with no
clock labelled countdown, or two different countdown texts, the read is ``no_clock``. The text and
the label are the fast model's guess (G10).
The witness thread never touches the Django database and waits with ``stop.wait``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, datetime

from launch_liftoff.engine.feeds import FrameFeedLike
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import RESTARTED_AT_KEY, Pulse
from launch_liftoff.engine.registry import WitnessFactory
from launch_liftoff.engine.witness import Emit, Witness
from launch_liftoff.errors import VisionError
from launch_liftoff.parse import parse_frame
from launch_liftoff.prompts import fast_frame_prompt
from launch_liftoff.timeutil import iso
from launch_liftoff.types import VisionBackend, VisionReply

__all__ = [
    "ERROR_KIND",
    "MOVING",
    "NAME",
    "NO_CLOCK",
    "STOPPED",
    "ClockTracker",
    "ClockWitness",
    "clock_factory",
]

NAME = "clock"
MOVING = "moving"
STOPPED = "stopped"
NO_CLOCK = "no_clock"
ERROR_KIND = "clock_error"  # a failed read; the state is kept (not the group's "error")


class ClockTracker:
    """The state machine. Not thread-safe: one witness thread is the only caller.

    ``observe(text, at)`` takes the countdown text of one read (None for no countdown) and the
    frame time, and returns the state to pulse, or None when there is nothing new to say (the
    same text for ``moving_s`` or more that is not yet ``still_s``, a clock that goes on standing
    still after its one ``stopped``, or one new text after a stop, which does not yet show that
    it runs). A read with no countdown changes nothing that is kept.
    Before a stop, two reads of one text more than ``gap_s`` apart do not show that it stood.
    ``restarted_at`` is the frame time of the newest change of text that ended a stop, or None.
    """

    def __init__(
        self,
        still_s: float,
        *,
        moving_s: float = EngineParams.clock_moving_s,
        gap_s: float = EngineParams.clock_gap_s,
    ) -> None:
        for name, value in (("still_s", still_s), ("moving_s", moving_s), ("gap_s", gap_s)):
            if not value > 0:
                raise ValueError(f"{name} must be positive, got {value!r}")
        self._still_s = still_s
        self._moving_s = moving_s
        self._gap_s = gap_s
        self._text: str | None = None
        self._since: datetime | None = None
        self._seen: datetime | None = None  # the newest read that showed ``_text``
        self._stopped = False
        self._changed: tuple[str, datetime] | None = None  # one new text after a stop
        self.restarted_at: datetime | None = None

    def observe(self, text: str | None, at: datetime) -> str | None:
        if not text:
            return NO_CLOCK
        if self._stopped:
            state = self._observe_stopped(text, at)
            if text == self._text:  # also a new text that was just taken over
                self._seen = at
            return state
        if text != self._text or (at - self._seen).total_seconds() > self._gap_s:
            self._text, self._since, self._seen = text, at, at
            return MOVING
        self._seen = at
        still = (at - self._since).total_seconds()
        if still >= self._still_s:
            self._stopped = True
            return STOPPED
        return MOVING if still < self._moving_s else None

    def _observe_stopped(self, text: str, at: datetime) -> str | None:
        if text == self._text:
            self._changed = None  # the new text was a misread
            return None
        if self._changed is None:
            self._changed = (text, at)
            return None
        changed_text, changed_at = self._changed
        if text != changed_text:  # it changed again: it runs
            self.restarted_at = changed_at
            self._text, self._since, self._stopped, self._changed = text, at, False, None
            return MOVING
        if (at - changed_at).total_seconds() >= self._still_s:  # set back, and it stands
            self._text, self._since, self._changed = text, changed_at, None
        return None


class ClockWitness(Witness):
    """Reads the newest frame of ``feed`` each ``every_s`` and pulses the clock state.

    ``on_reply`` gets each model reply that came back (parsed or not), so the runner's spend
    meter counts the cost. ``now`` gives ``arrived_at``; it is injected so a test never sleeps.
    """

    name = NAME

    def __init__(
        self,
        feed: FrameFeedLike,
        vision: VisionBackend,
        *,
        every_s: float = EngineParams.clock_read_every_s,
        still_s: float = EngineParams.clock_still_s,
        moving_s: float = EngineParams.clock_moving_s,
        gap_s: float = EngineParams.clock_gap_s,
        on_reply: Callable[[VisionReply], object] | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.every_s = every_s
        self.still_s = still_s
        self.moving_s = moving_s
        self.gap_s = max(gap_s, 2 * every_s)  # one missed read is no gap, at any read period
        self._feed = feed
        self._vision = vision
        self._on_reply = on_reply
        self._now = now or (lambda: datetime.now(UTC))
        self._tracker = ClockTracker(still_s, moving_s=moving_s, gap_s=self.gap_s)
        self._last_frame_at: datetime | None = None

    def step(self) -> Pulse | None:
        """One read. The pulse for it, or None: no new frame, or nothing new to say.

        A frame that was read before is skipped: a stalled feed must not look like a stopped
        clock. A model error or an unreadable reply gives a ``clock_error`` pulse and keeps the
        state. Any other error is a bug and goes up to the group.
        """
        frames = self._feed.latest(1, 0.0)
        if not frames or frames[-1].taken_at == self._last_frame_at:
            return None
        frame = frames[-1]
        self._last_frame_at = frame.taken_at
        try:
            reply = self._vision.ask(frame.jpeg, fast_frame_prompt(), "fast")
            if self._on_reply is not None:
                self._on_reply(reply)
            reading = parse_frame(reply.text, frame.taken_at)
        except VisionError as exc:
            return self._pulse(ERROR_KIND, {"error": type(exc).__name__}, frame.taken_at)
        text = reading.clock.text if reading.clock is not None else None
        state = self._tracker.observe(text, frame.taken_at)
        if state is None:
            return None
        value = {}
        if state == MOVING and self._tracker.restarted_at is not None:
            value[RESTARTED_AT_KEY] = iso(self._tracker.restarted_at)
        return self._pulse(state, value, frame.taken_at)

    def run(self, emit: Emit, stop: threading.Event) -> None:
        while not stop.is_set():
            pulse = self.step()
            if stop.is_set():
                return  # the stop came during the read (a slow model call): emit nothing late
            if pulse is not None:
                emit(pulse)
            stop.wait(self.every_s)

    def _pulse(self, kind: str, value: dict, frame_at: datetime) -> Pulse:
        return Pulse(
            witness=NAME, kind=kind, value=value, frame_at=frame_at, arrived_at=self._now()
        )


def clock_factory(
    feed: FrameFeedLike,
    vision: VisionBackend,
    params: EngineParams | None = None,
    *,
    on_reply: Callable[[VisionReply], object] | None = None,
    now: Callable[[], datetime] | None = None,
) -> WitnessFactory:
    """A zero-argument factory for ``WitnessRegistry.register(NAME, ...)``; the runner builds it."""
    numbers = params or EngineParams()

    def build() -> ClockWitness:
        return ClockWitness(
            feed,
            vision,
            every_s=numbers.clock_read_every_s,
            still_s=numbers.clock_still_s,
            moving_s=numbers.clock_moving_s,
            gap_s=numbers.clock_gap_s,
            on_reply=on_reply,
            now=now,
        )

    return build
