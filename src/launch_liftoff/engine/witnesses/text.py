"""The on-screen text witness (build unit U14). No Django import.

Each ``text_read_every_s`` (guess G5: 5 s) it sends the newest frame to the fast tier and pulses
what the picture says: ``scrub_card``, ``hold_card`` and the strings seen. It decides nothing
(D8). A card that gives a new time on the same day is a hold card, not a scrub card (the lesson
of Tasks#1862 item 1); the prompt says so, and the witness also corrects a reply that flags both.

The pulse of a read: witness ``text``, kind ``text``, ``frame_at`` the time of the frame,
``arrived_at`` the time of the answer, value
``{"scrub_card": bool, "hold_card": bool, "strings": [str, ...]}``. A read with no text gives
all false and no strings. A read that fails gives one ``error`` pulse (value ``error`` and
``message``, as the witness group's) and the witness goes on with the next frame.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from typing import Any

from launch_liftoff.engine.feeds import FrameFeedLike
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.prompts_text import NEW_TIME_KEY, text_frame_prompt
from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.engine.registry import WitnessFactory, WitnessRegistry
from launch_liftoff.engine.witness import ERROR_KIND, Emit, Witness
from launch_liftoff.errors import VisionError
from launch_liftoff.parse import extract_json, parse_frame
from launch_liftoff.types import Frame, VisionBackend, VisionReply

__all__ = ["KIND", "NAME", "TextWitness", "register_text_witness", "text_witness_factory"]

log = logging.getLogger(__name__)

NAME = "text"
KIND = "text"
MAX_TOKENS = 400  # the reply is a short JSON object
_MESSAGE_LIMIT = 200


def _same_day_new_time(text: str) -> bool:
    """True when the reply says the card gives a new time on the same day."""
    data = extract_json(text)
    if isinstance(data, dict) and isinstance(data.get("tiles"), list) and data["tiles"]:
        data = data["tiles"][0]
    return isinstance(data, dict) and data.get(NEW_TIME_KEY) is True


class TextWitness(Witness):
    """Reads the newest frame each ``every_s`` seconds. One thread; no Django.

    ``clock`` is injected (default: the UTC wall clock) so a test never sleeps. ``every_s``
    defaults to ``EngineParams().text_read_every_s``. ``on_reply`` gets each model reply that
    came back (parsed or not), so the runner's spend meter counts the cost.
    """

    name = NAME

    def __init__(
        self,
        feed: FrameFeedLike,
        vision: VisionBackend,
        every_s: float | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
        on_reply: Callable[[VisionReply], object] | None = None,
    ) -> None:
        if every_s is None:
            every_s = EngineParams().text_read_every_s
        if isinstance(every_s, bool) or not every_s > 0:
            raise ValueError(f"every_s must be a positive number, got {every_s!r}")
        self.every_s = float(every_s)
        self._feed = feed
        self._vision = vision
        self._clock = clock or (lambda: datetime.now(UTC))
        self._on_reply = on_reply
        self._last_frame_at: datetime | None = None

    def run(self, emit: Emit, stop: threading.Event) -> None:
        """Read, then wait out the rest of the period, until ``stop`` is set."""
        while not stop.is_set():
            started = self._clock()
            self.read_once(emit)
            spent = (self._clock() - started).total_seconds()
            if stop.wait(max(0.0, self.every_s - spent)):
                return

    def read_once(self, emit: Emit) -> bool:
        """Read the newest frame if it is newer than the last one read. Return True if it read.

        Emits one pulse for the read: the text pulse, or an ``error`` pulse when the read failed.
        A frame is tried once; a failed read is not repeated on the same frame.
        """
        frames = self._feed.latest(1, 0.0)
        if not frames:
            return False
        frame = frames[-1]
        if self._last_frame_at is not None and frame.taken_at <= self._last_frame_at:
            return False
        self._last_frame_at = frame.taken_at
        try:
            emit(self._read(frame))
        except VisionError as exc:
            log.warning("text read failed: %s", exc)
            emit(self._error_pulse(frame, exc))
        return True

    def _read(self, frame: Frame) -> Pulse:
        reply = self._vision.ask(frame.jpeg, text_frame_prompt(), "fast", max_tokens=MAX_TOKENS)
        if self._on_reply is not None:
            self._on_reply(reply)
        reading = parse_frame(reply.text, frame.taken_at)
        hold, scrub = reading.hold_card, reading.scrub_card
        if _same_day_new_time(reply.text):
            hold, scrub = True, False
        return self._pulse(
            frame,
            KIND,
            {"scrub_card": scrub, "hold_card": hold, "strings": list(reading.overlay_text)},
        )

    def _error_pulse(self, frame: Frame, exc: Exception) -> Pulse:
        value = {"error": type(exc).__name__, "message": str(exc)[:_MESSAGE_LIMIT]}
        return self._pulse(frame, ERROR_KIND, value)

    def _pulse(self, frame: Frame, kind: str, value: dict[str, Any]) -> Pulse:
        return Pulse(
            witness=NAME,
            kind=kind,
            value=value,
            frame_at=frame.taken_at,
            arrived_at=self._clock(),
        )


def text_witness_factory(
    feed: FrameFeedLike,
    vision: VisionBackend,
    every_s: float | None = None,
    *,
    clock: Callable[[], datetime] | None = None,
    on_reply: Callable[[VisionReply], object] | None = None,
) -> WitnessFactory:
    """A zero-argument factory for the registry."""
    return partial(TextWitness, feed, vision, every_s, clock=clock, on_reply=on_reply)


def register_text_witness(
    registry: WitnessRegistry,
    feed: FrameFeedLike,
    vision: VisionBackend,
    every_s: float | None = None,
    *,
    clock: Callable[[], datetime] | None = None,
    on_reply: Callable[[VisionReply], object] | None = None,
    replace: bool = False,
) -> None:
    """Register the witness under ``"text"``. The runner calls this once for each watch, with
    the feed and the vision backend of that watch."""
    registry.register(
        NAME,
        text_witness_factory(feed, vision, every_s, clock=clock, on_reply=on_reply),
        replace=replace,
    )
