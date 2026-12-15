"""The light and motion witnesses (build unit U22; design D8, D17, P17). No Django import.

Two wires watch the 5-frames-a-second feed and pulse ``light`` and ``motion`` as ``on`` or off
about once a second. They take no part in the liftoff call (P4); ``COUNTDOWN`` reads them only to
keep the mode open (P17). The code is the frozen wire code of Tasks#1864 (``wires.py`` and
``features.py`` of that test), written as a stream: one frame in, one yes or no out. Every number
below is the frozen number.

* **Camera cut.** The 64x36 grey picture differs from the one before by a mean of at least
  ``CUT_DIFF`` and its structure correlation is below ``CUT_NCC``. A flame flash alone is not a
  cut. After a cut no wire may fire for ``CUT_HOLDOFF_FRAMES`` frames and the light baseline
  starts again.
* **Light.** The share of pixels at grey ``LIGHT_BRIGHT_GREY`` or more (middle band of the
  picture), or the mean grey, jumps over the median of the last 30 s (the newest 1 s left out),
  and holds for ``LIGHT_SUSTAIN_FRAMES`` frames.
* **Motion.** Farneback flow at 160x90: the share of the frame moving up, and the median upward
  flow of the moving pixels, hold for ``MOTION_SUSTAIN_FRAMES`` frames.
* **Fire and hold.** A wire fires once and then needs ``REARM_FRAMES`` frames with its condition
  off. The witness holds the wire *on* for ``HOLD_S`` seconds of frame time after it fires
  (guess G15) and pulses the state each ``PULSE_EVERY_S`` seconds of frame time.

The pulse is ``witness`` and ``kind`` both ``light`` (or ``motion``), with ``{"on": bool}``.

**Blind.** While the wire feed is stalled or has ended, no frame comes and no state pulse can.
The witness then pulses ``light.blind`` (or ``motion.blind``) at once, again when the state
changes (``stalled`` to ``ended``), and then each ``BLIND_EVERY_S`` of wall time. The value is
``{"state": "stalled" | "ended", "since": <frame time of the last frame, or null>}``
and the pulse has the wall time as its frame time (like a tick, so it stays in the decider
window). A wire is blind from its newest blind pulse until a state pulse follows. The tree does
not read a blind wire as off (``trees/countdown.py``). A feed with no ``health`` and no
``ended`` flag (a replay) never pulses blind.

``numpy`` and ``opencv-python-headless`` come with the optional extra ``wires`` (guess G16). This
module imports without them; building a detector or a witness without them raises
``WiresUnavailableError``. The witness thread never touches the Django database.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol

from launch_liftoff.engine.feeds import ENDED, OK, FrameFeedLike
from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.engine.registry import WitnessFactory
from launch_liftoff.engine.witness import Emit, Witness
from launch_liftoff.timeutil import iso
from launch_liftoff.types import Frame

log = logging.getLogger(__name__)

__all__ = [
    "BASE_GAP_FRAMES",
    "BASE_MIN_FRAMES",
    "BASE_WINDOW_FRAMES",
    "BLIND_EVERY_S",
    "CUT_DIFF",
    "CUT_HOLDOFF_FRAMES",
    "CUT_NCC",
    "FPS",
    "HOLD_S",
    "LIGHT_BRIGHT_GREY",
    "LIGHT_JUMP_MEAN",
    "LIGHT_JUMP_REL",
    "LIGHT_JUMP_SHARE",
    "LIGHT_NAME",
    "LIGHT_SUSTAIN_FRAMES",
    "MOTION_NAME",
    "MOTION_SUSTAIN_FRAMES",
    "MOTION_UP_SHARE",
    "MOTION_VY_MEDIAN",
    "PULSE_EVERY_S",
    "REARM_FRAMES",
    "Detector",
    "LightDetector",
    "LightWitness",
    "MotionDetector",
    "MotionWitness",
    "WireWitness",
    "WiresUnavailableError",
    "blind_kind",
    "light_factory",
    "motion_factory",
    "wires_installed",
]

LIGHT_NAME = "light"
MOTION_NAME = "motion"
BLIND_SUFFIX = ".blind"  # the pulse kind of a wire whose feed is stalled or ended: ``light.blind``


def blind_kind(name: str) -> str:
    """The kind of the pulse that says wire ``name`` is blind."""
    return name + BLIND_SUFFIX


# --- the frozen numbers of Tasks#1864 (``P`` in its wires.py, ``frame_features`` in features.py)
FPS = 5  # frames a second the numbers below are counted in
CUT_DIFF = 12.0  # mean grey difference of two 64x36 pictures (cut_thr)
CUT_NCC = 0.6  # ... and structure correlation below this (cut_ncc)
CUT_HOLDOFF_FRAMES = 15  # 3.0 s: no wire fires after a cut (cut_holdoff)
BASE_WINDOW_FRAMES = 150  # 30 s of history for the light baseline (base_win)
BASE_GAP_FRAMES = 5  # 1.0 s: the newest history is left out of the baseline (base_gap)
BASE_MIN_FRAMES = 25  # 5.0 s of history since the last cut before light may fire (base_min)
LIGHT_BRIGHT_GREY = 200  # a bright pixel has at least this grey (b200)
LIGHT_JUMP_SHARE = 0.006  # jump of the bright share over the baseline, at least (light_b200)
LIGHT_JUMP_REL = 0.25  # ... and at least this fraction of the baseline (light_rel)
LIGHT_JUMP_MEAN = 40.0  # or a jump of the mean grey of this much (light_mean)
LIGHT_SUSTAIN_FRAMES = 5  # the condition holds this many frames, 1.0 s (light_sustain)
MOTION_UP_SHARE = 0.02  # share of the frame moving up (mot_vyup)
MOTION_VY_MEDIAN = -0.5  # median vertical flow of the moving pixels, at most (mot_vy)
MOTION_SUSTAIN_FRAMES = 6  # the condition holds this many frames, 1.2 s (mot_sustain)
REARM_FRAMES = 15  # 3.0 s with the condition off before a wire fires again (rearm)

# Frozen inside ``frame_features``: sizes and the flow settings.
_GREY_SIZE = (320, 180)  # (width, height) every frame is cut to before any number is taken
_BAND = (0.08, 0.88)  # brightness uses these rows: it skips the logo strip and the HUD
_CUT_SIZE = (64, 36)
_FLOW_SIZE = (160, 90)
_FLOW_ROWS = (7, 79)
_FLOW_ARGS = (0.5, 2, 9, 2, 5, 1.1, 0)  # pyramid scale, levels, window, iterations, poly_n, sigma
_MOVING_PX = 0.6  # a pixel moves when its flow is above this
_MOVING_MIN_PIXELS = 30  # the median needs more moving pixels than this

# --- the witness layer (not frozen by Tasks#1864) ---
HOLD_S = 3.0  # a fired wire stays on this long (guess G15, the Tasks#1865 worker's choice)
PULSE_EVERY_S = 1.0  # frame seconds between two pulses of one wire
# Wall seconds between two blind pulses of one wire (a change of state pulses at once). The decider
# window is 30 s, so the newest blind pulse is never older than this and two or three stay in it.
BLIND_EVERY_S = 10.0
_POLL_S = 0.2  # wall seconds between two looks at the feed
_READ_ALL = 10_000  # a poll reads every frame the feed holds, so a burst or a slow turn loses none


class _Unread:
    """The type of ``_UNREAD``: no feed state was given, so read it."""


_UNREAD = _Unread()


class WiresUnavailableError(ImportError):
    """``numpy`` or ``opencv-python-headless`` is not installed (the ``wires`` extra)."""


def wires_installed() -> bool:
    """True when the optional extra ``wires`` is there (``numpy`` and ``cv2``). It imports
    nothing: a host or the runner asks it before it builds a wire."""
    return all(importlib.util.find_spec(name) is not None for name in ("numpy", "cv2"))


def _load() -> tuple[Any, Any]:
    try:
        import cv2
        import numpy
    except ImportError as exc:
        raise WiresUnavailableError(
            "the light and motion wires need numpy and opencv-python-headless: "
            "install django-launch-liftoff[wires]"
        ) from exc
    return numpy, cv2


class Detector(Protocol):
    """One wire. ``update`` takes the next frame, in order; True when the wire fires on it."""

    def update(self, jpeg: bytes) -> bool: ...


class _Edge:
    """Fire when a condition has held ``sustain`` frames and the wire is armed (frozen ``_edges``).

    A blocked frame resets the run and changes nothing else. A wire re-arms after ``REARM_FRAMES``
    frames with the condition off.
    """

    def __init__(self, sustain: int) -> None:
        self._sustain = sustain
        self._run = 0
        self._off = REARM_FRAMES  # armed at the start
        self._armed = True

    def step(self, condition: bool, blocked: bool) -> bool:
        if blocked:
            self._run = 0
            return False
        if condition:
            self._run += 1
            self._off = 0
        else:
            self._run = 0
            self._off += 1
            if self._off >= REARM_FRAMES:
                self._armed = True
        if self._run >= self._sustain and self._armed:
            self._armed = False
            return True
        return False


class _Pictures:
    """Decodes a frame and tells a camera cut. One for each detector, so none shares state."""

    def __init__(self) -> None:
        self.np, self.cv2 = _load()
        self._prev_small: Any = None
        self._blocked_left = 0

    def observe(self, jpeg: bytes) -> tuple[Any, bool, bool] | None:
        """For the next frame: its grey picture, whether it is a cut, whether a cut holds the
        wire off. None when the bytes are not a picture."""
        grey = self.grey(jpeg)
        if grey is None:
            return None
        cut = self.is_cut(grey)
        return grey, cut, self.blocked(cut)

    def grey(self, jpeg: bytes) -> Any | None:
        """The 320x180 grey picture, or None when the bytes are not a picture."""
        np, cv2 = self.np, self.cv2
        picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if picture is None:
            return None
        return cv2.resize(picture, _GREY_SIZE, interpolation=cv2.INTER_AREA)

    def is_cut(self, grey: Any) -> bool:
        """True for a camera cut; also starts the hold-off. Call once for each frame."""
        np, cv2 = self.np, self.cv2
        small = cv2.resize(grey, _CUT_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
        prev, self._prev_small = self._prev_small, small
        if prev is None:
            return False
        diff = float(np.abs(small - prev).mean())
        a = small - small.mean()
        b = prev - prev.mean()
        den = float(np.sqrt((a * a).sum() * (b * b).sum()))
        ncc = float((a * b).sum() / den) if den > 1e-6 else 1.0
        return diff >= CUT_DIFF and ncc < CUT_NCC

    def blocked(self, cut: bool) -> bool:
        """True while a cut holds the wire off (the cut frame and the ones after it)."""
        if cut:
            self._blocked_left = CUT_HOLDOFF_FRAMES
        if self._blocked_left > 0:
            self._blocked_left -= 1
            return True
        return False


class LightDetector:
    """The light wire: bright share or mean grey over a 30 s median baseline."""

    def __init__(self) -> None:
        self._pictures = _Pictures()
        self._np = self._pictures.np
        self._history: deque[tuple[float, float]] = deque(maxlen=BASE_WINDOW_FRAMES)
        self._edge = _Edge(LIGHT_SUSTAIN_FRAMES)

    def update(self, jpeg: bytes) -> bool:
        seen = self._pictures.observe(jpeg)
        if seen is None:
            return False
        grey, cut, blocked = seen
        if cut:
            self._history.clear()  # the baseline starts again; the cut frame is not in it
        share, mean = self._measure(grey)
        condition = self._jump(share, mean)
        if not cut:
            self._history.append((share, mean))
        return self._edge.step(condition, blocked)

    def _measure(self, grey: Any) -> tuple[float, float]:
        h = grey.shape[0]
        band = grey[int(h * _BAND[0]) : int(h * _BAND[1])]
        return float((band >= LIGHT_BRIGHT_GREY).mean()), float(band.mean())

    def _jump(self, share: float, mean: float) -> bool:
        older = list(self._history)[: max(0, len(self._history) - BASE_GAP_FRAMES)]
        if len(older) < BASE_MIN_FRAMES:
            return False
        base_share = float(self._np.median([s for s, _ in older]))
        base_mean = float(self._np.median([m for _, m in older]))
        return (share - base_share >= max(LIGHT_JUMP_SHARE, LIGHT_JUMP_REL * base_share)) or (
            mean - base_mean >= LIGHT_JUMP_MEAN
        )


class MotionDetector:
    """The motion wire: dense upward flow at 160x90."""

    def __init__(self) -> None:
        self._pictures = _Pictures()
        self._np, self._cv2 = self._pictures.np, self._pictures.cv2
        self._prev_flow_in: Any = None
        self._edge = _Edge(MOTION_SUSTAIN_FRAMES)

    def update(self, jpeg: bytes) -> bool:
        seen = self._pictures.observe(jpeg)
        if seen is None:
            return False
        grey, cut, blocked = seen
        condition = self._upward(grey)
        return self._edge.step(condition, blocked)

    def _upward(self, grey: Any) -> bool:
        np, cv2 = self._np, self._cv2
        small = cv2.resize(grey, _FLOW_SIZE, interpolation=cv2.INTER_AREA)
        prev, self._prev_flow_in = self._prev_flow_in, small
        if prev is None:
            return False
        flow = cv2.calcOpticalFlowFarneback(prev, small, None, *_FLOW_ARGS)
        rows = slice(*_FLOW_ROWS)
        vy = flow[rows, :, 1]
        moving = np.hypot(flow[rows, :, 0], vy) > _MOVING_PX
        median = float(np.median(vy[moving])) if int(moving.sum()) > _MOVING_MIN_PIXELS else 0.0
        up_share = float((vy < -_MOVING_PX).mean())
        return up_share >= MOTION_UP_SHARE and median <= MOTION_VY_MEDIAN


class WireWitness(Witness):
    """Reads each new frame of ``feed`` in order, and pulses one wire's state each second.

    ``detector`` is built by the subclass unless a test passes its own. The state is *on* from
    the frame time the wire fires until ``hold_s`` later. Time is frame time only: the witness
    never reads a wall clock except for ``arrived_at`` (``now``), which a test injects.
    """

    name = ""

    def __init__(
        self,
        feed: FrameFeedLike,
        detector: Detector,
        *,
        hold_s: float = HOLD_S,
        pulse_every_s: float = PULSE_EVERY_S,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._feed = feed
        self._detector = detector
        self.hold_s = hold_s
        self.pulse_every_s = pulse_every_s
        self._now = now or (lambda: datetime.now(UTC))
        self._seen: datetime | None = None
        self._fired_at: datetime | None = None
        self._pulsed_at: datetime | None = None
        self._last_on = False  # what the last pulse said
        self._blind_at: datetime | None = None  # wall time of the last blind pulse
        self._blind_state: str | None = None  # the state that pulse said
        self._was_blind = False  # the feed was blind at the last look

    def pulses(self, feed_state: str | None | _Unread = _UNREAD) -> list[Pulse]:
        """Take every frame that is new since the last call, in order, and give each pulse that
        falls due. A pulse falls due (a) when ``pulse_every_s`` of frame time has passed since the
        last pulse, however the frames arrive (a group of 25 frames at 5 a second gives 5 pulses,
        1.0 s apart in frame time), or (b) on a frame where the wire fires while the last pulse
        said off: it is reported at once, with that frame's time and ``on``. Later fires inside
        the hold add no pulse (the cadence pulses say ``on`` until the hold ends), so a run of
        fires costs one extra pulse. The cadence counts from the last pulse. Frame time and frame
        order alone decide, so the same frames give the same pulses one by one or in a group."""
        out: list[Pulse] = []
        self._note_recovery(self._feed_state() if feed_state is _UNREAD else feed_state)
        for frame in self._new_frames():
            self._seen = frame.taken_at
            fired = self._detector.update(frame.jpeg)
            if fired:
                self._fired_at = frame.taken_at
            cadence = (
                self._pulsed_at is None
                or (frame.taken_at - self._pulsed_at).total_seconds() >= self.pulse_every_s
            )
            if not (cadence or (fired and not self._last_on)):
                continue
            self._pulsed_at = frame.taken_at
            self._last_on = (
                self._fired_at is not None
                and (frame.taken_at - self._fired_at).total_seconds() < self.hold_s
            )
            out.append(
                Pulse(
                    witness=self.name,
                    kind=self.name,
                    value={"on": self._last_on},
                    frame_at=frame.taken_at,
                    arrived_at=self._now(),
                )
            )
        return out

    def _note_recovery(self, feed_state: str | None) -> None:
        """When the feed is fine again after being blind, the first frame gives a state pulse at
        once (the cadence starts over), so the tree sees the wire is no longer blind without
        waiting up to ``pulse_every_s`` of frame time. The stamps of a feed that was opened again
        rise past the newest one read (``sources/ytdlp.py``, ``_FrameStamper``), so no frame is
        lost to ``_seen``."""
        blind = feed_state is not None
        if self._was_blind and not blind:
            self._pulsed_at = None
            self._blind_at = self._blind_state = None
        self._was_blind = blind

    def blind_pulse(self, feed_state: str | None | _Unread = _UNREAD) -> Pulse | None:
        """A ``<name>.blind`` pulse when the feed is stalled or ended and its state changed or
        ``BLIND_EVERY_S`` of wall time has passed since the last one; else None. Call it after
        ``pulses()``, so every frame that came is read first and ``since`` is the time of the last
        frame the wire saw."""
        state = self._feed_state() if feed_state is _UNREAD else feed_state
        if state is None:
            self._blind_at = self._blind_state = None
            return None
        now = self._now()
        if (
            self._blind_at is not None
            and state == self._blind_state
            and (now - self._blind_at).total_seconds() < BLIND_EVERY_S
        ):
            return None
        self._blind_at, self._blind_state = now, state
        return Pulse(
            witness=self.name,
            kind=blind_kind(self.name),
            value={"state": state, "since": None if self._seen is None else iso(self._seen)},
            frame_at=now,
            arrived_at=now,
        )

    def _feed_state(self) -> str | None:
        """``stalled`` or ``ended`` when the feed is blind, None when it is fine. A feed with no
        ``health`` (a replay feed, a test double) falls back to its ``ended`` flag."""
        health = getattr(self._feed, "health", None)
        if callable(health):
            state = health().state
            return None if state == OK else state
        return ENDED if getattr(self._feed, "ended", False) else None

    def step(self) -> Pulse | None:
        """``pulses()`` for a caller that wants one: the newest pulse due, or None. A caller that
        reads a group of frames in one call loses the older pulses of that group; ``run`` uses
        ``pulses()`` and loses none."""
        return next(iter(reversed(self.pulses())), None)

    def _new_frames(self) -> list[Frame]:
        # Known limit: a frame stamped at or before the newest one seen is never read, so a stream
        # time that steps back blinds the wire for that span.
        frames = self._feed.latest(_READ_ALL, 0.0)
        if self._seen is None:
            return frames
        return [f for f in frames if f.taken_at > self._seen]

    def run(self, emit: Emit, stop: threading.Event) -> None:
        warned = False
        while not stop.is_set():
            state = self._feed_state()  # read once a poll: both calls see the same state
            for pulse in self.pulses(state):
                emit(pulse)
            blind = self.blind_pulse(state)
            if blind is not None:
                emit(blind)
            stop.wait(_POLL_S)
            # ``ended`` is not on the ``FrameFeedLike`` protocol (it lives in engine/feeds.py, which
            # another task owns), so read it with ``getattr``. No warning at a normal stop.
            if not warned and not stop.is_set() and getattr(self._feed, "ended", False):
                warned = True  # the watch goes on with the looks; this wire sends nothing more
                log.warning("the wire feed of %s ended; the wire sends nothing more", self.name)


class LightWitness(WireWitness):
    name = LIGHT_NAME

    def __init__(self, feed: FrameFeedLike, detector: Detector | None = None, **kwargs: Any):
        super().__init__(feed, detector or LightDetector(), **kwargs)


class MotionWitness(WireWitness):
    name = MOTION_NAME

    def __init__(self, feed: FrameFeedLike, detector: Detector | None = None, **kwargs: Any):
        super().__init__(feed, detector or MotionDetector(), **kwargs)


def light_factory(
    feed: FrameFeedLike, *, now: Callable[[], datetime] | None = None
) -> WitnessFactory:
    """A zero-argument factory for ``WitnessRegistry.register(LIGHT_NAME, ...)``."""
    return lambda: LightWitness(feed, now=now)


def motion_factory(
    feed: FrameFeedLike, *, now: Callable[[], datetime] | None = None
) -> WitnessFactory:
    """A zero-argument factory for ``WitnessRegistry.register(MOTION_NAME, ...)``."""
    return lambda: MotionWitness(feed, now=now)
