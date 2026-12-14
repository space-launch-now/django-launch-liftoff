"""A scripted launch for the tests that need a spec, a clock and a frame source. No real
frame, no live call.

``timeline`` says what a webcast would show at each second (relative to NET). ``Rig`` builds
stub frames every 5 s and a ``FileFrameSource`` on a simulated clock. It holds no vision backend
(the modes runner is tested with scripted witnesses, see ``tests/engine/test_runner.py``). Time
moves only when the watch sleeps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from launch_liftoff.sources.file import FileFrameSource
from launch_liftoff.testing import stub_frame
from launch_liftoff.types import Deps, LaunchSpec, Notification, StreamRef

NET = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)
EVERY = 5


@dataclass(frozen=True)
class Look:
    state: str
    clock: str | None = None
    card: bool = False
    hold_card: bool = False


def _clock_text(seconds: int) -> str:
    sign = "-" if seconds < 0 else "+"
    a = abs(seconds)
    return f"T{sign}{a // 3600:02d}:{a % 3600 // 60:02d}:{a % 60:02d}"


def timeline(*, hold=None, never_lifts=False, scrub_after=None, clock_gone_after=None, clock=True):
    """Return ``look(t)``.

    ``hold=(h0, h1)`` stops the clock between those seconds from NET and shows a hold card
    (``h1`` may be None for a hold that never ends); the real liftoff is then ``h1 - h0``
    seconds after NET. ``never_lifts`` keeps the rocket on the pad. ``scrub_after`` shows a
    scrub card from that second. ``clock_gone_after`` hides the clock from that second;
    ``clock=False`` never shows one (the rules must not need it).
    """

    def look(t: datetime) -> Look:
        s = int((t - NET).total_seconds())
        eff = s
        held = False
        if hold is not None:
            h0, h1 = hold
            if s >= h0 and (h1 is None or s < h1):
                eff, held = h0, True
            elif h1 is not None and s >= h1:
                eff = s - (h1 - h0)
        card = scrub_after is not None and s >= scrub_after
        gone = not clock or (clock_gone_after is not None and s >= clock_gone_after)
        text = None if gone else _clock_text(eff)
        if never_lifts:
            return Look("pad", text if eff < 0 else None, card, held)
        if eff >= 0:
            return Look("rising" if eff < 10 else "flying", text, card, held)
        if eff > -3:
            return Look("ignition", text, card, held)
        return Look("pad", text, card, held)

    return look


@dataclass
class Rig:
    """One simulated watch: clock, frames, stream source, deps and the notices."""

    look: object
    start_s: float = -90
    end_s: float = 240
    streams: tuple = ()
    kind: str = "youtube"
    simulate_live: bool = True
    started_before: timedelta = timedelta(minutes=20)
    now: datetime = field(init=False)
    sent: list[Notification] = field(default_factory=list)

    def __post_init__(self):
        self.now = NET + timedelta(seconds=self.start_s)
        first = int(self.start_s - 600) // EVERY * EVERY
        frames = [
            stub_frame(NET + timedelta(seconds=s), self.look(NET + timedelta(seconds=s)).state)
            for s in range(first, int(self.end_s) + 1, EVERY)
        ]
        self.source = FileFrameSource(
            frames,
            self.clock,
            kind=self.kind,
            simulate_live=self.simulate_live,
            started_at=NET - self.started_before,
        )
        self.deps = Deps(
            frame_sources=[self.source],
            vision=object(),
            clock=self.clock,
            notifier=self.sent.append,
        )
        self.deps.state["test_sleep"] = self.sleep

    def clock(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)

    def spec(self, **over) -> LaunchSpec:
        fields = {
            "key": "launch-1",
            "name": "Test Launch",
            "net": NET,
            "window_start": NET,
            "window_end": NET + timedelta(minutes=10),
            "open": True,
            "streams": self.streams
            or (StreamRef(kind=self.kind, url="https://example.invalid/l"),),
        }
        fields.update(over)
        return LaunchSpec(**fields)

    @property
    def kinds(self) -> list[str]:
        return [n.kind for n in self.sent]
