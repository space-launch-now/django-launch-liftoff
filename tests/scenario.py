"""A scripted launch for the watch tests. No real frame, no live call.

``timeline`` says what a webcast would show at each second (relative to NET). ``Rig`` builds
stub frames every 5 s, a ``FileFrameSource`` on a simulated clock, and ``TruthVision``, a vision
backend that answers from the same timeline. Time moves only when the watch sleeps.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from launch_liftoff.parse import parse_clock
from launch_liftoff.sources.file import FileFrameSource
from launch_liftoff.testing import (
    TranscriptFrameSource,
    TranscriptTranscriber,
    stub_frame,
    tiles_reply,
)
from launch_liftoff.types import (
    Deps,
    LaunchSpec,
    Notification,
    Segment,
    StreamRef,
    Tier,
    TileReading,
    VisionReply,
)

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


def _speech_reply(prompt: str) -> str:
    """A stand-in for the strong model's read of the speech: it looks for a few exact words
    in the transcript part of the prompt (after ``Transcript:``)."""
    text = prompt.split("Transcript:", 1)[-1].lower()
    reply = {
        "lifted_off": "and liftoff" in text,
        "lifted_quote": "and liftoff",
        "called_off": "we are scrubbing today" in text,
        "quote": "we are scrubbing today",
        "hold": "hold, hold, hold" in text,
        "hold_quote": "hold, hold, hold",
        "resumed": "we are resuming the count" in text,
        "resumed_quote": "we are resuming the count",
    }
    return json.dumps(reply)


class TruthVision:
    """Answers each call from the timeline, for the frames the stream shows at the clock."""

    def __init__(self, clock, look, *, strong=None, tokens=(1000, 100), transcript_reply=None):
        self.clock = clock
        self.look = look
        self.strong = strong or look
        self.tokens = tokens
        self.transcript_reply = transcript_reply
        self.calls: list[tuple[str, int]] = []
        self.replies: list[dict] = []  # what a recording of this run would hold

    def _times(self, n: int) -> list[datetime]:
        now = self.clock()
        k = int((now - NET).total_seconds() // EVERY)
        newest = NET + timedelta(seconds=EVERY * k)
        return [newest - timedelta(seconds=EVERY * i) for i in range(n - 1, -1, -1)]

    def ask(self, image: bytes, prompt: str, tier: Tier) -> VisionReply:
        model = "claude-haiku-5-5" if tier == "fast" else "claude-sonnet-5-5"
        if not image:  # the transcript prompt
            self.calls.append((tier, 0))
            text = self.transcript_reply or _speech_reply(prompt)
            return self._reply(text, model)
        match = re.search(r"contact sheet of (\d+) frames", prompt)
        n = int(match.group(1)) if match else 1
        source = self.look if tier == "fast" else self.strong
        readings = []
        for t in self._times(n):
            seen = source(t)
            readings.append(
                TileReading(
                    taken_at=t,
                    state=seen.state,
                    clock=parse_clock(seen.clock),
                    scrub_card=seen.card,
                    hold_card=seen.hold_card,
                )
            )
        self.calls.append((tier, n))
        return self._reply(tiles_reply(readings), model)

    def _reply(self, text: str, model: str) -> VisionReply:
        self.replies.append(
            {"text": text, "tokens_in": self.tokens[0], "tokens_out": self.tokens[1]}
        )
        return VisionReply(text, *self.tokens, model)


@dataclass
class Rig:
    """One simulated watch: clock, frames, stream source, vision, deps and the notices."""

    look: object
    start_s: float = -90
    end_s: float = 240
    streams: tuple = ()
    kind: str = "youtube"
    simulate_live: bool = True
    started_before: timedelta = timedelta(minutes=20)
    transcriber: object = None
    speech: tuple = ()  # (seconds from NET, text): speech played as if live, no look-ahead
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
        self.vision = TruthVision(self.clock, self.look)
        sources = [self.source]
        transcriber = self.transcriber
        if self.speech:
            segments = [Segment(sec - 2, sec, text) for sec, text in self.speech]
            transcriber = TranscriptTranscriber(segments, NET, self.clock)
            sources = [TranscriptFrameSource(self.source, self.clock)]
        self.deps = Deps(
            frame_sources=sources,
            vision=self.vision,
            clock=self.clock,
            transcriber=transcriber,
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

    def watch(self, spec=None, deps=None, **kw):
        from launch_liftoff.services import watch_launch

        spec = spec or self.spec()
        return watch_launch(
            lambda: spec, deps or self.deps, clock=self.clock, sleep=self.sleep, **kw
        )

    @property
    def kinds(self) -> list[str]:
        return [n.kind for n in self.sent]
