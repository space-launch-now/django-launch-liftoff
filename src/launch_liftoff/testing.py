"""Fakes for tests and replays: RecordedVision, FakeStream, FakeFrameSource, stub frames.

Nothing here makes a live call.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Hashable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from launch_liftoff.errors import StreamError, VisionError
from launch_liftoff.types import (
    AudioClip,
    Frame,
    LiveCheck,
    LiveStream,
    Segment,
    SpokenLanguage,
    StreamRef,
    Tier,
    TileReading,
    VisionReply,
)


class RecordedRepliesExhausted(VisionError):
    """RecordedVision was asked for more replies than it holds."""


def image_digest(image: bytes, prompt: str = "") -> str:
    """The key RecordedVision uses in digest mode: SHA-256 of the image (the prompt for text)."""
    return hashlib.sha256(image if image else prompt.encode()).hexdigest()


class RecordedVision:
    """Replay recorded replies.

    ``replies`` is a list (replayed in call order) or a dict keyed by ``image_digest`` (a value
    may be a list, which is replayed in order for repeated images). An entry is reply text, a
    ``VisionReply``, a ``(text, tokens_in, tokens_out)`` tuple, or an exception to raise.
    Running out of replies raises ``RecordedRepliesExhausted`` (a ``VisionError``).
    """

    def __init__(
        self,
        replies: Sequence[Any] | Mapping[str, Any],
        *,
        fast_model: str = "claude-haiku-5-5",
        strong_model: str = "claude-sonnet-5-5",
        tokens_in: int = 0,
        tokens_out: int = 0,
    ):
        self._by_order = None if isinstance(replies, Mapping) else list(replies)
        self._by_digest = (
            {k: (list(v) if isinstance(v, list) else [v]) for k, v in replies.items()}
            if isinstance(replies, Mapping)
            else None
        )
        self._models = {"fast": fast_model, "strong": strong_model}
        self._default_tokens = (tokens_in, tokens_out)
        self.calls: list[dict[str, Any]] = []

    def ask(
        self,
        image: bytes,
        prompt: str,
        tier: Tier,
        max_tokens: int | None = None,
        thinking: dict[str, Any] | None = None,
    ) -> VisionReply:
        digest = image_digest(image, prompt)
        self.calls.append({"digest": digest, "prompt": prompt, "tier": tier})
        if self._by_order is not None:
            if not self._by_order:
                raise RecordedRepliesExhausted("No recorded replies left")
            entry = self._by_order.pop(0)
        else:
            queue = self._by_digest.get(digest) if self._by_digest is not None else None
            if not queue:
                raise RecordedRepliesExhausted(f"No recorded reply for image {digest[:12]}")
            entry = queue.pop(0)
        if isinstance(entry, BaseException):
            raise entry
        if isinstance(entry, VisionReply):
            return entry
        if isinstance(entry, tuple):
            text, t_in, t_out = entry
            return VisionReply(text, t_in, t_out, self._models[tier])
        return VisionReply(str(entry), *self._default_tokens, self._models[tier])

    @property
    def remaining(self) -> int:
        if self._by_order is not None:
            return len(self._by_order)
        return sum(len(q) for q in (self._by_digest or {}).values())


class FakeStream:
    """A scripted ``LiveStream``.

    ``live_checks``: one ``LiveCheck`` per call; the last one repeats. The default is live.
    ``audio_script``: one clip (or None) per ``audio()`` call; None once it runs out.
    """

    def __init__(
        self,
        live_checks: Sequence[Any] | None = None,
        audio_script: Sequence[Any] = (),
    ):
        self._checks = list(live_checks) if live_checks is not None else [LiveCheck(live=True)]
        self._audio = list(audio_script)
        self.live_check_calls = 0
        self.audio_calls = 0
        self.closed = False

    def live_check(self) -> LiveCheck:
        self.live_check_calls += 1
        entry = self._checks.pop(0) if len(self._checks) > 1 else self._checks[0]
        if isinstance(entry, BaseException):
            raise entry
        return entry

    def audio(self, seconds: float) -> AudioClip | None:
        self.audio_calls += 1
        if not self._audio:
            return None
        entry = self._audio.pop(0)
        if isinstance(entry, BaseException):
            raise entry
        return entry

    def close(self) -> None:
        self.closed = True


class FakeFrameSource:
    """A ``FrameSource`` that hands out scripted streams, one per ``open`` call.

    ``streams`` may hold ``LiveStream`` objects or exceptions (raised by ``open``). The last
    entry repeats.
    """

    def __init__(self, streams: Sequence[Any], kind: str = "youtube"):
        self.kind = kind
        self._streams = list(streams)
        self.opened: list[StreamRef] = []

    def open(self, ref: StreamRef) -> LiveStream:
        self.opened.append(ref)
        entry = self._streams.pop(0) if len(self._streams) > 1 else self._streams[0]
        if isinstance(entry, BaseException):
            raise entry
        return entry


class FakeTranscriber:
    """A ``Transcriber`` that returns scripted segments (the last list repeats)."""

    def __init__(self, scripts: Sequence[Sequence[Segment]] = ((),)):
        self._scripts = [list(s) for s in scripts]
        self.clips: list[AudioClip] = []
        self.streams: list[Hashable] = []  # the ``stream`` of each call, in call order

    def transcribe(self, clip: AudioClip, *, stream: Hashable = None) -> list[Segment]:
        self.clips.append(clip)
        self.streams.append(stream)
        return list(self._scripts.pop(0) if len(self._scripts) > 1 else self._scripts[0])


class FakeLanguageTranscriber(FakeTranscriber):
    """A ``FakeTranscriber`` that also says what language it hears (``spoken_language``).

    ``verdicts`` is a list of ``SpokenLanguage``: each call to ``transcribe`` moves to the next
    one (the last repeats), so a test scripts a verdict that changes during a watch.
    """

    def __init__(
        self,
        scripts: Sequence[Sequence[Segment]] = ((),),
        verdicts: Sequence[SpokenLanguage] = (SpokenLanguage(),),
    ):
        super().__init__(scripts)
        self._verdicts = list(verdicts)
        self.asked: list[Hashable] = []  # the ``stream`` of each ``spoken_language`` call

    def spoken_language(self, stream: Hashable = None) -> SpokenLanguage:
        self.asked.append(stream)
        return self._verdicts[max(0, min(len(self.clips), len(self._verdicts)) - 1)]


def _recorded_entry(entry: Any) -> Any:
    if isinstance(entry, Mapping):
        return (str(entry["text"]), int(entry.get("tokens_in", 0)), int(entry.get("tokens_out", 0)))
    return entry


def recorded_vision_from_directory(recording: str | Path) -> RecordedVision:
    """Build ``RecordedVision`` from ``<recording>/replies.json`` (for ``liftoff_replay``).

    The file holds a list (replayed in call order) or an object keyed by image digest. Each
    entry is the reply text, or ``{"text": ..., "tokens_in": ..., "tokens_out": ...}``.
    """
    data = json.loads((Path(recording) / "replies.json").read_text(encoding="utf-8"))
    if isinstance(data, Mapping) and "replies" in data:
        data = data["replies"]
    if isinstance(data, Mapping):
        replies: Any = {
            k: [_recorded_entry(e) for e in v] if isinstance(v, list) else _recorded_entry(v)
            for k, v in data.items()
        }
    else:
        replies = [_recorded_entry(e) for e in data]
    return RecordedVision(replies)


# --- Synthetic frames ---------------------------------------------------------------------

STATE_COLOURS = {
    "none": (30, 30, 60),
    "pad": (60, 90, 60),
    "ignition": (200, 120, 30),
    "rising": (90, 140, 220),
    "flying": (150, 190, 255),
}


def stub_jpeg(
    text: str = "", colour: tuple[int, int, int] = (40, 40, 40), size=(320, 180)
) -> bytes:
    """Draw a solid-colour JPEG with optional text. No real webcast frame is ever used."""
    image = Image.new("RGB", size, colour)
    if text:
        draw = ImageDraw.Draw(image)
        draw.text((10, size[1] // 2 - 8), text, fill=(255, 255, 255), font=ImageFont.load_default())
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=70)
    return out.getvalue()


def stub_frame(taken_at: datetime, state: str = "pad", text: str = "") -> Frame:
    """A frame whose colour follows ``state`` (so digests differ by state and time)."""
    return Frame(
        jpeg=stub_jpeg(
            text or f"{state} {taken_at.isoformat()}", STATE_COLOURS.get(state, (0, 0, 0))
        ),
        taken_at=taken_at,
    )


def stub_frames(start: datetime, states: Sequence[str], step_s: float = 5.0) -> list[Frame]:
    """One stub frame per state, ``step_s`` apart from ``start``."""
    return [stub_frame(start + timedelta(seconds=step_s * i), s) for i, s in enumerate(states)]


def tiles_reply(readings: Sequence[TileReading]) -> str:
    """The JSON reply a model would give for these readings (tile numbers from 1)."""
    tiles = []
    for i, r in enumerate(readings, start=1):
        tiles.append(
            {
                "tile": i,
                "state": r.state,
                "clock": r.clock.text if r.clock else None,
                "overlay_text": list(r.overlay_text),
                "scrub_card": r.scrub_card,
                "hold_card": r.hold_card,
            }
        )
    return json.dumps({"tiles": tiles})


def scrub_reply(called_off: bool, quote: str = "") -> str:
    return json.dumps({"called_off": called_off, "quote": quote})


__all__ = [
    "FakeFrameSource",
    "FakeLanguageTranscriber",
    "FakeStream",
    "FakeTranscriber",
    "RecordedRepliesExhausted",
    "RecordedVision",
    "StreamError",
    "image_digest",
    "recorded_vision_from_directory",
    "scrub_reply",
    "stub_frame",
    "stub_frames",
    "stub_jpeg",
    "tiles_reply",
]
