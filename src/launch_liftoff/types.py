"""Plain, Django-free types for the module (plan section 4).

Nothing here imports Django. The prompts, the parsers, the backends and the services build on
these names.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Protocol, runtime_checkable

from launch_liftoff.errors import (
    BudgetExceeded,
    LiftoffError,
    NotLive,
    StreamEnded,
    StreamError,
    StreamRefused,
    VisionError,
)

__all__ = [
    "AudioClip",
    "BudgetExceeded",
    "Clock",
    "ClockReading",
    "Confidence",
    "Deps",
    "Frame",
    "FrameSource",
    "LANGUAGE_ENGLISH",
    "LANGUAGE_NOT_ENGLISH",
    "LANGUAGE_UNKNOWN",
    "LanguageDetecting",
    "LaunchSpec",
    "LiftoffError",
    "LiveCheck",
    "LiveStream",
    "Mode",
    "ModelTokens",
    "Notification",
    "NotificationKind",
    "NotLive",
    "Notifier",
    "Progress",
    "Segment",
    "SpeechCall",
    "SpokenLanguage",
    "StepResult",
    "StreamEnded",
    "StreamError",
    "StreamKind",
    "StreamRef",
    "StreamRefused",
    "Tier",
    "TileReading",
    "TileState",
    "Transcriber",
    "VisionBackend",
    "VisionError",
    "VisionReply",
    "WatchResult",
    "Word",
    "notification_kind_for",
]

StreamKind = Literal["youtube", "x"]
Tier = Literal["fast", "strong"]
Mode = Literal["far", "close"]
Confidence = Literal["high", "medium"]
# ``scrub_pending`` and ``count_resumed`` (Tasks#1862) are notice forms only: a type, no stored
# choice. They ride on a hold event row (``notify.EVENT_NOTICES_KEY`` tells them apart).
NotificationKind = Literal[
    "liftoff", "scrub", "hold", "no_result", "scrub_pending", "count_resumed"
]
# The Render vocabulary (plan section 14). When unsure the model answers "ignition".
TileState = Literal["none", "pad", "ignition", "rising", "flying"]
TILE_STATES: tuple[str, ...] = ("none", "pad", "ignition", "rising", "flying")

# Detection outcomes (plan section 5). The models module builds its choices from these.
OUTCOMES: tuple[str, ...] = (
    "liftoff",
    "scrub",
    "window_closed",
    "stream_ended",
    "stream_refused",
    "not_live",
    "net_moved",
    "host_closed",
    "disabled",
    "budget",
    "timeout",
    "vision_failed",
)
# Outcomes that send a no_result notification (once).
NO_RESULT_OUTCOMES: tuple[str, ...] = (
    "window_closed",
    "budget",
    "timeout",
    "vision_failed",
    "stream_ended",
    "stream_refused",
)
# Outcomes that allow a new attempt (plan section 12). liftoff never does.
RETRYABLE_OUTCOMES: tuple[str, ...] = (
    "scrub",
    "net_moved",
    "window_closed",
    "stream_refused",
    "stream_ended",
    "not_live",
    "vision_failed",
    "budget",
    "timeout",
)


def notification_kind_for(outcome: str | None) -> NotificationKind | None:
    """Return the notification kind an outcome sends, or None when it sends nothing."""
    if outcome == "liftoff":
        return "liftoff"
    if outcome == "scrub":
        return "scrub"
    if outcome in NO_RESULT_OUTCOMES:
        return "no_result"
    return None


# --- Host-facing specs -------------------------------------------------------------------


@dataclass(frozen=True)
class StreamRef:
    kind: StreamKind
    url: str
    starts_at: datetime | None = None  # the host's start time for the stream, if it has one
    ends_at: datetime | None = None


@dataclass(frozen=True)
class LaunchSpec:
    key: str  # the host's launch id, as text
    name: str  # for the notification text
    net: datetime  # UTC
    window_start: datetime
    window_end: datetime
    open: bool  # False once the host says the launch is over
    streams: Sequence[StreamRef] = ()  # the host picks; the module never searches
    enabled: bool = True  # a host's own off switch for this launch
    status: str | None = None  # the host's Launch Library status; see engine.params
    # The Launch Library edit time (its ``last_updated``) of the record this spec was read
    # from, timezone-aware. The truth tracker stores it; ``None`` when the host cannot give it.
    ll_updated_at: datetime | None = None


# --- Stream and model data ---------------------------------------------------------------


@dataclass(frozen=True)
class Frame:
    jpeg: bytes
    taken_at: datetime  # picture time: counted from the run time (live feed); wall time (recording)


@dataclass(frozen=True)
class AudioClip:
    data: bytes
    started_at: datetime  # wall time of the first sample
    duration_s: float
    sample_rate: int = 16000
    encoding: str = "wav"


@dataclass(frozen=True)
class Word:
    """One spoken word with its times, in seconds from the start of the clip."""

    start_s: float
    end_s: float
    text: str


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    text: str
    # Set by a transcriber that times each word (``FasterWhisperTranscriber``); else ``None``.
    words: tuple[Word, ...] | None = None


@dataclass(frozen=True)
class LiveCheck:
    """The result of a live check (plan section 8.3).

    ``status`` is ``live`` only when every test passes. The other values map to a
    step result: ``upcoming`` waits, ``ended`` is ``StreamEnded``, ``replay`` and
    ``stalled`` are ``NotLive``.
    """

    live: bool
    status: Literal["live", "upcoming", "ended", "replay", "stalled"] = "live"
    started_at: datetime | None = None  # the source's own start time
    position_s: float | None = None
    newest_frame_age_s: float | None = None
    lag_s: float | None = None  # only when the stream carries a time source
    reason: str = ""


# No count of one reply comes near this; a larger one is junk and must not reach a bigint column.
MAX_TOKEN_COUNT = 10**9
# A model name goes into a jsonb column: no NUL, no control character, no space.
_MODEL_NAME = re.compile(r"[A-Za-z0-9._:/@\[\]+-]{1,100}")


def _value(block: object, name: str) -> Any:
    """``name`` of a usage block: a mapping, or an object such as the SDK's ``usage``."""
    return block.get(name) if isinstance(block, Mapping) else getattr(block, name, None)


def _is_count(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return 0 <= value <= MAX_TOKEN_COUNT


@dataclass(frozen=True)
class ModelTokens:
    """The tokens one model used for one reply, for their cost at API list prices (Tasks#2040).

    The two ``from_`` readers never raise: a reply with tokens that cannot be read is still a
    reply.
    """

    model: str
    input_tokens: int
    cache_write_5m_tokens: int
    cache_write_1h_tokens: int
    cache_read_tokens: int
    output_tokens: int

    @property
    def valid(self) -> bool:
        """True when the name is safe to store and every count is in range."""
        counts = (
            self.input_tokens,
            self.cache_write_5m_tokens,
            self.cache_write_1h_tokens,
            self.cache_read_tokens,
            self.output_tokens,
        )
        named = isinstance(self.model, str) and _MODEL_NAME.fullmatch(self.model) is not None
        return named and all(map(_is_count, counts))

    @classmethod
    def from_usage(cls, model: object, usage: object) -> ModelTokens | None:
        """From the ``usage`` block of one turn (the API's names), or None."""
        try:
            split = _value(usage, "cache_creation")
            if isinstance(split, str | int | float | list):
                return None
            return cls._checked(
                model,
                _value(usage, "input_tokens"),
                _value(usage, "output_tokens"),
                cache_read=_value(usage, "cache_read_input_tokens"),
                cache_write=_value(usage, "cache_creation_input_tokens"),
                write_5m=_value(split, "ephemeral_5m_input_tokens"),
                write_1h=_value(split, "ephemeral_1h_input_tokens"),
            )
        except Exception:  # noqa: BLE001 - never raises into a model call
            return None

    @classmethod
    def from_model_usage(cls, model_usage: object) -> tuple[ModelTokens, ...]:
        """From the ``modelUsage`` of the ``claude`` command, one entry for each model. ``()``
        unless it is a mapping that is not empty and every entry of it can be read."""
        try:
            if not isinstance(model_usage, Mapping):
                return ()
            found = tuple(
                cls._checked(
                    model,
                    _value(entry, "inputTokens"),
                    _value(entry, "outputTokens"),
                    cache_read=_value(entry, "cacheReadInputTokens"),
                    cache_write=_value(entry, "cacheCreationInputTokens"),
                    write_5m=_value(entry, "cacheCreationEphemeral5mInputTokens"),
                    write_1h=_value(entry, "cacheCreationEphemeral1hInputTokens"),
                )
                for model, entry in model_usage.items()
            )
            return found if all(found) else ()
        except Exception:  # noqa: BLE001 - never raises into a model call
            return ()

    @classmethod
    def _checked(
        cls,
        model: Any,
        input_tokens: Any,
        output_tokens: Any,
        *,
        cache_read: Any,
        cache_write: Any,
        write_5m: Any,
        write_1h: Any,
    ) -> ModelTokens | None:
        """The entry, or None. A cache count that is not there is 0; one that is there and is no
        count gives None. The part of the whole cache write that no split names counts as a 5
        minute write (the lower rate), so the cost stays a floor."""
        cache = [0 if v is None else v for v in (cache_read, cache_write, write_5m, write_1h)]
        if not all(map(_is_count, cache)):
            return None
        read, write, write_5m, write_1h = cache
        write_5m = max(write_5m, write - write_1h)
        found = cls(model, input_tokens, write_5m, write_1h, read, output_tokens)
        return found if found.valid else None


@dataclass(frozen=True)
class VisionReply:
    text: str
    tokens_in: int  # with ``tokens_out``, what ``MAX_COST_USD`` counts
    tokens_out: int
    model: str
    # Every token of the reply by model, for the API-price figure of the row only (never the cap).
    usage: tuple[ModelTokens, ...] = ()
    # False when ``usage`` is known to lack some of the reply's tokens: the call is then unpriced.
    usage_complete: bool = True


@dataclass(frozen=True)
class Notification:
    kind: NotificationKind
    launch_key: str
    launch_name: str
    attempt: int
    confidence: Confidence | None
    event_seen_at: datetime | None  # wall time of the first frame that showed it
    stream_kind: str
    lag_note: str
    signals: Sequence[str] = ()
    sheet: bytes | None = None  # one JPEG: the frames the call rests on, each with its frame time
    detail: str = ""  # a no_result reason, or the clock value of a hold (for example T-00:03:12)
    # One readable line for each signal behind the call, in time order, for example
    # ``07:26:08 look yes 0.95: <the model's reason>``. At most 8 lines of 200 characters.
    reasons: tuple[str, ...] = ()
    replay: bool = False  # True when the watch read a recording, not a live stream
    # What the commentary said (Tasks#1957): the last lines the speech witness heard before the
    # call, oldest first, each with its time (``07:26:03 "...the words..."``; at most 6 lines of
    # 160 characters, none older than 90 s before the call).
    heard: tuple[str, ...] = ()
    # ``agrees``, ``disagrees``, ``silent``, ``not_run``, or "" for a row with no such data.
    speech_verdict: str = ""
    speech_note: str = (
        ""  # one plain line of why, for example ``heard liftoff words 2 s after ...``
    )
    # The newest mode changes of the watch, oldest first, at most 20, each one line such as
    # ``07:25:10 COUNTDOWN -> HOLD (launch record status changed)`` (time in UTC). Tasks#1974.
    mode_changes: tuple[str, ...] = ()


Clock = Callable[[], datetime]
Notifier = Callable[[Notification], None]  # raises on failure; the host decides where it posts


@runtime_checkable
class LiveStream(Protocol):
    def live_check(self) -> LiveCheck: ...

    def audio(self, seconds: float) -> AudioClip | None:
        """The newest audio, or None when the host has no audio path."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class FrameSource(Protocol):
    kind: str

    def open(self, ref: StreamRef) -> LiveStream: ...


@runtime_checkable
class VisionBackend(Protocol):
    def ask(
        self,
        image: bytes,
        prompt: str,
        tier: Tier,
        max_tokens: int | None = None,
        thinking: dict[str, Any] | None = None,
    ) -> VisionReply: ...


@runtime_checkable
class Transcriber(Protocol):
    def transcribe(self, clip: AudioClip, *, stream: Hashable = None) -> list[Segment]:
        """The segments of ``clip``. ``stream`` names the stream of the clip, so a transcriber
        that keeps state between calls can keep it for each stream."""
        ...


# The language of the commentary. The transcriber writes English whatever it hears,
# so only a detection pass of the model can say that the commentary is not English.
LANGUAGE_ENGLISH = "english"
LANGUAGE_NOT_ENGLISH = "not_english"
LANGUAGE_UNKNOWN = "unknown"


@dataclass(frozen=True)
class SpokenLanguage:
    """The verdict on the language of one stream: ``kind`` is one of the three constants above,
    ``code`` the language code (``"zh"``) of an ``english`` or ``not_english`` verdict."""

    kind: str = LANGUAGE_UNKNOWN
    code: str = ""


@runtime_checkable
class LanguageDetecting(Protocol):
    """A ``Transcriber`` that also says what language it hears. The method is optional: the
    speech witness takes a transcriber without it as "unknown"."""

    def spoken_language(self, stream: Hashable = None) -> SpokenLanguage:
        """The newest verdict for ``stream`` (``unknown`` until the evidence is enough)."""
        ...


@dataclass
class Deps:
    """What the host passes to the service functions. The module has no notifier of its own."""

    frame_sources: Sequence[FrameSource]
    vision: VisionBackend
    clock: Clock
    transcriber: Transcriber | None = None
    notifier: Notifier | None = None
    # Working state of the service functions in this process: the open streams and the
    # leases this process holds. Leave it alone; ``watch_step`` fills it.
    state: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)


# --- Readings, speech calls, observations and decisions ----------------------------------


@dataclass(frozen=True)
class ClockReading:
    """One reading of the on-screen launch clock. ``seconds`` is negative for T-."""

    seconds: int
    text: str = ""  # the clock as shown, for example "T-00:03:12"

    @property
    def is_plus(self) -> bool:
        return self.seconds >= 0 and self.text[:2].upper() != "T-"

    @property
    def is_minus(self) -> bool:
        return not self.is_plus


@dataclass(frozen=True)
class TileReading:
    """What the model read on one tile."""

    taken_at: datetime  # wall time of the frame behind the tile
    state: TileState
    clock: ClockReading | None = None
    overlay_text: tuple[str, ...] = ()
    scrub_card: bool = False
    hold_card: bool = False  # on-screen text says the count is on hold


@dataclass(frozen=True)
class SpeechCall:
    """The strong model's read of the last 2 minutes of speech (plan 9.1 S3, widened 2026-12-11).

    Each call counts only with its quote. ``at`` is when the read happened. ``lifted_at``,
    ``hold_at`` and ``resumed_at`` are when the words of that call were spoken, when the module
    could place them: the read covers two minutes, so an old call can come back in a later read.
    """

    called_off: bool = False  # the launch team called off today's attempt
    quote: str = ""
    hold: bool = False  # the count is on hold now
    hold_quote: str = ""
    resumed: bool = False  # the count resumed after a hold
    resumed_quote: str = ""
    lifted_off: bool = False  # the speaker says the rocket has lifted off, as it happens
    lifted_quote: str = ""
    at: datetime | None = None
    lifted_at: datetime | None = None
    hold_at: datetime | None = None
    resumed_at: datetime | None = None


@dataclass
class Progress:
    """The watch's working state. It is JSON in ``LiftoffDetection.progress``.

    All timestamps are ISO 8601 strings in the stored form. Keys of the dict entries:

    - ``tiles``: ``{"t": iso, "state": str, "clock": int | None, "clock_text": str}``,
      the most recent tiles, de-duplicated by ``t``, newest last. The clock is evidence only.
    - ``clock_reads``: ``{"t": iso, "seconds": int, "text": str}``, newest last. Evidence only.
    - ``scrub_cards`` and ``hold_cards``: ISO times of tiles with ``scrub_card`` or
      ``hold_card`` true.
    - ``scrub_calls``: ``{"t": iso, "quote": str}`` from the strong transcript read.
    - ``liftoff_calls``: ``{"t": iso, "quote": str}``, ``t`` is when the words were spoken.
    - ``hold``: None, or ``{"clock_text": str, "since": iso, "quote": str}`` for an open hold.
    - ``candidate``: None, or the state of a liftoff candidate waiting for its second look.
    - ``signals``: short strings kept for the notification.
    - ``extra``: free space for rules that need more.
    """

    mode: Mode = "far"
    tiles: list[dict[str, Any]] = field(default_factory=list)
    clock_reads: list[dict[str, Any]] = field(default_factory=list)
    clock_first_seen_at: str | None = None
    clock_last_seen_at: str | None = None
    scrub_cards: list[str] = field(default_factory=list)
    hold_cards: list[str] = field(default_factory=list)
    scrub_calls: list[dict[str, Any]] = field(default_factory=list)
    liftoff_calls: list[dict[str, Any]] = field(default_factory=list)
    hold: dict[str, Any] | None = None
    hold_closed_at: str | None = (
        None  # when the last hold ended: older cards and calls do not count
    )
    recycles: int = 0
    candidate: dict[str, Any] | None = None
    signals: list[str] = field(default_factory=list)
    scrub_suspected: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "tiles": list(self.tiles),
            "clock_reads": list(self.clock_reads),
            "clock_first_seen_at": self.clock_first_seen_at,
            "clock_last_seen_at": self.clock_last_seen_at,
            "scrub_cards": list(self.scrub_cards),
            "hold_cards": list(self.hold_cards),
            "scrub_calls": list(self.scrub_calls),
            "liftoff_calls": list(self.liftoff_calls),
            "hold": self.hold,
            "hold_closed_at": self.hold_closed_at,
            "recycles": self.recycles,
            "candidate": self.candidate,
            "signals": list(self.signals),
            "scrub_suspected": self.scrub_suspected,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> Progress:
        """Build from stored JSON. Missing or unknown keys are tolerated."""
        data = data or {}
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class StepResult:
    done: bool
    outcome: str | None
    next_in_s: float
    notified: bool = False  # True when a notifier was called and returned
    detail: str = ""


@dataclass(frozen=True)
class WatchResult:
    outcome: str | None
    steps: int
    attempt: int | None = None
    cost_usd: Any = 0  # Decimal when read from a row
    stopped: bool = False  # True when ``stop`` ended the loop and the row is still watching
