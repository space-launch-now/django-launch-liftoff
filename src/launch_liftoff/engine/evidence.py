"""The evidence of a call: the lines that say why, and the picture of the frames it rests on
(Tasks#1957). No Django import.

``gather`` takes the call, the pulses the loop kept and the frames of the feed, and returns an
``Evidence``: ``reasons`` (one readable line for each signal behind the call, in time order) and
``sheet`` (one JPEG of the frames the call rests on, side by side, each with its frame time).

The limits (the host sends both to a chat service):

* ``REASONS_MAX`` lines, each of at most ``REASON_CHARS`` characters (the newest lines stay);
* ``SHEET_MAX_FRAMES`` frames in a sheet, and a sheet of at most ``SHEET_MAX_BYTES`` bytes
  (900 000, under one megabyte): the JPEG quality falls, then the tiles shrink, until it fits.

Pillow is imported inside ``build_sheet`` only. The host's API process loads ``types`` and
``notify`` and never this module, so it never loads Pillow. A picture that cannot be made gives
``sheet=None`` and one warning with the error type: a missing picture never stops a notice.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from launch_liftoff.engine.pulses import Event
from launch_liftoff.engine.trees import countdown, hold, signals
from launch_liftoff.timeutil import to_utc
from launch_liftoff.types import Frame

__all__ = [
    "CONTEXT_BEFORE_S",
    "EVIDENCE_WITNESSES",
    "FRAME_TOLERANCE_S",
    "REASONS_MAX",
    "REASON_CHARS",
    "SHEET_MAX_BYTES",
    "SHEET_MAX_FRAMES",
    "Evidence",
    "build_sheet",
    "gather",
    "pick_frames",
    "reason_lines",
]

logger = logging.getLogger(__name__)

REASONS_MAX = 8  # lines in one notice
REASON_CHARS = 200  # characters in one line
SHEET_MAX_FRAMES = 6
SHEET_MAX_BYTES = 900_000
CONTEXT_BEFORE_S = 4.0  # a liftoff sheet adds the frame this long before the first yes look
FRAME_TOLERANCE_S = 3.0  # how far from the wanted time a feed frame may be
NO_RESULT_LOOKS = 3  # the last looks a no-result notice shows
_QUOTE_CHARS = 120
# The witnesses whose pulses explain a call. The wires and the tick explain none.
EVIDENCE_WITNESSES = (
    countdown.LOOK_WITNESS,
    signals.SPEECH_WITNESS,
    signals.TEXT_WITNESS,
    signals.CLOCK_WITNESS,
    signals.RECORD_WITNESS,
)

_QUALITIES = (80, 70, 60, 50, 40)
_TILE_WIDTH = {1: 720, 2: 640}  # pixels; three or more frames use ``_TILE_WIDTH_MANY``
_TILE_WIDTH_MANY = 480
_COLUMNS = 3
_SHRINK = 0.75
_LABEL_SIZE = 22
_LABEL_COLOUR = (255, 255, 0)
_LABEL_BACKGROUND = (0, 0, 0)


@dataclass(frozen=True)
class Evidence:
    """What a call hands to its notice. Both parts may be empty."""

    sheet: bytes | None = None
    reasons: tuple[str, ...] = ()


def _clock(at: datetime) -> str:
    return f"{to_utc(at):%H:%M:%S}"


def _clip(text: str, limit: int = REASON_CHARS) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _quote(text: object) -> str:
    return _clip(str(text or ""), _QUOTE_CHARS)


def _look_line(event: Event) -> str:
    value = event.pulse.value
    yes = value.get(countdown.YES_KEY)
    answer = "yes" if yes is True else "no" if yes is False else "unclear"
    confidence = value.get("confidence")
    shown = f" {confidence:.2f}" if isinstance(confidence, int | float) else ""
    slow = " (slow look)" if value.get(hold.LOOK_SLOW_KEY) is True else ""
    why = _quote(value.get("why"))
    head = f"{_clock(event.pulse.frame_at)} look {answer}{shown}{slow}"
    return f"{head}: {why}" if why else head


def _speech_line(event: Event) -> str:
    value = event.pulse.value
    heard = (
        "called off"
        if value.get(hold.SPEECH_CALLED_OFF_KEY) is True
        else "resumed"
        if value.get(hold.SPEECH_RESUMED_KEY) is True
        else "hold"
        if value.get(signals.SPEECH_HOLD_KEY) is True
        else "read"
    )
    quote = _quote(value.get("quote"))
    return f"{_clock(event.pulse.frame_at)} speech {heard}" + (f': "{quote}"' if quote else "")


def _text_line(event: Event) -> str:
    value = event.pulse.value
    card = (
        "scrub card"
        if value.get(hold.TEXT_SCRUB_CARD_KEY) is True
        else "hold card"
        if value.get(signals.TEXT_HOLD_CARD_KEY) is True
        else "text"
    )
    strings = value.get("strings")
    shown = _quote("; ".join(str(s) for s in strings)) if isinstance(strings, list) else ""
    return f"{_clock(event.pulse.frame_at)} on-screen {card}" + (f': "{shown}"' if shown else "")


def _clock_line(event: Event) -> str:
    # The clock witness never puts the reading in its pulse (see ``witnesses/clock.py``).
    return f"{_clock(event.pulse.frame_at)} clock {event.pulse.kind} (the reading is not kept)"


def _record_line(event: Event) -> str:
    value = event.pulse.value
    status = value.get(signals.RECORD_STATUS_KEY) or value.get(signals.RECORD_BASELINE_STATUS_KEY)
    shown = f" {_quote(status)}" if status else ""
    return f"{_clock(event.pulse.frame_at)} Launch Library record status{shown}"


def _line(event: Event) -> str:
    witness = event.pulse.witness
    if witness == countdown.LOOK_WITNESS:
        return _look_line(event)
    if witness == signals.SPEECH_WITNESS:
        return _speech_line(event)
    if witness == signals.TEXT_WITNESS:
        return _text_line(event)
    if witness == signals.CLOCK_WITNESS:
        return _clock_line(event)
    return _record_line(event)


def _is_look(event: Event) -> bool:
    pulse = event.pulse
    return pulse.witness == countdown.LOOK_WITNESS and pulse.kind == countdown.LOOK_KIND


def _sorted(events: Iterable[Event]) -> list[Event]:
    return sorted(events, key=lambda e: (e.pulse.frame_at, e.seq))


def _deciding_looks(events: Sequence[Event], at: datetime) -> list[Event]:
    """The two looks of a liftoff: the look at ``at`` (the second yes) and the look before it."""
    upto = [e for e in _sorted(e for e in events if _is_look(e)) if e.pulse.frame_at <= at]
    return upto[-2:]


def _signal_events(
    events: Sequence[Event], call_kind: str, at: datetime, names: Sequence[str]
) -> list[Event]:
    """The pulses behind a hold or a scrub, among the signals the call names.

    A hold: the hold signals within ``signals.SAME_SECOND_S`` of the call time (the second that
    the hold rule groups into one call). A scrub: the called-off speech and the scrub card within
    ``hold.SCRUB_CARD_WINDOW_S`` of it."""
    if call_kind == hold.CALL_SCRUB:
        return [
            e
            for e in events
            if e.pulse.witness in names
            and abs((e.pulse.frame_at - at).total_seconds()) <= hold.SCRUB_CARD_WINDOW_S
            and (
                e.pulse.value.get(hold.SPEECH_CALLED_OFF_KEY) is True
                or e.pulse.value.get(hold.TEXT_SCRUB_CARD_KEY) is True
            )
        ]
    return [
        e
        for e in events
        if e.pulse.witness in names
        and 0 <= (e.pulse.frame_at - at).total_seconds() <= signals.SAME_SECOND_S
        and signals.find_hold_signals([e])
    ]


def reason_lines(
    call_kind: str | None,
    at: datetime | None,
    names: Sequence[str],
    events: Sequence[Event],
    *,
    from_record: bool = False,
) -> tuple[str, ...]:
    """One line for each signal behind the call, oldest first, at most ``REASONS_MAX`` (the
    newest stay). ``call_kind`` None is a no-result notice: it shows the last looks."""
    if call_kind is None or at is None:
        chosen = _sorted(e for e in events if _is_look(e))[-NO_RESULT_LOOKS:]
    elif call_kind == countdown.CALL_LIFTOFF:
        chosen = _deciding_looks(events, at)
    else:
        chosen = _signal_events(events, call_kind, at, names)
    lines = [_line(e) for e in _sorted(chosen)]
    if call_kind == signals.CALL_HOLD and from_record and lines:
        # Only the record gave this hold: no witness saw it.
        lines = [f"{line} (from the Launch Library record; no witness saw it)" for line in lines]
    return tuple(_clip(line) for line in lines[-REASONS_MAX:])


def pick_frames(
    frames: Sequence[Frame], wanted: Iterable[datetime], tolerance_s: float = FRAME_TOLERANCE_S
) -> list[Frame]:
    """For each wanted time, the feed frame nearest to it within ``tolerance_s`` (a frame once),
    oldest first."""
    chosen: dict[datetime, Frame] = {}
    for time in wanted:
        best = min(frames, key=lambda f: abs((f.taken_at - time).total_seconds()), default=None)
        if best is not None and abs((best.taken_at - time).total_seconds()) <= tolerance_s:
            chosen[best.taken_at] = best
    return [chosen[key] for key in sorted(chosen)][:SHEET_MAX_FRAMES]


def build_sheet(frames: Sequence[Frame]) -> bytes | None:
    """One JPEG of ``frames`` side by side (three in a row), each with its frame time (UTC,
    ``HH:MM:SS``) on it. At most ``SHEET_MAX_FRAMES`` frames and ``SHEET_MAX_BYTES`` bytes.
    None for no frame, or when a frame cannot be read (one warning, the error type only)."""
    if not frames:
        return None
    try:
        return _sheet(list(frames)[:SHEET_MAX_FRAMES])
    except Exception as exc:  # a picture must never stop a notice
        logger.warning("the evidence sheet was not made: %s", type(exc).__name__)
        return None


def _sheet(frames: list[Frame]) -> bytes:
    from PIL import Image, ImageDraw, ImageFont  # lazy: the host's API process never loads Pillow

    sources = []
    for frame in frames:
        with Image.open(io.BytesIO(frame.jpeg)) as opened:
            sources.append(opened.convert("RGB"))
    width = _TILE_WIDTH.get(len(frames), _TILE_WIDTH_MANY)
    ratio = sources[0].height / sources[0].width
    font = ImageFont.load_default(size=_LABEL_SIZE)
    scale = 1.0
    while True:
        tile_w, tile_h = round(width * scale), round(width * scale * ratio)
        columns = min(len(frames), _COLUMNS)
        rows = -(-len(frames) // columns)
        picture = Image.new("RGB", (tile_w * columns, tile_h * rows), (0, 0, 0))
        for index, (frame, source) in enumerate(zip(frames, sources, strict=True)):
            tile = source.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            draw = ImageDraw.Draw(tile)
            label = _clock(frame.taken_at)
            box = draw.textbbox((6, tile_h - _LABEL_SIZE - 10), label, font=font)
            draw.rectangle((box[0] - 4, box[1] - 2, box[2] + 4, box[3] + 2), fill=_LABEL_BACKGROUND)
            draw.text((6, tile_h - _LABEL_SIZE - 10), label, fill=_LABEL_COLOUR, font=font)
            row, column = divmod(index, columns)
            picture.paste(tile, (column * tile_w, row * tile_h))
        for quality in _QUALITIES:
            out = io.BytesIO()
            picture.save(out, format="JPEG", quality=quality)
            if out.tell() <= SHEET_MAX_BYTES:
                return out.getvalue()
        scale *= _SHRINK


def _sheet_times(
    call_kind: str | None, at: datetime | None, events: Sequence[Event]
) -> list[datetime]:
    """The frame times a call rests on. Liftoff: the two yes looks and one frame before them
    (``CONTEXT_BEFORE_S``). A hold or a scrub: the frame at the call. No result: none here (the
    newest frame is taken by the caller)."""
    if call_kind == countdown.CALL_LIFTOFF and at is not None:
        looks = _deciding_looks(events, at)
        times = [e.pulse.frame_at for e in looks]
        if times:
            times.insert(0, times[0] - timedelta(seconds=CONTEXT_BEFORE_S))
        return times or [at]
    if at is not None:
        return [at]
    return []


def gather(
    call_kind: str | None,
    at: datetime | None,
    names: Sequence[str],
    events: Sequence[Event],
    frames: Sequence[Frame],
    *,
    from_record: bool = False,
) -> Evidence:
    """The evidence of one call, or of a no-result end (``call_kind`` and ``at`` None).

    ``events`` are the pulses the loop kept (``EVIDENCE_WITNESSES``), ``frames`` the frames of the
    look feed, oldest first. A kind that has no frame in the feed gets no sheet."""
    reasons = reason_lines(call_kind, at, names, events, from_record=from_record)
    if call_kind is None:
        picked = list(frames[-1:])
    else:
        picked = pick_frames(frames, _sheet_times(call_kind, at, events))
    return Evidence(sheet=build_sheet(picked), reasons=reasons)
