"""The evidence of a call: the lines that say why, the film strip of the run-up to it and what
the commentary said (Tasks#1957). No Django import.

``gather`` takes the call, the pulses the loop kept, the frames of the feed and the words the
speech witness heard, and returns an ``Evidence``:

* ``reasons``: one readable line for each signal behind the call, in time order;
* ``sheet``: one JPEG film strip, the frames of the run-up to the call one second apart, the
  frame of the call last, each with a caption (its time and the answer of the look that read it);
* ``heard``, ``speech_verdict``, ``speech_note``: the last lines of commentary before the call and
  whether the audio agrees with it (``commentary.judge``).

The limits (the host sends them to a chat service):

* ``REASONS_MAX`` lines, each of at most ``REASON_CHARS`` characters (the newest lines stay);
* ``STRIP_FRAMES`` (8) frames of ``TILE_WIDTH`` (480) pixels each, in one row for up to four and
  two rows above that (1920 by about 600 pixels for eight), and at most ``SHEET_MAX_BYTES``
  (900 000, under one megabyte): the JPEG quality falls from 80 to 40 first, then the tiles shrink.

The strip holds no frame of its own: it reads the look feed's buffer (``FrameFeed``, the newest 60
seconds at one frame a second) when the call is made, and only the finished JPEG is kept.

Pillow is imported inside ``_strip`` only. The host's API process loads ``types`` and ``notify``
and never this module, so it never loads Pillow. A picture that cannot be made gives
``sheet=None`` and one warning with the error type: a missing picture never stops a notice.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from launch_liftoff.engine import commentary
from launch_liftoff.engine.feeds import pick_spaced
from launch_liftoff.engine.pulses import Event, said_at
from launch_liftoff.engine.speech_read import HeardWord
from launch_liftoff.engine.trees import countdown, hold, scrub, signals
from launch_liftoff.timeutil import to_utc
from launch_liftoff.types import Frame

__all__ = [
    "EVIDENCE_WITNESSES",
    "FRAME_TOLERANCE_S",
    "REASONS_MAX",
    "REASON_CHARS",
    "HOLD_SHEET_MAX_BYTES",
    "SHEET_MAX_BYTES",
    "STRIP_FRAMES",
    "TILE_WIDTH",
    "Evidence",
    "Tile",
    "build_film_strip",
    "gather",
    "reason_lines",
    "strip_frames",
    "tiles",
]

logger = logging.getLogger(__name__)

REASONS_MAX = 8  # lines in one notice
REASON_CHARS = 200  # characters in one line
STRIP_FRAMES = 8
STRIP_STEP_S = 1.0  # the frames of the strip are this far apart
STRIP_SLACK_S = 0.15  # a live frame is stamped when it leaves the pipe: gaps are 0.97 s, 1.03 s
TILE_WIDTH = 480  # pixels of one frame, before the size bound
SINGLE_TILE_WIDTH = 720  # a strip of one frame
SHEET_MAX_BYTES = 900_000  # a strip kept in ``evidence_sheet`` (a liftoff, a scrub, a no-result)
# A strip kept inside ``progress`` (a hold): the row is saved whole every 15 s, so the strip is
# small, about 270 kB as base64.
HOLD_SHEET_MAX_BYTES = 200_000
FRAME_TOLERANCE_S = 3.0  # the newest strip frame may be this far before the call
LOOK_MATCH_S = 0.5  # a look reads the frame within this of its pulse's frame time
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
_ONE_ROW = 4  # up to this many tiles stay in one row
_SHRINK = 0.75
_LABEL_SIZE = 22
_BAR_H = 34  # the caption bar under each frame
_BORDER = 6
_LABEL_COLOUR = (255, 255, 0)
_YES_COLOUR = (0, 255, 80)  # the border and the caption of a frame that a look read as yes


@dataclass(frozen=True)
class Evidence:
    """What a call hands to its notice. Every part may be empty."""

    sheet: bytes | None = None
    reasons: tuple[str, ...] = ()
    heard: tuple[str, ...] = ()
    speech_verdict: str = ""
    speech_note: str = ""


@dataclass(frozen=True)
class Tile:
    """One frame of the strip with its caption; ``yes`` marks a frame that a look read as yes."""

    frame: Frame
    caption: str
    yes: bool = False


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
    return f"{_clock(said_at(event.pulse))} speech {heard}" + (f': "{quote}"' if quote else "")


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
    return sorted(events, key=lambda e: (said_at(e.pulse), e.seq))


def _deciding_looks(events: Sequence[Event], at: datetime) -> list[Event]:
    """The two looks of a liftoff: the look at ``at`` (the second yes) and the look before it."""
    upto = [e for e in _sorted(e for e in events if _is_look(e)) if e.pulse.frame_at <= at]
    return upto[-2:]


def _signal_events(
    events: Sequence[Event], call_kind: str, at: datetime, names: Sequence[str]
) -> list[Event]:
    """The pulses behind a hold or a scrub, among the signals the call names.

    A hold: the hold signals within ``signals.SAME_SECOND_S`` of the call time (the second that
    the hold rule groups into one call). A scrub that is not confirmed (Tasks#1862): the
    called-off speech and the scrub card within ``hold.SCRUB_CARD_WINDOW_S`` of it. A scrub:
    the same from that long before it, with no limit after it, as the second signal has none."""
    if call_kind in (hold.CALL_SCRUB, scrub.CALL_SCRUB_PENDING):
        window = hold.SCRUB_CARD_WINDOW_S
        latest = window if call_kind == scrub.CALL_SCRUB_PENDING else float("inf")
        return [
            e
            for e in events
            if e.pulse.witness in names
            and -window <= (said_at(e.pulse) - at).total_seconds() <= latest
            and (
                e.pulse.value.get(hold.SPEECH_CALLED_OFF_KEY) is True
                or e.pulse.value.get(hold.TEXT_SCRUB_CARD_KEY) is True
            )
        ]
    return [
        e
        for e in events
        if e.pulse.witness in names
        and 0 <= (said_at(e.pulse) - at).total_seconds() <= signals.SAME_SECOND_S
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


def strip_frames(
    call_kind: str | None, at: datetime | None, frames: Sequence[Frame]
) -> list[Frame]:
    """The frames of the film strip, oldest first, one second apart, ending at the frame of the
    call: up to ``STRIP_FRAMES`` of them (fewer when the feed holds fewer). A no-result strip ends
    at the newest frame. Empty when the feed holds no frame within ``FRAME_TOLERANCE_S`` of the
    call: there is nothing to show."""
    upto = [f for f in frames if at is None or f.taken_at <= at + timedelta(seconds=0.5)]
    picked = pick_spaced(upto, STRIP_FRAMES, STRIP_STEP_S, slack_s=STRIP_SLACK_S)
    if call_kind is not None and at is not None:
        if not picked or (at - picked[-1].taken_at).total_seconds() > FRAME_TOLERANCE_S:
            return []
    return picked


def _look_for(frame: Frame, looks: Sequence[Event]) -> Event | None:
    """The look that read ``frame``: its pulse is stamped with the frame time of its newest
    frame, so the nearest one within ``LOOK_MATCH_S``."""
    best = min(
        looks, key=lambda e: abs((e.pulse.frame_at - frame.taken_at).total_seconds()), default=None
    )
    if best is None:
        return None
    near = abs((best.pulse.frame_at - frame.taken_at).total_seconds()) <= LOOK_MATCH_S
    return best if near else None


def tiles(picked: Sequence[Frame], events: Sequence[Event], *, call: bool) -> list[Tile]:
    """A tile for each frame: its caption (``HH:MM:SS``, then the answer and the confidence of
    the look that read it, for example ``no 0.90``) and whether that look said yes. With a call,
    the last tile says so."""
    looks = [e for e in events if _is_look(e)]
    made = []
    for index, frame in enumerate(picked):
        caption, yes = _clock(frame.taken_at), False
        look = _look_for(frame, looks)
        if look is not None:
            value = look.pulse.value
            yes = value.get(countdown.YES_KEY) is True
            answer = "yes" if yes else "no" if value.get(countdown.YES_KEY) is False else "?"
            confidence = value.get("confidence")
            shown = f" {confidence:.2f}" if isinstance(confidence, int | float) else ""
            caption += f" {answer}{shown}"
        if call and index == len(picked) - 1:
            caption += " CALL"
        made.append(Tile(frame, caption, yes))
    return made


def build_film_strip(strip: Sequence[Tile], max_bytes: int | None = None) -> bytes | None:
    """One JPEG film strip: the tiles in time order, left to right and top to bottom (one row
    for up to four, else two rows), each frame 480 pixels wide with its caption under it. A frame
    that a look read as yes has a bright border. At most ``STRIP_FRAMES`` tiles and
    ``SHEET_MAX_BYTES`` bytes. None for no tile, or when a frame cannot be read (one warning, the
    error type only)."""
    if not strip:
        return None
    try:
        return _strip(list(strip)[-STRIP_FRAMES:], max_bytes or SHEET_MAX_BYTES)
    except Exception as exc:  # a picture must never stop a notice
        logger.warning("the evidence strip was not made: %s", type(exc).__name__)
        return None


def _strip(strip: list[Tile], max_bytes: int) -> bytes:
    from PIL import Image, ImageDraw, ImageFont  # lazy: the host's API process never loads Pillow

    sources = []
    for tile in strip:
        with Image.open(io.BytesIO(tile.frame.jpeg)) as opened:
            sources.append(opened.convert("RGB"))
    columns = len(strip) if len(strip) <= _ONE_ROW else -(-len(strip) // 2)
    rows = -(-len(strip) // columns)
    width = TILE_WIDTH if len(strip) > 1 else SINGLE_TILE_WIDTH
    ratio = sources[0].height / sources[0].width
    scale = 1.0
    while True:
        tile_w = round(width * scale)
        tile_h = round(tile_w * ratio)
        bar = round(_BAR_H * scale)
        font = ImageFont.load_default(size=max(10, round(_LABEL_SIZE * scale)))
        picture = Image.new("RGB", (tile_w * columns, (tile_h + bar) * rows), (0, 0, 0))
        draw = ImageDraw.Draw(picture)
        for index, (tile, source) in enumerate(zip(strip, sources, strict=True)):
            row, column = divmod(index, columns)
            x, y = column * tile_w, row * (tile_h + bar)
            picture.paste(source.resize((tile_w, tile_h), Image.Resampling.BILINEAR), (x, y))
            if tile.yes:
                border = max(2, round(_BORDER * scale))
                draw.rectangle(
                    (x, y, x + tile_w - 1, y + tile_h - 1), outline=_YES_COLOUR, width=border
                )
            colour = _YES_COLOUR if tile.yes else _LABEL_COLOUR
            draw.text((x + 6, y + tile_h + round(4 * scale)), tile.caption, fill=colour, font=font)
        for quality in _QUALITIES:
            out = io.BytesIO()
            picture.save(out, format="JPEG", quality=quality)
            if out.tell() <= max_bytes:
                return out.getvalue()
        scale *= _SHRINK


def gather(
    call_kind: str | None,
    at: datetime | None,
    names: Sequence[str],
    events: Sequence[Event],
    frames: Sequence[Frame],
    *,
    from_record: bool = False,
    words: Sequence[HeardWord] = (),
    speech_ran: bool = False,
    heard_to: datetime | None = None,
    now: datetime | None = None,
    max_bytes: int | None = None,
) -> Evidence:
    """The evidence of one call, or of a no-result end (``call_kind`` and ``at`` None).

    ``events`` are the pulses the loop kept (``EVIDENCE_WITNESSES``), ``frames`` the frames of the
    look feed, oldest first, ``words`` what the speech witness heard, ``speech_ran`` whether it
    listened at all, ``heard_to`` the end of the newest audio it heard and ``now`` the time of a
    no-result end. A call with no frame in the feed gets no strip."""
    reasons = reason_lines(call_kind, at, names, events, from_record=from_record)
    picked = strip_frames(call_kind, at, frames)
    sheet = build_film_strip(tiles(picked, events, call=call_kind is not None), max_bytes)
    said = commentary.judge(
        call_kind, at, words, events, ran=speech_ran, heard_to=heard_to, now=now
    )
    return Evidence(
        sheet=sheet,
        reasons=reasons,
        heard=said.heard,
        speech_verdict=said.verdict,
        speech_note=said.note,
    )
