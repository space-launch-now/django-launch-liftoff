"""Parse the model's JSON replies (plan 7 and 9). Junk raises ``VisionError``.

``parse_frame`` reads the one-frame reply of ``prompts.fast_frame_prompt`` (the clock witness) and
of ``engine.prompts_text.text_frame_prompt`` (the text witness); the card fields (``overlay_text``,
``scrub_card``, ``hold_card``) are optional and read as empty or false when missing. Its ``clock``
is the launch countdown only (``_countdown_clock``).
``parse_speech_call`` reads the reply of ``prompts.transcript_prompt``.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

from launch_liftoff.errors import VisionError
from launch_liftoff.types import TILE_STATES, ClockReading, SpeechCall, TileReading, TileState

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_CLOCK = re.compile(
    r"^\s*(?:T\s*)?"
    # The sign: the word MINUS or PLUS, which wins over a dash beside it, or a sign alone.
    r"(?:(?:[+\-\u2212\u2013]\s*)?(MINUS|PLUS)(?:\s*[+\-\u2212\u2013])?"
    r"|([+\-\u2212\u2013]))"
    r"\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*$",
    re.I,
)


def extract_json(text: str) -> Any:
    """Return the JSON in a reply. Code fences and text around the JSON are tolerated."""
    if not isinstance(text, str) or not text.strip():
        raise VisionError("Empty reply from the vision model")
    candidates = [text.strip()]
    fenced = _FENCE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise VisionError(f"Reply is not JSON: {text[:120]!r}")


def _read_clock(value: Any) -> ClockReading | None:
    """Read ``T-00:03:12``, ``T-MINUS 00:03:12``, ``T+00:00:05``, ``-3:12`` or a signed integer
    of seconds."""
    if value is None or value is False or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        seconds = int(value)
        sign = "-" if seconds < 0 else "+"
        a = abs(seconds)
        return ClockReading(seconds, f"T{sign}{a // 3600:02d}:{a % 3600 // 60:02d}:{a % 60:02d}")
    if not isinstance(value, str):
        return None
    match = _CLOCK.match(value)
    if not match:
        return None
    word, symbol, first, second, third = match.groups()
    if third is None:  # MM:SS
        hours, minutes, secs = 0, int(first), int(second)
    else:
        hours, minutes, secs = int(first), int(second), int(third)
    total = hours * 3600 + minutes * 60 + secs
    minus = word.upper() == "MINUS" if word else symbol != "+"
    text = f"T{'-' if minus else '+'}{hours:02d}:{minutes:02d}:{secs:02d}"
    return ClockReading(-total if minus else total, text)


def _countdown_clock(entry: dict[str, Any]) -> ClockReading | None:
    """The launch countdown of one entry, or None when there is no clear one.

    A ``clocks`` list counts only the clocks of kind ``countdown``; none of them, or two with
    different texts, is no clock. An entry with no list has one ``clock``: the countdown.
    """
    if "clocks" not in entry:
        return _read_clock(entry.get("clock"))
    listed = entry["clocks"]
    if not isinstance(listed, list):
        return None
    found: dict[str, ClockReading] = {}
    for item in listed:
        if isinstance(item, dict) and str(item.get("kind")).strip().lower() == "countdown":
            reading = _read_clock(item.get("text"))
            if reading is not None:
                found[reading.text] = reading
    return next(iter(found.values())) if len(found) == 1 else None


def _state(value: Any) -> TileState:
    word = str(value or "").strip().lower()
    if word in TILE_STATES:
        return word  # type: ignore[return-value]
    return "ignition"  # an unknown word is "unsure", and unsure means ignition


def _strings(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, list):
        return tuple(str(v) for v in value if v)
    return ()


def _entries(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        inner = data.get("tiles")
        if isinstance(inner, list):
            data = inner
        elif "state" in data:
            data = [data]
        else:
            raise VisionError("Reply has no tiles")
    if not isinstance(data, list) or not all(isinstance(e, dict) for e in data):
        raise VisionError("Reply tiles are not a list of objects")
    return data


def parse_frame(text: str, taken_at: datetime) -> TileReading:
    """Parse a single-frame reply. The entry for tile 1 (by its ``tile`` number, or the first
    one when there is no number) is the reading.

    An unknown state word becomes ``ignition``. A reply with no entry for tile 1 is junk.
    """
    chosen = None
    for position, entry in enumerate(_entries(extract_json(text))):
        raw = entry.get("tile")
        index = (
            int(raw) - 1 if isinstance(raw, int | float) and not isinstance(raw, bool) else position
        )
        if index == 0:
            chosen = entry
    if chosen is None:
        raise VisionError("Reply has no usable tile")
    return TileReading(
        taken_at=taken_at,
        state=_state(chosen.get("state")),
        clock=_countdown_clock(chosen),
        overlay_text=_strings(chosen.get("overlay_text")),
        scrub_card=chosen.get("scrub_card") is True,
        hold_card=chosen.get("hold_card") is True,
    )


def _quoted(data: dict[str, Any], flag: str, key: str) -> tuple[bool, str]:
    """A call counts only with its quote (plan 9.1 S3)."""
    value = data.get(key)
    quote = value.strip() if isinstance(value, str) else ""
    return data.get(flag) is True and bool(quote), quote


def parse_speech_call(text: str, at: datetime | None = None) -> SpeechCall:
    """Parse the speech reply. A flag must be a real boolean; a reply with no flag is junk."""
    data = extract_json(text)
    flags = ("called_off", "hold", "resumed", "lifted_off")
    if not isinstance(data, dict) or not any(isinstance(data.get(f), bool) for f in flags):
        raise VisionError("Reply has no called_off answer")
    called_off, quote = _quoted(data, "called_off", "quote")
    hold, hold_quote = _quoted(data, "hold", "hold_quote")
    resumed, resumed_quote = _quoted(data, "resumed", "resumed_quote")
    lifted, lifted_quote = _quoted(data, "lifted_off", "lifted_quote")
    return SpeechCall(
        called_off=called_off,
        quote=quote,
        hold=hold,
        hold_quote=hold_quote,
        resumed=resumed,
        resumed_quote=resumed_quote,
        lifted_off=lifted,
        lifted_quote=lifted_quote,
        at=at,
    )
