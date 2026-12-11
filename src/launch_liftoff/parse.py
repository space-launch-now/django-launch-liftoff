"""Parse the model's JSON replies (plan 7 and 9). Junk raises ``VisionError``."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from launch_liftoff.errors import VisionError
from launch_liftoff.types import TILE_STATES, ClockReading, SpeechCall, TileReading, TileState

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_CLOCK = re.compile(r"^\s*(?:T\s*)?([+\-\u2212\u2013])\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*$", re.I)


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


def parse_clock(value: Any) -> ClockReading | None:
    """Read ``T-00:03:12``, ``T+00:00:05``, ``-3:12`` or a signed integer of seconds."""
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
    sign, first, second, third = match.groups()
    if third is None:  # MM:SS
        hours, minutes, secs = 0, int(first), int(second)
    else:
        hours, minutes, secs = int(first), int(second), int(third)
    total = hours * 3600 + minutes * 60 + secs
    minus = sign != "+"
    text = f"T{'-' if minus else '+'}{hours:02d}:{minutes:02d}:{secs:02d}"
    return ClockReading(-total if minus else total, text)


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


def parse_tiles(text: str, times: Sequence[datetime]) -> list[TileReading]:
    """Parse a sheet reply. ``times`` are the wall times of the tiles, tile 1 first.

    Entries map to tiles by their ``tile`` number (1-based), or by position when the number is
    missing. An unknown state word becomes ``ignition``. Tiles the model skipped are left out.
    """
    entries = _entries(extract_json(text))
    readings: dict[int, TileReading] = {}
    for position, entry in enumerate(entries):
        raw = entry.get("tile")
        index = (
            int(raw) - 1 if isinstance(raw, int | float) and not isinstance(raw, bool) else position
        )
        if not 0 <= index < len(times):
            continue
        readings[index] = TileReading(
            taken_at=times[index],
            state=_state(entry.get("state")),
            clock=parse_clock(entry.get("clock")),
            overlay_text=_strings(entry.get("overlay_text")),
            scrub_card=entry.get("scrub_card") is True,
            hold_card=entry.get("hold_card") is True,
        )
    if not readings:
        raise VisionError("Reply has no usable tile")
    return [readings[i] for i in sorted(readings)]


def parse_frame(text: str, taken_at: datetime) -> TileReading:
    """Parse a single-frame (far mode) reply."""
    return parse_tiles(text, [taken_at])[0]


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


parse_scrub_call = parse_speech_call  # the first name of this function
