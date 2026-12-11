"""Parse the model's JSON replies (plan 7 and 9). Junk raises ``VisionError``."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from launch_liftoff.errors import VisionError
from launch_liftoff.types import TILE_STATES, ClockReading, ScrubCall, TileReading, TileState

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
        )
    if not readings:
        raise VisionError("Reply has no usable tile")
    return [readings[i] for i in sorted(readings)]


def parse_frame(text: str, taken_at: datetime) -> TileReading:
    """Parse a single-frame (far mode) reply."""
    return parse_tiles(text, [taken_at])[0]


def parse_scrub_call(text: str, at: datetime | None = None) -> ScrubCall:
    """Parse the transcript reply. ``called_off`` must be a real boolean."""
    data = extract_json(text)
    if not isinstance(data, dict) or not isinstance(data.get("called_off"), bool):
        raise VisionError("Reply has no called_off answer")
    quote = data.get("quote")
    quote = quote.strip() if isinstance(quote, str) else ""
    # Plan 9.1 S3: a call counts only with the quote.
    return ScrubCall(called_off=data["called_off"] and bool(quote), quote=quote, at=at)
