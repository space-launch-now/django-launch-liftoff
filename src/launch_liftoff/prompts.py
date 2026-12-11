"""Prompt text for the vision backends (plan 7, 9 and 14).

The Render clip check owned the first form of these (plan 14). After this build the module
owns the text. Every prompt asks for JSON only, and ``parse`` reads the reply.
"""

from __future__ import annotations

from launch_liftoff.types import TILE_STATES

STATE_VOCABULARY = """Tile states (use exactly one word per tile):
- none: no rocket and no launch pad in view (a studio, a graphic, a map, a speaker).
- pad: the rocket stands on the pad and nothing is moving.
- ignition: engines are lit, or there is smoke or flame at the pad, and the rocket has not
  visibly moved.
- rising: the rocket has left the pad and is climbing, with the pad still in view or just left.
- flying: the rocket is well above the pad, in flight.
When you are unsure whether the rocket has moved, call it "ignition", not "rising"."""

_CLOCK_RULES = """Clock: if the webcast shows a launch clock on the tile (for example T-00:00:10 or
T+00:00:05), read it as text with its sign. If no clock shows, use null. Never guess a clock."""

_OVERLAY_RULES = """overlay_text: a list of the on-screen text strings on the tile (may be empty).
scrub_card: true only when the on-screen text says the launch is scrubbed, scrub, stand down,
postponed, a new launch date, or "no launch today". A hold (the clock is paused) is NOT a
scrub card. Otherwise false."""

_TILE_JSON = (
    '{"tiles": [{"tile": 1, "state": "pad", "clock": "T-00:00:10" or null, '
    '"overlay_text": ["..."], "scrub_card": false}, ...]}'
)


def fast_frame_prompt() -> str:
    """The far-mode prompt: one frame, one tile."""
    return (
        "You read one frame of a rocket launch webcast.\n"
        f"{STATE_VOCABULARY}\n{_CLOCK_RULES}\n{_OVERLAY_RULES}\n"
        'Answer with JSON only, no other text: {"tiles": [{"tile": 1, "state": "<state>", '
        '"clock": "T-00:00:10" or null, "overlay_text": [], "scrub_card": false}]}'
    )


def fast_sheet_prompt(n_tiles: int) -> str:
    """The close-mode prompt: one contact sheet, ``n_tiles`` tiles."""
    return (
        f"This image is a contact sheet of {n_tiles} frames from a rocket launch webcast, "
        "oldest first. Each tile has a white number (its position) at the top left and a "
        "yellow label at the top right (its second, counted from the first tile).\n"
        f"{STATE_VOCABULARY}\n{_CLOCK_RULES}\n{_OVERLAY_RULES}\n"
        f"Give one entry for each of the {n_tiles} tiles, in order. "
        f"Answer with JSON only, no other text: {_TILE_JSON}"
    )


def strong_sheet_prompt(n_tiles: int) -> str:
    """The second-look prompt for the strong model: the same schema, more care."""
    return (
        fast_sheet_prompt(n_tiles)
        + "\nBe strict. A launch graphic, a replay, a render or an animation is not a rocket "
        "climbing in the live view: call such a tile 'none'. A rocket that lifts off and falls "
        "back is not 'flying'. If a tile could be ignition or rising, answer 'ignition'."
    )


def transcript_prompt(transcript: str) -> str:
    """The S3 prompt (text only): did the launch team call off today's attempt?"""
    return (
        "Below is the last two minutes of speech from a rocket launch webcast.\n"
        "Decide whether the launch team has CALLED OFF today's launch attempt (a scrub).\n"
        "Answer true only when the speaker says now that today's attempt is called off (\"we are "
        'scrubbing today", "stand down for today", "no launch today").\n'
        "Answer false for each of these:\n"
        '- a hypothetical or a risk ("a scrub is possible", "if we scrub", "we may have to '
        'scrub");\n'
        '- a past event ("they scrubbed on Tuesday", "after last week\'s scrub");\n'
        '- a hold ("hold, hold, hold", "we are in a hold", "holding the count"): a hold is a '
        "pause, not a scrub;\n"
        "- a call for another launch, not this one.\n"
        'Answer with JSON only, no other text: {"called_off": true or false, '
        '"quote": "the exact words that called it off, or an empty string"}\n\n'
        f"Transcript:\n{transcript}"
    )


__all__ = [
    "STATE_VOCABULARY",
    "TILE_STATES",
    "fast_frame_prompt",
    "fast_sheet_prompt",
    "strong_sheet_prompt",
    "transcript_prompt",
]
