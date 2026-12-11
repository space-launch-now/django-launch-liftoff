"""Prompt text for the vision backends (plan 7, 9 and 14).

The Render clip check owned the first form of these (plan 14). After this build the module
owns the text. Every prompt asks for JSON only, and ``parse`` reads the reply.
"""

from __future__ import annotations

from launch_liftoff.types import TILE_STATES

STATE_VOCABULARY = """Tile states (use exactly one word per tile):
- none: not the live view of the rocket: a studio, a graphic, a map, a speaker, or a replay,
  a render or an animation of a rocket.
- pad: the rocket stands on the pad and nothing is moving. A tight close-up of the rocket
  against its tower is "pad" while the rocket does not move against the tower, even with
  vapour, smoke or a lit plume in view.
- ignition: engines are lit, or there is smoke or flame at the pad, and the rocket has not
  visibly moved.
- rising: the rocket has left the pad and is climbing. Compare with the earlier tiles on the
  sheet: it is higher against the tower, the pad or the horizon, and the pad or tower is
  dropping away below it.
- flying: the rocket is well above the pad, in flight.
When you are unsure whether the rocket has moved, call it "ignition", not "rising"."""

_CLOCK_RULES = """Clock: if the webcast shows a launch clock on the tile (for example T-00:00:10 or
T+00:00:05), read it as text with its sign. If no clock shows, use null. Never guess a clock.
The clock is only a note: decide the state from the picture, never from the clock."""

_OVERLAY_RULES = """overlay_text: a list of the on-screen text strings on the tile (may be empty).
scrub_card: true only when the on-screen text says the launch is scrubbed, scrub, stand down,
postponed, a new launch date, or "no launch today". Otherwise false.
hold_card: true only when the on-screen text says the countdown is on hold or holding
(for example "HOLD", "launch on hold"). A scrub card is not a hold card, and a clock that
merely looks stopped is not a hold card. Otherwise false."""

_TILE_JSON = (
    '{"tiles": [{"tile": 1, "state": "pad", "clock": "T-00:00:10" or null, '
    '"overlay_text": ["..."], "scrub_card": false, "hold_card": false}, ...]}'
)


def fast_frame_prompt() -> str:
    """The far-mode prompt: one frame, one tile."""
    return (
        "You read one frame of a rocket launch webcast.\n"
        f"{STATE_VOCABULARY}\n{_CLOCK_RULES}\n{_OVERLAY_RULES}\n"
        'Answer with JSON only, no other text: {"tiles": [{"tile": 1, "state": "<state>", '
        '"clock": "T-00:00:10" or null, "overlay_text": [], "scrub_card": false, '
        '"hold_card": false}]}'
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
    """The speech prompt (text only): what the last two minutes of speech say is happening now.

    ``transcript`` has one line per segment, oldest first, each starting with how long ago the
    segment ended, for example ``[12 s ago] And liftoff.``
    """
    return (
        "Below is the last two minutes of speech from a rocket launch webcast, oldest first. "
        "Each line starts with how many seconds ago it ended.\n"
        "Answer four questions about the launch attempt that is happening now:\n"
        '1. lifted_off: true only when the speaker says now that the rocket has lifted off ("and '
        'liftoff", "we have liftoff", "the vehicle has cleared the tower", or a call right after '
        'liftoff such as "Falcon 9 has lifted off" or "T plus 30 seconds"). Answer false for the '
        'countdown before liftoff ("ten, nine, eight"), for "at liftoff the arm will ...", '
        '"after liftoff", "T-minus 4 minutes to liftoff", for a past launch, a replay or a '
        "description of the rocket.\n"
        "2. called_off: true only when the speaker says now that today's attempt is called off "
        '(a scrub): "we are scrubbing today", "stand down for today", "no launch today". Answer '
        'false for a hypothetical or a risk ("a scrub is possible", "if we scrub", "if for any '
        'reason launch is called off, a backup is tomorrow"), for a past event ("they scrubbed '
        'on Tuesday"), for a hold, and for a call about another launch.\n'
        "3. hold: true only when the speaker says now that the countdown is on hold or has "
        'stopped ("hold, hold, hold", "we are in a hold", "holding the count", "the count is '
        'holding"). A hold is a pause, not a scrub. A planned built-in hold counts. Answer false '
        'for "hold-down" clamps or arms, and for a hold that is already over.\n'
        "4. resumed: true only when the speaker says now that the count has resumed after a "
        "hold.\n"
        "Each true answer needs the exact words, copied from the transcript, as its quote.\n"
        'Answer with JSON only, no other text: {"lifted_off": true or false, "lifted_quote": "", '
        '"called_off": true or false, "quote": "", "hold": true or false, "hold_quote": "", '
        '"resumed": true or false, "resumed_quote": ""}\n\n'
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
