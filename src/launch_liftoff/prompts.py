"""Prompt text for the vision backends (plan 7, 9 and 14).

The Render clip check owned the first form of these (plan 14). After this build the module
owns the text. Every prompt asks for JSON only, and ``parse`` reads the reply. Only the clock
witness uses ``fast_frame_prompt``; the speech read uses ``transcript_prompt``.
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

_CLOCK_RULES = """\
Clocks: list every clock on the tile, each with its text and its kind:
- "countdown": the webcast's clock that counts to liftoff and up after it, often on the launch
  timeline near the bottom. It shows T- or a minus sign before liftoff and T+ or a plus sign after,
  whatever its label. One clock with such a sign is the countdown. A pause or hold mark beside a
  clock means the count is held: that clock is the countdown, and a different clock that still runs
  is "planned_t0". Write the countdown with its sign, T- before liftoff and T+ after, also when the
  screen shows the sign only as a label or not at all (for example T-00:00:10).
- "wall": a time-of-day clock (UTC or local).
- "planned_t0": the planned T-0 time, or a second timer to the planned liftoff, often in a corner
  or a banner.
- "other": any other clock.
Copy the text of these other clocks as shown. When you cannot tell which clock is the countdown,
call none "countdown". If no clock shows, use []. Never guess a clock.
The clocks are only a note: decide the state from the picture, never from the clock."""


def fast_frame_prompt() -> str:
    """The far-mode prompt: one frame, one tile."""
    return (
        "You read one frame of a rocket launch webcast.\n"
        f"{STATE_VOCABULARY}\n{_CLOCK_RULES}\n"
        'Answer with JSON only, no other text: {"tiles": [{"tile": 1, "state": "<state>", '
        '"clocks": [{"text": "T-00:00:10", "kind": "countdown"}]}]}'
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
        '(a scrub): "we are scrubbing today", "stand down for today", "no launch today". A delay '
        "is not a scrub: answer false for a new T-0 or a moved launch time on the same day, "
        '"we are recycling", "holding", "standing down from this attempt for now and resetting '
        'the clock". Answer false for a hypothetical or a risk ("a scrub is possible", '
        '"if we scrub", "if for any reason launch is called off, a backup is tomorrow"), '
        'for a past event ("they scrubbed on Tuesday"), for a hold, and for a call about '
        "another launch. When it is true, quote the newest sentence that says it: of all the "
        "lines that say that today's attempt is off, the one with the fewest seconds ago, even "
        "when an earlier line says it more clearly.\n"
        "3. hold: true only when the speaker says now that the countdown is on hold or has "
        'stopped ("hold, hold, hold", "we are in a hold", "holding the count", "the count is '
        'holding"), or that this attempt just had an abort, an engine stop, or engines that lit '
        "and the rocket did not lift off. Judge the words in any language. A hold is a pause, "
        "not a scrub: a call-off of today's attempt is a scrub (question 2). A planned built-in "
        'hold counts. Answer false for "hold-down" clamps or arms, for a hold that is already '
        "over, for an explanation of an earlier stop (one from minutes ago, not one that has just "
        "happened), for a possible abort, abort modes or a launch abort system, and for a stop of "
        "an earlier attempt or another launch. The words come from speech recognition, which can "
        'write "abort" as "a board" or "aboard": when the count has just run out and "a board" '
        'or "aboard" makes no sense as written, read it as "abort".\n'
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
    "transcript_prompt",
]
