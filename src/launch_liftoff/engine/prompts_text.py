"""The prompt of the on-screen text witness (build unit U14).

It lives apart from ``prompts.py`` so that the work on that file does not clash with this one.
The reply is JSON in the shape ``parse_frame`` reads, plus one extra flag, ``new_time_same_day``,
that the witness reads itself.
"""

from __future__ import annotations

__all__ = ["NEW_TIME_KEY", "text_frame_prompt"]

NEW_TIME_KEY = "new_time_same_day"

_RULES = """You read the on-screen text of one frame of a rocket launch webcast. Read only text that
is drawn on the picture: a title card, a banner, a lower third, a graphic. Do not read a sign
or a label that is part of the scene itself, and do not guess at text you cannot read.

overlay_text: a list of the text strings you can read on the frame (empty when there is none).

scrub_card: true only when the on-screen text says the launch is scrubbed: for example
"scrub", "scrubbed", "stand down", "no launch today", "launch postponed", or a new launch DATE
on a later day. Otherwise false.

hold_card: true only when the on-screen text says the countdown is on hold or holding (for
example "HOLD", "holding", "launch on hold"), or gives a NEW launch TIME on the SAME DAY (for
example "new launch time 3:45 PM", "now targeting 4:10 PM today", "T-0 moved to 3:45 PM").
A new time on the same day is a hold, not a scrub. Otherwise false.

new_time_same_day: true only when the text gives a new launch time on the same day. When it is
true, hold_card is true and scrub_card is false. Otherwise false.

A card that says both a hold and a scrub is a scrub only when it says the launch will not
happen today. A clock that merely looks stopped is not a card. A launch clock, a mission
name and a "live" badge are text, but they are not cards."""

_JSON = (
    '{"tiles": [{"tile": 1, "overlay_text": ["..."], "scrub_card": false, '
    '"hold_card": false, "new_time_same_day": false}]}'
)


def text_frame_prompt() -> str:
    """The prompt for one frame, for the fast tier."""
    return f"{_RULES}\nAnswer with JSON only, no other text: {_JSON}"
