"""The frozen prompt of the strong look (build plan U11, Tasks#1865). No Django import.

The text is our own words, copied from the frozen look of the rolling-look test. Do not edit it:
the test pinned the accuracy of exactly these words, and ``tests/engine/test_look.py`` pins the
text.
"""

from __future__ import annotations

__all__ = ["LOOK_PROMPT", "look_prompt"]


def look_prompt(n: int = 4) -> str:
    """The question for a picture of ``n`` frames, 1 second apart."""
    return (
        f"These {n} frames come from a live rocket-launch webcast. They are 1 second apart, "
        "in time order "
        f"(frame 1 is the oldest, frame {n} is the newest), left to right then top to bottom. "
        "Question: as of the newest frame, is a real rocket climbing away from its launch pad "
        "on the live camera feed? "
        "Do not use any on-screen clock, countdown, T-plus or T-minus text, or telemetry "
        "numbers: judge only from the pictures of the rocket and scene. "
        "Answer true only if the rocket has visibly left the pad and moved upward: its body "
        "or flame is clearly higher against the pad, tower or horizon "
        "in the newest frames than in the first frames, and it is still rising. "
        "Answer false if the rocket is still standing on the pad (engine start, flame, smoke, "
        "glare or a camera cut, with the rocket not yet moved up), "
        "for a replay or highlight clip, a computer render or animation, a promo or graphic, "
        "a hold or abort, or when no rocket is in view. "
        "Write no reasoning. Your whole reply must be one JSON object and nothing else, "
        'starting with {: {"climbing": true or false, "confidence": number 0 to 1, '
        '"why": "at most 8 words"}'
    )


LOOK_PROMPT = look_prompt(4)
