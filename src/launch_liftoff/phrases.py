"""Phrases for the speech pre-filter (plan 9.1). They decide only whether the strong model reads
the transcript; the strong model makes the call (see ``prompts.transcript_prompt``).

Four kinds of speech start a read: a liftoff call, a scrub, a hold and a resume. Hold phrases
are cut out before the scrub search, because a hold is a pause and not a scrub.
"""

from __future__ import annotations

import re

SCRUB_PHRASES: tuple[str, ...] = (
    "scrub",
    "scrubbed",
    "scrubbing",
    "stand down",
    "standing down",
    "no launch today",
    "will not launch today",
    "called off",
    "try again tomorrow",
    "stand down for today",
    "abort",
    "aborted",
    "aborting",
    "window tomorrow",
    # The plain misses (Tasks#1862): the list is a fast path, not a gate. The timed reads of the
    # speech witness hear a scrub in any words, so this list need not be complete.
    "won't launch",
    "will not launch",
    "not going to launch",
    "not gonna launch",
    "not launching",
    "not going to fly",
    "not gonna fly",
    "no launch tonight",
    "no launch this evening",
    "call it for today",
    "done for the day",
    "done for tonight",
    "scrubs",
)

# A hold is a pause, not a scrub. These never start a scrub check; they start a hold check.
HOLD_PHRASES: tuple[str, ...] = (
    "hold, hold, hold",
    "hold hold hold",
    "we are in a hold",
    "we're in a hold",
    "in a hold",
    "on hold",
    "holding the count",
    "holding at",
    "we are holding",
    "we're holding",
    "count is holding",
    "countdown is holding",
    "hold hold",
)

# A hold said with a gap in the words: "a call from the launch director to hold". Each one is a
# regular expression. At most 5 words may stand inside the gap, and no full stop, question mark
# or exclamation mark: "the call is go. Ready to hold the vehicle" is no hold.
HOLD_PATTERNS: tuple[str, ...] = (r"\bcall\b(?:[^\w.!?]+\w+){0,5}?[^\w.!?]+to[^\w.!?]+hold\b",)

# The count goes on after a hold.
RESUME_PHRASES: tuple[str, ...] = (
    "resume",
    "resumed",
    "resuming",
    "resumes",
    "back in the count",
    "picked up the count",
    "pick up the count",
    "counting again",
)

# The words of a liftoff call, and of the calls right after it.
LIFTOFF_PHRASES: tuple[str, ...] = (
    "liftoff",
    "liftoffs",
    "lift off",
    "lift-off",
    "lifts off",
    "lifted off",
    "lifting off",
    "cleared the tower",
    "clear the tower",
    "clears the tower",
    "we have liftoff",
    "t plus",
    "t-plus",
)

_HOLD_RE = re.compile(
    "|".join(
        [re.escape(p) for p in sorted(HOLD_PHRASES, key=len, reverse=True)] + list(HOLD_PATTERNS)
    )
)
_SCRUB_RE = re.compile(r"\b(?:" + "|".join(re.escape(p) for p in SCRUB_PHRASES) + r")\b")
_RESUME_RE = re.compile(r"\b(?:" + "|".join(re.escape(p) for p in RESUME_PHRASES) + r")\b")
_LIFTOFF_RE = re.compile(r"\b(?:" + "|".join(re.escape(p) for p in LIFTOFF_PHRASES) + r")\b")


_KINDS = {"scrub": _SCRUB_RE, "hold": _HOLD_RE, "resume": _RESUME_RE, "liftoff": _LIFTOFF_RE}


def speech_triggers(text: str) -> set[str]:
    """The kinds of speech in ``text``: any of ``scrub``, ``hold``, ``resume``, ``liftoff``.

    Hold phrases are cut out before the scrub search: a hold is a pause, not a scrub.
    """
    lowered = text.lower().replace("’", "'")  # a curly apostrophe is a plain one
    found = {kind for kind, regex in _KINDS.items() if kind != "scrub" and regex.search(lowered)}
    if _SCRUB_RE.search(_HOLD_RE.sub(" ", lowered)):
        found.add("scrub")
    return found
