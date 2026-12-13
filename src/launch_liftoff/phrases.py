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


def scrub_phrase_hits(text: str) -> list[str]:
    """Return the scrub phrases in ``text``, with hold phrases cut out first."""
    lowered = _HOLD_RE.sub(" ", text.lower())
    return sorted(set(_SCRUB_RE.findall(lowered)))


def has_scrub_phrase(text: str) -> bool:
    """True when the strong model should read the transcript for a scrub."""
    return bool(scrub_phrase_hits(text))


_KINDS = {"scrub": _SCRUB_RE, "hold": _HOLD_RE, "resume": _RESUME_RE, "liftoff": _LIFTOFF_RE}


def has_hold_phrase(text: str) -> bool:
    return bool(_HOLD_RE.search(text.lower()))


def has_resume_phrase(text: str) -> bool:
    return bool(_RESUME_RE.search(text.lower()))


def has_liftoff_phrase(text: str) -> bool:
    return bool(_LIFTOFF_RE.search(text.lower()))


def speech_triggers(text: str) -> set[str]:
    """The kinds of speech in ``text``: any of ``scrub``, ``hold``, ``resume``, ``liftoff``."""
    lowered = text.lower()
    found = {kind for kind, regex in _KINDS.items() if kind != "scrub" and regex.search(lowered)}
    if has_scrub_phrase(text):
        found.add("scrub")
    return found
