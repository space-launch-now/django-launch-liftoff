"""Phrases for the S3 pre-filter (plan 9.1). Hold phrases are cut out before the scrub search.

The filter only decides whether the strong model reads the transcript. The strong model
makes the call (see ``prompts.transcript_prompt``).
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
)

# A hold is a pause, not a scrub. These never start a scrub check.
HOLD_PHRASES: tuple[str, ...] = (
    "hold, hold, hold",
    "hold hold hold",
    "we are in a hold",
    "we're in a hold",
    "in a hold",
    "holding the count",
    "holding at",
    "count is holding",
    "hold hold",
)

_HOLD_RE = re.compile("|".join(re.escape(p) for p in sorted(HOLD_PHRASES, key=len, reverse=True)))
_SCRUB_RE = re.compile(r"\b(?:" + "|".join(re.escape(p) for p in SCRUB_PHRASES) + r")\b")


def scrub_phrase_hits(text: str) -> list[str]:
    """Return the scrub phrases in ``text``, with hold phrases cut out first."""
    lowered = _HOLD_RE.sub(" ", text.lower())
    return sorted(set(_SCRUB_RE.findall(lowered)))


def has_scrub_phrase(text: str) -> bool:
    """True when the strong model should read the transcript."""
    return bool(scrub_phrase_hits(text))
