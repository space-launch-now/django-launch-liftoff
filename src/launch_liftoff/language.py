"""The language of the commentary (Tasks#1973). Pure code: no model, no Django.

The transcriber is forced to English, and for speech in another language it writes a rough
English rendering anyway, so the words cannot say that the commentary is not English. A
detection pass of the model can: it reads the audio and gives a language and a probability.
One pass is not trusted. ``LanguageTracker`` says "not English" only when ``LANGUAGE_PASSES``
passes in a row agree on one language that is not English, each above ``LANGUAGE_MIN_PROBABILITY``.
Anything else (music, engine noise, mixed audio, too few passes) is "unknown", and English is
"English" by the same rule.
"""

from __future__ import annotations

from launch_liftoff.types import (
    LANGUAGE_ENGLISH,
    LANGUAGE_NOT_ENGLISH,
    LANGUAGE_UNKNOWN,
    SpokenLanguage,
)

__all__ = [
    "LANGUAGE_MIN_PROBABILITY",
    "LANGUAGE_PASSES",
    "LanguageTracker",
    "language_name",
    "language_note",
]

# Detection passes in a row that must agree on one language before the verdict is not "unknown".
LANGUAGE_PASSES = 3
# A pass counts only when the model gives its top language more than this probability.
LANGUAGE_MIN_PROBABILITY = 0.6

_ENGLISH_CODE = "en"
_SILENT = "silent"  # the audio verdict of ``engine.commentary`` that the note replaces

# The names of the languages that a launch webcast may use. Any other code stays a code.
_NAMES = {
    "ar": "Arabic", "de": "German", "es": "Spanish", "fr": "French", "he": "Hebrew",
    "hi": "Hindi", "id": "Indonesian", "it": "Italian", "ja": "Japanese", "ko": "Korean",
    "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "ru": "Russian", "sv": "Swedish",
    "th": "Thai", "tr": "Turkish", "uk": "Ukrainian", "vi": "Vietnamese", "zh": "Chinese",
}  # fmt: skip


def language_name(code: str) -> str:
    """The English name of a language code, or the code itself when it is not in the list."""
    return _NAMES.get(code, code)


class LanguageTracker:
    """The run of detection passes of one stream, and the verdict it gives."""

    def __init__(
        self,
        passes: int = LANGUAGE_PASSES,
        min_probability: float = LANGUAGE_MIN_PROBABILITY,
    ) -> None:
        self._passes = max(1, passes)
        self._min = min_probability
        self._code = ""  # the language of the run
        self._count = 0  # the passes in the run

    def observe(self, code: str, probability: float) -> None:
        """Take one pass. A pass below the threshold, or with another language, ends the run."""
        if not code or probability <= self._min:
            self._code, self._count = "", 0
        elif code == self._code:
            self._count += 1
        else:
            self._code, self._count = code, 1

    def verdict(self) -> SpokenLanguage:
        if self._count < self._passes:
            return SpokenLanguage(LANGUAGE_UNKNOWN)
        if self._code == _ENGLISH_CODE:
            return SpokenLanguage(LANGUAGE_ENGLISH, self._code)
        return SpokenLanguage(LANGUAGE_NOT_ENGLISH, self._code)


def language_note(speech_verdict: str, language: SpokenLanguage | None) -> str:
    """The note of a notice when the audio verdict is ``silent`` and the commentary is not
    English; an empty string for every other case (the notice keeps its own note)."""
    if speech_verdict != _SILENT or language is None or language.kind != LANGUAGE_NOT_ENGLISH:
        return ""
    return f"commentary is not English ({language_name(language.code)})"
