"""The rule that turns detection passes into a verdict on the language of the commentary.
Pure code: no model, no audio, no clock."""

from launch_liftoff.language import (
    LANGUAGE_MIN_PROBABILITY,
    LANGUAGE_PASSES,
    LanguageTracker,
    language_name,
    language_note,
)
from launch_liftoff.types import (
    LANGUAGE_ENGLISH,
    LANGUAGE_NOT_ENGLISH,
    LANGUAGE_UNKNOWN,
    SpokenLanguage,
)

SURE = 0.95
NOT_ENGLISH = SpokenLanguage(LANGUAGE_NOT_ENGLISH, "zh")


def run(*passes, tracker=None):
    tracker = tracker or LanguageTracker()
    for code, probability in passes:
        tracker.observe(code, probability)
    return tracker.verdict()


def test_the_defaults_are_three_passes_and_a_probability_above_a_half():
    assert LANGUAGE_PASSES == 3
    assert 0.5 < LANGUAGE_MIN_PROBABILITY < 1


def test_a_new_tracker_says_unknown():
    assert LanguageTracker().verdict() == SpokenLanguage(LANGUAGE_UNKNOWN)


def test_three_passes_in_a_row_on_one_other_language_say_not_english():
    assert run(("zh", SURE), ("zh", SURE), ("zh", SURE)) == NOT_ENGLISH


def test_two_passes_are_not_enough():
    assert run(("zh", SURE), ("zh", SURE)).kind == LANGUAGE_UNKNOWN


def test_a_pass_at_or_below_the_threshold_gives_no_verdict_and_ends_the_run():
    below = LANGUAGE_MIN_PROBABILITY
    assert run(("zh", SURE), ("zh", SURE), ("zh", below)).kind == LANGUAGE_UNKNOWN
    # The weak pass ended the run: it takes three new passes to say not English.
    tracker = LanguageTracker()
    run(("zh", SURE), ("zh", SURE), ("zh", below), tracker=tracker)
    assert run(("zh", SURE), ("zh", SURE), tracker=tracker).kind == LANGUAGE_UNKNOWN
    assert run(("zh", SURE), tracker=tracker) == NOT_ENGLISH


def test_noise_that_names_a_different_language_each_pass_says_unknown():
    noise = [("zh", SURE), ("es", SURE), ("ja", SURE), ("ru", SURE), ("zh", SURE), ("es", SURE)]
    assert run(*noise).kind == LANGUAGE_UNKNOWN


def test_music_with_low_probabilities_says_unknown_however_long_it_lasts():
    assert run(*[("zh", 0.4)] * 10).kind == LANGUAGE_UNKNOWN


def test_three_passes_in_a_row_on_english_say_english():
    assert run(("en", SURE), ("en", SURE), ("en", SURE)) == SpokenLanguage(LANGUAGE_ENGLISH, "en")


def test_english_between_two_other_passes_says_unknown_not_english():
    assert run(("zh", SURE), ("en", SURE), ("zh", SURE), ("zh", SURE)).kind == LANGUAGE_UNKNOWN


def test_a_change_of_language_resets_the_run():
    tracker = LanguageTracker()
    run(("zh", SURE), ("zh", SURE), tracker=tracker)
    assert run(("es", SURE), tracker=tracker).kind == LANGUAGE_UNKNOWN  # not three in a row
    assert run(("zh", SURE), ("zh", SURE), tracker=tracker).kind == LANGUAGE_UNKNOWN
    assert run(("zh", SURE), tracker=tracker) == NOT_ENGLISH


def test_a_verdict_of_not_english_goes_back_to_unknown_when_a_pass_disagrees():
    tracker = LanguageTracker()
    assert run(("zh", SURE), ("zh", SURE), ("zh", SURE), tracker=tracker) == NOT_ENGLISH
    assert run(("en", SURE), tracker=tracker).kind == LANGUAGE_UNKNOWN


def test_the_passes_and_the_threshold_are_arguments():
    tracker = LanguageTracker(passes=2, min_probability=0.9)
    assert run(("zh", 0.85), ("zh", 0.85), tracker=tracker).kind == LANGUAGE_UNKNOWN
    assert run(("zh", 0.91), ("zh", 0.91), tracker=tracker) == NOT_ENGLISH


# --- The note of a notice ------------------------------------------------------------------------


def test_a_silent_notice_with_not_english_commentary_says_so_with_the_language_name():
    assert language_note("silent", NOT_ENGLISH) == "commentary is not English (Chinese)"


def test_a_code_with_no_name_is_shown_as_the_code():
    assert language_name("zz") == "zz"
    assert language_note("silent", SpokenLanguage(LANGUAGE_NOT_ENGLISH, "zz")) == (
        "commentary is not English (zz)"
    )


def test_no_other_verdict_gets_the_line():
    for verdict in ("agrees", "disagrees", "not_run", ""):
        assert language_note(verdict, NOT_ENGLISH) == ""


def test_no_other_language_verdict_gets_the_line():
    for language in (None, SpokenLanguage(), SpokenLanguage(LANGUAGE_ENGLISH, "en")):
        assert language_note("silent", language) == ""


def test_the_silent_verdict_is_the_one_of_the_commentary_judge():
    # language.py keeps its own copy: the transcribers may not import the engine.
    from launch_liftoff.engine.commentary import SILENT
    from launch_liftoff.language import _SILENT

    assert _SILENT == SILENT
