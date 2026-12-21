import pytest

from launch_liftoff import prompts
from launch_liftoff.phrases import LIFTOFF_PHRASES, SCRUB_PHRASES, speech_triggers


def test_the_frame_prompt_carries_the_vocabulary_and_the_unsure_rule():
    text = prompts.fast_frame_prompt()
    for word in ("none", "pad", "ignition", "rising", "flying"):
        assert word in text
    assert 'call it "ignition", not "rising"' in text
    assert "JSON" in text
    flat = " ".join(text.split())
    assert "never from the clock" in flat  # the clock is a note, not a deciding input
    assert "replay, a render or an animation" in flat
    assert "Never guess a clock" in flat


def test_the_frame_prompt_asks_for_every_clock_and_its_kind():
    flat = " ".join(prompts.fast_frame_prompt().split())
    assert "list every clock" in flat
    for kind in ('"countdown"', '"wall"', '"planned_t0"', '"other"'):
        assert kind in flat
    assert '"clocks": [' in flat
    assert 'call none "countdown"' in flat


def test_the_frame_prompt_keeps_a_held_countdown_apart_from_a_timer_that_runs_on():
    flat = " ".join(prompts.fast_frame_prompt().split())
    # A held countdown can show a pause mark and drop its sign; it is still the countdown.
    assert "A pause or hold mark beside a clock means the count is held" in flat
    assert "Write the countdown with its sign, T- before liftoff and T+ after" in flat
    assert "One clock with such a sign is the countdown" in flat
    assert "a second timer to the planned liftoff" in flat
    assert 'a different clock that still runs is "planned_t0"' in flat
    assert "Copy the text of these other clocks as shown" in flat


def test_the_frame_prompt_asks_for_no_card_answer_because_the_clock_witness_drops_it():
    # Only the clock witness uses this prompt, and it reads the clock and nothing else. A card
    # line here could never reach a decision, and it once lacked the same-day rule (a new time
    # on the same day is a hold card, never a scrub card). The text witness owns the cards.
    text = prompts.fast_frame_prompt()
    for word in ("scrub_card", "hold_card", "overlay_text", "postponed"):
        assert word not in text


def test_the_speech_prompt_says_a_delay_is_not_called_off():
    flat = " ".join(prompts.transcript_prompt("[3 s ago] we are recycling").split())
    start = flat.index("2. called_off")
    question = flat[start : flat.index("3. hold")]
    assert "A delay is not a scrub" in question
    for delay in (
        "a new T-0 or a moved launch time on the same day",
        '"we are recycling"',
        "resetting the clock",
    ):
        assert delay in question
    assert "answer false" in question
    # the true cases stay
    for scrub in ('"we are scrubbing today"', '"stand down for today"', '"no launch today"'):
        assert scrub in question


def test_transcript_prompt_asks_four_questions_and_rejects_hypothetical_past_and_replay():
    text = prompts.transcript_prompt("[3 s ago] hold, hold, hold")
    for key in ("lifted_off", "called_off", "hold", "resumed", "lifted_quote", "resumed_quote"):
        assert key in text
    assert "hypothetical" in text
    assert "past event" in text
    assert "past launch, a replay" in text
    assert "hold-down" in text
    assert text.endswith("[3 s ago] hold, hold, hold")


def test_the_hold_question_takes_an_abort_after_ignition_and_not_an_earlier_stop():
    # Tasks#2150: with no case for an abort the reader gave no hold, or a late one.
    flat = " ".join(prompts.transcript_prompt("[3 s ago] engine stop").split())
    question = flat[flat.index("3. hold") : flat.index("4. resumed")]
    cases = ("an abort", "an engine stop", "engines that lit", "did not lift off", "any language")
    for case in cases:
        assert case in question
    assert "a call-off of today's attempt is a scrub" in question
    assert "an explanation of an earlier stop" in question
    for no in ("abort modes", "launch abort system", "a possible abort", "another launch"):
        assert no in question
    # The transcriber wrote "abort" as "a board" in three of the five aborts of the replay set.
    assert '"abort" as "a board" or "aboard"' in question


def test_speech_triggers_name_each_kind_once():
    assert speech_triggers("hold, hold, hold") == {"hold"}
    assert speech_triggers("we may scrub; ten, nine, liftoff") == {"scrub", "liftoff"}
    assert speech_triggers("resuming the count after the hold at T-5") == {"resume"}
    assert speech_triggers("a clean pad and a clear sky") == set()


@pytest.mark.parametrize("phrase", SCRUB_PHRASES)
def test_every_scrub_phrase_starts_a_scrub_read(phrase):
    assert "scrub" in speech_triggers(f"Okay, folks, {phrase}. Thanks.")


def test_hold_phrases_are_cut_out_before_the_scrub_search():
    for text in ("hold, hold, hold", "We are in a hold right now", "holding the count at T-3"):
        assert "scrub" not in speech_triggers(text)
    assert "scrub" in speech_triggers("we are in a hold, but we may scrub")
    assert speech_triggers("They SCRUBBED on Tuesday") == {"scrub"}
    assert speech_triggers("a clean pad and a clear sky") == set()


@pytest.mark.parametrize("phrase", LIFTOFF_PHRASES)
def test_every_liftoff_phrase_starts_a_liftoff_read(phrase):
    assert "liftoff" in speech_triggers(f"Okay, {phrase}, go Falcon.")


def test_liftoff_words_as_a_transcriber_writes_them():
    for text in ("And liftoffs. Go, SpaceX.", "3, 2, 1, lift off the Falcon 9", "Lift-off!"):
        assert "liftoff" in speech_triggers(text)
    assert "liftoff" not in speech_triggers("the shiftoffset of the clamp")


def test_hold_and_resume_phrases():
    assert "hold" in speech_triggers("Hold, hold, hold.")
    assert "hold" in speech_triggers("the count is on hold")
    assert "hold" not in speech_triggers("the four hold downs of the rocket")  # clamps, not a hold
    assert "resume" in speech_triggers("We are resuming the count")
    assert "resume" not in speech_triggers("the rocket is fully loaded")


# --- Tasks#1894: abort words, "window tomorrow" and "call ... to hold" -------------------


@pytest.mark.parametrize(
    "text",
    [
        "launch abort is running",
        "this launch has been aborted.",
        "we are aborting the countdown",
        "We have another window tomorrow",
    ],
)
def test_abort_words_and_window_tomorrow_start_a_scrub_read(text):
    assert speech_triggers(text) == {"scrub"}


def test_a_call_to_hold_is_a_hold_and_not_a_scrub():
    text = "we got a call from the launch director to hold"
    assert speech_triggers(text) == {"hold"}
    assert "hold" in speech_triggers("Call to hold. Call to hold.")
    assert "hold" in speech_triggers("the call, again, is to hold")


@pytest.mark.parametrize(
    "text",
    [
        "the call is go. We are ready to hold the vehicle on the pad",
        "the call from the weather officer and the range and the director to hold",
        "to hold the line, call the director",
        "a call for propellant loading to begin and then the crew will hold hands",
        "recall to hold",
    ],
)
def test_call_and_to_hold_far_apart_or_out_of_order_are_no_hold(text):
    assert "hold" not in speech_triggers(text)


def test_a_word_that_only_contains_abort_is_no_scrub():
    assert "scrub" not in speech_triggers("the labor of an aborigine")
    assert "scrub" not in speech_triggers("an abortive attempt")


# --- Tasks#1862: the plain misses are on the list, the list is a fast path -----------------------


@pytest.mark.parametrize(
    "text",
    [
        "we won't launch today",
        "we won\u2019t launch today",  # a curly apostrophe is a plain one
        "We are not gonna launch tonight",
        "we are not going to launch",
        "that is not launching today",
        "no launch tonight folks",
        "we will call it for today",
        "we are done for the day",
        "the teams are done for tonight",
        "another scrubs the attempt",
    ],
)
def test_the_plain_misses_start_a_scrub_read(text):
    assert speech_triggers(text) == {"scrub"}


def test_words_that_no_phrase_holds_start_no_read_by_phrase():
    # The timed reads of the speech witness hear these (tests/engine/test_speech.py).
    assert speech_triggers("well that is it for tonight everybody") == set()


def test_the_called_off_quote_is_the_newest_sentence_that_says_it():
    # Tasks#1862: the words said again confirm a scrub only when the model quotes the new ones.
    flat = " ".join(prompts.transcript_prompt("[3 s ago] we are done for today").split())
    question = flat[flat.index("2. called_off") : flat.index("3. hold")]
    assert "quote the newest sentence that says it" in question
