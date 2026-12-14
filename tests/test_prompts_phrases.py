import io

import pytest
from PIL import Image

from launch_liftoff import prompts
from launch_liftoff.errors import StreamError
from launch_liftoff.phrases import (
    LIFTOFF_PHRASES,
    SCRUB_PHRASES,
    has_hold_phrase,
    has_liftoff_phrase,
    has_resume_phrase,
    has_scrub_phrase,
    scrub_phrase_hits,
    speech_triggers,
)
from launch_liftoff.sheet import build_sheet
from launch_liftoff.testing import stub_frames
from launch_liftoff.types import Frame

from .helpers import NET


def open_sheet(sheet):
    return Image.open(io.BytesIO(sheet.jpeg))


def test_sheet_of_nine_is_three_columns_of_480():
    frames = stub_frames(NET, ["pad"] * 9)
    sheet = build_sheet(frames)
    image = open_sheet(sheet)
    assert image.width == 3 * 480
    assert image.height == 3 * 270  # 320x180 scaled to 480 wide is 270 high
    assert sheet.times == tuple(f.taken_at for f in frames)


def test_sheet_keeps_the_newest_fifteen():
    frames = stub_frames(NET, ["pad"] * 20)
    sheet = build_sheet(frames)
    assert len(sheet.frames) == 15
    assert sheet.frames[0] is frames[5]
    assert open_sheet(sheet).height == 5 * 270


def test_sheet_with_one_frame_is_one_tile_wide():
    image = open_sheet(build_sheet(stub_frames(NET, ["pad"])))
    assert image.width == 480


def test_sheet_labels_are_drawn_in_yellow():
    sheet = build_sheet(stub_frames(NET, ["none"] * 3, step_s=5))
    image = open_sheet(sheet).convert("RGB")
    yellow = sum(
        1
        for x in range(image.width - 200, image.width, 2)
        for y in range(0, 50)
        if image.getpixel((x, y))[0] > 200 and image.getpixel((x, y))[2] < 120
    )
    assert yellow > 20


def test_sheet_needs_frames_and_real_images():
    with pytest.raises(ValueError):
        build_sheet([])
    with pytest.raises(StreamError):
        build_sheet([Frame(jpeg=b"not an image", taken_at=NET)])


def test_prompts_carry_the_vocabulary_and_the_unsure_rule():
    for text in (
        prompts.fast_frame_prompt(),
        prompts.fast_sheet_prompt(9),
        prompts.strong_sheet_prompt(9),
    ):
        for word in ("none", "pad", "ignition", "rising", "flying"):
            assert word in text
        assert 'call it "ignition", not "rising"' in text
        assert "overlay_text" in text
        assert "scrub_card" in text
        assert "hold_card" in text
        assert "JSON" in text
    assert "9 frames" in prompts.fast_sheet_prompt(9)
    sheet = " ".join(prompts.fast_sheet_prompt(9).split())
    assert "A scrub card is not a hold card" in sheet
    assert "never from the clock" in sheet  # the clock is a note, not a deciding input
    assert "replay, a render or an animation" in sheet


def test_transcript_prompt_asks_four_questions_and_rejects_hypothetical_past_and_replay():
    text = prompts.transcript_prompt("[3 s ago] hold, hold, hold")
    for key in ("lifted_off", "called_off", "hold", "resumed", "lifted_quote", "resumed_quote"):
        assert key in text
    assert "hypothetical" in text
    assert "past event" in text
    assert "past launch, a replay" in text
    assert "hold-down" in text
    assert text.endswith("[3 s ago] hold, hold, hold")


@pytest.mark.parametrize("phrase", SCRUB_PHRASES)
def test_every_scrub_phrase_is_found(phrase):
    assert has_scrub_phrase(f"Okay, folks, {phrase}. Thanks.")


def test_hold_phrases_are_excluded():
    for text in ("hold, hold, hold", "We are in a hold right now", "holding the count at T-3"):
        assert not has_scrub_phrase(text)
    assert has_scrub_phrase("we are in a hold, but we may scrub")
    assert scrub_phrase_hits("They SCRUBBED on Tuesday") == ["scrubbed"]
    assert not has_scrub_phrase("a clean pad and a clear sky")


@pytest.mark.parametrize("phrase", LIFTOFF_PHRASES)
def test_every_liftoff_phrase_is_found(phrase):
    assert has_liftoff_phrase(f"Okay, {phrase}, go Falcon.")


def test_liftoff_words_as_a_transcriber_writes_them():
    for text in ("And liftoffs. Go, SpaceX.", "3, 2, 1, lift off the Falcon 9", "Lift-off!"):
        assert has_liftoff_phrase(text)
    assert not has_liftoff_phrase("the shiftoffset of the clamp")


def test_hold_and_resume_phrases():
    assert has_hold_phrase("Hold, hold, hold.")
    assert has_hold_phrase("the count is on hold")
    assert not has_hold_phrase("the four hold downs of the rocket")  # clamps, not a hold
    assert has_resume_phrase("We are resuming the count")
    assert not has_resume_phrase("the rocket is fully loaded")


def test_speech_triggers_name_each_kind_once():
    assert speech_triggers("hold, hold, hold") == {"hold"}
    assert speech_triggers("we may scrub; ten, nine, liftoff") == {"scrub", "liftoff"}
    assert speech_triggers("resuming the count after the hold at T-5") == {"resume"}
    assert speech_triggers("a clean pad and a clear sky") == set()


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
    assert has_hold_phrase(text)
    assert speech_triggers(text) == {"hold"}
    assert not has_scrub_phrase(text)
    assert has_hold_phrase("Call to hold. Call to hold.")
    assert has_hold_phrase("the call, again, is to hold")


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
    assert not has_hold_phrase(text)


def test_a_word_that_only_contains_abort_is_no_scrub():
    assert not has_scrub_phrase("the labor of an aborigine")
    assert not has_scrub_phrase("an abortive attempt")
