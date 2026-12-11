import io

import pytest
from PIL import Image

from launch_liftoff import prompts
from launch_liftoff.errors import StreamError
from launch_liftoff.phrases import SCRUB_PHRASES, has_scrub_phrase, scrub_phrase_hits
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
        assert "JSON" in text
    assert "9 frames" in prompts.fast_sheet_prompt(9)
    assert "NOT a scrub card" in " ".join(prompts.fast_sheet_prompt(9).split())


def test_transcript_prompt_rejects_hypothetical_past_and_hold():
    text = prompts.transcript_prompt("hold, hold, hold")
    assert "hypothetical" in text
    assert "past event" in text
    assert "hold" in text
    assert "called_off" in text
    assert text.endswith("hold, hold, hold")


@pytest.mark.parametrize("phrase", SCRUB_PHRASES)
def test_every_scrub_phrase_is_found(phrase):
    assert has_scrub_phrase(f"Okay, folks, {phrase}. Thanks.")


def test_hold_phrases_are_excluded():
    for text in ("hold, hold, hold", "We are in a hold right now", "holding the count at T-3"):
        assert not has_scrub_phrase(text)
    assert has_scrub_phrase("we are in a hold, but we may scrub")
    assert scrub_phrase_hits("They SCRUBBED on Tuesday") == ["scrubbed"]
    assert not has_scrub_phrase("a clean pad and a clear sky")
