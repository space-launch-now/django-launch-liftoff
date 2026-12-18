import json

import pytest

from launch_liftoff.errors import VisionError
from launch_liftoff.parse import extract_json, parse_frame, parse_speech_call

from .helpers import at


def reply(*entries):
    return json.dumps({"tiles": list(entries)})


def frame(*entries):
    return parse_frame(reply(*entries), at(0))


def test_parse_frame_reads_every_field_of_the_entry_for_tile_1():
    tile = frame(
        {"tile": 2, "state": "flying"},
        {
            "tile": 1,
            "state": "rising",
            "clock": "T+00:00:03",
            "overlay_text": ["LIFTOFF"],
            "hold_card": True,
        },
    )
    assert tile.state == "rising"
    assert tile.taken_at == at(0)
    assert tile.clock.seconds == 3
    assert tile.clock.is_plus
    assert tile.overlay_text == ("LIFTOFF",)
    assert tile.hold_card is True


def test_parse_tolerates_fences_and_prose():
    body = json.dumps({"tiles": [{"tile": 1, "state": "pad", "clock": None}]})
    for text in (
        f"```json\n{body}\n```",
        f"Here you go:\n```\n{body}\n```\nDone.",
        f"Sure. {body}",
    ):
        assert parse_frame(text, at(0)).state == "pad"


def test_parse_accepts_a_bare_list_and_takes_the_first_by_position():
    text = json.dumps([{"state": "pad"}, {"state": "none"}])
    assert parse_frame(text, at(0)).state == "pad"


def test_unknown_state_means_ignition():
    assert frame({"tile": 1, "state": "exploding"}).state == "ignition"
    assert frame({"tile": 1}).state == "ignition"


def test_an_entry_for_another_tile_is_no_reading():
    with pytest.raises(VisionError, match="no usable tile"):
        frame({"tile": 9, "state": "pad"})


def test_scrub_card_must_be_true():
    assert frame({"tile": 1, "state": "pad", "scrub_card": "yes"}).scrub_card is False
    assert frame({"tile": 1, "state": "pad", "scrub_card": True}).scrub_card


@pytest.mark.parametrize(
    ("value", "seconds", "text"),
    [
        ("T-00:03:12", -192, "T-00:03:12"),
        ("T+00:00:05", 5, "T+00:00:05"),
        ("t-3:12", -192, "T-00:03:12"),
        ("-00:00:10", -10, "T-00:00:10"),
        (-90, -90, "T-00:01:30"),
        (7, 7, "T+00:00:07"),
        ("T-MINUS 00:01:03", -63, "T-00:01:03"),
        ("t minus 1:03", -63, "T-00:01:03"),
        ("T-PLUS 00:00:05", 5, "T+00:00:05"),
        ("T-MINUS -00:00:10", -10, "T-00:00:10"),
    ],
)
def test_the_clock_of_a_frame_is_read(value, seconds, text):
    reading = frame({"tile": 1, "state": "pad", "clock": value}).clock
    assert (reading.seconds, reading.text) == (seconds, text)


@pytest.mark.parametrize("value", [None, "", "none", "12:30 PM", {}, True])
def test_a_clock_that_is_no_clock_is_none(value):
    assert frame({"tile": 1, "state": "pad", "clock": value}).clock is None


def test_t_minus_zero_is_still_minus():
    assert frame({"tile": 1, "state": "pad", "clock": "T-00:00:00"}).clock.is_minus


def clocks(*entries, **extra):
    return frame({"tile": 1, "state": "pad", "clocks": list(entries), **extra}).clock


def clock(text, kind="countdown"):
    return {"text": text, "kind": kind}


def test_the_countdown_is_the_clock_labelled_countdown():
    reading = clocks(
        clock("+12:00:05", "wall"), clock("T-00:00:10", " Countdown "), clock("-1:00", "planned_t0")
    )
    assert (reading.seconds, reading.text) == (-10, "T-00:00:10")


def test_one_countdown_text_shown_twice_is_one_countdown():
    assert clocks(clock("T-00:00:10"), clock("-00:00:10")).seconds == -10


@pytest.mark.parametrize(
    "entries",
    [
        [],
        [clock("T-00:00:10", "other")],
        [clock("T-00:00:10", "wall"), clock("T-00:10:00", "planned_t0")],
        [clock("T-00:00:10"), clock("T-00:10:00")],
        [{"text": "T-00:00:10"}],
        [clock("T-00:00:10", 5)],
        [clock("12:30 PM")],
        [clock({})],
        ["T-00:00:10", None, 7],
    ],
)
def test_no_single_countdown_is_no_clock(entries):
    assert clocks(*entries) is None


@pytest.mark.parametrize("value", [None, "T-00:00:10", 5, {"text": "T-00:00:10"}])
def test_clocks_that_are_not_a_list_are_no_clock(value):
    assert frame({"tile": 1, "state": "pad", "clocks": value}).clock is None


def test_the_list_of_clocks_wins_over_the_single_clock():
    assert clocks(clock("+12:00:05", "wall"), clock="T-00:00:10") is None


@pytest.mark.parametrize(
    "junk",
    [
        "",
        "   ",
        "not json",
        "{broken",
        '{"tiles": "no"}',
        '{"other": 1}',
        "[1, 2]",
        '{"tiles": []}',
    ],
)
def test_junk_raises_vision_error(junk):
    with pytest.raises(VisionError):
        parse_frame(junk, at(0))


def test_parse_frame_single():
    tile = parse_frame('{"tiles":[{"tile":1,"state":"flying","clock":"T+00:01:00"}]}', at(30))
    assert tile.state == "flying"
    assert tile.taken_at == at(30)
    flat = parse_frame('{"state": "pad"}', at(30))
    assert flat.state == "pad"


def test_parse_speech_call():
    call = parse_speech_call('```json\n{"called_off": true, "quote": "we scrub today"}\n```', at(1))
    assert call.called_off
    assert call.quote == "we scrub today"
    assert call.at == at(1)
    assert not parse_speech_call('{"called_off": false, "quote": ""}').called_off


def test_called_off_needs_a_quote():
    assert not parse_speech_call('{"called_off": true, "quote": ""}').called_off


@pytest.mark.parametrize("junk", ["nope", '{"called_off": "yes"}', "[]", '{"quote": "x"}'])
def test_scrub_call_junk_raises(junk):
    with pytest.raises(VisionError):
        parse_speech_call(junk)


def test_parse_speech_call_reads_all_four_answers_and_each_needs_its_quote():
    reply = (
        '{"lifted_off": true, "lifted_quote": "and liftoff", "called_off": false, "quote": "", '
        '"hold": true, "hold_quote": "hold, hold, hold", "resumed": true, "resumed_quote": ""}'
    )
    call = parse_speech_call(reply, at(5))
    assert (call.lifted_off, call.lifted_quote) == (True, "and liftoff")
    assert (call.hold, call.hold_quote) == (True, "hold, hold, hold")
    assert not call.resumed  # true without a quote does not count
    assert not call.called_off
    assert call.at == at(5)


def test_parse_speech_call_takes_a_reply_with_only_some_keys():
    call = parse_speech_call('{"hold": true, "hold_quote": "we are holding"}')
    assert call.hold and not call.lifted_off and not call.called_off


def test_extract_json_raises_on_empty():
    with pytest.raises(VisionError):
        extract_json("")
