import json

import pytest

from launch_liftoff.errors import VisionError
from launch_liftoff.parse import (
    extract_json,
    parse_clock,
    parse_frame,
    parse_scrub_call,
    parse_speech_call,
    parse_tiles,
)

from .helpers import at

TIMES = [at(0), at(5), at(10)]


def reply(*entries):
    return json.dumps({"tiles": list(entries)})


def test_parse_tiles_maps_by_tile_number():
    text = reply(
        {"tile": 2, "state": "rising", "clock": "T+00:00:03", "overlay_text": ["LIFTOFF"]},
        {"tile": 1, "state": "ignition", "clock": "T-00:00:01", "scrub_card": False},
    )
    tiles = parse_tiles(text, TIMES)
    assert [t.state for t in tiles] == ["ignition", "rising"]
    assert tiles[0].taken_at == at(0)
    assert tiles[1].clock.seconds == 3
    assert tiles[1].clock.is_plus
    assert tiles[0].clock.is_minus
    assert tiles[1].overlay_text == ("LIFTOFF",)


def test_parse_tolerates_fences_and_prose():
    body = json.dumps({"tiles": [{"tile": 1, "state": "pad", "clock": None}]})
    for text in (
        f"```json\n{body}\n```",
        f"Here you go:\n```\n{body}\n```\nDone.",
        f"Sure. {body}",
    ):
        assert parse_tiles(text, TIMES)[0].state == "pad"


def test_parse_accepts_a_bare_list_and_positions():
    text = json.dumps([{"state": "pad"}, {"state": "none"}])
    assert [t.state for t in parse_tiles(text, TIMES)] == ["pad", "none"]


def test_unknown_state_means_ignition():
    assert parse_tiles(reply({"tile": 1, "state": "exploding"}), TIMES)[0].state == "ignition"
    assert parse_tiles(reply({"tile": 1}), TIMES)[0].state == "ignition"


def test_tiles_outside_the_sheet_are_dropped():
    tiles = parse_tiles(reply({"tile": 1, "state": "pad"}, {"tile": 9, "state": "pad"}), TIMES)
    assert len(tiles) == 1


def test_scrub_card_must_be_true():
    assert (
        parse_tiles(reply({"tile": 1, "state": "pad", "scrub_card": "yes"}), TIMES)[0].scrub_card
        is False
    )
    assert parse_tiles(reply({"tile": 1, "state": "pad", "scrub_card": True}), TIMES)[0].scrub_card


@pytest.mark.parametrize(
    ("value", "seconds", "text"),
    [
        ("T-00:03:12", -192, "T-00:03:12"),
        ("T+00:00:05", 5, "T+00:00:05"),
        ("t-3:12", -192, "T-00:03:12"),
        ("-00:00:10", -10, "T-00:00:10"),
        (-90, -90, "T-00:01:30"),
        (7, 7, "T+00:00:07"),
    ],
)
def test_parse_clock(value, seconds, text):
    reading = parse_clock(value)
    assert (reading.seconds, reading.text) == (seconds, text)


@pytest.mark.parametrize("value", [None, "", "none", "12:30 PM", {}, True])
def test_parse_clock_rejects_non_clocks(value):
    assert parse_clock(value) is None


def test_t_minus_zero_is_still_minus():
    assert parse_clock("T-00:00:00").is_minus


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
        parse_tiles(junk, TIMES)


def test_parse_frame_single():
    tile = parse_frame('{"tiles":[{"tile":1,"state":"flying","clock":"T+00:01:00"}]}', at(30))
    assert tile.state == "flying"
    assert tile.taken_at == at(30)
    flat = parse_frame('{"state": "pad"}', at(30))
    assert flat.state == "pad"


def test_parse_scrub_call():
    call = parse_scrub_call('```json\n{"called_off": true, "quote": "we scrub today"}\n```', at(1))
    assert call.called_off
    assert call.quote == "we scrub today"
    assert call.at == at(1)
    assert not parse_scrub_call('{"called_off": false, "quote": ""}').called_off


def test_called_off_needs_a_quote():
    assert not parse_scrub_call('{"called_off": true, "quote": ""}').called_off


@pytest.mark.parametrize("junk", ["nope", '{"called_off": "yes"}', "[]", '{"quote": "x"}'])
def test_scrub_call_junk_raises(junk):
    with pytest.raises(VisionError):
        parse_scrub_call(junk)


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


def test_hold_card_is_read_from_a_tile():
    tiles = parse_tiles('{"tiles": [{"state": "pad", "hold_card": true}, {"state": "pad"}]}', TIMES)
    assert [t.hold_card for t in tiles] == [True, False]


def test_extract_json_raises_on_empty():
    with pytest.raises(VisionError):
        extract_json("")
