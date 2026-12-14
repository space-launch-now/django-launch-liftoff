"""The evidence of a call (Tasks#1957): the reason lines and the picture.

All data is made up: stub frames (a plain colour) and invented pulse values.
"""

from __future__ import annotations

import io
import subprocess
import sys

from PIL import Image

from launch_liftoff.engine import evidence
from launch_liftoff.engine.evidence import (
    REASON_CHARS,
    REASONS_MAX,
    SHEET_MAX_BYTES,
    STRIP_FRAMES,
    TILE_WIDTH,
    Tile,
    build_film_strip,
    gather,
    reason_lines,
    strip_frames,
    tiles,
)
from launch_liftoff.engine.pulses import Event, Pulse
from launch_liftoff.testing import stub_frame
from launch_liftoff.types import Frame
from tests.helpers import at


def event(seq, witness, kind, value, offset):
    when = at(offset)
    return Event(Pulse(witness, kind, value, when, when), seq)


def look(seq, offset, yes=True, confidence=0.95, why="the rocket rises"):
    value = {"yes": yes, "confidence": confidence, "why": why}
    return event(seq, "look", "look", value, offset)


def frames(*offsets):
    return [stub_frame(at(o), "pad") for o in offsets]


# --- The reason lines ---------------------------------------------------------------------------


def test_a_liftoff_gives_one_line_for_each_of_the_two_yes_looks_in_time_order():
    events = [look(1, -5, yes=False), look(2, 1, why="flame at the base"), look(3, 2)]

    lines = reason_lines("liftoff", at(2), ("look",), events)

    assert lines == (
        "14:00:01 look yes 0.95: flame at the base",
        "14:00:02 look yes 0.95: the rocket rises",
    )


def test_a_look_line_names_no_answer_a_missing_confidence_and_the_slow_look():
    events = [
        look(1, 1, yes=False, confidence=None, why=""),
        event(2, "look", "look", {"yes": None, "confidence": None, "why": ""}, 2),
        event(3, "look", "look", {"yes": True, "confidence": 0.5, "why": "x", "slow": True}, 3),
    ]

    lines = reason_lines(None, None, (), events)

    assert lines == (
        "14:00:01 look no",
        "14:00:02 look unclear",
        "14:00:03 look yes 0.50 (slow look): x",
    )


def test_a_hold_gives_a_line_for_each_signal_at_the_call_time():
    events = [
        event(1, "clock", "stopped", {}, 10),
        event(
            2,
            "speech",
            "read",
            {"hold": True, "resumed": False, "called_off": False, "quote": "we are holding"},
            10.5,
        ),
        event(3, "text", "text", {"hold_card": True, "scrub_card": False, "strings": ["HOLD"]}, 10),
        event(4, "speech", "read", {"hold": True, "quote": "much later"}, 30),
        look(5, 10),
    ]

    lines = reason_lines("hold", at(10), ("clock", "speech", "text"), events)

    assert lines == (
        "14:00:10 clock stopped (the reading is not kept)",
        '14:00:10 on-screen hold card: "HOLD"',
        '14:00:10 speech hold: "we are holding"',
    )


def test_a_hold_that_only_the_record_gave_says_so():
    events = [event(1, "record", "record.status", {"old": "Go", "new": "Hold"}, 5)]

    lines = reason_lines("hold", at(5), ("record",), events, from_record=True)

    assert lines == (
        "14:00:05 Launch Library record status Hold "
        "(from the Launch Library record; no witness saw it)",
    )


def test_a_scrub_gives_the_called_off_words_and_the_card():
    events = [
        event(1, "speech", "read", {"called_off": True, "quote": "we are scrubbing"}, 20),
        event(2, "text", "text", {"scrub_card": True, "strings": ["SCRUB"]}, 40),
        event(3, "speech", "read", {"resumed": True, "quote": "counting again"}, 25),
    ]

    lines = reason_lines("scrub", at(20), ("speech", "text"), events)

    assert lines == (
        '14:00:20 speech called off: "we are scrubbing"',
        '14:00:40 on-screen scrub card: "SCRUB"',
    )


def test_a_no_result_shows_the_last_three_looks():
    events = [look(n, n) for n in range(1, 6)]

    assert len(reason_lines(None, None, (), events)) == 3
    assert reason_lines(None, None, (), events)[-1].startswith("14:00:05 look")


def test_the_count_and_the_length_of_the_lines_are_capped():
    events = [look(n, n, why="w" * 500) for n in range(1, 20)]
    events += [event(100, "speech", "read", {"hold": True, "quote": "q" * 900}, 30)]

    lines = reason_lines("hold", at(30), ("speech",), events)

    assert 1 <= len(lines) <= REASONS_MAX
    many = reason_lines(
        "scrub",
        at(30),
        ("speech",),
        [
            event(n, "speech", "read", {"called_off": True, "quote": "q" * 900}, 30 + n)
            for n in range(1, 20)
        ],
    )
    assert len(many) == REASONS_MAX
    assert all(len(line) <= REASON_CHARS for line in (*lines, *many))
    assert "..." in many[0]


def test_a_call_with_no_matching_pulse_gives_no_line():
    assert reason_lines("liftoff", at(2), ("look",), []) == ()
    assert reason_lines("hold", at(2), ("clock",), [look(1, 2)]) == ()


# --- The film strip ----------------------------------------------------------------------------


def size_of(jpeg):
    with Image.open(io.BytesIO(jpeg)) as image:
        assert image.format == "JPEG"
        return image.size


def test_the_strip_frames_are_one_second_apart_and_end_at_the_call():
    feed = frames(*range(-20, 11))

    picked = strip_frames("liftoff", at(2), feed)

    assert [f.taken_at for f in picked] == [at(s) for s in range(-5, 3)]
    assert len(picked) == STRIP_FRAMES


def test_a_feed_with_fewer_frames_gives_what_is_there():
    assert [f.taken_at for f in strip_frames("hold", at(2), frames(0, 1, 2))] == [
        at(0),
        at(1),
        at(2),
    ]


def test_no_strip_when_the_feed_holds_no_frame_near_the_call():
    assert strip_frames("hold", at(30), frames(0, 1, 2)) == []
    assert strip_frames("hold", at(30), []) == []


def test_a_no_result_strip_ends_at_the_newest_frame():
    picked = strip_frames(None, None, frames(*range(0, 20)))

    assert picked[-1].taken_at == at(19) and len(picked) == STRIP_FRAMES


def test_each_tile_has_the_time_and_the_answer_of_the_look_that_read_it():
    events = [
        look(1, 0, yes=False, confidence=0.9),
        look(2, 1, yes=True, confidence=0.6),
        look(3, 2, yes=True, confidence=0.95),
    ]
    made = tiles(frames(-1, 0, 1, 2), events, call=True)

    assert [(t.caption, t.yes) for t in made] == [
        ("13:59:59", False),  # no look read this frame
        ("14:00:00 no 0.90", False),
        ("14:00:01 yes 0.60", True),
        ("14:00:02 yes 0.95 CALL", True),
    ]


def test_a_notice_with_no_call_has_no_call_mark():
    made = tiles(frames(0), [], call=False)

    assert made[0].caption == "14:00:00"


def test_a_strip_of_eight_is_two_rows_of_four_with_a_caption_bar_under_each_frame():
    sheet = build_film_strip(tiles(frames(*range(8)), [], call=True))

    width, height = size_of(sheet)
    tile_h = round(TILE_WIDTH * 180 / 320)
    assert (width, height) == (4 * TILE_WIDTH, 2 * (tile_h + 34))


def test_up_to_four_frames_stay_in_one_row_and_one_frame_is_larger():
    four = size_of(build_film_strip(tiles(frames(0, 1, 2, 3), [], call=False)))
    assert four[0] == 4 * TILE_WIDTH and four[1] == round(TILE_WIDTH * 180 / 320) + 34
    assert size_of(build_film_strip(tiles(frames(0), [], call=False)))[0] == 720
    assert size_of(build_film_strip(tiles(frames(*range(6)), [], call=False)))[0] == 3 * TILE_WIDTH


def test_a_yes_frame_has_a_bright_border_and_every_frame_has_a_drawn_caption():
    made = tiles(frames(0, 1), [look(1, 1, yes=True)], call=True)

    with Image.open(io.BytesIO(build_film_strip(made))) as image:
        rgb = image.convert("RGB")
        tile_h = round(TILE_WIDTH * 180 / 320)

        def green(x, y):
            r, g, b = rgb.getpixel((x, y))
            return g > 200 and r < 100

        assert green(TILE_WIDTH + 3, tile_h // 2)  # the border of the yes frame (the second)
        assert not green(3, tile_h // 2)  # the first frame has none
        for index in range(2):  # a caption is drawn in each bar
            bar = [
                rgb.getpixel((index * TILE_WIDTH + x, tile_h + y))
                for x in range(6, 200)
                for y in range(4, 30)
            ]
            assert any(sum(pixel) > 300 for pixel in bar)


def test_a_strip_is_kept_under_the_byte_limit_by_lowering_quality_then_size(monkeypatch):
    noisy = Image.effect_noise((1280, 720), 90).convert("RGB")
    out = io.BytesIO()
    noisy.save(out, format="JPEG", quality=95)
    big = [Frame(jpeg=out.getvalue(), taken_at=at(n)) for n in range(8)]

    sheet = build_film_strip(tiles(big, [], call=True))
    assert sheet is not None and len(sheet) <= SHEET_MAX_BYTES

    monkeypatch.setattr(evidence, "SHEET_MAX_BYTES", 60_000)
    small = build_film_strip(tiles(big, [], call=True))
    assert small is not None and len(small) <= 60_000
    assert size_of(small)[0] < size_of(sheet)[0]  # the tiles shrank


def test_no_tile_or_an_unreadable_frame_gives_no_strip_and_one_warning(caplog):
    assert build_film_strip([]) is None
    with caplog.at_level("WARNING"):
        assert build_film_strip([Tile(Frame(jpeg=b"not an image", taken_at=at(0)), "x")]) is None
    assert "UnidentifiedImageError" in caplog.text


# --- gather -------------------------------------------------------------------------------------


def test_a_liftoff_gets_the_reasons_and_the_strip_with_the_run_up():
    events = [look(n + 10, n, yes=n >= 1) for n in range(-5, 3)]
    result = gather("liftoff", at(2), ("look",), events, frames(*range(-20, 6)))

    assert len(result.reasons) == 2
    assert size_of(result.sheet)[0] == 4 * TILE_WIDTH
    assert result.speech_verdict == "not_run"


def test_a_hold_gets_a_strip_when_the_feed_has_frames_and_none_when_it_has_not():
    events = [event(1, "clock", "stopped", {}, 10)]

    with_frames = gather("hold", at(10), ("clock",), events, frames(*range(0, 12)))
    without = gather("hold", at(10), ("clock",), events, [])

    assert size_of(with_frames.sheet)[0] == 4 * TILE_WIDTH
    assert without.sheet is None and without.reasons == with_frames.reasons


def test_a_no_result_gets_the_last_looks_and_a_strip_of_the_newest_frames():
    result = gather(None, None, (), [look(1, 1, yes=False)], frames(1, 2, 3))

    assert size_of(result.sheet)[0] == 3 * TILE_WIDTH
    assert result.reasons == ("14:00:01 look no 0.95: the rocket rises",)


# --- The host's API process never loads Pillow --------------------------------------------------


def test_the_host_modules_do_not_load_pillow():
    code = (
        "import os, sys\n"
        "os.environ['DJANGO_SETTINGS_MODULE'] = 'tests.settings'\n"
        "import django\n"
        "django.setup()\n"
        "import launch_liftoff.types, launch_liftoff.notify, launch_liftoff.models\n"
        "import launch_liftoff.engine.evidence\n"
        "print('PIL' in sys.modules)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=True
    )
    assert done.stdout.strip() == "False"
