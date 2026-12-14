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
    SHEET_MAX_FRAMES,
    build_sheet,
    gather,
    pick_frames,
    reason_lines,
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


# --- The picture --------------------------------------------------------------------------------


def size_of(jpeg):
    with Image.open(io.BytesIO(jpeg)) as image:
        assert image.format == "JPEG"
        return image.size


def test_pick_frames_takes_the_nearest_frame_within_the_tolerance_once():
    feed = frames(0, 1, 2, 3, 10)

    picked = pick_frames(feed, [at(2.2), at(1.8), at(5), at(20)], tolerance_s=3.0)

    assert [f.taken_at for f in picked] == [at(2), at(3)]
    assert pick_frames(feed, [at(100)], tolerance_s=3.0) == []
    assert pick_frames([], [at(1)]) == []


def test_a_sheet_puts_the_frames_side_by_side_and_draws_the_frame_time_on_each():
    sheet = build_sheet(frames(0, 1, 2))

    width, height = size_of(sheet)
    assert (width, height) == (3 * 480, round(480 * 180 / 320))
    with Image.open(io.BytesIO(sheet)) as image:
        rgb = image.convert("RGB")
        label_box = (6, height - 40, 6 + 120, height - 10)
        yellow = sum(
            1
            for x in range(label_box[0], label_box[2])
            for y in range(label_box[1], label_box[3])
            if rgb.getpixel((x, y))[0] > 200 and rgb.getpixel((x, y))[2] < 120
        )
    assert yellow > 20  # the label is drawn: yellow text on its own black box


def test_one_and_two_frames_use_larger_tiles_and_more_than_three_go_in_two_rows():
    assert size_of(build_sheet(frames(0)))[0] == 720
    assert size_of(build_sheet(frames(0, 1)))[0] == 2 * 640
    four = size_of(build_sheet(frames(0, 1, 2, 3)))
    assert four[0] == 3 * 480 and four[1] == 2 * round(480 * 180 / 320)


def test_a_sheet_holds_at_most_six_frames():
    width, height = size_of(build_sheet(frames(*range(10))))
    assert width == 3 * 480 and height == 2 * round(480 * 180 / 320)
    assert SHEET_MAX_FRAMES == 6


def test_a_sheet_is_kept_under_the_byte_limit_by_lowering_quality_then_size(monkeypatch):
    noisy = Image.effect_noise((1280, 720), 90).convert("RGB")
    out = io.BytesIO()
    noisy.save(out, format="JPEG", quality=95)
    big = [Frame(jpeg=out.getvalue(), taken_at=at(n)) for n in range(6)]

    sheet = build_sheet(big)
    assert sheet is not None and len(sheet) <= SHEET_MAX_BYTES

    monkeypatch.setattr(evidence, "SHEET_MAX_BYTES", 60_000)
    small = build_sheet(big)
    assert small is not None and len(small) <= 60_000
    assert size_of(small)[0] < size_of(sheet)[0]  # the tiles shrank


def test_no_frame_or_an_unreadable_frame_gives_no_sheet_and_one_warning(caplog):
    assert build_sheet([]) is None
    with caplog.at_level("WARNING"):
        assert build_sheet([Frame(jpeg=b"not an image", taken_at=at(0))]) is None
    assert "UnidentifiedImageError" in caplog.text


# --- gather -------------------------------------------------------------------------------------


def test_a_liftoff_sheet_has_the_two_yes_frames_and_one_frame_before():
    events = [look(1, 1), look(2, 2)]
    feed = frames(*range(-10, 6))

    result = gather("liftoff", at(2), ("look",), events, feed)

    assert len(result.reasons) == 2
    assert size_of(result.sheet)[0] == 3 * 480  # at(-3), at(1), at(2)


def test_a_hold_sheet_is_the_frame_at_the_call_when_the_feed_has_one():
    events = [event(1, "clock", "stopped", {}, 10)]

    with_frame = gather("hold", at(10), ("clock",), events, frames(8, 9, 10, 11))
    no_frame = gather("hold", at(10), ("clock",), events, [])

    assert size_of(with_frame.sheet)[0] == 720
    assert no_frame.sheet is None and no_frame.reasons == with_frame.reasons


def test_a_no_result_sheet_is_the_newest_frame():
    result = gather(None, None, (), [look(1, 1, yes=False)], frames(1, 2, 3))

    assert size_of(result.sheet)[0] == 720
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
