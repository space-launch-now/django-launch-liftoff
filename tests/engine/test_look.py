"""Tests of the strong-look witness (build plan U11).

No model call and no network: the backends here are ``RecordedVision`` and small hand-written
fakes. Test pictures are solid colours made in code. Every wait has a time limit.
"""

import hashlib
import io
import threading
from datetime import timedelta
from decimal import Decimal

import pytest
from PIL import Image, ImageDraw, ImageFont

from launch_liftoff.backends.anthropic import FROZEN_LOOK_MAX_TOKENS, FROZEN_LOOK_THINKING
from launch_liftoff.engine.feeds import FrameFeed
from launch_liftoff.engine.intake import Intake
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.prompts_look import LOOK_PROMPT, look_prompt
from launch_liftoff.engine.spend import SpendMeter
from launch_liftoff.engine.strip import (
    LABEL_BOX,
    LABEL_COLOUR,
    LABEL_SIZE,
    LABEL_XY,
    TILE_H,
    TILE_W,
    build_strip,
)
from launch_liftoff.engine.witnesses.look import LOOK_ERROR, LOOK_KIND, LookWitness, read_look
from launch_liftoff.errors import VisionError
from launch_liftoff.testing import RecordedRepliesExhausted, RecordedVision, stub_jpeg
from launch_liftoff.types import Frame, VisionReply
from tests.engine.builders import BASE

WAIT = 5.0
PRICES = {"claude-sonnet-5-5": {"input": "2.00", "output": "10.00"}}
YES = '{"climbing": true, "confidence": 0.9, "why": "rocket above the tower"}'
NO = '{"climbing": false, "confidence": 0.8, "why": "still on the pad"}'

# The frozen prompt for four frames, copied from the frozen look of Tasks#1865 (the function
# ``prompt(4)`` of ``rolling_look_FROZEN.py``). Its length and SHA-256 are pinned as well.
FROZEN_PROMPT = (
    "These 4 frames come from a live rocket-launch webcast. They are 1 second apart, in time "
    "order (frame 1 is the oldest, frame 4 is the newest), left to right then top to bottom. "
    "Question: as of the newest frame, is a real rocket climbing away from its launch pad on "
    "the live camera feed? Do not use any on-screen clock, countdown, T-plus or T-minus text, "
    "or telemetry numbers: judge only from the pictures of the rocket and scene. Answer true "
    "only if the rocket has visibly left the pad and moved upward: its body or flame is "
    "clearly higher against the pad, tower or horizon in the newest frames than in the first "
    "frames, and it is still rising. Answer false if the rocket is still standing on the pad "
    "(engine start, flame, smoke, glare or a camera cut, with the rocket not yet moved up), "
    "for a replay or highlight clip, a computer render or animation, a promo or graphic, a "
    "hold or abort, or when no rocket is in view. Write no reasoning. Your whole reply must "
    "be one JSON object and nothing else, starting with {: "
    '{"climbing": true or false, "confidence": number 0 to 1, "why": "at most 8 words"}'
)
FROZEN_PROMPT_LENGTH = 1096
FROZEN_PROMPT_SHA256 = "c92c783f9bfc0a232716a3a6080ac68701ac9299775473c99444e6ea35159aef"


# --- Builders -------------------------------------------------------------------------------


def colour_of(index: int) -> tuple[int, int, int]:
    """A solid colour for frame ``index``; far enough from every other that JPEG keeps it apart."""
    return (15 * index + 10, 250 - 15 * index, 60 + (index % 3) * 60)


def frame(index: int, step_s: float = 1.0) -> Frame:
    return Frame(
        jpeg=stub_jpeg(colour=colour_of(index), size=(640, 360)),
        taken_at=BASE + timedelta(seconds=step_s * index),
    )


def tile_pixel(picture: Image.Image, number: int, x: int = TILE_W // 2, y: int = TILE_H // 2):
    column, row = (number - 1) % 2, (number - 1) // 2
    return picture.getpixel((column * TILE_W + x, row * TILE_H + y))


def frame_in_tile(jpeg: bytes, number: int) -> int | None:
    """The index of the frame shown in tile ``number`` of a picture, or None for a black tile."""
    with Image.open(io.BytesIO(jpeg)) as picture:
        pixel = tile_pixel(picture.convert("RGB"), number)
    if sum(pixel) < 40:
        return None

    def distance(i: int) -> int:
        return sum(abs(a - b) for a, b in zip(pixel, colour_of(i), strict=True))

    best = min(range(40), key=distance)
    assert distance(best) < 45, pixel
    return best


class Spy:
    """A backend that records each call and answers by the newest frame of the picture."""

    def __init__(self, answers=None, default=NO):
        self.answers = answers or {}
        self.default = default
        self.calls = []
        self._lock = threading.Lock()

    def ask(self, image, prompt, tier, max_tokens=None, thinking=None):
        newest = frame_in_tile(image, 4)
        with self._lock:
            self.calls.append(
                {
                    "image": image,
                    "prompt": prompt,
                    "tier": tier,
                    "max_tokens": max_tokens,
                    "thinking": thinking,
                    "newest": newest,
                }
            )
        return VisionReply(self.answers.get(newest, self.default), 1000, 100, "claude-sonnet-5-5")


class WatchedFeed(FrameFeed):
    """A feed that says when a witness has subscribed."""

    def __init__(self):
        super().__init__()
        self.subscribed = threading.Event()
        self.callbacks = []

    def subscribe(self, callback):
        self.callbacks.append(callback)
        remove = super().subscribe(callback)
        self.subscribed.set()
        return remove


class Running:
    """A witness running on a thread, with its pulses in an intake."""

    def __init__(self, backend, *, max_cost="1.00", params=None, now=None):
        self.feed = WatchedFeed()
        self.meter = SpendMeter(PRICES, max_cost)
        self.witness = LookWitness(self.feed, backend, self.meter, params, now)
        self.intake = Intake()
        self.stop = threading.Event()
        self.thread = threading.Thread(
            target=self.witness.run, args=(self.intake.put, self.stop), daemon=True
        )

    def __enter__(self):
        self.thread.start()
        assert self.feed.subscribed.wait(WAIT)
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(WAIT)
        assert not self.thread.is_alive()

    def push(self, *frames):
        for item in frames:
            self.feed.push(item)

    def push_in_chunks(self, frames, size=4):
        """Push ``size`` frames, wait for their pulses, and go on (the queue holds few looks)."""
        events = []
        for start in range(0, len(frames), size):
            chunk = frames[start : start + size]
            self.push(*chunk)
            events += self.events(len(chunk))
        return events

    def events(self, count):
        events = []
        while len(events) < count:
            event = self.intake.get(timeout=WAIT)
            assert event is not None, f"only {len(events)} of {count} pulses came"
            events.append(event)
        return events


# --- The prompt -----------------------------------------------------------------------------


def test_prompt_equals_the_frozen_text():
    assert look_prompt(4) == FROZEN_PROMPT
    assert LOOK_PROMPT == FROZEN_PROMPT


def test_prompt_is_pinned_by_length_and_hash():
    assert len(LOOK_PROMPT) == FROZEN_PROMPT_LENGTH
    assert hashlib.sha256(LOOK_PROMPT.encode("utf-8")).hexdigest() == FROZEN_PROMPT_SHA256


def test_prompt_names_the_frame_count():
    assert "These 6 frames" in look_prompt(6)
    assert "frame 6 is the newest" in look_prompt(6)


# --- The picture ----------------------------------------------------------------------------


def test_picture_is_854_by_480_and_a_jpeg():
    jpeg = build_strip([frame(i) for i in range(4)])
    with Image.open(io.BytesIO(jpeg)) as picture:
        assert picture.format == "JPEG"
        assert picture.size == (854, 480)


def test_tiles_hold_the_frames_in_order_oldest_first():
    jpeg = build_strip([frame(i) for i in (3, 4, 5, 6)])
    assert [frame_in_tile(jpeg, n) for n in (1, 2, 3, 4)] == [3, 4, 5, 6]


def test_picture_of_more_frames_keeps_the_newest_four():
    jpeg = build_strip([frame(i) for i in range(8)])
    assert [frame_in_tile(jpeg, n) for n in (1, 2, 3, 4)] == [4, 5, 6, 7]


def test_a_stream_that_has_just_begun_gives_black_first_tiles_and_the_newest_last():
    jpeg = build_strip([frame(0), frame(1)])
    assert [frame_in_tile(jpeg, n) for n in (1, 2, 3, 4)] == [None, None, 0, 1]


def test_picture_needs_a_frame():
    with pytest.raises(ValueError):
        build_strip([])
    with pytest.raises(ValueError):
        build_strip([frame(0)], count=0)


def _label_mask(crop: Image.Image) -> set[tuple[int, int]]:
    return {
        (x, y)
        for x in range(crop.width)
        for y in range(crop.height)
        if (p := crop.getpixel((x, y)))[0] > 170 and p[1] > 170 and p[2] < 130
    }


def _reference_label(number: int, background) -> set[tuple[int, int]]:
    tile = Image.new("RGB", (TILE_W, TILE_H), background)
    font = ImageFont.load_default(size=LABEL_SIZE)
    ImageDraw.Draw(tile).text(LABEL_XY, str(number), fill=LABEL_COLOUR, font=font)
    return _label_mask(tile.crop(LABEL_BOX))


def _overlap(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def test_tiles_are_numbered_1_to_4():
    background = (0, 0, 120)  # no frame colour of the label's yellow
    frames = [
        Frame(jpeg=stub_jpeg(colour=background, size=(640, 360)), taken_at=BASE + timedelta(s))
        for s in range(4)
    ]
    with Image.open(io.BytesIO(build_strip(frames))) as picture:
        picture = picture.convert("RGB")
        masks = {}
        for number in (1, 2, 3, 4):
            column, row = (number - 1) % 2, (number - 1) // 2
            left, top, right, bottom = LABEL_BOX
            crop = picture.crop(
                (
                    column * TILE_W + left,
                    row * TILE_H + top,
                    column * TILE_W + right,
                    row * TILE_H + bottom,
                )
            )
            masks[number] = _label_mask(crop)
    references = {n: _reference_label(n, background) for n in (1, 2, 3, 4)}
    for number, mask in masks.items():
        assert mask, f"no label in tile {number}"
        own = _overlap(mask, references[number])
        others = [_overlap(mask, references[n]) for n in references if n != number]
        assert own > 0.45, (number, own)
        assert own > max(others), (number, own, others)


# --- Reading the reply ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (YES, (True, 0.9, "rocket above the tower")),
        (NO, (False, 0.8, "still on the pad")),
        ('```json\n{"climbing": true, "confidence": 1, "why": "x"}\n```', (True, 1, "x")),
        ('Here: {"climbing": false, "confidence": 0.2, "why": "y"} done', (False, 0.2, "y")),
        ('{"climbing": true, "confidence": "high", "why": "z"}', (True, None, "z")),
        ('{"climbing": true, "confidence": true}', (True, None, "")),
        # not valid JSON, but the word after "climbing" is there
        ('{"climbing": true, "confidence": 0.9, "why": "cut off', (True, None, "")),
        ('{"climbing":false,', (False, None, "")),
        # JSON whose "climbing" is not a true or a false
        ('{"climbing": "true"}', (None, None, "")),
        ('{"climbing": 1}', (None, None, "")),
        ("I cannot tell.", (None, None, "")),
        ("", (None, None, "")),
        ("[1, 2]", (None, None, "")),
    ],
)
def test_read_look(text, expected):
    assert read_look(text) == expected


def test_a_long_why_is_cut():
    assert len(read_look('{"climbing": true, "why": "' + "w" * 500 + '"}')[2]) == 80


# --- The witness: pulses and frame_at --------------------------------------------------------


def test_n_frames_give_n_pulses_with_the_frame_at_of_each_frame():
    frames = [frame(i) for i in range(8)]
    replies = [YES if i >= 5 else NO for i in range(8)]
    with Running(RecordedVision(replies), params=EngineParams(max_looks_in_flight=1)) as run:
        events = run.push_in_chunks(frames)
    pulses = [e.pulse for e in events]
    assert [p.frame_at for p in pulses] == [f.taken_at for f in frames]
    assert [p.kind for p in pulses] == [LOOK_KIND] * 8
    assert [p.witness for p in pulses] == ["look"] * 8
    assert [p.value["yes"] for p in pulses] == [i >= 5 for i in range(8)]
    assert pulses[7].value == {
        "yes": True,
        "confidence": 0.9,
        "why": "rocket above the tower",
        "frames": 4,
    }


def test_a_pulse_is_stamped_with_the_time_of_the_reply_apart_from_frame_at():
    answered = BASE + timedelta(minutes=5)
    with Running(RecordedVision([YES]), now=lambda: answered) as run:
        run.push(frame(0))
        (event,) = run.events(1)
    assert event.pulse.frame_at == BASE
    assert event.pulse.arrived_at == answered


def test_a_backend_that_answers_frame_5_before_frame_4_gives_the_right_frame_at():
    four_asked = threading.Event()
    five_answered = threading.Event()

    class Backend(Spy):
        def ask(self, image, prompt, tier, max_tokens=None, thinking=None):
            newest = frame_in_tile(image, 4)
            if newest == 4:
                four_asked.set()
                assert five_answered.wait(WAIT), "frame 5 was never asked"
            reply = super().ask(image, prompt, tier, max_tokens, thinking)
            if newest == 5:
                five_answered.set()
            return reply

    backend = Backend(answers={4: NO, 5: YES})
    with Running(backend) as run:
        run.push(*[frame(i) for i in range(4)])
        run.events(4)
        run.push(frame(4))
        assert four_asked.wait(WAIT)
        run.push(frame(5))
        events = run.events(2)
    assert [e.pulse.frame_at for e in events] == [frame(5).taken_at, frame(4).taken_at]
    assert [e.pulse.value["yes"] for e in events] == [True, False]
    assert [e.seq for e in events] == [5, 6]  # frame 5 got its number first


def test_no_frame_in_the_picture_is_newer_than_t():
    backend = Spy()
    frames = [frame(i) for i in range(10)]
    with Running(backend) as run:
        run.push(*frames)
        run.events(10)
    assert len(backend.calls) == 10
    for call in backend.calls:
        t = call["newest"]
        tiles = [frame_in_tile(call["image"], n) for n in (1, 2, 3, 4)]
        shown = [i for i in tiles if i is not None]
        assert shown == sorted(shown)
        assert max(shown) == t
        # the source frame times, not the colours: none of them is after frame t
        assert all(frames[i].taken_at <= frames[t].taken_at for i in shown)
        assert shown == list(range(max(0, t - 3), t + 1))


def test_a_replay_feed_that_hands_out_frames_in_one_go_never_shows_the_future():
    backend = Spy()
    frames = [frame(i) for i in range(6)]
    with Running(backend, params=EngineParams(max_looks_in_flight=1)) as run:
        # A replay feed has every frame visible before the first callback runs; the witness
        # must show only the frames it was given up to then.
        (callback,) = run.feed.callbacks
        for item in frames[:4]:
            callback(item)
        run.events(4)
        for item in frames[4:]:
            callback(item)
        run.events(2)
    for call in backend.calls:
        shown = [
            i for i in (frame_in_tile(call["image"], n) for n in (1, 2, 3, 4)) if i is not None
        ]
        assert max(shown) == call["newest"]


def test_the_call_uses_the_strong_tier_the_frozen_prompt_and_the_frozen_settings():
    backend = Spy()
    with Running(backend) as run:
        run.push(frame(0))
        run.events(1)
    (call,) = backend.calls
    assert call["tier"] == "strong"
    assert call["prompt"] == FROZEN_PROMPT
    assert call["max_tokens"] == FROZEN_LOOK_MAX_TOKENS == 600
    assert call["thinking"] == FROZEN_LOOK_THINKING == {"type": "between_tools"}


def test_one_look_each_second_when_frames_come_faster():
    backend = Spy()
    frames = [frame(i, step_s=0.25) for i in range(13)]  # 3 s of frames, 4 a second
    with Running(backend) as run:
        run.push(*frames)
        events = run.events(4)
    times = sorted(e.pulse.frame_at for e in events)
    assert times == [BASE + timedelta(seconds=s) for s in (0, 1, 2, 3)]
    assert len(backend.calls) == 4


def test_frames_a_little_under_a_second_apart_still_get_a_look_each():
    backend = Spy()
    frames = [
        Frame(jpeg=frame(i).jpeg, taken_at=BASE + timedelta(seconds=0.97 * i)) for i in range(6)
    ]
    with Running(backend) as run:
        run.push(*frames)
        run.events(6)
    assert len(backend.calls) == 6


def test_calls_overlap_on_a_pool_of_four():
    in_flight = 0
    peak = 0
    lock = threading.Lock()
    four_in = threading.Event()
    release = threading.Event()

    class Slow(Spy):
        def ask(self, image, prompt, tier, max_tokens=None, thinking=None):
            nonlocal in_flight, peak
            with lock:
                in_flight += 1
                peak = max(peak, in_flight)
                if in_flight == 4:
                    four_in.set()
            assert release.wait(WAIT)
            with lock:
                in_flight -= 1
            return super().ask(image, prompt, tier, max_tokens, thinking)

    with Running(Slow()) as run:
        run.push(*[frame(i) for i in range(6)])
        assert four_in.wait(WAIT), "four calls were not in flight together"
        release.set()
        run.events(6)
    assert peak == 4


def test_stopping_ends_the_run_and_no_pulse_comes_after():
    backend = Spy()
    run = Running(backend)
    with run:
        run.push(frame(0))
        run.events(1)
    run.push(frame(1))  # the callback is gone
    assert run.intake.get(timeout=0.2) is None
    assert len(backend.calls) == 1


# --- Errors ---------------------------------------------------------------------------------


def test_the_frames_of_a_look_grow_to_the_strip_size_after_the_witness_starts():
    # Tasks#2176: the first looks have black tiles; the tree does not count them.
    frames = [frame(i) for i in range(6)]
    with Running(RecordedVision([NO] * 6), params=EngineParams(max_looks_in_flight=1)) as run:
        events = run.push_in_chunks(frames)
    assert [e.pulse.value["frames"] for e in events] == [1, 2, 3, 4, 4, 4]


def test_unreadable_text_gives_yes_none():
    with Running(RecordedVision(["I cannot tell what this is."])) as run:
        run.push(frame(0))
        (event,) = run.events(1)
    assert event.pulse.kind == LOOK_KIND
    assert event.pulse.value == {"yes": None, "confidence": None, "why": "", "frames": 1}
    assert event.pulse.frame_at == BASE


def test_a_vision_error_gives_a_look_error_pulse_and_the_loop_goes_on():
    replies = [VisionError("rate limited"), YES, RuntimeError("bug in a backend"), NO]
    params = EngineParams(max_looks_in_flight=1)
    with Running(RecordedVision(replies), params=params) as run:
        run.push(*[frame(i) for i in range(4)])
        events = run.events(4)
    pulses = [e.pulse for e in events]
    assert [p.kind for p in pulses] == [LOOK_ERROR, LOOK_KIND, LOOK_ERROR, LOOK_KIND]
    assert pulses[0].value == {"error": "VisionError", "message": "rate limited"}
    assert pulses[2].value["error"] == "RuntimeError"
    assert [p.frame_at for p in pulses] == [frame(i).taken_at for i in range(4)]
    assert [p.value.get("yes") for p in pulses if p.kind == LOOK_KIND] == [True, False]


def test_a_failed_call_gives_back_its_place_in_the_meter():
    meter = SpendMeter(PRICES, "1.00")
    witness = LookWitness(WatchedFeed(), RecordedVision([VisionError("x")]), meter)
    witness.look([frame(0)])
    assert meter.in_flight == 0
    assert meter.cost == 0


def test_a_run_out_of_replies_is_a_look_error():
    witness = LookWitness(WatchedFeed(), RecordedVision([]), SpendMeter(PRICES, "1.00"))
    pulse = witness.look([frame(0)])
    assert pulse.kind == LOOK_ERROR
    assert pulse.value["error"] == RecordedRepliesExhausted.__name__


# --- The cost cap ---------------------------------------------------------------------------


def priced(text, tokens_out=300):
    """A reply that costs 300 * 10 / 1e6 = $0.003."""
    return VisionReply(text, 0, tokens_out, "claude-sonnet-5-5")


def test_cost_at_the_cap_stops_calls_and_gives_one_look_error():
    backend = RecordedVision([priced(YES)] * 10)
    meter = SpendMeter(PRICES, "0.005", reserve_usd="0.001")
    witness = LookWitness(WatchedFeed(), backend, meter)
    pulses = [witness.look([frame(i)]) for i in range(6)]
    assert [p.kind if p else None for p in pulses] == [
        LOOK_KIND,
        LOOK_KIND,
        LOOK_ERROR,
        None,
        None,
        None,
    ]
    assert pulses[2].value["error"] == "BudgetExceeded"
    assert "0.006" in pulses[2].value["message"]
    assert pulses[2].frame_at == frame(2).taken_at
    assert backend.remaining == 8  # two calls were made, four were refused
    assert meter.cost == Decimal("0.006")


def test_cost_at_the_cap_in_a_run():
    backend = RecordedVision([priced(YES)] * 10)
    params = EngineParams(max_looks_in_flight=1)
    with Running(backend, max_cost="0.005", params=params) as run:
        run.push(*[frame(i) for i in range(6)])
        events = run.events(3)
        assert run.intake.get(timeout=0.3) is None  # one look_error, then nothing
    assert [e.pulse.kind for e in events] == [LOOK_KIND, LOOK_KIND, LOOK_ERROR]
    assert backend.remaining == 8


# --- SpendMeter -----------------------------------------------------------------------------


def test_meter_prices_a_reply_by_the_model_name_prefix():
    meter = SpendMeter({"claude-sonnet": {"input": "2", "output": "10"}}, "1")
    reply = VisionReply("x", 1_000_000, 100_000, "claude-sonnet-5-5")
    assert meter.price(reply) == Decimal("3")
    assert meter.price(VisionReply("x", 5, 5, "other-model")) == Decimal(0)


def test_meter_prefers_the_longest_matching_name():
    prices = {
        "claude": {"input": "1", "output": "1"},
        "claude-sonnet": {"input": "2", "output": "2"},
    }
    reply = VisionReply("x", 1_000_000, 0, "claude-sonnet-5-5")
    assert SpendMeter(prices, "10").price(reply) == Decimal("2")


def test_meter_reserves_for_calls_in_flight():
    meter = SpendMeter(PRICES, "0.010", reserve_usd="0.004")
    assert [meter.begin() for _ in range(4)] == [True, True, True, False]
    assert meter.in_flight == 3
    meter.end(None)
    assert meter.begin() is True


def test_meter_counts_the_cost_of_replies_and_starts_from_a_base():
    meter = SpendMeter(PRICES, "1", initial="0.5")
    assert meter.begin()
    assert meter.end(priced(YES)) == Decimal("0.503")


def test_meter_is_thread_safe():
    meter = SpendMeter(PRICES, "1000", reserve_usd="0")
    reply = VisionReply("x", 1000, 0, "claude-sonnet-5-5")  # $0.002

    def work():
        for _ in range(500):
            assert meter.begin()
            meter.end(reply)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT * 4)
    assert meter.cost == Decimal("8.000")
    assert meter.in_flight == 0


def test_meter_cap_holds_under_threads():
    meter = SpendMeter(PRICES, "0.5", reserve_usd="0.01")
    granted = []

    def work():
        for _ in range(100):
            if meter.begin():
                granted.append(1)  # never ended: each call stays in flight

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT)
    assert len(granted) == 50


def test_a_backend_slower_than_the_pool_does_not_grow_a_queue_without_limit():
    release = threading.Event()

    class Stuck(Spy):
        def ask(self, image, prompt, tier, max_tokens=None, thinking=None):
            assert release.wait(WAIT)
            return super().ask(image, prompt, tier, max_tokens, thinking)

    backend = Stuck()
    params = EngineParams(max_looks_in_flight=2)
    with Running(backend, params=params) as run:
        run.push(*[frame(i) for i in range(30)])
        release.set()
        events = run.events(8)  # 2 in flight times QUEUE_FACTOR
        assert run.intake.get(timeout=0.5) is None
    assert len(events) == 8
    assert len(backend.calls) == 8
