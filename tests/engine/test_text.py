"""Tests of the on-screen text witness (build unit U14).

Replies are hand-written shape only; no model call is made. The clock is injected and the
stop flag is a stand-in, so no test sleeps.
"""

import json
import threading

import pytest

from launch_liftoff.engine.feeds import FrameFeed
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.prompts_text import text_frame_prompt
from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.engine.registry import WitnessRegistry
from launch_liftoff.engine.witness import ERROR_KIND, Witness
from launch_liftoff.engine.witnesses.text import (
    KIND,
    NAME,
    TextWitness,
    register_text_witness,
    text_witness_factory,
)
from launch_liftoff.errors import VisionError
from launch_liftoff.testing import RecordedRepliesExhausted, RecordedVision, stub_frame
from launch_liftoff.types import Frame
from tests.helpers import at


def reply(strings=(), scrub=False, hold=False, same_day=None) -> str:
    tile = {"tile": 1, "overlay_text": list(strings), "scrub_card": scrub, "hold_card": hold}
    if same_day is not None:
        tile["new_time_same_day"] = same_day
    return json.dumps({"tiles": [tile]})


class Clock:
    def __init__(self, start=0.0):
        self.sec = start

    def __call__(self):
        return at(self.sec)


class StopAfter:
    """A stand-in stop flag: ``wait`` records the time asked and ends after ``n`` waits."""

    def __init__(self, n, clock=None, advance=0.0):
        self.n, self.waits, self.clock, self.advance = n, [], clock, advance

    def wait(self, seconds):
        self.waits.append(seconds)
        if self.clock is not None:
            self.clock.sec += self.advance or seconds
        return len(self.waits) >= self.n

    def is_set(self):
        return len(self.waits) >= self.n


def frame(sec, text=None) -> Frame:
    return stub_frame(at(sec), text=text or f"f{sec}")


def make(replies, frames=(), **kw):
    clock = kw.pop("clock", None) or Clock(0.0)
    feed = FrameFeed(clock)
    for f in frames:
        feed.push(f)
    vision = RecordedVision(replies)
    return TextWitness(feed, vision, clock=clock, **kw), feed, vision, clock


def read(replies, **kw):
    """One read of one frame; returns the pulse."""
    w, _, _, _ = make(replies, [frame(0)], **kw)
    out = []
    w.read_once(out.append)
    assert len(out) == 1
    return out[0]


# --- Done when: the cards --------------------------------------------------------------


def test_a_same_day_new_time_card_gives_hold_card_only():
    p = read([reply(["NEW LAUNCH TIME 3:45 PM"], hold=True)])
    assert p.value["hold_card"] is True
    assert p.value["scrub_card"] is False
    assert p.value["strings"] == ["NEW LAUNCH TIME 3:45 PM"]


def test_a_model_that_flags_a_same_day_new_time_as_scrub_is_corrected_to_hold():
    p = read([reply(["NEW TIME 3:45 PM"], scrub=True, same_day=True)])
    assert (p.value["scrub_card"], p.value["hold_card"]) == (False, True)


def test_same_day_flag_false_leaves_the_scrub_card_alone():
    p = read([reply(["NEW LAUNCH DATE TOMORROW"], scrub=True, same_day=False)])
    assert (p.value["scrub_card"], p.value["hold_card"]) == (True, False)


@pytest.mark.parametrize("text", ["SCRUB", "STAND DOWN", "NO LAUNCH TODAY"])
def test_a_scrub_card_gives_scrub_card(text):
    p = read([reply([text], scrub=True)])
    assert (p.value["scrub_card"], p.value["hold_card"]) == (True, False)
    assert p.value["strings"] == [text]


def test_no_text_gives_an_empty_pulse():
    p = read([reply()])
    assert p.value == {"scrub_card": False, "hold_card": False, "strings": []}


def test_text_that_is_no_card_keeps_the_strings_and_no_flag():
    p = read([reply(["LIVE", "Falcon 9"])])
    assert p.value == {"scrub_card": False, "hold_card": False, "strings": ["LIVE", "Falcon 9"]}


def test_the_pulse_shape_and_times():
    w, _, _, clock = make([reply()], [frame(3)])
    clock.sec = 4.0
    out = []
    w.read_once(out.append)
    p = out[0]
    assert isinstance(p, Pulse)
    assert (p.witness, p.kind) == (NAME, KIND) == ("text", "text")
    assert p.frame_at == at(3)
    assert p.arrived_at == at(4)


# --- One pulse for each read ---------------------------------------------------------


def test_one_pulse_for_each_read_and_the_fast_tier_with_one_frame():
    w, feed, vision, clock = make([reply(), reply(["HOLD"], hold=True), reply()], [frame(0)])
    out = []
    w.read_once(out.append)
    feed.push(frame(5))
    w.read_once(out.append)
    feed.push(frame(10))
    w.read_once(out.append)
    assert len(out) == 3
    assert [c["tier"] for c in vision.calls] == ["fast"] * 3
    assert all(c["prompt"] == text_frame_prompt() for c in vision.calls)
    assert [p.value["hold_card"] for p in out] == [False, True, False]


def test_the_same_frame_is_not_read_twice():
    w, _, vision, _ = make([reply(), reply()], [frame(0)])
    out = []
    assert w.read_once(out.append) is True
    assert w.read_once(out.append) is False
    assert len(out) == 1
    assert len(vision.calls) == 1


def test_no_frame_yet_gives_no_pulse_and_no_call():
    w, _, vision, _ = make([reply()])
    out = []
    assert w.read_once(out.append) is False
    assert out == []
    assert vision.calls == []


def test_the_newest_frame_is_read():
    w, _, vision, _ = make([reply()], [frame(0), frame(1), frame(2)])
    out = []
    w.read_once(out.append)
    assert out[0].frame_at == at(2)


# --- Failures -------------------------------------------------------------------------


def test_a_junk_reply_gives_an_error_pulse_and_the_next_read_works():
    w, feed, _, _ = make(["not json at all", reply(["SCRUB"], scrub=True)], [frame(0)])
    out = []
    w.read_once(out.append)
    feed.push(frame(5))
    w.read_once(out.append)
    assert out[0].kind == ERROR_KIND
    assert out[0].witness == NAME
    assert out[0].value["error"] == "VisionError"
    assert out[0].frame_at == at(0)
    assert out[1].kind == KIND and out[1].value["scrub_card"] is True


def test_a_backend_error_gives_an_error_pulse():
    w, _, _, _ = make([VisionError("down")], [frame(0)])
    out = []
    w.read_once(out.append)
    assert out[0].kind == ERROR_KIND
    assert out[0].value["message"] == "down"


def test_a_failed_read_is_not_retried_on_the_same_frame():
    w, _, vision, _ = make([VisionError("down"), reply()], [frame(0)])
    out = []
    w.read_once(out.append)
    w.read_once(out.append)
    assert len(vision.calls) == 1


def test_replies_run_out_is_an_error_pulse_not_a_crash():
    w, feed, _, _ = make([], [frame(0)])
    out = []
    w.read_once(out.append)
    assert out[0].kind == ERROR_KIND
    assert RecordedRepliesExhausted.__name__ in out[0].value["error"]


# --- run: the loop --------------------------------------------------------------------


def test_run_reads_each_period_and_waits_the_rest_of_the_period():
    clock = Clock(0.0)
    w, feed, vision, _ = make([reply(), reply(), reply()], [frame(0)], clock=clock)
    stop = StopAfter(3, clock)
    out = []

    def emit(p):
        out.append(p)
        feed.push(frame(clock.sec + 0.5))  # a newer frame for the next read

    w.run(emit, stop)
    assert len(out) == 3
    assert stop.waits == [5.0, 5.0, 5.0]


def test_run_takes_the_read_time_off_the_wait():
    clock = Clock(0.0)
    w, _, vision, _ = make([reply()], [frame(0)], clock=clock)

    class Slow(RecordedVision):
        def ask(self, *a, **k):
            clock.sec += 2.0  # the model takes 2 s
            return super().ask(*a, **k)

    w._vision = Slow([reply()])
    stop = StopAfter(1, clock, advance=0.0)
    w.run(lambda p: None, stop)
    assert stop.waits == [3.0]


def test_run_ends_at_once_when_stop_is_set_before_it_starts():
    w, _, vision, _ = make([reply()], [frame(0)])
    stop = threading.Event()
    stop.set()
    w.run(lambda p: None, stop)
    assert vision.calls == []


def test_run_on_a_real_event_ends_when_set():
    w, _, _, _ = make([reply()], [frame(0)], every_s=30.0)
    stop = threading.Event()
    out = []

    def emit(p):
        out.append(p)
        stop.set()

    t = threading.Thread(target=w.run, args=(emit, stop), daemon=True)
    t.start()
    t.join(5.0)
    assert not t.is_alive()
    assert len(out) == 1


# --- Numbers, registry, prompt ---------------------------------------------------------


def test_the_period_comes_from_the_engine_params_and_can_be_set():
    w, _, _, _ = make([])
    assert w.every_s == EngineParams().text_read_every_s == 5.0
    w2, _, _, _ = make([], every_s=2.0)
    assert w2.every_s == 2.0
    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            make([], every_s=bad)


def test_it_is_a_witness_named_text():
    w, _, _, _ = make([])
    assert isinstance(w, Witness)
    assert w.name == NAME == "text"


def test_register_text_witness_builds_a_witness_from_the_registry():
    registry = WitnessRegistry()
    feed = FrameFeed(Clock())
    register_text_witness(registry, feed, RecordedVision([]), every_s=3.0)
    assert registry.names() == ("text",)
    built = registry.get("text")()
    assert isinstance(built, TextWitness) and built.every_s == 3.0
    with pytest.raises(ValueError):
        register_text_witness(registry, feed, RecordedVision([]))
    register_text_witness(registry, feed, RecordedVision([]), replace=True)


def test_the_factory_takes_no_argument():
    factory = text_witness_factory(FrameFeed(Clock()), RecordedVision([]))
    assert isinstance(factory(), TextWitness)


def test_the_prompt_says_a_same_day_new_time_is_a_hold_card():
    prompt = text_frame_prompt()
    low = prompt.lower()
    assert "same day" in low
    assert "hold_card" in prompt and "scrub_card" in prompt
    for phrase in ("scrub", "stand down", "no launch today"):
        assert phrase in low
    assert "json" in low


def test_a_frame_older_than_the_last_one_read_is_skipped():
    w, feed, vision, _ = make([reply(), reply()], [frame(5)])
    out = []
    w.read_once(out.append)
    feed.push(frame(1))
    assert w.read_once(out.append) is False


# --- cost --------------------------------------------------------------------------------


def test_the_cost_of_each_read_reaches_the_reply_callback():
    seen = []
    w, feed, _, _ = make([("{}", 10, 2), (reply(), 1200, 60)], [frame(0)], on_reply=seen.append)

    w.read_once(lambda p: None)  # a reply that did not parse still cost money
    feed.push(frame(5))
    w.read_once(lambda p: None)

    assert [(r.tokens_in, r.tokens_out) for r in seen] == [(10, 2), (1200, 60)]


def test_a_failed_read_costs_nothing_and_does_not_reach_the_reply_callback():
    seen = []
    out = []
    w, _, _, _ = make([VisionError("down")], [frame(0)], on_reply=seen.append)

    w.read_once(out.append)

    assert seen == []
    assert out[0].kind == ERROR_KIND


def test_the_factory_and_the_register_helper_pass_the_reply_callback():
    seen = []
    clock = Clock()
    feed = FrameFeed(clock)
    feed.push(frame(0))
    vision = RecordedVision([("{}", 7, 3)])
    registry = WitnessRegistry()
    register_text_witness(registry, feed, vision, clock=clock, on_reply=seen.append)

    registry.get(NAME)().read_once(lambda p: None)

    assert [(r.tokens_in, r.tokens_out) for r in seen] == [(7, 3)]
