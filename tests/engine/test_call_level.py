"""A liftoff call stores the state of the light and motion wires (unit U29, D35). Its row keeps a
level, by ``persist.liftoff_level`` (Tasks#1968).

The run is the real runner, the real table and the real trees. The witnesses are scripted: no
frame, no model call, no network call. ``progress["extra"]["engine"]["calls"]`` holds one entry for
each call with its kind, its frame time and the state of each wire at that frame time.
"""

from __future__ import annotations

import threading
from datetime import timedelta

import pytest

from launch_liftoff.engine.feeds import STALLED, FeedHealth, FrameFeed
from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.engine.runner import WitnessContext, Witnesses
from launch_liftoff.engine.witness import Witness
from launch_liftoff.timeutil import iso
from tests.engine.test_end_to_end import Launch, called_off, stopped
from tests.engine.test_runner import Harness, looks, sec

pytestmark = pytest.mark.django_db


@pytest.fixture(autouse=True)
def live(liftoff_settings):
    return liftoff_settings


class ScriptedWire(Witness):
    """Hand-written ``{"on": bool}`` pulses of one wire. ``pump`` runs on the loop thread and
    emits the rows whose frame time plus ``lag_s`` has come."""

    def __init__(self, name, rows, born, lag_s=0.0):
        self.name = name
        self._rows = sorted(rows)
        self._born = born
        self._lag = timedelta(seconds=lag_s)
        self._emitted = 0
        self._emit = None
        self.ready = threading.Event()
        self.stop_event: threading.Event | None = None

    def run(self, emit, stop):
        self._emit, self.stop_event = emit, stop
        self.ready.set()
        stop.wait(5.0)

    def pump(self, now):
        if not self.ready.wait(1.0) or self.stop_event.is_set():
            return
        while self._emitted < len(self._rows):
            offset, on = self._rows[self._emitted]
            frame = sec(offset)
            if frame + self._lag > now:
                return
            self._emitted += 1
            if frame > self._born:
                if isinstance(on, str):  # a blind pulse: "stalled" or "ended" (Tasks#1960)
                    value = {"state": on, "since": iso(frame)}
                    self._emit(Pulse(self.name, f"{self.name}.blind", value, frame, frame))
                else:
                    self._emit(Pulse(self.name, self.name, {"on": on}, frame, frame))


class WireHarness(Harness):
    """The scripted-look harness of the runner tests, plus scripted wires by name."""

    def __init__(self, *args, wires=None, look_lag_s=0.0, **kw):
        super().__init__(*args, **kw)
        self.wires = wires or {}  # name -> [(offset from NET, on)]
        self.look_lag_s = look_lag_s

    def witnesses(self, ctx: WitnessContext) -> Witnesses:
        def make_look():
            witness = Harness.witnesses(self, ctx).factories["look"]()
            witness._lag = timedelta(seconds=self.look_lag_s)
            return witness

        def make_wire(name):
            def make():
                witness = ScriptedWire(name, self.wires[name], self.now)
                self.instances.append(witness)
                return witness

            return make

        factories = {"look": make_look}
        factories.update({name: make_wire(name) for name in self.wires})
        return Witnesses(factories)

    def calls(self):
        return self.row().progress["extra"]["engine"]["calls"]


LIFTOFF = looks((1, True), (2, True))  # the call is at the frame time of the second yes: NET+2


def test_light_on_and_motion_off_at_the_call_are_stored():
    harness = WireHarness(
        -60,
        rows=LIFTOFF,
        wires={"light": [(-1, False), (1, True)], "motion": [(-1, False), (1, False)]},
    )

    result = harness.run()

    assert result.outcome == "liftoff"
    assert harness.calls() == [
        {"kind": "liftoff", "at": iso(sec(2)), "wires": {"light": True, "motion": False}}
    ]


def test_a_run_with_no_wire_witness_stores_null_for_both_wires():
    harness = WireHarness(-60, rows=LIFTOFF)

    harness.run()

    (call,) = harness.calls()
    assert call["wires"] == {"light": None, "motion": None}


def test_a_wire_with_no_pulse_before_the_call_is_null_and_the_other_is_stored():
    harness = WireHarness(-60, rows=LIFTOFF, wires={"motion": [(0, True)]})

    harness.run()

    assert harness.calls()[0]["wires"] == {"light": None, "motion": True}


def test_a_wire_pulse_after_the_frame_time_of_the_call_is_not_used():
    # The look arrives late (3 s), so the later wire pulses reach the loop before the call does.
    harness = WireHarness(
        -60,
        rows=LIFTOFF,
        look_lag_s=3,
        wires={"light": [(1, False), (2.5, True)], "motion": [(1.5, True), (2.5, False)]},
    )

    harness.run()

    assert harness.calls()[0]["wires"] == {"light": False, "motion": True}


def test_the_newest_pulse_at_or_before_the_call_wins_over_an_older_one():
    harness = WireHarness(
        -60, rows=LIFTOFF, wires={"light": [(0, True), (1, False), (2, True)], "motion": []}
    )

    harness.run()

    assert harness.calls()[0]["wires"] == {"light": True, "motion": None}


def test_a_liftoff_called_by_the_look_alone_keeps_the_level_medium():
    harness = WireHarness(-60, rows=LIFTOFF, wires={"light": [(1, False)]})

    harness.run()

    assert harness.row().confidence == "medium"
    assert [n.kind for n in harness.sent] == ["liftoff"]
    assert harness.sent[0].confidence == "medium"
    assert "level" not in harness.row().evidence[-1]["call"]["detail"]


def test_a_scrub_call_keeps_its_level_and_stores_the_wire_state(live):
    # Tasks#1862: the first called-off read is a notice; the second sentence is the scrub, and the
    # call is timed at the first words.
    launch = Launch(-60, {"clock": [stopped(-40)], "speech": [called_off(-30), called_off(-20)]})

    launch.run()

    row = launch.row()
    assert row.confidence == "medium"
    assert launch.sent[-1].confidence == "medium"
    calls = row.progress["extra"]["engine"]["calls"]
    assert [c["kind"] for c in calls] == ["hold", "scrub_pending", "scrub"]
    assert calls[-1] == {
        "kind": "scrub",
        "at": iso(sec(-30)),
        "wires": {"light": None, "motion": None},
    }


def test_the_end_record_is_kept_beside_the_calls():
    harness = WireHarness(-60, rows=LIFTOFF)

    harness.run()

    engine = harness.row().progress["extra"]["engine"]
    assert engine["end"]["reason"] == "liftoff"
    assert engine["end"]["called"] is True
    assert len(engine["calls"]) == 1


# --- blind wires and dead feeds (Tasks#1960) ---------------------------------------------------

BLIND = {"light": [(-1, False), (0.5, "stalled")], "motion": [(-1, False), (0.5, "stalled")]}


def test_a_call_made_while_the_wires_are_blind_stores_null_not_the_old_state():
    # Mutation: ``_WireLog.at`` ignores the blind spans: it stores False for both wires.
    harness = WireHarness(-60, rows=LIFTOFF, wires=BLIND)

    result = harness.run()

    assert result.outcome == "liftoff"
    assert harness.calls()[0]["wires"] == {"light": None, "motion": None}


def test_the_notice_and_the_call_name_the_blind_wires():
    # Mutation: ``_with_feeds_note`` returns the call as it is: the signals stay ``("look",)``.
    harness = WireHarness(-60, rows=LIFTOFF, wires=BLIND)

    harness.run()

    assert list(harness.sent[0].signals) == ["look", "feeds:light_stalled+motion_stalled"]
    assert harness.row().progress["signals"] == list(harness.sent[0].signals)


def test_a_wire_that_is_fine_again_before_the_call_is_read_and_named_no_more():
    # Mutation: a blind span that never closes: wires null and the signal stays.
    harness = WireHarness(
        -60,
        rows=LIFTOFF,
        wires={"light": [(-2, False), (-1, "ended"), (0, True)], "motion": [(0.5, False)]},
    )

    harness.run()

    assert harness.calls()[0]["wires"] == {"light": True, "motion": False}
    assert list(harness.sent[0].signals) == ["look"]


def test_the_state_before_the_feed_went_blind_is_kept_for_a_call_before_it():
    # The wire goes blind at 2.5 s, after the call time (2 s): the call still reads its state.
    harness = WireHarness(
        -60, rows=LIFTOFF, wires={"light": [(-1, True), (2.5, "stalled")], "motion": []}
    )

    harness.run()

    assert harness.calls()[0]["wires"] == {"light": True, "motion": None}
    assert list(harness.sent[0].signals) == ["look"]  # blind only after the call time


class FeedHarness(WireHarness):
    """The same, with a look feed whose health the test sets, and the audio callback kept."""

    def __init__(self, *args, feed=None, audio_ends_at_sleep=None, **kw):
        super().__init__(*args, **kw)
        self.feed, self.ctx, self._audio_at = feed, None, audio_ends_at_sleep

    def witnesses(self, ctx):
        self.ctx = ctx
        found = super().witnesses(ctx)
        return Witnesses(found.factories, self.feed)

    def sleep(self, seconds):
        super().sleep(seconds)
        if self._audio_at is not None and self.sleeps == self._audio_at and self.ctx is not None:
            self.ctx.on_audio_end("the audio ended: no more data")


def test_a_stalled_look_feed_is_named_on_the_call():
    feed = FrameFeed()
    feed.set_health(FeedHealth(STALLED, sec(-30), "no frame"))
    harness = FeedHarness(-60, rows=LIFTOFF, feed=feed)

    harness.run()

    assert list(harness.sent[0].signals) == ["look", "feeds:look_stalled"]


def test_audio_that_ended_for_good_is_named_on_the_call():
    harness = FeedHarness(-60, rows=LIFTOFF, audio_ends_at_sleep=3)

    harness.run()

    assert list(harness.sent[0].signals) == ["look", "feeds:audio_ended"]


def test_healthy_feeds_add_no_note():
    harness = FeedHarness(-60, rows=LIFTOFF, feed=FrameFeed())

    harness.run()

    assert list(harness.sent[0].signals) == ["look"]
