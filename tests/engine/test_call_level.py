"""A liftoff call stores the state of the light and motion wires, not a level (unit U29, D35).

The run is the real runner, the real table and the real trees. The witnesses are scripted: no
frame, no model call, no network call. ``progress["extra"]["engine"]["calls"]`` holds one entry for
each call with its kind, its frame time and the state of each wire at that frame time.
"""

from __future__ import annotations

import threading
from datetime import timedelta

import pytest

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


def test_the_row_has_no_confidence_and_the_notice_no_level_for_a_liftoff():
    harness = WireHarness(-60, rows=LIFTOFF, wires={"light": [(1, True)]})

    harness.run()

    assert harness.row().confidence in (None, "")
    assert [n.kind for n in harness.sent] == ["liftoff"]
    assert harness.sent[0].confidence is None
    assert "level" not in harness.row().evidence[-1]["call"]["detail"]


def test_a_scrub_call_keeps_its_level_and_stores_the_wire_state(live):
    launch = Launch(-60, {"clock": [stopped(-40)], "speech": [called_off(-20)]})

    launch.run()

    row = launch.row()
    assert row.confidence == "medium"
    assert launch.sent[1].confidence == "medium"
    calls = row.progress["extra"]["engine"]["calls"]
    assert [c["kind"] for c in calls] == ["hold", "scrub"]
    assert calls[-1] == {
        "kind": "scrub",
        "at": iso(sec(-20)),
        "wires": {"light": None, "motion": None},
    }


def test_the_end_record_is_kept_beside_the_calls():
    harness = WireHarness(-60, rows=LIFTOFF)

    harness.run()

    engine = harness.row().progress["extra"]["engine"]
    assert engine["end"]["reason"] == "liftoff"
    assert engine["end"]["called"] is True
    assert len(engine["calls"]) == 1
