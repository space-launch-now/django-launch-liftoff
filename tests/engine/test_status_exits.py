"""Status exits and the limit after In Flight (build unit U28; design D26, D27, D33, D34, A10).

The first half runs hand-written pulses through the real ``Decider`` built from
``engine_parts()``. The second half runs the real runner on a simulated clock with a scripted
look witness. No model call, no network call, no real stream.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from datetime import timedelta

import pytest

from launch_liftoff.engine import hook
from launch_liftoff.engine.actions import Call, EndWatch, EnterMode
from launch_liftoff.engine.decider import Decider
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Pulse, Sequencer
from launch_liftoff.engine.runner import (
    Witnesses,
    engine_parts,
    outcome_for_end,
    run_modes_watch,
)
from launch_liftoff.engine.trees import signals
from launch_liftoff.engine.witness import Witness
from launch_liftoff.errors import StreamError
from launch_liftoff.models import LiftoffDetection
from launch_liftoff.testing import FakeFrameSource, FakeStream
from launch_liftoff.timeutil import iso, parse_iso
from launch_liftoff.types import Deps, LaunchSpec, LiveCheck, StreamRef
from tests.helpers import NET

END_STATUSES = ["Success", "Failure", "Partial Failure", "TBD", "TBC"]
MODES = ["PRE_LAUNCH", "COUNTDOWN", "HOLD"]


def sec(offset: float):
    return NET + timedelta(seconds=offset)


# --- Through the real decider -------------------------------------------------------------------


class Script:
    """A real ``Decider`` from ``engine_parts()`` and a sequencer; each helper feeds one pulse."""

    def __init__(self) -> None:
        parts = engine_parts()
        self.decider = Decider(
            parts.table, parts.trees, parts.params, keep_latest=parts.keep_latest
        )
        self.seq = Sequencer()
        self.actions: list = []

    def feed(self, pulse: Pulse) -> list:
        out = self.decider.feed(self.seq.stamp(pulse))  # a TreeError would fail the test
        self.actions += out
        return out

    def tick(self, offset: float) -> list:
        value = {"second": int(offset)}
        return self.feed(Pulse("tick", "tick", value, sec(offset), sec(offset)))

    def status(self, offset: float, new: str, old: str = "Go for Launch") -> list:
        value = {"old": old, "new": new, "from_record": True}
        return self.feed(Pulse("record", "record.status", value, sec(offset), sec(offset)))

    def baseline(self, offset: float) -> list:
        value = {"status": "Go for Launch", "net": iso(NET), "open": True}
        return self.feed(Pulse("record", "record.baseline", value, sec(offset), sec(offset)))

    def look(self, offset: float, yes: bool) -> list:
        value = {"yes": yes}
        return self.feed(Pulse("look", "look", value, sec(offset), sec(offset)))

    def to_mode(self, mode: str) -> Script:
        """Bring the decider into ``mode``; the pulses end at NET - 20 s."""
        self.baseline(-60)
        if mode == "PRE_LAUNCH":
            self.tick(-40)
        else:
            self.tick(-20)  # the time rule opens COUNTDOWN
            if mode == "HOLD":
                self.status(-19, "Hold")
        assert self.decider.mode == mode
        return self

    def calls(self, kind: str) -> list[Call]:
        return [c for c in self.decider.calls if c.kind == kind]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("status", END_STATUSES)
def test_an_end_status_ends_the_watch_once_in_each_mode(mode, status):
    script = Script().to_mode(mode)

    out = script.status(-10, status)

    assert out == [EndWatch(f"status_exit:{status}")]
    assert script.decider.mode == "ENDED" and script.decider.done
    assert script.tick(-9) == []  # a final mode takes no more events
    assert script.status(-8, "TBD") == []  # nothing a second time
    assert [a for a in script.actions if isinstance(a, EndWatch)] == out
    assert signals.status_of_reason(out[0].reason) == status


@pytest.mark.parametrize("mode", MODES)
def test_hold_and_go_end_nothing(mode):
    script = Script().to_mode(mode)

    assert script.status(-10, "Go for Launch", old="Hold") == []
    assert script.decider.mode == mode
    out = script.status(-9, "Hold", old="Go for Launch")
    assert not any(isinstance(a, EndWatch) for a in out)
    assert not script.decider.done
    assert script.decider.mode == ("HOLD" if mode != "HOLD" else mode)


def test_a_hold_status_still_gives_the_hold_call_with_the_status_exit_in_front():
    script = Script().to_mode("COUNTDOWN")

    out = script.status(-10, "Hold")

    assert [type(a) for a in out] == [Call, EnterMode]
    assert [c.kind for c in script.calls("hold")] == ["hold"]
    assert script.calls("hold")[0].from_record is True
    assert script.decider.mode == "HOLD"


def test_the_status_exit_wins_over_the_time_rule_in_the_same_run():
    script = Script()
    script.baseline(-60)

    out = script.status(-20, "TBC")  # the tick at -20 would open COUNTDOWN
    assert out == [EndWatch("status_exit:TBC")]
    assert script.tick(-20) == []


def test_a_record_name_of_the_status_is_read_like_the_short_one():
    script = Script().to_mode("COUNTDOWN")

    assert script.status(-10, "Launch Successful") == [EndWatch("status_exit:Success")]


def test_an_unknown_status_ends_nothing():
    script = Script().to_mode("COUNTDOWN")

    assert script.status(-10, "Payload Deployed") == []
    assert script.decider.mode == "COUNTDOWN"


def test_a_call_made_before_in_flight_is_not_changed_by_a_later_in_flight():
    script = Script().to_mode("COUNTDOWN")
    script.look(-5, True)
    script.look(-4, True)
    script.look(-3, True)  # before the NET the call needs a third yes (Tasks#2176)
    before = script.decider.calls
    assert [c.kind for c in before] == ["liftoff"] and script.decider.mode == "LIFTOFF_CONFIRMED"

    assert script.status(10, "In Flight") == []
    assert script.status(20, "Success", old="In Flight") == []

    assert script.decider.calls == before


def test_the_in_flight_pulse_is_not_an_exit_and_is_recognised():
    script = Script().to_mode("COUNTDOWN")

    assert script.status(-10, "In Flight") == []
    assert script.decider.mode == "COUNTDOWN"
    pulse = Pulse("record", "record.status", {"new": "In Flight"}, sec(0), sec(0))
    assert signals.in_flight_seen(pulse)
    assert not signals.in_flight_seen(replace(pulse, value={"new": "Hold"}))


def test_outcomes_follow_guess_g21():
    assert outcome_for_end("status_exit:Failure") == "host_closed"
    assert outcome_for_end("status_exit:TBD") == "host_closed"
    assert outcome_for_end("status_exit") == "window_closed"  # no status: not a status exit


# --- Through the real runner --------------------------------------------------------------------

REF = StreamRef(kind="youtube", url="https://example.invalid/live")
LIVE = LiveCheck(live=True, status="live", started_at=NET - timedelta(hours=1))


class ScriptedLook(Witness):
    """Hand-written look pulses, handed out on the loop thread by the test's ``sleep``."""

    name = "look"

    def __init__(self, rows, born):
        self._rows = sorted(rows)
        self._born = born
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
            offset, yes = self._rows[self._emitted]
            frame = sec(offset)
            if frame > now:
                return
            self._emitted += 1
            if frame > self._born:
                self._emit(Pulse("look", "look", {"yes": yes}, frame, frame))


class Harness:
    """A simulated clock, a ``FakeStream`` and scripted looks. ``statuses`` is a list of
    ``(offset, status)``: from that time on the launch record shows the status."""

    def __init__(
        self, start_s, statuses=(), looks=(), step_s=1.0, params=None, in_flight_open=True
    ):
        self.in_flight_open = in_flight_open  # False: the host calls an In Flight launch not open
        self.now = sec(start_s)
        self.statuses = sorted(statuses)
        self.looks = list(looks)
        self.step_s = step_s
        self.params = params
        self.sent = []
        self.instances: list[ScriptedLook] = []
        self.stop = threading.Event()
        self.deps = Deps(
            frame_sources=[FakeFrameSource([FakeStream(live_checks=[LIVE])])],
            vision=object(),
            clock=self.clock,
            notifier=self.sent.append,
        )

    def clock(self):
        return self.now

    def spec(self):
        status = "Go for Launch"
        for offset, new in self.statuses:
            if self.now >= sec(offset):
                status = new
        return LaunchSpec(
            key="launch-1",
            name="Test Launch",
            net=NET,
            window_start=NET,
            window_end=NET + timedelta(hours=1),
            open=self.in_flight_open or status not in ("In Flight", "Payload Deployed"),
            streams=(REF,),
            status=status,
        )

    def sleep(self, seconds):
        self.now += timedelta(seconds=self.step_s)
        for witness in list(self.instances):
            witness.pump(self.now)

    def witnesses(self, ctx):
        def make():
            witness = ScriptedLook(self.looks, self.now)
            self.instances.append(witness)
            return witness

        return Witnesses({"look": make})

    def run(self):
        return run_modes_watch(
            self.spec,
            self.deps,
            clock=self.clock,
            sleep=self.sleep,
            stop=self.stop,
            witnesses=self.witnesses,
            params=self.params,
        )

    def row(self):
        return LiftoffDetection.objects.get(launch_key="launch-1")

    def end(self):
        return self.row().progress["extra"]["engine"]["end"]


@pytest.fixture(autouse=True)
def clean_registry():
    hook.unregister_engine("modes")
    yield
    hook.unregister_engine("modes")


# The record turns to the end status at this time, for each mode the watch is in then. The look
# witness starts at NET - 30 s, COUNTDOWN opens at NET - 30 s, and Hold comes at NET - 20 s.
_RUNNER_CASES = {
    "PRE_LAUNCH": (-50, []),
    "COUNTDOWN": (-10, []),
    "HOLD": (-5, [(-20, "Hold")]),
}


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("status", END_STATUSES)
def test_an_end_status_ends_the_row_host_closed_with_called_false(mode, status):
    offset, before = _RUNNER_CASES[mode]
    harness = Harness(-60, statuses=[*before, (offset, status)])

    result = harness.run()

    row = harness.row()
    assert result.outcome == "host_closed"
    assert (row.state, row.outcome) == ("done", "host_closed")
    assert row.ended_at == sec(offset)
    engine = row.progress["extra"]["engine"]
    assert engine["mode"] == "ENDED"
    assert engine["end"] == {
        "reason": "status_exit",
        "status": status,
        "at": iso(sec(offset)),
        "called": False,
    }
    assert "liftoff" not in [n.kind for n in harness.sent]
    assert all(w.stop_event.is_set() for w in harness.instances)


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
@pytest.mark.parametrize("status", ["Hold", "Go for Launch"])
def test_hold_and_go_end_no_watch(status):
    harness = Harness(-60, statuses=[(-20, "Hold"), (-10, status)])  # Hold, then Hold or Go

    # No end: the loop stops itself after 40 steps.
    stopper = harness.sleep

    def sleep(seconds):
        stopper(seconds)
        if harness.now >= sec(20):
            harness.stop.set()

    harness.sleep = sleep
    result = harness.run()

    assert result.stopped is True and result.outcome is None
    row = harness.row()
    assert row.state == "watching"
    assert "end" not in row.progress["extra"]["engine"]


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_in_flight_then_two_yes_looks_20_s_later_give_one_call_and_the_20_s_gap():
    t = -5  # In Flight at NET - 5 s
    harness = Harness(
        -60, statuses=[(t, "In Flight")], looks=[(t + 19, True), (t + 20, True)], step_s=0.5
    )

    result = harness.run()

    row = harness.row()
    assert result.outcome == "liftoff"
    assert [n.kind for n in harness.sent] == ["liftoff"]
    assert row.event_seen_at == sec(t + 20)
    end = harness.end()
    assert (end["reason"], end["called"], end["status"]) == ("liftoff", True, None)
    assert end["in_flight_gap_s"] == 20.0
    assert row.progress["extra"]["engine"]["in_flight_at"] == iso(sec(t))


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_liftoff_with_no_in_flight_stores_no_gap():
    harness = Harness(-60, looks=[(1, True), (2, True)])

    assert harness.run().outcome == "liftoff"

    end = harness.end()
    assert end["called"] is True and "in_flight_gap_s" not in end
    assert "in_flight_at" not in harness.row().progress["extra"]["engine"]


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_in_flight_with_no_call_ends_the_watch_at_60_s_and_not_before():
    t = -5
    harness = Harness(-60, statuses=[(t, "In Flight")], step_s=0.1)
    seen = []
    base_sleep = harness.sleep
    harness.sleep = lambda s: (base_sleep(s), seen.append(harness.now))

    result = harness.run()

    row = harness.row()
    assert result.outcome == "timeout"
    assert (row.state, row.outcome) == ("done", "timeout")
    assert row.ended_at == sec(t + 60.0)
    # Each entry is the clock after a step that did not end the watch. The step at 59.9 s ran
    # (it slept on to 60.0 s), and the step at 60.0 s ended the watch.
    assert sec(t + 59.9) in seen
    assert max(seen) == sec(t + 60.0)
    assert harness.end() == {
        "reason": "in_flight_limit",
        "status": "In Flight",
        "at": iso(sec(t + 60.0)),
        "called": False,
    }


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_the_limit_comes_from_the_param():
    harness = Harness(
        -60, statuses=[(-5, "In Flight")], params=EngineParams(in_flight_limit_s=10.0)
    )

    assert harness.run().outcome == "timeout"
    assert harness.row().ended_at == sec(5)


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_success_inside_the_limit_ends_the_watch_at_once():
    t = -5
    harness = Harness(-60, statuses=[(t, "In Flight"), (t + 30, "Success")])

    result = harness.run()

    row = harness.row()
    assert result.outcome == "host_closed"
    assert row.ended_at == sec(t + 30)
    end = harness.end()
    assert (end["reason"], end["status"], end["called"]) == ("status_exit", "Success", False)


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_watch_with_no_in_flight_keeps_the_max_watch_limit(liftoff_settings):
    liftoff_settings(MAX_WATCH_H=0.01)  # 36 s
    harness = Harness(-60)

    assert harness.run().outcome == "timeout"
    # No In Flight pulse: the limit is MAX_WATCH_H, and no In Flight end record is written.
    assert "end" not in harness.row().progress["extra"]["engine"]


def test_a_status_exit_row_ends_as_the_module_has_outcome():
    valid = {c.value for c in LiftoffDetection.Outcome}
    assert outcome_for_end("status_exit:Success") in valid


def test_a_restart_reads_the_saved_in_flight_time_and_ignores_a_bad_one():
    from launch_liftoff.engine.runner import _Watch

    assert _Watch._saved_in_flight({"in_flight_at": iso(sec(-5))}) == sec(-5)
    assert _Watch._saved_in_flight({"in_flight_at": "not a time"}) is None
    assert _Watch._saved_in_flight({"in_flight_at": 5}) is None
    assert _Watch._saved_in_flight({}) is None


# --- Tasks#1950: the host calls an In Flight launch not open; the limit still runs ----------------


def host_harness(*args, **kwargs):
    return Harness(*args, in_flight_open=False, **kwargs)


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_not_open_in_flight_launch_keeps_the_watch_and_a_call_inside_the_limit_is_made():
    t = -5
    harness = host_harness(
        -60, statuses=[(t, "In Flight")], looks=[(t + 19, True), (t + 20, True)], step_s=0.5
    )

    result = harness.run()

    assert result.outcome == "liftoff"
    assert [n.kind for n in harness.sent] == ["liftoff"]
    end = harness.end()
    assert (end["reason"], end["called"], end["in_flight_gap_s"]) == ("liftoff", True, 20.0)


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_not_open_in_flight_launch_with_no_call_ends_timeout_at_the_limit_and_sends_once():
    t = -5
    harness = host_harness(-60, statuses=[(t, "In Flight")], step_s=0.1)

    result = harness.run()

    row = harness.row()
    assert result.outcome == "timeout"
    assert (row.state, row.outcome) == ("done", "timeout")
    assert row.ended_at == sec(t + 60.0)
    assert [n.kind for n in harness.sent] == ["no_result"]
    assert harness.end() == {
        "reason": "in_flight_limit",
        "status": "In Flight",
        "at": iso(sec(t + 60.0)),
        "called": False,
    }


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_not_open_launch_that_is_not_in_flight_still_ends_host_closed():
    class Closed(Harness):
        def spec(self):
            return replace(super().spec(), open=False)

    harness = Closed(-60, statuses=[(-5, "Go for Launch")])

    result = harness.run()

    assert result.outcome == "host_closed"
    assert harness.instances == []


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
@pytest.mark.parametrize("status", ["Success", "Failure", "Partial Failure", "TBD", "TBC"])
def test_an_end_status_after_a_not_open_in_flight_ends_the_watch_host_closed(status):
    t = -5
    harness = host_harness(-60, statuses=[(t, "In Flight"), (t + 30, status)])

    result = harness.run()

    assert result.outcome == "host_closed"
    assert harness.row().ended_at == sec(t + 30)


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_launch_that_is_gone_after_in_flight_ends_host_closed():
    t = -5

    class Gone(Harness):
        def spec(self):
            return None if self.now >= sec(t + 10) else super().spec()

    harness = Gone(-60, statuses=[(t, "In Flight")], in_flight_open=False)

    result = harness.run()

    assert result.outcome == "host_closed"
    assert harness.row().ended_at == sec(t + 10)


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_watcher_that_starts_on_an_in_flight_launch_starts_no_watch():
    harness = host_harness(-4, statuses=[(-5, "In Flight")])

    result = harness.run()

    assert result.outcome == "host_closed"
    assert harness.instances == []  # no witness, no stream
    assert harness.sent == []
    assert not LiftoffDetection.objects.filter(state="watching").exists()


@pytest.mark.django_db
def test_due_watches_never_lists_an_in_flight_launch_even_inside_the_start_lead():
    from launch_liftoff.services import due_watches

    in_flight = LaunchSpec(
        key="launch-1",
        name="Test Launch",
        net=NET,
        window_start=NET,
        window_end=NET + timedelta(hours=1),
        open=False,
        streams=(REF,),
        status="In Flight",
    )
    assert due_watches([in_flight], sec(-4)) == []
    assert due_watches([replace(in_flight, open=True)], sec(-4)) == []


# --- Tasks#1952: a restart or Payload Deployed inside the In Flight window ------------------------


def prior_row(*, in_flight_at=None, started=-120, lease=None, key="launch-1"):
    """A row left ``watching`` by a watch process that stopped: the lease is out (or ``lease``)."""
    from launch_liftoff.store import new_row

    spec = LaunchSpec(
        key=key,
        name="Test Launch",
        net=NET,
        window_start=NET,
        window_end=NET + timedelta(hours=1),
        open=True,
        streams=(REF,),
        status="Go for Launch",
    )
    row = new_row(spec, 1, sec(started))
    row.lease_until = lease
    if in_flight_at is not None:
        engine = {"name": hook.MODES, "in_flight_at": iso(in_flight_at)}
        row.progress = {**row.progress, "extra": {**row.progress["extra"], "engine": engine}}
    row.save()
    return row


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_watching_row_of_an_in_flight_launch_resumes_and_the_limit_ends_it():
    row = prior_row(in_flight_at=sec(-30))
    harness = host_harness(-4, statuses=[(-60, "In Flight")], step_s=1.0)

    result = harness.run()

    row.refresh_from_db()
    assert result.outcome == "timeout"
    assert (row.state, row.outcome, row.attempt) == ("done", "timeout", 1)
    assert row.ended_at == sec(30)  # saved In Flight time -30 s plus the 60 s limit
    assert [n.kind for n in harness.sent] == ["no_result"]


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_resumed_row_with_no_saved_in_flight_time_counts_the_limit_from_the_resume():
    row = prior_row()
    harness = host_harness(-4, statuses=[(-60, "In Flight")], step_s=1.0)

    result = harness.run()

    row.refresh_from_db()
    assert result.outcome == "timeout"
    assert row.ended_at == sec(-4 + 60)  # the resume time plus the limit
    assert row.progress["extra"]["engine"]["end"]["reason"] == "in_flight_limit"
    assert [n.kind for n in harness.sent] == ["no_result"]


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_launch_in_flight_with_no_watching_row_still_starts_no_watch_after_a_done_row():
    from launch_liftoff.store import finish_row

    row = prior_row()
    harness = host_harness(-4, statuses=[(-60, "In Flight")])
    finish_row(row.pk, sec(-100), "stream_ended", harness.deps)

    result = harness.run()

    assert result.outcome == "host_closed"
    assert harness.instances == []
    assert harness.sent == []
    assert LiftoffDetection.objects.count() == 1


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_payload_deployed_inside_the_window_ends_timeout_with_one_no_result():
    t = -5
    harness = host_harness(
        -60, statuses=[(t, "In Flight"), (t + 20, "Payload Deployed")], step_s=0.5
    )

    result = harness.run()

    row = harness.row()
    assert result.outcome == "timeout"
    assert (row.state, row.outcome) == ("done", "timeout")
    assert row.ended_at == sec(t + 60.0)  # the limit counts from In Flight, not from the change
    assert [n.kind for n in harness.sent] == ["no_result"]


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_payload_deployed_ends_a_liftoff_call_inside_the_window_too():
    t = -5
    harness = host_harness(
        -60,
        statuses=[(t, "In Flight"), (t + 10, "Payload Deployed")],
        looks=[(t + 19, True), (t + 20, True)],
        step_s=0.5,
    )

    assert harness.run().outcome == "liftoff"
    assert [n.kind for n in harness.sent] == ["liftoff"]


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_watching_row_of_a_launch_at_payload_deployed_resumes_and_ends_timeout():
    prior_row()
    harness = host_harness(-4, statuses=[(-60, "Payload Deployed")], step_s=1.0)

    result = harness.run()

    assert result.outcome == "timeout"
    assert [n.kind for n in harness.sent] == ["no_result"]


@pytest.mark.parametrize(
    "raw", ["Payload Deployed", " payload deployed ", "In Flight", "Launch in Flight"]
)
def test_is_in_flight_knows_in_flight_and_payload_deployed(raw):
    from launch_liftoff.engine.statuses import is_in_flight

    assert is_in_flight(raw)


@pytest.mark.parametrize("raw", [None, "", "Success", "Go", "Hold", "Scrubbed"])
def test_is_in_flight_is_false_for_the_rest(raw):
    from launch_liftoff.engine.statuses import is_in_flight

    assert not is_in_flight(raw)


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_watching_row_of_a_closed_launch_still_ends_host_closed_with_no_notice():
    class Closed(Harness):
        def spec(self):
            return replace(super().spec(), open=False)

    row = prior_row()
    harness = Closed(-4, statuses=[(-60, "Success")])

    assert harness.run().outcome == "host_closed"
    row.refresh_from_db()
    assert (row.state, row.outcome) == ("done", "host_closed")
    assert harness.sent == []


# Point 4: a row that no process resumes. The host tick (``due_watches``) ends it.


def stale_row(key="other-launch", **kwargs):
    kwargs.setdefault("started", -9 * 3600)
    return prior_row(key=key, **kwargs)


def tick(now_s=-60, specs=()):
    from launch_liftoff.services import due_watches

    return due_watches(list(specs), sec(now_s))


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_the_host_tick_ends_an_abandoned_watching_row_with_no_notice():
    stale = stale_row(in_flight_at=sec(-9 * 3600 + 5))
    events = stale.events.count()

    tick()

    stale.refresh_from_db()
    assert (stale.state, stale.outcome, stale.lease_until) == ("done", "host_closed", None)
    assert stale.ended_at == sec(-60)
    assert stale.notify_claimed_at is None
    assert events == stale.events.count()


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("a row inside the longest watch", {"started": -3600}),
        ("a row whose lease still runs", {"lease": sec(600)}),
    ],
)
def test_the_host_tick_leaves_a_watching_row_that_may_still_run(name, kwargs):
    row = stale_row(**kwargs)
    tick()

    row.refresh_from_db()
    assert row.state == "watching", name


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_the_host_tick_leaves_the_row_of_a_launch_the_host_still_offers():
    row = stale_row(key="launch-1")
    spec = replace(Harness(-60).spec(), key="launch-1")

    tick(specs=[spec])

    row.refresh_from_db()
    assert row.state == "watching"  # its own watch ends it by its limits


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_the_host_tick_skips_a_replay_row():
    from launch_liftoff.notify import REPLAY_KEY

    row = stale_row()
    row.progress["extra"][REPLAY_KEY] = True
    row.save()

    tick()

    row.refresh_from_db()
    assert row.state == "watching"


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_the_host_tick_ends_at_most_fifty_rows_oldest_first():
    from launch_liftoff.attempts import ABANDONED_PER_CALL

    rows = [stale_row(key=f"k{i}", started=-9 * 3600 - i) for i in range(ABANDONED_PER_CALL + 2)]

    tick()

    states = [LiftoffDetection.objects.get(pk=r.pk).state for r in rows]
    assert states.count("done") == ABANDONED_PER_CALL
    assert states[:2] == ["watching", "watching"]  # the two newest are left for the next call


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_row_whose_lease_was_renewed_after_the_read_is_not_ended(monkeypatch):
    """The lease check is repeated under the lock (a live owner checkpoints at any time)."""
    from launch_liftoff import attempts

    row = stale_row()
    real = attempts.is_replay

    def renew_then_check(candidate):
        LiftoffDetection.objects.filter(pk=candidate.pk).update(lease_until=sec(600))
        return real(candidate)

    monkeypatch.setattr(attempts, "is_replay", renew_then_check)

    tick()

    row.refresh_from_db()
    assert (row.state, row.lease_until) == ("watching", sec(600))


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_database_fault_in_the_cleanup_never_stops_the_tick(monkeypatch, caplog):
    from django.db import DatabaseError

    from launch_liftoff import services

    def fail(*args, **kwargs):
        raise DatabaseError("secret row data")

    monkeypatch.setattr(services, "end_abandoned_rows", fail)
    spec = Harness(-4).spec()

    with caplog.at_level("WARNING"):
        due = services.due_watches([spec], sec(-4))

    assert due == [spec]
    warnings = [r.getMessage() for r in caplog.records if "abandoned" in r.getMessage()]
    assert len(warnings) == 1
    assert "secret" not in warnings[0]


# Point 5: the owner of a row that another process ended.


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_an_owner_whose_row_was_ended_elsewhere_ends_without_bringing_it_back():
    from launch_liftoff.store import finish_row

    class Ended(Harness):
        done = False

        def sleep(self, seconds):
            super().sleep(seconds)
            if not self.done and self.now >= sec(-40):
                self.done = True
                finish_row(self.row().pk, self.now, "host_closed", self.deps)

    harness = Ended(-60, step_s=1.0)

    result = harness.run()

    row = harness.row()
    assert (row.state, row.outcome) == ("done", "host_closed")
    assert result.outcome == "host_closed"
    assert harness.sent == []
    assert row.ended_at < sec(-20)  # the owner stopped at its next checkpoint


# Tasks#1952 review: the limit starts when a look is possible, and a restart keeps it.


class SlowSearch(Harness):
    """The live check of the stream search sleeps its 30 s (the harness sleep honours it)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        checks = [replace(LIVE, position_s=100.0), replace(LIVE, position_s=130.0)]
        self.deps.frame_sources[:] = [FakeFrameSource([FakeStream(live_checks=checks)])]

    def sleep(self, seconds):
        if seconds >= 30:
            self.now += timedelta(seconds=seconds)
            return
        super().sleep(seconds)


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_the_limit_of_a_resumed_watch_starts_after_the_stream_search():
    prior_row()
    harness = SlowSearch(
        -4,
        statuses=[(-60, "In Flight")],
        params=EngineParams(in_flight_limit_s=20.0),
        in_flight_open=False,
        step_s=1.0,
    )

    result = harness.run()

    row = harness.row()
    assert result.outcome == "timeout"
    assert row.ended_at >= sec(-4 + 30 + 20)  # the 30 s search is not part of the 20 s window
    assert [n.kind for n in harness.sent] == ["no_result"]


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_second_restart_keeps_the_in_flight_time_the_first_one_saved():
    row = prior_row()

    class Dies(Harness):
        def sleep(self, seconds):
            super().sleep(seconds)
            if self.now >= self.die_at:
                raise RuntimeError("the process died")

    first = Dies(-4, statuses=[(-60, "In Flight")], in_flight_open=False)
    first.die_at = sec(0)
    with pytest.raises(RuntimeError):
        first.run()
    LiftoffDetection.objects.filter(pk=row.pk).update(lease_until=None)

    second = Dies(10, statuses=[(-60, "In Flight")], in_flight_open=False)
    second.die_at = sec(20)
    with pytest.raises(RuntimeError):
        second.run()

    saved = LiftoffDetection.objects.get(pk=row.pk).progress["extra"]["engine"]
    assert saved["in_flight_at"] == iso(sec(-4))


# Tasks#1952 round 2.


class NoStream(Harness):
    """The first ``waits`` stream searches fail soft and wait; the next one finds it live."""

    def __init__(self, *args, waits=1000, **kwargs):
        super().__init__(*args, **kwargs)
        streams = [FakeStream(live_checks=[StreamError("not yet")]) for _ in range(waits)]
        self.deps.frame_sources[:] = [FakeFrameSource([*streams, FakeStream(live_checks=[LIVE])])]


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_resumed_watch_whose_stream_never_binds_ends_timeout_at_twice_the_limit():
    from launch_liftoff.live_check import UPCOMING_RECHECK_S

    limit = 4 * UPCOMING_RECHECK_S  # 240 s: the search waits 60 s between tries
    prior_row()
    harness = NoStream(
        -4,
        params=EngineParams(in_flight_limit_s=limit),
        in_flight_open=False,
        statuses=[(-60, "In Flight")],
        step_s=1.0,
    )

    result = harness.run()

    row = harness.row()
    assert result.outcome == "timeout"
    assert sec(-4 + 2 * limit) <= row.ended_at <= sec(-4 + 2 * limit + 2)  # not before the limit
    assert [n.kind for n in harness.sent] == ["no_result"]


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_stream_that_binds_inside_the_first_limit_gets_a_full_window_from_the_bind():
    from launch_liftoff.live_check import UPCOMING_RECHECK_S

    limit = 4 * UPCOMING_RECHECK_S  # 240 s: the search waits 60 s between tries
    prior_row()
    harness = NoStream(
        -4,
        waits=2,
        params=EngineParams(in_flight_limit_s=limit),
        in_flight_open=False,
        statuses=[(-60, "In Flight")],
        step_s=1.0,
    )

    harness.run()

    saved = harness.row().progress["extra"]["engine"]
    bound = parse_iso(saved["in_flight_at"])
    assert sec(-4 + UPCOMING_RECHECK_S) <= bound < sec(-4 + limit)  # the bind, not the give-up
    assert harness.row().ended_at >= bound + timedelta(seconds=limit)


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_restart_in_the_middle_keeps_the_first_in_flight_seen_time():
    from launch_liftoff.live_check import UPCOMING_RECHECK_S

    limit = 4 * UPCOMING_RECHECK_S  # 240 s: the search waits 60 s between tries
    row = prior_row()

    class Dies(NoStream):
        def sleep(self, seconds):
            super().sleep(seconds)
            if self.now >= self.die_at:
                raise RuntimeError("the process died")

    def run(start, die):
        harness = Dies(
            start,
            params=EngineParams(in_flight_limit_s=limit),
            in_flight_open=False,
            statuses=[(-60, "In Flight")],
            step_s=1.0,
        )
        harness.die_at = sec(die)
        with pytest.raises(RuntimeError):
            harness.run()
        LiftoffDetection.objects.filter(pk=row.pk).update(lease_until=None)

    run(-4, 0)
    run(5, 9)  # the second resume starts later; the time of the first one stays
    saved = LiftoffDetection.objects.get(pk=row.pk).progress["extra"]["engine"]
    assert saved["in_flight_seen_at"] == iso(sec(-4))


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_call_in_the_step_where_the_row_was_lost_is_not_made():
    """The In Flight pulse checkpoints at once and finds the row ended; the liftoff call that the
    same step would decide is dropped, and the watch ends with no notice of its own."""
    from launch_liftoff.store import finish_row

    t = -5

    class Ended(Harness):
        done = False

        def sleep(self, seconds):
            super().sleep(seconds)
            if not self.done and self.now >= sec(t + 19.5):
                self.done = True
                finish_row(self.row().pk, self.now, "host_closed", self.deps)

    harness = Ended(
        -60, statuses=[(t + 20, "In Flight")], looks=[(t + 19, True), (t + 20, True)], step_s=0.5
    )

    result = harness.run()

    assert result.outcome == "host_closed"
    assert harness.sent == []
    assert harness.row().outcome == "host_closed"


@pytest.mark.django_db
@pytest.mark.usefixtures("liftoff_settings")
def test_a_new_attempt_row_starts_with_no_in_flight_seen_time(liftoff_settings):
    from launch_liftoff.store import finish_row

    liftoff_settings(MAX_WATCH_H=0.01)
    old = prior_row()
    old.progress["extra"]["engine"] = {"name": hook.MODES, "in_flight_seen_at": iso(sec(-300))}
    old.save()
    harness = Harness(-60)
    finish_row(old.pk, sec(-100), "host_closed", harness.deps)

    harness.run()

    new = LiftoffDetection.objects.get(launch_key="launch-1", attempt=2)
    assert "in_flight_seen_at" not in new.progress["extra"]["engine"]
