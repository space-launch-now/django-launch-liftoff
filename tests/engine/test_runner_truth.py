"""The runner wires the truth tracker, the scorer and the live check (Tasks#1913).

A simulated clock, a scripted reader and scripted witnesses: no frame, no model, no network, and
no test waits in real time (the tail uses the loop's own clock and sleep).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import replace

import pytest

from launch_liftoff.engine import hook, runner
from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.engine.runner import Witnesses
from launch_liftoff.engine.witness import Witness
from launch_liftoff.models import LiftoffCall, LiftoffScore, LiftoffTruth
from tests.engine.test_runner import Harness, looks, sec

pytestmark = pytest.mark.django_db


@pytest.fixture(autouse=True)
def clean_registry():
    hook.unregister_engine("modes")
    yield
    hook.unregister_engine("modes")


@pytest.fixture
def live(liftoff_settings):
    return liftoff_settings


GO_EDIT = sec(-3600)
YES = looks((1, True), (2, True))  # the liftoff call is at NET + 2 s


def reader(in_flight_at=None, raise_from=None):
    """A spec reader: Go for Launch, then In Flight from ``in_flight_at`` (seconds from NET)."""

    def over(spec, now):
        if raise_from is not None and now >= sec(raise_from):
            raise RuntimeError("the reader failed")
        if in_flight_at is not None and now >= sec(in_flight_at):
            return replace(spec, status="In Flight", ll_updated_at=sec(in_flight_at))
        return replace(spec, ll_updated_at=GO_EDIT)

    return over


class PulseWitness(Witness):
    """A scripted ``stream_live`` witness: ``(offset, kind, value)`` rows, handed out by sleep."""

    name = "stream_live"

    def __init__(self, rows):
        self._rows = sorted(rows)
        self._emit = None
        self.ready = threading.Event()

    def run(self, emit, stop):
        self._emit = emit
        self.ready.set()
        stop.wait(5.0)

    def pump(self, now):
        if not self.ready.wait(1.0):
            return
        while self._rows and sec(self._rows[0][0]) <= now:
            offset, kind, value = self._rows.pop(0)
            self._emit(Pulse("stream_live", kind, value, sec(offset), sec(offset)))


def with_live_check(harness, rows):
    """Add the scripted live-check witness to the harness's witnesses."""
    build = harness.witnesses

    def witnesses(ctx):
        made = build(ctx)

        def make():
            witness = PulseWitness(rows)
            harness.instances.append(witness)
            return witness

        return Witnesses({**made.factories, "stream_live": make}, made.feed)

    harness.witnesses = witnesses


def notice_times(harness):
    times = []
    send = harness.sent.append
    harness.deps = replace(
        harness.deps, notifier=lambda note: (send(note), times.append(harness.now))
    )
    return times


# --- the truth tracker -------------------------------------------------------------------------


def test_go_then_in_flight_writes_one_truth_row_tied_to_the_detection(live):
    harness = Harness(-60, rows=YES, spec_over=reader(in_flight_at=30))

    result = harness.run()

    row = LiftoffTruth.objects.get()
    assert result.outcome == "liftoff"
    assert row.detection_id == harness.row().pk
    assert (row.kind, row.status_name, row.ll_updated_at) == ("status", "In Flight", sec(30))


def test_after_a_liftoff_call_the_notice_goes_out_at_once_and_the_tail_ends_at_in_flight(live):
    harness = Harness(-60, rows=YES, spec_over=reader(in_flight_at=30))
    times = notice_times(harness)

    result = harness.run()

    row = harness.row()
    assert [n.kind for n in harness.sent] == ["liftoff"]
    assert times[0] <= sec(3)  # at the call, not at the end of the tail
    assert harness.instances[0].stopped
    assert harness.now < sec(40)  # the tail read on to the In Flight row and no further
    assert (result.outcome, row.outcome, row.event_seen_at) == ("liftoff", "liftoff", sec(2))


def test_with_no_in_flight_row_the_tail_ends_at_600_seconds(live):
    harness = Harness(-60, rows=YES, spec_over=reader())

    harness.run()

    assert sec(600) <= harness.now <= sec(610)
    assert LiftoffTruth.objects.count() == 0
    assert harness.row().outcome == "liftoff"


def test_a_stop_during_the_tail_ends_it_and_the_watch_still_scores(live):
    def stop_late(h):
        if h.now >= sec(10):
            h.stop.set()

    harness = Harness(-60, rows=YES, spec_over=reader(in_flight_at=300), on_sleep=stop_late)

    result = harness.run()

    assert harness.now < sec(15)
    assert (result.outcome, result.stopped) == ("liftoff", False)
    assert [s.label for s in LiftoffScore.objects.all()] == ["false"]


def test_a_reader_that_raises_in_the_tail_ends_nothing_and_logs(live, caplog):
    harness = Harness(-60, rows=YES, spec_over=reader(raise_from=4))

    with caplog.at_level(logging.WARNING):
        result = harness.run()

    assert result.outcome == "liftoff"
    assert [n.kind for n in harness.sent] == ["liftoff"]
    assert "truth tracker read failed: RuntimeError" in caplog.text
    assert "the reader failed" not in caplog.text  # the class only, never the text


# --- the scorer --------------------------------------------------------------------------------


def test_the_end_of_the_watch_scores_the_liftoff_call_against_the_in_flight_row(live):
    harness = Harness(-60, rows=YES, spec_over=reader(in_flight_at=30))

    harness.run()

    score = LiftoffScore.objects.get()
    assert (score.rule, score.decider, score.kind, score.label) == (
        "d37-v1",
        "modes",
        "liftoff",
        "matched",
    )
    assert score.call == LiftoffCall.objects.get()
    assert score.gap_s == -28.0  # the call was 28 s before Launch Library said In Flight


def test_a_liftoff_call_with_no_in_flight_row_scores_false(live):
    harness = Harness(-60, rows=YES, spec_over=reader())

    harness.run()

    score = LiftoffScore.objects.get()
    assert (score.kind, score.label, score.gap_s) == ("liftoff", "false", None)


def test_a_scorer_that_raises_ends_nothing_and_logs_one_line(live, caplog, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("the scorer failed")

    monkeypatch.setattr(runner, "score_detection", fail)
    harness = Harness(-60, rows=YES, spec_over=reader(in_flight_at=30))

    with caplog.at_level(logging.WARNING):
        result = harness.run()

    assert (result.outcome, harness.row().outcome) == ("liftoff", "liftoff")
    assert caplog.text.count("scoring failed: RuntimeError") == 1
    assert LiftoffScore.objects.count() == 0


# --- the replay switch -------------------------------------------------------------------------


def test_store_events_false_runs_no_tracker_no_tail_and_no_scorer(live):
    harness = Harness(-60, rows=YES, spec_over=reader(in_flight_at=3))

    result = harness.run(store_events=False)

    assert result.outcome == "liftoff"
    assert harness.now < sec(5)  # no tail wait
    assert LiftoffTruth.objects.count() == 0
    assert LiftoffScore.objects.count() == 0


# --- the live check ----------------------------------------------------------------------------


def test_a_stream_lost_pulse_ends_the_watch_as_stream_ended_with_no_liftoff_notice(live):
    harness = Harness(-60, rows=YES)
    with_live_check(harness, [(-50, "stream_lost", {"status": "ended"})])

    result = harness.run()

    assert (result.outcome, harness.row().outcome) == ("stream_ended", "stream_ended")
    assert "liftoff" not in [n.kind for n in harness.sent]
    assert harness.now < sec(-40)


def test_a_stream_live_error_pulse_changes_nothing(live):
    harness = Harness(-60, rows=YES)
    with_live_check(harness, [(-50, "stream_live_error", {"error": "OSError"})])

    assert harness.run().outcome == "liftoff"


def test_a_stream_live_pulse_changes_nothing(live):
    harness = Harness(-60, rows=YES)
    with_live_check(harness, [(-50, "stream_live", {"status": "live"})])

    assert harness.run().outcome == "liftoff"


def test_the_default_witnesses_give_the_live_check_the_streams_own_check(live):
    from launch_liftoff.engine.params import EngineParams
    from launch_liftoff.engine.spend import SpendMeter
    from launch_liftoff.testing import FakeStream
    from launch_liftoff.types import Deps, LiveCheck
    from tests.helpers import NET

    stream = FakeStream(live_checks=[LiveCheck(live=False, status="upcoming")])
    ctx = runner.WitnessContext(
        stream, Deps([], object(), lambda: NET), EngineParams(), SpendMeter({}, 1), lambda: NET
    )

    pulse = runner.default_witnesses(ctx).factories["stream_live"]().step()

    assert (pulse.kind, pulse.value) == ("stream_lost", {"status": "upcoming"})
    assert stream.live_check_calls == 1


def test_the_mode_table_names_the_live_check_for_prelaunch_and_hold_only():
    from launch_liftoff.engine.modes import DEFAULT_ROWS

    named = {row.name for row in DEFAULT_ROWS if "stream_live" in row.witnesses}
    assert named == {
        "PRE_LAUNCH",
        "HOLD",
    }  # HOLD: the broadcast that ends confirms a scrub (Tasks#1862)


def test_the_replay_command_passes_the_switch():
    import inspect

    from launch_liftoff.management.commands import liftoff_replay

    assert "store_events=False" in inspect.getsource(liftoff_replay)


def test_a_timeout_after_a_not_open_in_flight_launch_scores_missed(live):
    # Tasks#1950: the host calls an In Flight launch not open; the watch runs to the limit.
    base = reader(in_flight_at=30)

    def over(spec, now):
        flown = base(spec, now)
        return replace(flown, open=flown.status != "In Flight")

    harness = Harness(-60, rows=(), spec_over=over)

    result = harness.run()

    assert result.outcome == "timeout"
    assert harness.row().ended_at == sec(90)
    assert [(s.kind, s.label) for s in LiftoffScore.objects.all()] == [("liftoff", "missed")]
