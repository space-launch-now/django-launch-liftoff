"""The watch runner of the modes engine (build plan U18).

No model call, no network call, no real stream. The witnesses are scripted: a scripted witness
holds its pulses and the test's ``sleep`` hands out the ones that are due on the loop thread, so
a run is the same each time. The decision trees are the real ones, unless a test says otherwise.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal

import pytest
from django.db import DatabaseError

from launch_liftoff.engine import hook, runner
from launch_liftoff.engine.actions import Call
from launch_liftoff.engine.decider import Decider, ModeState
from launch_liftoff.engine.eventlog import EngineParts, read_events, replay_calls
from launch_liftoff.engine.feeds import STALLED, FeedHealth, FrameFeed
from launch_liftoff.engine.modes import DEFAULT_ROWS, ModeError
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.persist import EventStore, stored_events
from launch_liftoff.engine.pulses import Pulse, Sequencer
from launch_liftoff.engine.runner import (
    WitnessContext,
    Witnesses,
    default_witnesses,
    engine_parts,
    outcome_for_end,
    register_modes_engine,
    run_modes_watch,
)
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from launch_liftoff.engine.witness import Witness
from launch_liftoff.models import (
    CallKind,
    LiftoffCall,
    LiftoffDetection,
    LiftoffEvent,
    LiftoffSwitch,
    LiftoffWitnessEvent,
)
from launch_liftoff.services import watch_launch
from launch_liftoff.sources.file import FileFrameSource
from launch_liftoff.testing import FakeFrameSource, FakeStream, stub_frame
from launch_liftoff.types import Deps, LaunchSpec, LiveCheck, StreamRef, VisionReply
from tests.helpers import NET

pytestmark = pytest.mark.django_db

REF = StreamRef(kind="youtube", url="https://example.invalid/live")
LIVE = LiveCheck(live=True, status="live", started_at=NET - timedelta(hours=1))
ENDED = LiveCheck(live=False, status="ended", reason="the scripted stream ended")


def sec(offset: float):
    return NET + timedelta(seconds=offset)


class ScriptedWitness(Witness):
    """Hand-written pulses. ``pump`` runs on the loop thread and emits the rows that are due now
    (frame time after the witness was made, up to ``now``)."""

    name = "look"

    def __init__(self, rows, born, lag_s=0.0, name="look"):
        self.name = name
        self._lag = timedelta(seconds=lag_s)
        self._rows = sorted(rows, key=lambda r: r[0])
        self._born = born
        self._emitted = 0
        self._emit = None
        self.ready = threading.Event()
        self.stop_event: threading.Event | None = None

    def run(self, emit, stop):
        self._emit, self.stop_event = emit, stop
        self.ready.set()
        stop.wait(5.0)

    @property
    def stopped(self) -> bool:
        return self.stop_event is not None and self.stop_event.is_set()

    def pump(self, now):
        if not self.ready.wait(1.0) or self.stopped:
            return
        while self._emitted < len(self._rows):
            offset, kind, value = self._rows[self._emitted]
            frame = sec(offset)
            if frame + self._lag > now:
                return
            self._emitted += 1
            if frame <= self._born:
                continue
            self._emit(Pulse(self.name, kind, value, frame, frame))


def looks(*rows):
    """Rows for the scripted look: ``(offset from NET, yes)`` pairs."""
    return [(offset, "look", {"yes": yes, "confidence": 0.9, "why": ""}) for offset, yes in rows]


class Harness:
    """A simulated clock, a ``FakeStream``, a stub notifier and scripted witnesses."""

    def __init__(
        self,
        start_s,
        *,
        rows=(),
        stop_after=None,
        spec_over=None,
        live_checks=(LIVE,),
        on_sleep=None,
        lag_s=0.0,
        scripted="look",
    ):
        self.scripted = scripted
        self.lag_s = lag_s
        self.now = sec(start_s)
        self.rows = list(rows)
        self.stop_after = stop_after
        self.stop = threading.Event()
        self.sleeps = 0
        self.sent = []
        self.instances: list[ScriptedWitness] = []
        self.meter = None
        self.on_sleep = on_sleep
        self.spec_over = spec_over or (lambda spec, now: spec)
        self.stream = FakeStream(live_checks=list(live_checks))
        self.deps = Deps(
            frame_sources=[FakeFrameSource([self.stream])],
            vision=object(),
            clock=self.clock,
            notifier=self.sent.append,
        )

    def clock(self):
        return self.now

    def spec(self):
        base = LaunchSpec(
            key="launch-1",
            name="Test Launch",
            net=NET,
            window_start=NET,
            window_end=NET + timedelta(hours=1),
            open=True,
            streams=(REF,),
            status="Go for Launch",
        )
        return self.spec_over(base, self.now)

    def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)
        self.sleeps += 1
        for witness in list(self.instances):
            witness.pump(self.now)
        if self.on_sleep is not None:
            self.on_sleep(self)
        if self.stop_after is not None and self.sleeps >= self.stop_after:
            self.stop.set()

    def witnesses(self, ctx: WitnessContext) -> Witnesses:
        self.meter = ctx.meter

        def make():
            witness = ScriptedWitness(self.rows, self.now, self.lag_s, self.scripted)
            self.instances.append(witness)
            return witness

        return Witnesses({self.scripted: make})

    def run(self, **kw):
        return run_modes_watch(
            self.spec,
            self.deps,
            clock=self.clock,
            sleep=self.sleep,
            stop=self.stop,
            witnesses=self.witnesses,
            **kw,
        )

    def row(self):
        return LiftoffDetection.objects.get(launch_key="launch-1")


@pytest.fixture(autouse=True)
def clean_registry():
    hook.unregister_engine("modes")
    yield
    hook.unregister_engine("modes")


@pytest.fixture
def live(liftoff_settings):
    return liftoff_settings


def liftoff_threads():
    return {t for t in threading.enumerate() if t.name.startswith("liftoff-")}


# --- The main path -----------------------------------------------------------------------------


def test_prelaunch_then_countdown_then_two_yes_looks_gives_one_liftoff_notice(live):
    harness = Harness(-60, rows=looks((-5, False), (1, True), (2, True)))
    register_modes_engine(witnesses=harness.witnesses)
    before = liftoff_threads()

    result = watch_launch(
        harness.spec,
        harness.deps,
        clock=harness.clock,
        sleep=harness.sleep,
        stop=harness.stop,
    )

    row = harness.row()
    assert result.outcome == "liftoff"
    assert (row.state, row.outcome, row.notify_kind) == ("done", "liftoff", "liftoff")
    assert [n.kind for n in harness.sent] == ["liftoff"]
    assert row.notified_at is not None
    assert row.progress["extra"]["engine"]["name"] == "modes"
    assert row.progress["extra"]["engine"]["mode"] == "LIFTOFF_CONFIRMED"
    assert liftoff_threads() == before
    assert harness.instances[0].stopped


def test_the_liftoff_time_is_the_frame_time_of_the_second_yes(live):
    harness = Harness(-60, rows=looks((1, True), (2, True)), lag_s=3)  # the loop sees it late

    harness.run()

    row = harness.row()
    assert row.ended_at == sec(5)
    assert row.event_seen_at == sec(2)
    assert harness.sent[0].event_seen_at == sec(2)
    assert row.progress["signals"] == ["look"]
    assert row.evidence[-1]["call"]["kind"] == "liftoff"


def test_the_look_witness_starts_at_net_minus_30_and_not_before(live):
    harness = Harness(-60, rows=(), stop_after=45)

    harness.run()

    assert len(harness.instances) == 1
    assert harness.instances[0]._born == sec(-30)


def test_a_second_run_of_the_same_launch_sends_nothing_more(live):
    first = Harness(-60, rows=looks((1, True), (2, True)))
    first.run()
    second = Harness(-60, rows=looks((1, True), (2, True)))
    second.deps.notifier = first.sent.append  # one notifier for both runs

    result = second.run()

    assert result.outcome == "liftoff"
    assert [n.kind for n in first.sent] == ["liftoff"]
    assert second.instances == []
    assert LiftoffDetection.objects.count() == 1


def test_notify_log_sends_none_and_writes_log_only(live):
    live(NOTIFY="log")
    harness = Harness(-60, rows=looks((1, True), (2, True)))

    result = harness.run()

    row = harness.row()
    assert result.outcome == "liftoff"
    assert harness.sent == []
    assert row.notify_error == "log_only"
    assert row.notify_kind == "liftoff"


def test_notify_off_reads_nothing_and_writes_no_row(live):
    live(NOTIFY="off")
    harness = Harness(-60)

    result = harness.run()

    assert result.outcome is None
    assert LiftoffDetection.objects.count() == 0
    assert harness.instances == []


def test_stop_ends_the_loop_with_the_row_still_watching_and_no_thread_left(live):
    harness = Harness(-60, rows=looks((-5, False)), stop_after=40)
    before = liftoff_threads()

    result = harness.run()

    row = harness.row()
    assert result.stopped is True and result.outcome is None
    assert (row.state, row.outcome) == ("watching", None)
    assert row.progress["extra"]["engine"]["mode"] == "COUNTDOWN"
    assert row.lease_until is not None
    assert harness.sent == []
    assert harness.instances[0].stopped
    assert liftoff_threads() == before


def test_a_stream_that_ends_at_the_search_gives_stream_ended(live):
    harness = Harness(-60, live_checks=[ENDED])

    result = harness.run()

    row = harness.row()
    assert result.outcome == "stream_ended"
    assert (row.state, row.outcome) == ("done", "stream_ended")
    assert [n.kind for n in harness.sent] == ["no_result"]


class EndingFeed:
    ended = False


def test_a_frame_feed_that_ends_during_the_watch_gives_stream_ended(live):
    feed = EndingFeed()

    def end_feed(h):
        feed.ended = h.sleeps >= 5

    harness = Harness(-60, on_sleep=end_feed)
    build = harness.witnesses
    harness.witnesses = lambda ctx: Witnesses(build(ctx).factories, feed)

    result = harness.run()

    assert result.outcome == "stream_ended"
    assert harness.row().outcome == "stream_ended"
    assert [n.kind for n in harness.sent] == ["no_result"]


def test_a_look_feed_that_the_reader_gave_up_ends_the_watch_and_names_the_cause(live):
    feed = FrameFeed()
    cause = "ffmpeg exit 1: IO error: End of file; gave up after 3 tries to open it again"

    def end_feed(h):
        if h.sleeps == 5:
            feed.finish(cause)

    harness = Harness(-60, on_sleep=end_feed)
    build = harness.witnesses
    harness.witnesses = lambda ctx: Witnesses(build(ctx).factories, feed)

    result = harness.run()

    assert result.outcome == "stream_ended"
    row = harness.row()
    assert row.outcome == "stream_ended"
    assert f"the look feed ended: {cause}" in json.dumps(row.progress)  # the notice can say why
    assert [n.kind for n in harness.sent] == ["no_result"]


def test_a_stalled_look_feed_does_not_end_the_watch(live):
    feed = FrameFeed()

    def stall(h):
        if h.sleeps == 3:
            feed.set_health(FeedHealth(STALLED, h.now, "ffmpeg is alive but gives no data"))

    harness = Harness(-60, stop_after=30, on_sleep=stall)
    build = harness.witnesses
    harness.witnesses = lambda ctx: Witnesses(build(ctx).factories, feed)

    result = harness.run()

    assert result.stopped is True and result.outcome is None


def test_a_bound_stream_is_never_searched_again_so_no_probe_stops_the_countdown(live):
    live(LIVE_CHECK_EVERY=5.0)  # the old rule would re-check every 5 s
    first = LiveCheck(live=True, status="live", started_at=NET - timedelta(hours=1), position_s=100)
    second = LiveCheck(
        live=True, status="live", started_at=NET - timedelta(hours=1), position_s=130
    )
    probe_sleeps = []
    harness = Harness(
        -300,
        rows=looks(*[(s, False) for s in range(-30, 1)]) + looks((1, True), (2, True)),
        live_checks=[first, second],
    )
    real_sleep = harness.sleep
    harness.sleep = lambda seconds: (probe_sleeps.append(seconds), real_sleep(seconds))[1]

    result = harness.run()

    assert result.outcome == "liftoff"
    assert harness.stream.live_check_calls == 2  # the one probe pair at the search
    assert probe_sleeps.count(30.0) == 1  # and it came before the bind
    assert harness.row().event_seen_at == sec(2)


def test_a_closed_launch_ends_host_closed_and_a_dropped_spec_too(live):
    harness = Harness(-60)
    harness.spec_over = lambda spec, now: None if now >= sec(-50) else spec

    assert harness.run().outcome == "host_closed"


def test_a_switched_off_launch_does_not_run(live):
    LiftoffSwitch.objects.create(launch_key="launch-1", enabled=False)
    harness = Harness(-60)

    result = harness.run()

    assert result.outcome == "disabled"
    assert harness.instances == []


def test_a_host_look_rate_of_one_each_two_seconds_still_calls_a_liftoff(live):
    params = EngineParams(look_every_s=2.0, max_looks_in_flight=2)
    harness = Harness(-60, rows=looks((-5, False), (1, True), (3, True)))

    result = harness.run(params=params)

    assert result.outcome == "liftoff"
    assert harness.row().event_seen_at == sec(3)


# --- The real trees, scripted pulses ----------------------------------------------------------


def test_real_trees_from_five_minutes_before_to_a_liftoff(live, caplog):
    rows = looks(*[(s, False) for s in range(-300, 1)]) + looks((1, True), (2, True))
    harness = Harness(-300, rows=rows)

    with caplog.at_level(logging.INFO):
        result = harness.run()

    assert result.outcome == "liftoff"
    assert harness.row().event_seen_at == sec(2)
    assert [n.kind for n in harness.sent] == ["liftoff"]
    assert "decision tree failed" not in caplog.text


def test_real_trees_to_three_minutes_after_net_with_no_yes_end_cleanly(live, caplog):
    rows = looks(*[(s, False) for s in range(-30, 180)])
    harness = Harness(-300, rows=rows, stop_after=480)

    with caplog.at_level(logging.INFO):
        result = harness.run()

    row = harness.row()
    assert result.stopped is True
    assert row.state == "watching"
    assert row.progress["extra"]["engine"]["mode"] == "PRE_LAUNCH"  # COUNTDOWN left at NET + 120
    assert harness.sent == []
    assert "decision tree failed" not in caplog.text
    assert "call climb_out_of_span" not in caplog.text  # no yes at all, so no note either


def test_a_hold_status_moves_to_hold_and_a_moved_net_ends_the_watch(live, caplog):
    def spec_over(spec, now):
        from dataclasses import replace

        if now >= sec(-10):
            spec = replace(spec, net=NET + timedelta(minutes=10))
        if now >= sec(-20):
            spec = replace(spec, status="Hold")
        return spec

    harness = Harness(-60, rows=looks((-25, False)), spec_over=spec_over)

    with caplog.at_level(logging.INFO):
        result = harness.run()

    row = harness.row()
    assert result.outcome == "net_moved"
    assert (row.state, row.outcome) == ("done", "net_moved")
    # net_moved sends no notice; the hold itself sent one (unit U20), from the record
    assert [(n.kind, tuple(n.signals)) for n in harness.sent] == [("hold", ("from the record",))]
    assert "call hold" in caplog.text
    assert "mode HOLD" in caplog.text
    assert harness.instances[0].stopped  # the fast look stopped when the hold began
    assert row.progress["extra"]["engine"]["mode"] == "ENDED"


# --- Calls that only get logged -----------------------------------------------------------------


def note_tree(window, mode, params):
    at = window[-1].pulse.frame_at
    return [Call("climb_out_of_span", at, ("look",))]


def parts_with(tree):
    trees = TreeRegistry()
    for row in DEFAULT_ROWS:
        if row.tree is not None:
            trees.register(row.tree, tree)
    return EngineParts(ModeTable(DEFAULT_ROWS, trees), trees, EngineParams())


def test_a_climb_out_of_span_call_is_logged_and_sends_no_notice(live, caplog):
    # Changed in U20: this test also pinned "hold and scrub send no notice"; they now send
    # (see test_end_to_end.py), so only the climb note is left here.
    harness = Harness(-60, stop_after=5)

    with caplog.at_level(logging.INFO):
        result = harness.run(parts=parts_with(note_tree))

    row = harness.row()
    assert result.stopped is True
    assert (row.state, row.outcome) == ("watching", None)
    assert harness.sent == []
    assert row.evidence == []
    assert "call climb_out_of_span" in caplog.text


# --- A tree that breaks its contract -----------------------------------------------------------


def broken_tree(window, mode, params):
    return "not actions"


def test_a_broken_tree_is_logged_once_counted_and_ends_the_watch(live, caplog, monkeypatch):
    monkeypatch.setattr(runner, "TREE_ERRORS_MAX", 7)
    harness = Harness(-60)

    with caplog.at_level(logging.INFO):
        result = harness.run(parts=parts_with(broken_tree))

    row = harness.row()
    assert result.outcome == "vision_failed"
    assert row.outcome == "vision_failed"
    assert "decision tree failed" in row.progress["extra"]["svc"]["detail"]
    messages = [r for r in caplog.records if r.getMessage().startswith("decision tree failed")]
    assert len(messages) == 1  # one line for the one distinct message, not one per event
    assert "TreeError" in messages[0].getMessage()
    assert harness.sleeps < 20  # it did not spin


def test_a_tree_that_recovers_resets_the_count(live, monkeypatch):
    monkeypatch.setattr(runner, "TREE_ERRORS_MAX", 4)
    state = {"n": 0}

    def flaky(window, mode, params):
        state["n"] += 1
        return "bad" if state["n"] % 3 else []

    harness = Harness(-60, stop_after=30)

    result = harness.run(parts=parts_with(flaky))

    assert result.stopped is True  # never four in a row


# --- Limits ------------------------------------------------------------------------------------


def test_the_cost_of_the_look_meter_ends_the_watch_as_budget_and_is_saved(live):
    def spend(h):
        if h.sleeps == 3:
            h.meter.begin()
            h.meter.end(VisionReply("x", 1_000_000, 0, "claude-sonnet-5-5"))  # $2.00 at 2.00/M

    harness = Harness(-60, on_sleep=spend)

    result = harness.run()

    row = harness.row()
    assert result.outcome == "budget"
    assert row.cost_usd == Decimal("2.000000")
    assert [n.kind for n in harness.sent] == ["no_result"]


def test_a_budget_look_error_ends_the_watch_as_budget(live):
    rows = [(-25, "look_error", {"error": "BudgetExceeded", "message": "cap"})]
    harness = Harness(-60, rows=rows)

    assert harness.run().outcome == "budget"


def test_too_many_look_errors_in_a_row_end_vision_failed(live):
    live(VISION_ERRORS_MAX=3)
    rows = [(-25 + i, "look_error", {"error": "VisionError", "message": "x"}) for i in range(3)]
    harness = Harness(-60, rows=rows)

    assert harness.run().outcome == "vision_failed"


def test_a_good_look_resets_the_look_error_count(live):
    live(VISION_ERRORS_MAX=3)
    err = {"error": "VisionError", "message": "x"}
    rows = [
        (-25, "look_error", err),
        (-24, "look_error", err),
        (-23, "look", {"yes": False, "confidence": 0.5, "why": ""}),
        (-22, "look_error", err),
        (-21, "look_error", err),
    ]
    harness = Harness(-60, rows=rows, stop_after=45)

    assert harness.run().stopped is True


def test_max_watch_hours_ends_the_watch_as_timeout(live):
    # MAX_WATCH_H is a whole number of hours in the settings row (0.01 would be stored as 0 and
    # end the watch on its first step). One hour from the start is before the window closes.
    live(MAX_WATCH_H=1)
    start = sec(-60)
    limit = timedelta(hours=1)
    ticks = []
    harness = Harness(-60, on_sleep=lambda h: ticks.append(h.now))

    result = harness.run()

    # The row and the simulated clock share one time base, so only the limit ends this watch.
    assert harness.row().started_at == start
    assert result.outcome == "timeout"
    assert ticks[0] - start < limit  # the watch ran before the limit
    assert len(ticks) > 100  # for many steps, not one
    assert limit < harness.now - start < limit + timedelta(minutes=1)  # and ended just after it


def test_a_watch_inside_max_watch_hours_does_not_time_out(live):
    live(MAX_WATCH_H=1)
    harness = Harness(-60, stop_after=500)

    result = harness.run()

    assert result.outcome is None and result.stopped is True
    assert harness.now - sec(-60) < timedelta(hours=1)


def test_the_window_closing_ends_the_watch_as_window_closed(live):
    def spec_over(spec, now):
        from dataclasses import replace

        return replace(spec, window_end=NET - timedelta(seconds=50))

    live(GRACE=timedelta(seconds=5))
    harness = Harness(-60, spec_over=spec_over)

    assert harness.run().outcome == "window_closed"


def test_the_row_is_saved_every_15_seconds_with_the_engine_state(live):
    harness = Harness(-60, stop_after=20)
    saves = []

    def watch(h):
        row = LiftoffDetection.objects.get(launch_key="launch-1")
        saves.append(row.last_step_at)

    harness.on_sleep = watch
    harness.run()

    distinct = {s for s in saves}
    assert 2 <= len(distinct) <= 4  # one save at the start, one near 15 s, and the stop
    engine = harness.row().progress["extra"]["engine"]
    assert engine["name"] == "modes" and engine["seq"] > 0


def test_a_liftoff_call_beats_a_limit_error_in_the_same_batch(live, tmp_path):
    rows = looks((1, True), (2, True)) + [(2, "look_error", {"error": "BudgetExceeded"})]
    harness = Harness(-60, rows=rows)
    path = tmp_path / "events.jsonl"

    result = harness.run(event_path=path)

    assert result.outcome == "liftoff"
    assert [n.kind for n in harness.sent] == ["liftoff"]
    assert any(e.pulse.kind == "look_error" for e in read_events(path).events)  # still written


# --- The event files --------------------------------------------------------------------------


def run_launch(key, event_dir, *, stop_after=6, start_s=-60):
    harness = Harness(start_s, stop_after=stop_after)
    harness.spec_over = lambda spec, now: replace(spec, key=key)
    harness.run(event_dir=event_dir)
    return harness


def test_two_launches_with_one_event_dir_write_two_readable_files(live, tmp_path):
    run_launch("launch-a", tmp_path)
    run_launch("launch-b", tmp_path)

    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ["launch-a-a1.jsonl", "launch-b-a1.jsonl"]
    for name in files:
        assert read_events(tmp_path / name).events


def test_a_key_with_a_slash_or_dots_stays_inside_the_event_dir(live, tmp_path):
    folder = tmp_path / "events"
    for key in ("../../evil", "a/b\\c", ".."):
        run_launch(key, folder, stop_after=2)

    written = {p.name for p in folder.iterdir()}
    assert written == {".._.._evil-a1.jsonl", "a_b_c-a1.jsonl", "..-a1.jsonl"}
    assert [p for p in tmp_path.iterdir()] == [folder]


def test_a_restart_of_the_same_attempt_appends_to_its_file_with_no_repeated_seq(live, tmp_path):
    run_launch("launch-1", tmp_path, stop_after=8)
    LiftoffDetection.objects.update(lease_until=None)

    run_launch("launch-1", tmp_path, stop_after=8, start_s=-50)

    path = tmp_path / "launch-1-a1.jsonl"
    seqs = [e.seq for e in read_events(path).events]  # a repeated seq raises
    assert seqs == list(range(1, len(seqs) + 1))
    assert LiftoffDetection.objects.count() == 1


def test_the_event_dir_wins_over_the_event_path(live, tmp_path):
    single = tmp_path / "single.jsonl"
    folder = tmp_path / "dir"
    harness = Harness(-60, stop_after=3)

    harness.run(event_dir=folder, event_path=single)

    assert not single.exists()
    assert (folder / "launch-1-a1.jsonl").exists()


# --- A restart ---------------------------------------------------------------------------------


def test_a_restart_enters_the_saved_mode_with_an_empty_window(live, tmp_path):
    path = tmp_path / "events.jsonl"
    first = Harness(-60, stop_after=40)
    first.run(event_path=path)
    saved = first.row().progress["extra"]["engine"]
    assert saved["mode"] == "COUNTDOWN"
    LiftoffDetection.objects.update(lease_until=None)  # the first process died
    row = first.row()
    row.progress["extra"]["engine"]["mode"] = "HOLD"  # make the saved mode tell itself apart
    row.save()

    second = Harness(-20, stop_after=6)
    second.run(event_path=path)

    assert second.instances == []  # HOLD names no look; the time rule did not reopen COUNTDOWN
    assert second.row().progress["extra"]["engine"]["mode"] == "HOLD"
    seqs = [e.seq for e in read_events(path).events]  # a repeated seq would raise
    assert seqs == sorted(set(seqs)) and seqs[0] == 1
    assert max(seqs) > saved["seq"]


def test_a_restart_does_not_reuse_a_seq_from_the_event_file(live, tmp_path):
    path = tmp_path / "events.jsonl"
    first = Harness(-60, stop_after=10)
    first.run(event_path=path)
    LiftoffDetection.objects.update(lease_until=None)
    row = first.row()
    row.progress["extra"]["engine"]["seq"] = 0  # the save lagged behind the file
    row.save()

    Harness(-50, stop_after=5).run(event_path=path)

    seqs = [e.seq for e in read_events(path).events]
    assert seqs == list(range(1, len(seqs) + 1))


def test_the_live_lease_of_another_watch_ends_the_call_at_once(live):
    first = Harness(-60, stop_after=3)
    first.run()
    second = Harness(-55)
    second.deps.state.clear()

    result = second.run()

    assert result.outcome is None and result.steps == 0
    assert second.instances == []


# --- The pieces --------------------------------------------------------------------------------


def test_every_end_watch_reason_maps_to_an_outcome_the_module_has():
    valid = {c.value for c in LiftoffDetection.Outcome}
    for reason in ("net_moved", "stream_ended", "timeout", "host_closed", "window_closed", "x"):
        assert outcome_for_end(reason) in valid
    assert outcome_for_end("net_moved") == "net_moved"


def test_engine_parts_joins_three_trees_and_one_keep_list():
    parts = engine_parts()

    assert set(parts.trees.names()) == {"pre_launch", "countdown", "hold"}
    assert {"record.baseline", "record.net", "stopped"} <= set(parts.keep_latest)
    assert len(parts.keep_latest) == len(set(parts.keep_latest))
    assert parts.decider().mode == "PRE_LAUNCH"


# --- One notice for one hold (Tasks#2155) ------------------------------------------------------


def clock_at(offset, state):
    return Pulse("clock", state, {}, sec(offset), sec(offset))


def speech_at(offset, **flags):
    value = {"hold": False, "resumed": False, "called_off": False, **flags}
    value.update(quote="hand written words", read_at="2026-01-01T00:00:00Z", placed=True)
    return Pulse("speech", "read", value, sec(offset), sec(offset))


def calls_after(*pulses):
    """The kinds of the calls the real trees make for ``pulses``, and the mode at the end."""
    decider = engine_parts().decider()
    sequencer = Sequencer()
    for pulse in pulses:
        decider.feed(sequencer.stamp(pulse))
    return [call.kind for call in decider.calls], decider.mode


@pytest.mark.parametrize(("ran_s", "holds"), [(4, 1), (19.9, 1), (20, 2), (60, 2)])
def test_a_count_that_ran_a_short_time_between_two_holds_gives_no_second_notice(ran_s, holds):
    kinds, mode = calls_after(
        clock_at(0, "stopped"), clock_at(10, "moving"), clock_at(10 + ran_s, "stopped")
    )

    assert kinds == ["hold"] * holds
    assert mode == "HOLD"


def test_many_short_runs_are_still_one_hold_and_a_long_one_ends_it():
    short = [clock_at(0, "stopped")]
    for start in (10, 20, 30):
        short += [clock_at(start, "moving"), clock_at(start + 4, "stopped")]

    assert calls_after(*short)[0] == ["hold"]
    long_run = [clock_at(40, "moving"), clock_at(70, "stopped")]
    assert calls_after(*short, *long_run)[0] == ["hold", "hold"]


def test_a_spoken_resume_and_a_spoken_hold_soon_after_are_one_hold():
    kinds, _ = calls_after(
        speech_at(0, hold=True), speech_at(10, resumed=True), speech_at(15, hold=True)
    )

    assert kinds == ["hold"]


def test_a_hold_soon_after_a_count_resumed_notice_is_told():
    # the watch said that the count is on again, so the next stop needs its own notice
    kinds, _ = calls_after(
        clock_at(0, "stopped"),
        speech_at(10, called_off=True),
        clock_at(30, "moving"),
        clock_at(34, "stopped"),
    )

    assert kinds == ["hold", "scrub_pending", "count_resumed", "hold"]


def slow_yes_at(offset):
    return Pulse("look", "look", {"yes": True, "slow": True}, sec(offset), sec(offset))


@pytest.mark.parametrize(("gap_s", "holds"), [(54, 1), (119, 1), (120, 2), (300, 2)])
def test_a_hold_soon_after_a_slow_look_alone_opened_the_count_is_the_same_hold(gap_s, holds):
    # Tasks#2175: one yes on old footage while the clock stands, then the clock reads stopped
    kinds, mode = calls_after(
        clock_at(0, "stopped"), slow_yes_at(10), clock_at(10 + gap_s, "stopped")
    )

    assert kinds == ["hold"] * holds
    assert mode == "HOLD"


def test_after_a_slow_look_a_moving_clock_does_not_widen_the_same_hold_limit():
    # the clock ran, so the move to COUNTDOWN is the clock's: the 20 s limit counts again
    kinds, _ = calls_after(clock_at(0, "stopped"), clock_at(10, "moving"), clock_at(64, "stopped"))

    assert kinds == ["hold", "hold"]


def test_a_hold_after_a_countdown_that_did_not_come_from_hold_is_told():
    window = (Sequencer().stamp(clock_at(5, "stopped")),)
    calls = (Call("hold", sec(-3600), ("clock",)),)
    mode = ModeState("COUNTDOWN", sec(0), calls, came_from="PRE_LAUNCH")

    actions = engine_parts().trees.get("countdown")(window, mode, EngineParams())

    assert [a.kind for a in actions if isinstance(a, Call)] == ["hold"]


def test_a_short_run_of_the_count_keeps_one_hold_row_and_one_notice(live):
    rows = [(-300, "stopped", {}), (-290, "moving", {}), (-286, "stopped", {})]
    harness = Harness(-310, rows=rows, stop_after=40, scripted="clock")

    harness.run()

    events = LiftoffEvent.objects.filter(kind=LiftoffEvent.Kind.HOLD)
    assert [(e.first_seen_at, e.resolved_at) for e in events] == [(sec(-300), None)]
    assert len(harness.sent) == 1
    assert LiftoffCall.objects.filter(kind=CallKind.HOLD).count() == 1


def test_register_modes_engine_puts_a_runner_under_modes():
    assert hook.get_engine  # imported
    with pytest.raises(Exception, match="not built"):
        hook.get_engine("modes")

    register_modes_engine()

    assert callable(hook.get_engine("modes"))


def test_default_witnesses_builds_the_look_over_a_file_feed():
    now = sec(-5)
    frames = [stub_frame(sec(s)) for s in range(-10, 0)]
    stream = FileFrameSource(frames, lambda: now).open(REF)
    from launch_liftoff.engine.spend import SpendMeter

    ctx = WitnessContext(
        stream, Deps([], object(), lambda: now), EngineParams(), SpendMeter({}, 1), lambda: now
    )

    built = default_witnesses(ctx)

    # The live check, the look, the slow look, the clock, the text witness and the two wires (the
    # ``wires`` extra is in the dev group); no speech (no transcriber).
    assert set(built.factories) == {
        "stream_live",
        "look",
        "look_slow",
        "clock",
        "text",
        "light",
        "motion",
    }
    assert built.feed is not None
    assert built.factories["look"]().name == "look"
    assert built.factories["look_slow"]()._slow is True
    assert built.factories["clock"]().name == "clock"
    assert built.factories["text"]().name == "text"


def _file_feed_context():
    from launch_liftoff.engine.spend import SpendMeter

    now = sec(-5)
    frames = [stub_frame(sec(s)) for s in range(-10, 0)]
    stream = FileFrameSource(frames, lambda: now).open(REF)
    return WitnessContext(
        stream, Deps([], object(), lambda: now), EngineParams(), SpendMeter({}, 1), lambda: now
    )


def test_default_witnesses_adds_the_light_and_motion_wires_over_the_feed():
    built = default_witnesses(_file_feed_context())

    light, motion = built.factories["light"](), built.factories["motion"]()
    assert (light.name, motion.name) == ("light", "motion")


def test_default_witnesses_skips_the_wires_with_one_warning_when_the_extra_is_missing(
    caplog, monkeypatch
):
    monkeypatch.setattr(runner, "wires_installed", lambda: False)

    with caplog.at_level(logging.WARNING):
        built = default_witnesses(_file_feed_context())

    assert {"light", "motion"}.isdisjoint(built.factories)
    assert {"look", "clock", "text"} <= set(built.factories)  # the watch goes on
    assert len([r for r in caplog.records if "wires" in r.getMessage()]) == 1


def test_default_witnesses_gives_no_wires_when_the_stream_has_no_frame_feed():
    from launch_liftoff.engine.spend import SpendMeter

    ctx = WitnessContext(
        FakeStream(),
        Deps([], object(), lambda: NET),
        EngineParams(),
        SpendMeter({}, 1),
        lambda: NET,
    )

    assert {"light", "motion"}.isdisjoint(default_witnesses(ctx).factories)


def test_default_witnesses_adds_speech_when_the_host_has_a_transcriber():
    from launch_liftoff.engine.spend import SpendMeter
    from launch_liftoff.testing import FakeTranscriber

    deps = Deps([], object(), lambda: NET, transcriber=FakeTranscriber())
    ctx = WitnessContext(FakeStream(), deps, EngineParams(), SpendMeter({}, 1), lambda: NET)

    built = default_witnesses(ctx)

    # FakeStream has audio but no frame feed; the live check needs neither.
    assert set(built.factories) == {"stream_live", "speech"}
    assert built.factories["speech"]().name == "speech"


def test_default_witnesses_skips_speech_with_one_warning_when_there_is_no_transcriber(caplog):
    from launch_liftoff.engine.spend import SpendMeter

    ctx = WitnessContext(
        FakeStream(),
        Deps([], object(), lambda: NET),
        EngineParams(),
        SpendMeter({}, 1),
        lambda: NET,
    )

    with caplog.at_level(logging.WARNING):
        built = default_witnesses(ctx)

    assert "speech" not in built.factories
    assert caplog.text.count("no transcriber") == 1


def test_default_witnesses_with_no_frame_feed_gives_none_and_says_so(caplog):
    from launch_liftoff.engine.spend import SpendMeter

    ctx = WitnessContext(
        FakeStream(),
        Deps([], object(), lambda: NET),
        EngineParams(),
        SpendMeter({}, 1),
        lambda: NET,
    )

    with caplog.at_level(logging.WARNING):
        built = default_witnesses(ctx)

    assert set(built.factories) == {"stream_live"} and built.feed is None
    assert "no frame feed" in caplog.text


def test_the_text_witness_charges_the_spend_meter_and_the_cost_reaches_the_row(live):
    from launch_liftoff.testing import RecordedVision

    frames = [stub_frame(sec(s)) for s in range(-70, -60)]
    vision = RecordedVision([("{}", 100_000, 0)])  # one read, $0.01 at the haiku price
    texts = []
    live(GRACE=timedelta(seconds=5))
    harness = Harness(
        -60, spec_over=lambda spec, now: replace(spec, window_end=NET - timedelta(seconds=50))
    )

    def build(ctx):
        stream = FileFrameSource(frames, ctx.clock).open(REF)
        deps = replace(ctx.deps, vision=vision)
        built = default_witnesses(replace(ctx, stream=stream, deps=deps))
        text = built.factories["text"]()
        text.run = lambda emit, stop: stop.wait(5.0)  # the test reads by hand, on the loop thread
        texts.append(text)
        return Witnesses({"text": lambda: text}, built.feed)

    harness.witnesses = build
    harness.on_sleep = lambda h: texts[0].read_once(lambda pulse: None)

    result = harness.run()

    assert result.outcome == "window_closed"  # the watch ended, and the row has the cost
    assert harness.row().cost_usd == Decimal("0.01")


# --- Decider(start_mode=...) -------------------------------------------------------------------


def test_the_decider_starts_in_the_given_mode_with_an_empty_window():
    parts = engine_parts()

    decider = Decider(parts.table, parts.trees, parts.params, start_mode="COUNTDOWN")

    assert decider.mode == "COUNTDOWN"
    assert decider.window == ()


def test_the_decider_refuses_a_final_or_unknown_start_mode():
    parts = engine_parts()
    for bad in ("LIFTOFF_CONFIRMED", "ENDED", "SCRUBBED", "NOWHERE"):
        with pytest.raises(ModeError):
            Decider(parts.table, parts.trees, parts.params, start_mode=bad)


def test_the_decider_keeps_the_table_start_with_no_start_mode():
    parts = engine_parts()

    assert Decider(parts.table, parts.trees, parts.params).mode == "PRE_LAUNCH"


def test_the_settings_numbers_reach_the_params_of_a_watch_through_the_real_runner(live):
    from launch_liftoff.models import LiftoffAdminSettings

    seen = []
    harness = Harness(-60, rows=(), stop_after=3)

    def build(ctx):
        seen.append(ctx.params)
        return harness.witnesses(ctx)

    row = LiftoffAdminSettings.load()
    row.engine, row.countdown_opens_s = "modes", 45.0
    row.save()
    register_modes_engine(witnesses=build)

    watch_launch(
        harness.spec, harness.deps, clock=harness.clock, sleep=harness.sleep, stop=harness.stop
    )

    assert seen
    assert seen[0].countdown_opens_s == 45.0
    assert seen[0].look_frames == EngineParams().look_frames


def test_the_replay_command_default_engine_is_the_real_engine():
    from launch_liftoff.management.commands.liftoff_replay_events import default_engine

    parts = default_engine()

    assert set(parts.trees.names()) == {"pre_launch", "countdown", "hold"}
    assert parts.keep_latest == engine_parts().keep_latest


# --- The stored event log and the stored calls (unit U32) ---------------------------------------
#
# The writer thread has a connection of its own, so these tests use ``transaction=True``: rows made
# inside a test transaction would be invisible to it.

stored = pytest.mark.django_db(transaction=True)


def stored_seqs(detection):
    return list(
        LiftoffWitnessEvent.objects.filter(detection=detection)
        .order_by("seq")
        .values_list("seq", flat=True)
    )


@stored
def test_every_event_of_a_watch_is_stored_with_seq_1_to_n_and_equals_the_file(live, tmp_path):
    path = tmp_path / "events.jsonl"
    harness = Harness(-60, rows=looks((-5, False), (1, True), (2, True)))

    result = harness.run(event_path=path)

    row = harness.row()
    assert result.outcome == "liftoff"
    from_file = read_events(path).events
    assert stored_seqs(row) == list(range(1, len(from_file) + 1))
    assert stored_events(row.pk) == from_file  # the same events, field for field
    assert row.progress["extra"]["engine"]["seq"] == len(from_file)


@stored
def test_a_liftoff_call_writes_one_row_with_the_wires_live_true_and_no_level(live):
    from tests.engine.test_call_level import LIFTOFF, WireHarness

    harness = WireHarness(
        -60,
        rows=LIFTOFF,
        wires={"light": [(-1, False), (1, True)], "motion": [(-1, False), (1, False)]},
    )

    harness.run()

    (call,) = LiftoffCall.objects.all()
    deciding = LiftoffWitnessEvent.objects.get(
        detection=harness.row(), kind="look", frame_at=sec(2)
    )
    assert (call.detection, call.decider, call.kind) == (harness.row(), "modes", "liftoff")
    assert call.called_at == sec(2)
    assert call.decided_at >= call.called_at
    assert call.decided_seq == deciding.seq
    assert (call.wire_light, call.wire_motion) == (True, False)
    assert (call.live, call.level, call.from_record, call.event) == (True, "", False, None)
    assert call.signals == ["look"]
    # the progress list stays, with the same pair
    (entry,) = harness.row().progress["extra"]["engine"]["calls"]
    assert entry["wires"] == {"light": True, "motion": False}


@stored
def test_a_liftoff_with_no_wire_witness_stores_null_wires(live):
    harness = Harness(-60, rows=looks((1, True), (2, True)))

    harness.run()

    (call,) = LiftoffCall.objects.all()
    assert (call.wire_light, call.wire_motion) == (None, None)


@stored
def test_a_replay_from_the_stored_rows_gives_the_calls_of_the_live_run(live):
    rows = looks(*[(s, False) for s in range(-30, 1)]) + looks((1, True), (2, True))
    harness = Harness(-60, rows=rows)

    harness.run()

    row = harness.row()
    replayed = [
        call
        for _, call in replay_calls(stored_events(row.pk), engine_parts().decider())
        if call.kind in CallKind.values
    ]
    stored_calls = list(LiftoffCall.objects.filter(detection=row))
    assert [(c.kind, c.at) for c in replayed] == [(c.kind, c.called_at) for c in stored_calls]
    assert [c.kind for c in replayed] == ["liftoff"]
    assert [c.signals for c in stored_calls] == [list(c.signals) for c in replayed]


@stored
def test_a_hold_call_row_points_at_its_event_and_says_it_came_from_the_record(live):
    def spec_over(spec, now):
        return replace(spec, status="Hold") if now >= sec(-20) else spec

    harness = Harness(-60, stop_after=60, spec_over=spec_over)

    harness.run()

    (call,) = LiftoffCall.objects.all()
    event = LiftoffEvent.objects.get(detection=harness.row(), kind="hold")
    assert call.kind == "hold" and call.event == event
    assert call.from_record is True and call.live is True and call.level == ""
    assert call.called_at == event.first_seen_at
    assert call.decided_seq >= 1


@stored
def test_a_scrub_call_row_keeps_its_level_and_a_hold_before_it_has_its_own_row(live):
    from tests.engine.test_end_to_end import Launch, called_off, stopped

    # Tasks#1862: the scrub comes on the second sentence; the scrub_pending call is a note and
    # writes no row.
    launch = Launch(-60, {"clock": [stopped(-40)], "speech": [called_off(-30), called_off(-20)]})

    launch.run()

    calls = list(LiftoffCall.objects.order_by("called_at"))
    assert [c.kind for c in calls] == ["hold", "scrub"]
    assert calls[0].event is not None and calls[0].level == ""
    assert (calls[1].level, calls[1].event, calls[1].live) == ("medium", None, True)
    assert calls[1].wire_light is None and calls[1].wire_motion is None


@stored
def test_a_note_that_is_no_call_writes_no_row(live):
    harness = Harness(-60, stop_after=5)

    harness.run(parts=parts_with(note_tree))

    assert LiftoffCall.objects.count() == 0


@stored
def test_the_same_call_written_twice_gives_one_row_and_a_shadow_decider_writes_live_false(live):
    from launch_liftoff.engine.persist import WatchRow

    harness = Harness(-60, stop_after=2)
    watching = {}
    real_checkpoint = WatchRow.checkpoint

    def spy(self, *args, **kw):
        watching["row"] = self
        return real_checkpoint(self, *args, **kw)

    WatchRow.checkpoint = spy
    try:
        harness.run()
    finally:
        WatchRow.checkpoint = real_checkpoint
    row = watching["row"]
    call = Call("liftoff", sec(2), ("look",))
    wires = {"light": None, "motion": None}
    kw = {"decided_seq": 7, "decided_at": sec(3), "wires": wires}

    first = row.record_call(call, decider="modes", live=True, **kw)
    again = row.record_call(call, decider="modes", live=True, **kw)
    shadow = row.record_call(call, decider="shadow", live=False, **kw)

    assert first.pk == again.pk and shadow.pk != first.pk
    assert shadow.live is False
    assert LiftoffCall.objects.count() == 2
    assert harness.sent == []  # a call row sends no notice


@stored
def test_a_database_fault_of_the_event_writer_never_stops_the_watch(live, monkeypatch, caplog):
    def broken(self, batch):
        raise DatabaseError("the database is gone")

    monkeypatch.setattr(EventStore, "__call__", broken)
    harness = Harness(-60, rows=looks((1, True), (2, True)))

    with caplog.at_level(logging.ERROR):
        result = harness.run()

    assert result.outcome == "liftoff"
    assert [n.kind for n in harness.sent] == ["liftoff"]
    assert LiftoffWitnessEvent.objects.count() == 0
    assert LiftoffCall.objects.count() == 1  # the loop thread writes its rows as before
    assert "stored event log write failed" in caplog.text


@stored
def test_a_blocked_event_writer_does_not_delay_the_loop_or_the_notice(live, monkeypatch):
    release = threading.Event()
    entered = threading.Event()
    notice_seen_blocked = []

    def blocked(self, batch):
        entered.set()
        release.wait(5.0)

    monkeypatch.setattr(EventStore, "__call__", blocked)
    monkeypatch.setattr(runner, "STORE_CLOSE_S", 0.05)
    harness = Harness(-60, rows=looks((1, True), (2, True)))

    def notifier(notice):
        notice_seen_blocked.append(not release.is_set())
        harness.sent.append(notice)

    harness.deps = replace(harness.deps, notifier=notifier)

    try:
        result = harness.run()
    finally:
        release.set()

    assert result.outcome == "liftoff"
    assert entered.is_set()
    assert notice_seen_blocked == [True]  # the notice went out while the writer was still blocked
    assert LiftoffCall.objects.count() == 1


@stored
def test_a_restart_numbers_after_the_stored_rows_when_there_is_no_file(live):
    first = Harness(-60, stop_after=8)
    first.run()
    row = first.row()
    first_last = row.progress["extra"]["engine"]["seq"]
    assert stored_seqs(row) == list(range(1, first_last + 1))
    row.progress["extra"]["engine"]["seq"] = 0  # the save lagged behind the table
    row.lease_until = None  # the first process died
    row.save()

    second = Harness(-50, stop_after=6)
    second.run()

    last = second.row().progress["extra"]["engine"]["seq"]
    assert last > first_last
    assert stored_seqs(second.row()) == list(range(1, last + 1))  # no gap, no repeat lost


@stored
def test_no_writer_thread_is_left_after_a_watch(live):
    before = liftoff_threads()

    Harness(-60, rows=looks((1, True), (2, True))).run()

    assert liftoff_threads() == before


@stored
def test_store_events_false_starts_no_writer_and_writes_no_row(live, monkeypatch):
    from launch_liftoff.engine.persist import WatchRow

    def refuse(self):
        raise AssertionError("no stored writer is wanted")

    monkeypatch.setattr(WatchRow, "event_writer", refuse)
    harness = Harness(-60, rows=looks((1, True), (2, True)))

    result = harness.run(store_events=False)

    assert result.outcome == "liftoff"
    assert [n.kind for n in harness.sent] == ["liftoff"]
    assert LiftoffWitnessEvent.objects.count() == 0 and LiftoffCall.objects.count() == 0


def test_make_runner_passes_store_events_on(monkeypatch):
    seen = {}
    monkeypatch.setattr(runner, "run_modes_watch", lambda *a, **kw: seen.update(kw))

    runner.make_runner(store_events=False)(lambda: None, None, clock=None, sleep=None, stop=None)

    assert seen["store_events"] is False
