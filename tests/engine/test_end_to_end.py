"""Hold and scrub notices through the real runner (build plan U20), and the slow look in HOLD.

Three scripted launches run through ``run_modes_watch`` with the real mode table and the real
trees. The witnesses are scripted by name: each one hands out the pulses that are due on the
loop thread (the test's ``sleep``), so a run is the same each time. The notifier is a stub list.
No model call, no network call, no recorded frame.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from datetime import timedelta

import pytest

from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.engine.runner import WitnessContext, Witnesses, run_modes_watch
from launch_liftoff.engine.witness import Witness
from launch_liftoff.models import LiftoffDetection, LiftoffEvent
from launch_liftoff.notify import retry_event_notification
from launch_liftoff.testing import FakeFrameSource, FakeStream
from launch_liftoff.types import Deps, LaunchSpec, LiveCheck, StreamRef
from tests.helpers import NET

pytestmark = pytest.mark.django_db


@pytest.fixture
def live(liftoff_settings):
    return liftoff_settings


REF = StreamRef(kind="youtube", url="https://example.invalid/live")
LIVE = LiveCheck(live=True, status="live", started_at=NET - timedelta(hours=1))
WITNESS_NAMES = ("look", "look_slow", "clock", "speech", "text")


def sec(offset: float):
    return NET + timedelta(seconds=offset)


class Scripted(Witness):
    """Hand-written pulses of one witness. ``pump`` runs on the loop thread and emits the rows
    that are due now and newer than the moment the witness was started."""

    def __init__(self, name, pulse_witness, rows, born):
        self.name = name
        self._pulse_witness = pulse_witness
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
            if frame > now:
                return
            self._emitted += 1
            if frame > self._born:
                self._emit(Pulse(self._pulse_witness, kind, value, frame, frame))


def look(offset, yes, slow=False):
    value = {"yes": yes, "confidence": 0.9, "why": ""}
    if slow:
        value["slow"] = True
    return (offset, "look", value)


def stopped(offset):
    return (offset, "stopped", {})


def moving(offset):
    return (offset, "moving", {})


def called_off(offset):
    return (offset, "read", {"called_off": True})


def scrub_card(offset):
    return (offset, "text", {"scrub_card": True})


def hold_card(offset):
    return (offset, "text", {"hold_card": True, "scrub_card": False, "strings": []})


class EndingFeed:
    """A frame feed that reports its end once the simulated time passes ``ends_at``."""

    def __init__(self, launch, ends_at):
        self._launch = launch
        self._ends_at = ends_at

    @property
    def ended(self):
        return self._launch.now >= self._ends_at


class Launch:
    """A simulated clock, a ``FakeStream``, a stub notifier and the scripted witnesses."""

    def __init__(
        self, start_s, script, *, stop_after=None, spec_over=None, sent=None, feed_ends_at=None
    ):
        self.now = sec(start_s)
        self.feed = None if feed_ends_at is None else EndingFeed(self, sec(feed_ends_at))
        self.script = script  # registry name -> rows
        self.stop_after = stop_after
        self.stop = threading.Event()
        self.sleeps = 0
        self.sent = [] if sent is None else sent
        self.started: list[Scripted] = []  # every witness the runner started, in order
        self.spec_over = spec_over or (lambda spec, now: spec)
        self.deps = Deps(
            frame_sources=[FakeFrameSource([FakeStream(live_checks=[LIVE])])],
            vision=object(),
            clock=lambda: self.now,
            notifier=self.sent.append,
        )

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
        for witness in list(self.started):
            witness.pump(self.now)
        if self.stop_after is not None and self.sleeps >= self.stop_after:
            self.stop.set()

    def witnesses(self, ctx: WitnessContext) -> Witnesses:
        def maker(name):
            pulse_witness = "look" if name == "look_slow" else name

            def make():
                witness = Scripted(name, pulse_witness, self.script.get(name, ()), self.now)
                self.started.append(witness)
                return witness

            return make

        return Witnesses({name: maker(name) for name in WITNESS_NAMES}, self.feed)

    def run(self):
        return run_modes_watch(
            self.spec,
            self.deps,
            clock=lambda: self.now,
            sleep=self.sleep,
            stop=self.stop,
            witnesses=self.witnesses,
        )

    def kinds(self):
        return [n.kind for n in self.sent]

    def row(self):
        return LiftoffDetection.objects.get(launch_key="launch-1")

    def running_names(self):
        return [w.name for w in self.started if not w.stopped]


def hold_then_resume_then_liftoff():
    return {
        "clock": [stopped(-40), moving(-35)],
        "look": [look(-30, True), look(-29, True)],
    }


# --- The three scripted launches ---------------------------------------------------------------


def test_a_plain_liftoff_gives_one_liftoff_notice(live):
    launch = Launch(-60, {"look": [look(1, True), look(2, True)]})

    result = launch.run()

    assert result.outcome == "liftoff"
    assert launch.kinds() == ["liftoff"]
    assert launch.row().notify_kind == "liftoff"


def test_a_hold_then_the_clock_moves_then_liftoff_gives_hold_then_liftoff(live):
    launch = Launch(-60, hold_then_resume_then_liftoff())

    result = launch.run()

    assert result.outcome == "liftoff"
    assert launch.kinds() == ["hold", "liftoff"]
    event = LiftoffEvent.objects.get()
    assert (event.kind, event.first_seen_at) == ("hold", sec(-40))
    assert event.resolved_at is not None  # the watch left HOLD when the clock moved
    assert event.notified_at is not None
    assert launch.sent[0].signals == ("clock",)
    assert launch.sent[0].event_seen_at == sec(-40)


def test_a_hold_then_one_called_off_read_gives_hold_then_scrub_pending_and_no_scrub(live):
    # Tasks#1862: one read is a notice, never the scrub; with no second signal the watch ends
    # with no result, and the notice says that a scrub was called and not confirmed.
    launch = Launch(-60, {"clock": [stopped(-40)], "speech": [called_off(-20)]})

    result = launch.run()

    row = launch.row()
    assert result.outcome == "window_closed"
    assert launch.kinds() == ["hold", "scrub_pending", "no_result"]
    assert (row.state, row.outcome, row.notify_kind) == ("done", "window_closed", "no_result")
    assert launch.sent[1].signals == ("speech",)
    assert launch.sent[1].event_seen_at == sec(-20)
    assert launch.sent[2].detail.startswith("Scrub called, not confirmed.")


def test_a_hold_then_two_called_off_sentences_gives_hold_pending_scrub(live):
    launch = Launch(-60, {"clock": [stopped(-40)], "speech": [called_off(-30), called_off(-20)]})

    result = launch.run()

    row = launch.row()
    assert result.outcome == "scrub"
    assert launch.kinds() == ["hold", "scrub_pending", "scrub"]
    scrub = launch.sent[2]
    assert (scrub.signals, scrub.confidence) == (("speech",), "medium")
    assert scrub.event_seen_at == sec(-30)  # the first words
    assert (row.state, row.outcome, row.notify_kind) == ("done", "scrub", "scrub")
    assert all(e.resolved_at is not None for e in LiftoffEvent.objects.all())
    assert row.evidence[-1]["call"]["kind"] == "scrub"


def test_a_second_run_after_a_scrub_sends_nothing_more(live):
    script = {"clock": [stopped(-40)], "speech": [called_off(-30), called_off(-20)]}
    first = Launch(-60, script)
    first.run()

    second = Launch(-60, script, sent=first.sent)
    result = second.run()

    assert result.outcome == "scrub"
    assert first.kinds() == ["hold", "scrub_pending", "scrub"]
    assert second.started == []


def test_a_scrub_card_in_the_same_minute_makes_the_scrub_final_with_level_high(live):
    script = {"clock": [stopped(-40)], "speech": [called_off(-20)], "text": [scrub_card(-21)]}
    launch = Launch(-60, script)

    launch.run()

    assert launch.kinds() == ["hold", "scrub_pending", "scrub"]
    scrub = launch.sent[2]
    assert (scrub.signals, scrub.confidence) == (("speech", "text"), "high")


def test_a_same_day_delay_card_then_the_stream_ends_gives_hold_then_no_result_never_a_scrub(live):
    # The card says a new time on the same day: a hold card, and (a wrong model answer) a scrub
    # card too. No speech says the attempt is called off. The stream then ends with no liftoff.
    script = {"clock": [stopped(-40)], "text": [hold_card(-40), scrub_card(-30)]}
    launch = Launch(-60, script, feed_ends_at=-10)

    result = launch.run()

    assert result.outcome == "stream_ended"
    assert launch.kinds() == ["hold", "no_result"]
    assert "scrub" not in launch.kinds()
    row = launch.row()
    assert (row.state, row.outcome, row.notify_kind) == ("done", "stream_ended", "no_result")


# --- Hold details ------------------------------------------------------------------------------


def test_a_hold_set_by_the_record_says_from_the_record(live):
    def spec_over(spec, now):
        return replace(spec, status="Hold") if now >= sec(-20) else spec

    launch = Launch(-60, {}, stop_after=60, spec_over=spec_over)

    launch.run()

    assert launch.kinds() == ["hold"]
    assert tuple(launch.sent[0].signals) == ("from the record",)
    assert LiftoffEvent.objects.get().notified_at is not None


def test_a_second_hold_in_one_watch_is_a_second_event_row(live):
    script = {"clock": [stopped(-40), moving(-35), stopped(-20)]}
    launch = Launch(-60, script, stop_after=50)

    launch.run()

    events = list(LiftoffEvent.objects.order_by("first_seen_at"))
    assert [e.first_seen_at for e in events] == [sec(-40), sec(-20)]
    assert launch.kinds() == ["hold", "hold"]
    assert events[0].resolved_at is not None and events[1].resolved_at is None


def test_retry_event_notification_sends_the_hold_notice_again(live):
    launch = Launch(-60, hold_then_resume_then_liftoff())
    launch.run()
    event = LiftoffEvent.objects.get()

    sent_again = retry_event_notification(event.pk, launch.deps)

    assert sent_again is True
    assert launch.kinds() == ["hold", "liftoff", "hold"]


def test_a_restart_after_a_hold_notice_sends_no_second_hold_notice(live):
    first = Launch(-60, {"clock": [stopped(-40)]}, stop_after=25)
    first.run()
    assert first.kinds() == ["hold"]
    LiftoffDetection.objects.update(lease_until=None)  # the first process died
    assert first.row().progress["extra"]["engine"]["mode"] == "HOLD"

    second = Launch(-34, {"clock": [stopped(-40)]}, stop_after=10, sent=first.sent)
    second.run()

    assert first.kinds() == ["hold"]
    assert LiftoffEvent.objects.count() == 1


def test_notify_log_sends_nothing_and_writes_log_only(live):
    live(NOTIFY="log")
    launch = Launch(-60, hold_then_resume_then_liftoff())

    result = launch.run()

    assert result.outcome == "liftoff"
    assert launch.sent == []
    assert LiftoffEvent.objects.get().notify_error == "log_only"
    assert launch.row().notify_error == "log_only"


# --- A hold is resolved however the watch ends ------------------------------------------------


def test_a_hold_is_resolved_when_the_net_moves_and_the_watch_ends(live):
    def spec_over(spec, now):
        if now >= sec(-30):
            spec = replace(spec, net=NET + timedelta(minutes=10))
        return replace(spec, status="Hold") if now >= sec(-40) else spec

    launch = Launch(-60, {}, spec_over=spec_over)

    result = launch.run()

    assert result.outcome == "net_moved"
    assert launch.kinds() == ["hold"]
    assert LiftoffEvent.objects.get().resolved_at is not None


def test_a_hold_is_resolved_when_a_scrub_ends_the_watch_and_no_end_record_says_called(live):
    launch = Launch(-60, {"clock": [stopped(-40)], "speech": [called_off(-30), called_off(-20)]})

    launch.run()

    assert [e.resolved_at is not None for e in LiftoffEvent.objects.order_by("pk")] == [True, True]
    assert "end" not in launch.row().progress["extra"]["engine"]  # a scrub is not a liftoff


def test_a_hold_is_resolved_when_a_success_status_ends_the_watch(live):
    def spec_over(spec, now):
        if now >= sec(-20):
            return replace(spec, status="Launch Successful")
        return replace(spec, status="Hold") if now >= sec(-40) else spec

    launch = Launch(-60, {}, spec_over=spec_over)

    result = launch.run()

    assert result.outcome == "host_closed"
    assert launch.kinds() == ["hold"]
    assert LiftoffEvent.objects.get().resolved_at is not None


# --- The slow look of HOLD ---------------------------------------------------------------------


def test_in_hold_only_the_slow_look_runs_and_each_mode_change_swaps_the_looks(live):
    script = {
        "clock": [stopped(-40)],
        "look_slow": [look(-30, True, slow=True)],  # a slow yes: back to COUNTDOWN
        "look": [],
    }
    launch = Launch(-60, script, stop_after=50)
    seen = {}

    def record_mode(now_s, label):
        original = launch.sleep

        def sleep(seconds):
            original(seconds)
            if launch.now == sec(now_s):
                seen[label] = sorted(launch.running_names())

        launch.sleep = sleep

    record_mode(-39, "hold")
    record_mode(-20, "countdown_again")
    launch.run()

    assert [w.name for w in launch.started if w.name.startswith("look")] == ["look_slow", "look"]
    assert [n for n in seen["hold"] if n.startswith("look")] == ["look_slow"]
    assert [n for n in seen["countdown_again"] if n.startswith("look")] == ["look"]


def test_a_hold_then_a_slow_yes_then_two_fast_yes_looks_gives_hold_then_liftoff(live):
    script = {
        "clock": [stopped(-40)],
        "look_slow": [look(-30, True, slow=True)],
        "look": [look(-25, True), look(-24, True)],
    }
    launch = Launch(-60, script)

    result = launch.run()

    assert result.outcome == "liftoff"
    assert launch.kinds() == ["hold", "liftoff"]


def test_a_retried_hold_from_the_clock_keeps_its_signal_names(live):
    launch = Launch(-60, hold_then_resume_then_liftoff())
    launch.run()
    event = LiftoffEvent.objects.get()

    assert retry_event_notification(event.pk, launch.deps) is True

    assert launch.sent[0].signals == ("clock",)
    assert launch.sent[-1].kind == "hold"
    assert launch.sent[-1].signals == ("clock",)


def test_a_retried_hold_from_the_record_says_from_the_record(live):
    def spec_over(spec, now):
        return replace(spec, status="Hold") if now >= sec(-20) else spec

    launch = Launch(-60, {}, stop_after=60, spec_over=spec_over)
    launch.run()
    event = LiftoffEvent.objects.get()

    assert retry_event_notification(event.pk, launch.deps) is True

    assert [n.signals for n in launch.sent] == [("from the record",), ("from the record",)]


def test_a_retried_hold_still_has_its_signals_after_the_watch_ended(live):
    script = {"clock": [stopped(-40)], "speech": [called_off(-30), called_off(-20)]}
    launch = Launch(-60, script)
    launch.run()
    assert launch.row().state == "done"
    event = LiftoffEvent.objects.order_by(
        "pk"
    ).first()  # the hold row; the next is the scrub notice

    retry_event_notification(event.pk, launch.deps)

    assert launch.kinds() == ["hold", "scrub_pending", "scrub", "hold"]
    assert launch.sent[-1].signals == ("clock",)
