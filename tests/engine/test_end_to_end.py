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
from launch_liftoff.notify import retry_event_notification, retry_notification
from launch_liftoff.testing import FakeFrameSource, FakeStream
from launch_liftoff.timeutil import iso
from launch_liftoff.types import Deps, LaunchSpec, LiveCheck, StreamRef
from tests.helpers import NET

pytestmark = pytest.mark.django_db


@pytest.fixture
def live(liftoff_settings):
    return liftoff_settings


REF = StreamRef(kind="youtube", url="https://example.invalid/live")
LIVE = LiveCheck(live=True, status="live", started_at=NET - timedelta(hours=1))
WITNESS_NAMES = ("look", "look_slow", "clock", "speech", "text", "stream_live")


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


def no_clock(offset):
    """The clock left the screen: a slow yes does not end a hold while a stopped clock shows."""
    return (offset, "no_clock", {})


def called_off(offset):
    return (offset, "read", {"called_off": True})


def scrub_card(offset):
    return (offset, "text", {"scrub_card": True})


def broadcast_ended(offset):
    return (offset, "stream_lost", {"status": "ended"})


def stream_stalled(offset):
    return (offset, "stream_lost", {"status": "stalled"})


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
        self,
        start_s,
        script,
        *,
        stop_after=None,
        spec_over=None,
        sent=None,
        feed_ends_at=None,
        parts=None,
        last_words=(),
    ):
        self.parts = parts
        self.last_words = last_words  # the (kind, value) pulses of the forced last speech read
        self.now = sec(start_s)
        self.feed = None if feed_ends_at is None else EndingFeed(self, sec(feed_ends_at))
        self.script = script  # registry name -> rows
        self.stop_after = stop_after
        self.stop = threading.Event()
        self.sleeps = 0
        self.sent = [] if sent is None else sent
        self.started: list[Scripted] = []  # every witness the runner started, in order
        self.read_requests: list[str] = []  # the reasons of the speech read requests of the loop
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
        ctx.read_trigger.attach(self.read_requests.append)  # stands in for the speech witness

        def last_read(emit, stopped):
            for kind, value in self.last_words:
                emit(Pulse("speech", kind, value, self.now, self.now))
            return bool(self.last_words)

        ctx.read_trigger.attach_last_read(last_read)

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
            parts=self.parts,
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
        "look": [look(-30, True), look(-29, True), look(-28, True)],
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
    script = {"clock": [stopped(-40), moving(-35), stopped(-10)]}  # the count ran for 25 s
    launch = Launch(-60, script, stop_after=60)

    launch.run()

    events = list(LiftoffEvent.objects.order_by("first_seen_at"))
    assert [e.first_seen_at for e in events] == [sec(-40), sec(-10)]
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
        "clock": [stopped(-40), no_clock(-35)],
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
        "clock": [stopped(-40), no_clock(-35)],
        "look_slow": [look(-30, True, slow=True)],
        "look": [look(-25, True), look(-24, True), look(-23, True)],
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


# --- Tasks#1862: a scrub in any mode (the rows of the design table) ----------------------------
# NET is at offset 0; a watch that starts at -60 is in PRE_LAUNCH until -30, then in COUNTDOWN.


def test_scrub_said_once_in_countdown_gives_a_notice_and_then_the_scrub_on_a_second_signal(live):
    # Row 1: words with a listed phrase, in COUNTDOWN (the clock never stopped). Seconds later a
    # scrub card on screen is the second signal.
    script = {"speech": [called_off(-20)], "text": [scrub_card(-12)]}
    launch = Launch(-25, script)

    result = launch.run()

    assert result.outcome == "scrub"
    assert launch.kinds() == ["scrub_pending", "scrub"]
    assert launch.sent[0].signals == ("speech",)
    assert launch.sent[0].event_seen_at == sec(-20)
    assert (launch.sent[1].signals, launch.sent[1].confidence) == (("speech", "text"), "high")


def test_a_scrub_card_more_than_a_minute_after_the_words_makes_the_scrub_final(live):
    script = {"speech": [called_off(-50)], "text": [scrub_card(15), scrub_card(20)]}
    launch = Launch(-60, script, stop_after=200)

    result = launch.run()

    assert result.outcome == "scrub"
    assert launch.kinds() == ["scrub_pending", "scrub"]
    assert (launch.sent[1].signals, launch.sent[1].confidence) == (("speech", "text"), "high")
    assert any("scrub card" in line for line in launch.sent[1].reasons)


def test_scrub_said_once_in_prelaunch_gives_the_notice_and_moves_to_hold(live):
    launch = Launch(-60, {"speech": [called_off(-50)]}, stop_after=20)

    launch.run()

    assert launch.kinds() == ["scrub_pending"]
    assert launch.row().progress["extra"]["engine"]["mode"] == "HOLD"
    assert LiftoffEvent.objects.count() == 1
    assert launch.row().state == "watching"  # the watch goes on


def test_last_weeks_scrub_misread_in_hold_is_one_notice_and_the_watch_goes_on(live):
    # Row 3: the model calls a past scrub "called off" in HOLD. One notice; no scrub, no end.
    script = {"clock": [stopped(-40)], "speech": [called_off(-30)]}
    launch = Launch(-60, script, stop_after=50)

    result = launch.run()

    assert result.stopped and result.outcome is None
    assert launch.kinds() == ["hold", "scrub_pending"]
    assert launch.row().state == "watching"


def test_called_off_then_the_broadcast_ends_gives_the_scrub_with_level_high(live):
    # Row 4: outside HOLD this used to be a NO RESULT; it is a scrub now.
    script = {"speech": [called_off(-50)], "stream_live": [broadcast_ended(-20)]}
    launch = Launch(-60, script)

    result = launch.run()

    assert result.outcome == "scrub"
    assert launch.kinds() == ["scrub_pending", "scrub"]
    assert (launch.sent[1].signals, launch.sent[1].confidence) == (("speech", "stream"), "high")


def test_a_broadcast_that_only_stalls_is_no_second_signal_and_does_not_end_the_hold(live):
    script = {"speech": [called_off(-50)], "stream_live": [stream_stalled(-20)]}
    launch = Launch(-60, script, stop_after=50)

    result = launch.run()

    assert result.stopped and launch.kinds() == ["scrub_pending"]


def test_called_off_then_the_count_resumes_gives_the_notice_then_count_resumed_then_liftoff(live):
    # Row 5: the clock stops, the words come (false alarm), the clock moves: "Count resumed"; the
    # liftoff is still seen.
    script = {
        "clock": [stopped(-40), moving(-30)],
        "speech": [called_off(-35)],
        "look": [look(-20, True), look(-19, True), look(-18, True)],
    }
    launch = Launch(-60, script)

    result = launch.run()

    assert result.outcome == "liftoff"
    assert launch.kinds() == ["hold", "scrub_pending", "count_resumed", "liftoff"]
    assert launch.sent[2].signals == ("clock",)
    markers = launch.row().progress["extra"]["event_notices"]
    assert sorted(markers.values()) == ["count_resumed", "scrub_pending"]


def test_a_stopped_clock_with_a_scrub_open_is_no_second_signal_but_starts_a_read(live):
    # Difference 2: a real hold stops the clock, so the clock cannot confirm a scrub. It asks the
    # speech witness for a read (the request is recorded) and nothing more.
    script = {"speech": [called_off(-50)], "clock": [stopped(-40), (-30, "no_clock", {})]}
    launch = Launch(-60, script, stop_after=45)

    result = launch.run()

    assert result.stopped
    # the scrub notice moved the watch to HOLD already, so the stopped clock gives no hold call
    assert launch.kinds() == ["scrub_pending"]
    assert "clock_stopped" in launch.read_requests
    assert "clock_missing" in launch.read_requests


def test_a_no_result_end_with_a_scrub_open_says_scrub_called_not_confirmed(live):
    script = {"speech": [called_off(-50)]}
    launch = Launch(-60, script)  # the window closes with no result

    result = launch.run()

    assert result.outcome == "window_closed"
    assert launch.kinds() == ["scrub_pending", "no_result"]
    assert launch.sent[1].detail.startswith("Scrub called, not confirmed.")


def test_a_no_result_end_with_no_scrub_open_has_no_such_words(live):
    launch = Launch(-60, {"clock": [stopped(-40)]})

    launch.run()

    assert launch.kinds() == ["hold", "no_result"]
    assert "not confirmed" not in launch.sent[1].detail


def _net_moved_at(offset, delta):
    def spec_over(spec, now):
        if now >= sec(offset):
            return replace(spec, net=spec.net + delta, window_end=spec.window_end + delta)
        return spec

    return spec_over


def test_a_net_move_to_another_day_with_a_scrub_open_is_the_second_signal(live):
    script = {"speech": [called_off(-50)]}
    launch = Launch(-60, script, spec_over=_net_moved_at(-30, timedelta(days=1)))

    result = launch.run()

    assert result.outcome == "scrub"
    assert launch.kinds() == ["scrub_pending", "scrub"]
    assert launch.sent[1].confidence == "high"


def test_a_net_move_to_another_day_with_no_scrub_open_is_net_moved(live):
    launch = Launch(-60, {}, spec_over=_net_moved_at(-30, timedelta(days=1)))

    result = launch.run()

    assert result.outcome == "net_moved"
    assert launch.kinds() == []


@pytest.mark.parametrize("move", [timedelta(minutes=10), timedelta(hours=6)])
def test_a_net_move_on_the_same_day_with_a_scrub_open_is_net_moved_with_a_closing_notice(
    live, move
):
    # Ten minutes: the HOLD tree ends the watch. Six hours: the limit on a long delay does.
    script = {"speech": [called_off(-50)]}
    launch = Launch(-60, script, spec_over=_net_moved_at(-30, move))

    result = launch.run()

    row = launch.row()
    assert result.outcome == "net_moved"
    assert launch.kinds() == ["scrub_pending", "no_result"]
    assert launch.sent[1].detail.startswith("Scrub called, not confirmed.")
    assert "NET moved" in launch.sent[1].detail
    assert (row.state, row.outcome, row.notify_kind) == ("done", "net_moved", "no_result")

    assert retry_notification(row.pk, launch.deps) is True  # a retry sends the same notice
    assert launch.sent[-1].kind == "no_result"
    assert launch.sent[-1].detail == launch.sent[1].detail


def test_a_net_move_with_no_scrub_open_sends_no_closing_notice(live):
    launch = Launch(
        -60, {"clock": [stopped(-40)]}, spec_over=_net_moved_at(-30, timedelta(hours=6))
    )

    result = launch.run()

    assert result.outcome == "net_moved"
    assert launch.kinds() == ["hold"]


def test_while_a_scrub_is_open_the_look_runs_each_second_and_two_yes_looks_call_the_liftoff(live):
    script = {
        "speech": [called_off(-50)],
        "look": [look(-20, True), look(-19, True), look(-18, True)],
        "look_slow": [],
    }
    launch = Launch(-60, script)

    result = launch.run()

    assert result.outcome == "liftoff"
    assert launch.kinds() == ["scrub_pending", "liftoff"]
    names = sorted(w.name for w in launch.started if w.name.startswith("look"))
    # the notice opened HOLD: the slow look runs as before and the look of COUNTDOWN beside it
    assert names == ["look", "look_slow"]


@pytest.mark.parametrize("t", [100, 300, 1200])
def test_a_false_scrub_in_a_real_hold_does_not_lose_the_liftoff(live, t):
    # The clock stops at T-40, one read wrongly says "called off", Launch Library does not move
    # the NET and the rocket goes at T+t. Past the climb span only the slow look can open
    # COUNTDOWN again, so it must go on running while the scrub is open.
    script = {
        "clock": [stopped(-40), no_clock(-35)],
        "speech": [called_off(-30)],
        "look_slow": [look(t, True, slow=True)],
        "look": [look(t + 1, True), look(t + 2, True), look(t + 3, True)],
    }
    launch = Launch(-60, script)

    result = launch.run()

    assert result.outcome == "liftoff"
    assert launch.kinds() == ["hold", "scrub_pending", "count_resumed", "liftoff"]
    assert launch.sent[2].signals == ("look",)


def test_a_slow_look_that_says_no_does_not_break_the_two_yes_looks_of_an_open_scrub(live):
    # Both looks run while the scrub is open: a slow "no" between two fast "yes" is another
    # witness's look, not a look in the row.
    script = {
        "speech": [called_off(-50)],
        "look": [look(-20, True), look(-19, True), look(-18, True)],
        "look_slow": [look(-19.5, False, slow=True)],
    }
    launch = Launch(-60, script, stop_after=60)

    result = launch.run()

    assert result.outcome == "liftoff"
    assert launch.kinds() == ["scrub_pending", "liftoff"]


def test_with_no_scrub_open_hold_runs_only_the_slow_look(live):
    launch = Launch(-60, {"clock": [stopped(-40)]}, stop_after=40)

    launch.run()

    assert [w.name for w in launch.started if w.name.startswith("look")] == ["look_slow"]
    assert "look" not in launch.running_names()


def test_the_loop_asks_for_a_read_on_a_card_a_record_change_and_after_t0_once_for_each_net(live):
    def spec_over(spec, now):
        return replace(spec, status="Hold") if now >= sec(-10) else spec

    script = {"clock": [stopped(-45)], "text": [hold_card(-40), hold_card(-39)]}
    launch = Launch(-60, script, spec_over=spec_over, stop_after=100)

    launch.run()

    requests = launch.read_requests
    assert requests.count("text_card") == 1  # a card that stays up asks once
    assert requests.count("record_changed") == 1  # the status changed once
    assert requests.count("no_liftoff") == 1  # 20 s after T-0, once for this NET


def test_a_new_net_gets_its_own_read_after_t0(live):
    def spec_over(spec, now):
        if now >= sec(30):  # the NET moves 2 minutes later: a new NET
            return replace(spec, net=spec.net + timedelta(minutes=2))
        return spec

    launch = Launch(-60, {}, spec_over=spec_over, stop_after=260)

    launch.run()

    assert launch.read_requests.count("no_liftoff") == 2
    assert launch.read_requests.count("record_changed") == 1


def test_a_restart_keeps_an_open_scrub(live):
    first = Launch(-60, {"clock": [stopped(-40)], "speech": [called_off(-30)]}, stop_after=32)
    first.run()
    assert first.kinds() == ["hold", "scrub_pending"]
    saved = first.row().progress["extra"]["engine"]
    assert saved["mode"] == "HOLD" and saved["scrub_open"]["at"]
    LiftoffDetection.objects.update(lease_until=None)  # the first process died

    # The second process knows nothing but the row: a second sentence now confirms the scrub.
    second = Launch(-26, {"speech": [called_off(-20)]}, sent=first.sent)
    result = second.run()

    assert result.outcome == "scrub"
    assert first.kinds() == ["hold", "scrub_pending", "scrub"]  # no second notice
    assert first.sent[-1].event_seen_at == sec(-30)  # timed at the first words


def test_a_restart_with_no_open_scrub_or_an_old_state_loads_as_before(live):
    first = Launch(-60, {"clock": [stopped(-40)]}, stop_after=25)
    first.run()
    row = first.row()
    assert first.kinds() == ["hold"]
    assert "scrub_open" not in row.progress["extra"]["engine"]  # nothing open: no key
    row.progress["extra"]["engine"]["scrub_open"] = {"at": "not a time"}  # a damaged key
    row.save()
    LiftoffDetection.objects.update(lease_until=None)

    # A damaged key loads as no open scrub: one called-off read is a notice, not a scrub.
    second = Launch(-34, {"speech": [called_off(-20)]}, stop_after=20, sent=first.sent)
    second.run()

    assert first.kinds() == ["hold", "scrub_pending"]


def test_a_hold_and_a_notice_at_one_frame_time_are_two_rows_and_a_repeat_finds_its_own(live):
    # The same frame time for a hold call and a scrub notice: two event rows, so one never takes
    # the other's notice form. The same call again finds its own row (a restart).
    from launch_liftoff.engine.persist import WatchRow
    from launch_liftoff.notify import EVENT_NOTICES_KEY

    row = LiftoffDetection.objects.create(
        launch_key="launch-1", attempt=1, state="watching", started_at=sec(-60)
    )
    at = sec(-20)
    hold = WatchRow._event_row(row, at, None)
    row.progress = {"extra": {EVENT_NOTICES_KEY: {}}}
    notice = WatchRow._event_row(row, at, "scrub_pending")
    row.progress = {"extra": {EVENT_NOTICES_KEY: {str(notice.pk): "scrub_pending"}}}

    assert hold.pk != notice.pk
    assert WatchRow._event_row(row, at, None).pk == hold.pk
    assert WatchRow._event_row(row, at, "scrub_pending").pk == notice.pk
    assert LiftoffEvent.objects.count() == 2


def _parts_where_hold_ignores_the_stream():
    """The real table and trees, but the ``HOLD`` tree never sees a ``stream_lost`` pulse: the
    decider gives no scrub for the end of the broadcast (the runner then ends the watch itself)."""
    from launch_liftoff.engine.eventlog import EngineParts
    from launch_liftoff.engine.modes import DEFAULT_ROWS
    from launch_liftoff.engine.runner import engine_parts
    from launch_liftoff.engine.table import ModeTable, TreeRegistry

    real = engine_parts()
    trees = TreeRegistry()
    for row in DEFAULT_ROWS:
        if row.tree is None:
            continue
        tree = real.trees.get(row.tree)
        if row.tree == "hold":
            inner = tree

            def tree(window, mode, params, inner=inner):
                return inner(
                    tuple(e for e in window if e.pulse.kind != "stream_lost"), mode, params
                )

        trees.register(row.tree, tree)
    return EngineParts(ModeTable(DEFAULT_ROWS, trees), trees, real.params, real.keep_latest)


def test_the_broadcast_ended_with_a_scrub_open_ends_the_watch_as_before_when_no_scrub_comes(live):
    # The fallback of ``_decide``: the decider gave no scrub for the end of the broadcast, so the
    # runner ends the watch with the no-result of a stream that ended, and says that a scrub was
    # called and not confirmed.
    script = {"speech": [called_off(-50)], "stream_live": [broadcast_ended(-20)]}
    launch = Launch(-60, script, parts=_parts_where_hold_ignores_the_stream())

    result = launch.run()

    assert result.outcome == "stream_ended"
    assert launch.kinds() == ["scrub_pending", "no_result"]
    assert launch.sent[1].detail.startswith("Scrub called, not confirmed.")


def test_the_broadcast_ended_with_no_scrub_open_ends_the_watch_in_hold_as_before(live):
    script = {"clock": [stopped(-40)], "stream_live": [broadcast_ended(-20)]}
    launch = Launch(-60, script)

    result = launch.run()

    assert result.outcome == "stream_ended"
    assert launch.kinds() == ["hold", "no_result"]
    assert "not confirmed" not in launch.sent[1].detail


def test_a_stream_that_stalls_in_hold_does_not_end_the_watch(live):
    script = {"clock": [stopped(-40)], "stream_live": [stream_stalled(-20)]}
    launch = Launch(-60, script, stop_after=60)

    result = launch.run()

    assert result.stopped and launch.kinds() == ["hold"]


# --- Tasks#1862: the words that only the forced last read finds --------------------------------

LAST_WORDS = (("read", {"called_off": True}),)


def test_called_off_words_found_by_the_last_read_and_the_broadcast_over_give_the_scrub(live):
    script = {"stream_live": [broadcast_ended(-45)]}
    launch = Launch(-60, script, last_words=LAST_WORDS)

    result = launch.run()

    assert result.outcome == "scrub"
    assert launch.kinds() == ["scrub_pending", "scrub"]
    assert (launch.sent[1].signals, launch.sent[1].confidence) == (("speech", "stream"), "high")


@pytest.mark.parametrize(
    "lost",
    [{"script": {}, "feed_ends_at": -45}, {"script": {"stream_live": [stream_stalled(-45)]}}],
    ids=["feed", "stall"],
)
def test_called_off_words_found_by_the_last_read_of_a_lost_stream_are_said(live, lost):
    # A lost stream is not the broadcast over: the notice, and no scrub.
    launch = Launch(-60, last_words=LAST_WORDS, **lost)

    result = launch.run()

    assert result.outcome == "stream_ended"
    assert launch.kinds() == ["scrub_pending", "no_result"]
    assert launch.sent[1].detail.startswith("Scrub called, not confirmed.")


def test_a_last_read_that_finds_nothing_ends_the_watch_as_before(live):
    launch = Launch(-60, {"stream_live": [broadcast_ended(-45)]})

    result = launch.run()

    assert result.outcome == "stream_ended"
    assert launch.kinds() == ["no_result"]


def test_words_still_queued_when_a_lost_stream_ends_the_watch_are_taken(live):
    # A read finished just before the limit check saw the lost stream: its pulse is queued and no
    # step has taken it. The last read then has nothing left to read.
    script = {"speech": [called_off(-45)]}
    launch = Launch(-60, script, feed_ends_at=-45)

    result = launch.run()

    assert result.outcome == "stream_ended"
    assert launch.kinds() == ["scrub_pending", "no_result"]
    assert launch.sent[1].detail.startswith("Scrub called, not confirmed.")


@pytest.mark.parametrize("reply_at", [-12, 30])
def test_a_count_that_stopped_before_the_words_and_moves_after_them_is_said_to_resume(
    live, reply_at
):
    # The clock stops at T-40, the words are said at T-30, the clock moves at T-20 and the reply
    # arrives after that, also more than 30 s after it.
    restart = {"restarted_at": iso(sec(-20))}
    moves = [(offset, "moving", restart) for offset in range(-20, 40, 2)]
    words = (reply_at, "read", {"called_off": True, "quote_start": iso(sec(-30))})
    launch = Launch(-60, {"clock": [stopped(-40), *moves], "speech": [words]}, stop_after=100)

    launch.run()

    assert launch.kinds() == ["hold", "scrub_pending", "count_resumed"]
    assert launch.sent[2].signals == ("clock",)


def test_a_watch_that_is_told_to_stop_starts_no_last_read(live):
    # The host stops the watch in the step that also sees the lost stream. A child is killed soon
    # after that, so no new model read may start.
    def spec_over(spec, now):
        if now >= sec(-45):
            launch.stop.set()
        return spec

    launch = Launch(-60, last_words=LAST_WORDS, feed_ends_at=-45, script={}, spec_over=spec_over)

    result = launch.run()

    assert result.outcome == "stream_ended"
    assert launch.kinds() == ["no_result"]


# --- Tasks#2070: the speech witness knows when the watch is in HOLD -----------------------------


class Told(Launch):
    """A ``Launch`` that keeps what the read trigger says: at each sleep of the loop, and when
    each witness is made."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trigger = None
        self.hold_at: dict[float, bool] = {}
        self.hold_at_start: list[tuple[str, bool]] = []

    def witnesses(self, ctx):
        self.trigger = ctx.read_trigger
        built = super().witnesses(ctx)

        def told(name, factory):
            def make():
                self.hold_at_start.append((name, ctx.read_trigger.hold))
                return factory()

            return make

        factories = {name: told(name, f) for name, f in built.factories.items()}
        return Witnesses(factories, built.feed)

    def sleep(self, seconds):
        if self.trigger is not None:
            self.hold_at[(self.now - NET).total_seconds()] = self.trigger.hold
        super().sleep(seconds)


def test_the_trigger_says_hold_while_the_watch_is_in_hold(live):
    launch = Told(-60, {"clock": [stopped(-40), moving(-35)]}, stop_after=40)

    launch.run()

    # The clock stops at -40 and moves at -35: each is taken in that same second.
    assert [s for s, hold in launch.hold_at.items() if hold] == [-40, -39, -38, -37, -36]
    assert launch.hold_at[-35] is False


def test_a_restart_in_hold_tells_the_trigger_before_the_witnesses_start(live):
    Told(-60, {"clock": [stopped(-40)]}, stop_after=30).run()
    LiftoffDetection.objects.update(lease_until=None)  # the first process died
    again = Told(-20, {}, stop_after=3)

    again.run()

    assert ("speech", True) in again.hold_at_start
    assert all(hold for _, hold in again.hold_at_start)
