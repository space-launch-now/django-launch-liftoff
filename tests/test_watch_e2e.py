"""End to end: a scripted launch from the pad to liftoff to a notification."""

from datetime import timedelta
from decimal import Decimal

import pytest

from launch_liftoff.models import LiftoffDetection, LiftoffEvent
from launch_liftoff.services import finish_and_notify, watch_launch, watch_step
from tests.scenario import NET, Rig, timeline

pytestmark = pytest.mark.django_db


def test_liftoff_from_pad_to_notification(liftoff_settings):
    # The commentary says "and liftoff" at NET; the picture climbs from NET.
    rig = Rig(timeline(), speech=[(0, "ten, nine, three, two, one and liftoff")])
    result = rig.watch()

    assert result.outcome == "liftoff"
    row = LiftoffDetection.objects.get()
    assert (row.state, row.outcome, row.confidence) == ("done", "liftoff", "high")
    assert row.event_seen_at == NET  # the first climbing frame
    assert row.stream_kind == "youtube"
    assert bytes(row.evidence_sheet)[:2] == b"\xff\xd8"  # the confirming sheet is a JPEG
    assert rig.kinds == ["liftoff"]
    note = rig.sent[0]
    assert note.launch_key == "launch-1"
    assert note.confidence == "high"
    assert note.event_seen_at == NET
    assert 'commentary: "and liftoff"' in note.signals
    assert "strong model confirmed twice" in note.signals
    assert "seen on the stream at 14:00:00 UTC" in note.lag_note
    assert note.sheet == bytes(row.evidence_sheet)
    assert row.notified_at is not None and row.notify_error == ""
    # The two strong looks are made on this step and the next: the watch ends 30 s after NET.
    assert row.ended_at - row.event_seen_at == timedelta(seconds=30)
    assert row.cost_usd > 0


def test_liftoff_without_commentary_or_clock_waits_for_the_picture_to_hold(liftoff_settings):
    # A stream with no speech and no clock: the rocket must stay airborne for a minute.
    rig = Rig(timeline(clock=False))
    result = rig.watch()

    assert result.outcome == "liftoff"
    row = LiftoffDetection.objects.get()
    assert row.confidence == "medium"
    assert row.event_seen_at == NET
    assert rig.kinds == ["liftoff"]
    assert any(s.startswith("picture held for") for s in rig.sent[0].signals)
    assert timedelta(seconds=60) <= row.ended_at - row.event_seen_at <= timedelta(seconds=90)


def test_commentary_that_says_liftoff_with_the_rocket_on_the_pad_gives_nothing(liftoff_settings):
    # A pre-show reel says "and liftoff" while the pad stays quiet: speech never decides alone.
    rig = Rig(timeline(never_lifts=True), speech=[(-40, "in this reel, and liftoff")])
    rig.watch(rig.spec(window_end=NET + timedelta(minutes=2)))
    assert LiftoffDetection.objects.get().outcome != "liftoff"
    assert "liftoff" not in rig.kinds


def test_cost_is_counted_from_prices_into_calls_and_cost_usd(liftoff_settings):
    rig = Rig(timeline())
    rig.watch()
    row = LiftoffDetection.objects.get()
    fast = [c for c in rig.vision.calls if c[0] == "fast"]
    strong = [c for c in rig.vision.calls if c[0] == "strong"]
    assert len(strong) == 2
    assert row.calls == len(fast) + len(strong)
    expected = (
        len(fast) * (Decimal(1000) * Decimal("0.10") + Decimal(100) * Decimal("0.50"))
        + len(strong) * (Decimal(1000) * Decimal("2.00") + Decimal(100) * Decimal("10.00"))
    ) / Decimal(1_000_000)
    assert row.cost_usd == expected.quantize(Decimal("0.000001"))


def test_restart_does_not_send_a_second_liftoff_notification(liftoff_settings):
    rig = Rig(timeline())
    rig.watch()
    row = LiftoffDetection.objects.get()
    assert rig.kinds == ["liftoff"]

    assert finish_and_notify(row, rig.deps) is False  # a repeat call
    assert rig.watch().outcome == "liftoff"  # a second watch_launch
    assert watch_step(rig.spec(), rig.deps, rig.now).done is True  # and a bare step
    assert rig.kinds == ["liftoff"]
    assert LiftoffDetection.objects.count() == 1


def test_a_crash_between_claim_and_send_leaves_the_claim_and_sends_nothing(liftoff_settings):
    rig = Rig(timeline())
    rig.watch()
    row = LiftoffDetection.objects.get()
    # Simulate the crash: the claim exists, the send never happened.
    LiftoffDetection.objects.filter(pk=row.pk).update(notified_at=None, notify_error="")
    rig.sent.clear()

    assert finish_and_notify(row, rig.deps) is False
    assert rig.watch().outcome == "liftoff"
    assert rig.sent == []
    stuck = LiftoffDetection.objects.get()
    assert stuck.notify_claimed_at is not None and stuck.notified_at is None


def test_a_hold_gives_a_hold_detection_and_one_notice_per_episode(liftoff_settings):
    # A hold card shows from T-00:02:00 for good, and the clock stops. Nothing else happens.
    liftoff_settings(GRACE=timedelta(minutes=2))
    look = timeline(hold=(-120, None), never_lifts=True)
    rig = Rig(look, start_s=-150, end_s=1000)
    rig.watch(rig.spec(window_end=NET + timedelta(minutes=10)))

    row = LiftoffDetection.objects.get()
    event = LiftoffEvent.objects.get()
    assert (event.kind, event.clock_value) == ("hold", "T-00:02:00")
    assert event.detection_id == row.pk
    assert event.notified_at is not None
    assert rig.kinds.count("hold") == 1
    hold = next(n for n in rig.sent if n.kind == "hold")
    assert hold.detail == "T-00:02:00"
    # A hold is not a scrub, and the detection row's own notice is not used up by it.
    assert row.outcome == "window_closed"
    assert "scrub" not in rig.kinds
    assert rig.kinds.count("no_result") == 1
    assert event.resolved_at == row.ended_at  # a hold open at the end is closed with the watch


def test_hold_then_liftoff_ends_liftoff_with_one_liftoff_notification(liftoff_settings):
    look = timeline(hold=(-120, -60))  # a 60 s hold, so liftoff comes at NET + 60
    rig = Rig(look, start_s=-150, end_s=300, speech=[(-70, "we are resuming the count")])
    result = rig.watch()

    assert result.outcome == "liftoff"
    row = LiftoffDetection.objects.get()
    assert row.event_seen_at == NET + timedelta(seconds=60)
    event = LiftoffEvent.objects.get()
    assert event.resolved_at is not None  # the speech said the count resumed
    assert event.resolved_at <= row.event_seen_at
    assert rig.kinds == ["hold", "liftoff"]
    assert row.outcome == "liftoff"  # the hold gave no outcome of its own


def test_a_second_hold_is_a_second_event_row(liftoff_settings):
    # Hold 1, the clock runs, then hold 2 at a later value: two rows, two notices.
    def look(t):
        s = int((t - NET).total_seconds())
        shifted = timeline(hold=(-200, -140), never_lifts=True)(t)
        if s >= -100:  # a second stop: the clock reads T-00:01:20 and a hold card shows
            return type(shifted)("pad", "T-00:01:20", False, True)
        return shifted

    rig = Rig(look, start_s=-230, end_s=100, speech=[(-135, "we are resuming the count")])
    rig.watch(rig.spec(window_end=NET + timedelta(minutes=1)))
    events = list(LiftoffEvent.objects.order_by("first_seen_at"))
    assert [e.clock_value for e in events] == ["T-00:03:20", "T-00:01:20"]
    assert events[0].resolved_at is not None
    assert rig.kinds.count("hold") == 2


def test_a_scrub_ends_scrub_and_restart_sends_nothing_more(liftoff_settings):
    # Scrub text from NET + 30 s, then the stream ends: one signal plus "stream ended".
    look = timeline(never_lifts=True, scrub_after=30)
    rig = Rig(look, start_s=-60, end_s=150)
    result = rig.watch()

    assert result.outcome == "scrub"
    row = LiftoffDetection.objects.get()
    assert row.confidence == "medium"
    assert rig.kinds == ["scrub"]
    assert "scrub text on screen" in rig.sent[0].signals
    assert rig.watch().outcome == "scrub"
    watch_launch(lambda: rig.spec(), rig.deps, clock=rig.clock, sleep=rig.sleep)
    assert rig.kinds == ["scrub"]


def test_a_hold_notice_is_sent_once_even_if_the_hold_is_replayed(liftoff_settings):
    from launch_liftoff.services import _notify_event

    liftoff_settings(GRACE=timedelta(minutes=2))
    look = timeline(hold=(-120, None), never_lifts=True)
    rig = Rig(look, start_s=-150, end_s=1000)
    rig.watch()
    event = LiftoffEvent.objects.get()
    before = rig.kinds.count("hold")
    assert _notify_event(event.pk, rig.deps) is False
    assert rig.kinds.count("hold") == before == 1


def test_a_hold_called_in_speech_is_a_hold_and_a_resume_closes_it(liftoff_settings):
    liftoff_settings(GRACE=timedelta(minutes=2))
    look = timeline(never_lifts=True, clock=False)  # no clock and no card: speech is all there is
    speech = [(-100, "hold, hold, hold"), (-40, "we are resuming the count")]
    rig = Rig(look, start_s=-150, end_s=600, speech=speech)
    rig.watch(rig.spec(window_end=NET + timedelta(minutes=2)))

    event = LiftoffEvent.objects.get()
    assert event.kind == "hold"
    assert event.clock_value == ""  # no clock was on screen
    assert event.first_seen_at == NET - timedelta(seconds=100)
    assert event.resolved_at is not None
    assert event.resolved_at < LiftoffDetection.objects.get().ended_at  # the speech closed it
    assert rig.kinds.count("hold") == 1
    assert "scrub" not in rig.kinds


def test_a_clock_that_stops_with_no_word_and_no_card_is_no_hold(liftoff_settings):
    liftoff_settings(GRACE=timedelta(minutes=2))
    look = timeline(hold=(-120, None), never_lifts=True)

    def clock_only(t):  # the same stop, but the screen shows no hold card
        seen = look(t)
        return type(seen)(seen.state, seen.clock, seen.card, False)

    rig = Rig(clock_only, start_s=-150, end_s=600)
    rig.watch(rig.spec(window_end=NET + timedelta(minutes=2)))
    assert LiftoffEvent.objects.count() == 0
    assert "hold" not in rig.kinds


def test_one_scrub_call_in_speech_with_the_window_ending_is_a_medium_scrub(liftoff_settings):
    liftoff_settings(GRACE=timedelta(minutes=2))
    look = timeline(never_lifts=True)
    rig = Rig(look, start_s=-150, end_s=600, speech=[(-60, "we are scrubbing today")])
    rig.watch(rig.spec(window_end=NET + timedelta(minutes=2)))
    # One signal needs support (the stream ended or the window closed): it gets it at the end.
    row = LiftoffDetection.objects.get()
    assert row.outcome == "scrub" and row.confidence == "medium"
    assert 'launch team called off: "we are scrubbing today"' in rig.sent[0].signals


def test_a_retried_hold_of_the_old_engine_sends_the_notice_as_before(liftoff_settings):
    from launch_liftoff.services import retry_event_notification

    liftoff_settings(GRACE=timedelta(minutes=2))
    look = timeline(hold=(-120, None), never_lifts=True)
    rig = Rig(look, start_s=-150, end_s=1000)
    rig.watch()
    event = LiftoffEvent.objects.get()

    assert retry_event_notification(event.pk, rig.deps) is True

    assert rig.kinds.count("hold") == 2
    assert rig.sent[-1].signals == rig.sent[0].signals == ()
    assert "hold_signals" not in (LiftoffDetection.objects.get().progress.get("extra") or {})


def test_a_hold_notice_sent_with_signals_keeps_them_for_a_retry(liftoff_settings):
    from launch_liftoff.notify import _notify_event, retry_event_notification

    liftoff_settings(GRACE=timedelta(minutes=2))
    look = timeline(hold=(-120, None), never_lifts=True)
    rig = Rig(look, start_s=-150, end_s=1000)
    rig.watch()
    event = LiftoffEvent.objects.get()
    LiftoffEvent.objects.filter(pk=event.pk).update(notify_claimed_at=None, notified_at=None)

    assert _notify_event(event.pk, rig.deps, signals=("clock", "text")) is True
    assert retry_event_notification(event.pk, rig.deps) is True

    assert [n.signals for n in rig.sent if n.kind == "hold"][-2:] == [("clock", "text")] * 2
