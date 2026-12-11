from datetime import timedelta

from launch_liftoff.types import Progress, SpeechCall

from .helpers import (
    NET,
    at,
    climb_tiles,
    confirmed,
    held_tiles,
    hold_call,
    liftoff_call,
    obs,
    resume_call,
    spec,
    step,
    strong_look,
    tile,
)

# --- liftoff ------------------------------------------------------------------------------


def test_three_climbing_frames_give_candidate_then_liftoff():
    d1 = step(Progress(), obs(climb_tiles()))
    assert not d1.done
    assert d1.want_strong_look
    assert d1.progress.candidate["first_climb_at"] == at(15).isoformat()
    done = confirmed()
    assert done.done
    assert done.outcome == "liftoff"
    assert done.confidence == "high"
    assert done.event_seen_at == at(15)
    assert done.next_mode == "close"
    assert done.signals == (
        "3 climbing frames",
        'commentary: "and liftoff"',
        "strong model confirmed twice",
    )


def test_the_clock_decides_nothing():
    # No clock, a T- clock inside the climb, and a clock that never reads T+: all the same.
    for clock in (False, True):
        assert confirmed(tiles=climb_tiles(clock=clock)).outcome == "liftoff"
    tiles = climb_tiles()
    tiles[4] = tile(20, "rising", "T-00:00:30")
    assert step(Progress(), obs(tiles)).progress.candidate is not None
    no_plus = [
        tile(5 * i, t.state, "T-00:00:01" if i > 2 else f"T-00:00:{20 - 5 * i:02d}")
        for i, t in enumerate(climb_tiles())
    ]
    assert step(Progress(), obs(no_plus)).progress.candidate is not None


def test_ignition_alone_does_not_count():
    tiles = [
        tile(5 * i, s)
        for i, s in enumerate(["pad", "pad", "ignition", "ignition", "ignition", "ignition"])
    ]
    d = step(Progress(), obs(tiles))
    assert d.progress.candidate is None
    assert not d.done


def test_two_climbing_frames_are_not_enough():
    tiles = climb_tiles()[:5]
    assert step(Progress(), obs(tiles)).progress.candidate is None


def test_climb_without_two_pad_tiles_before_is_not_enough():
    tiles = [tile(0, "none"), tile(5, "ignition")] + [tile(10 + 5 * i, "rising") for i in range(3)]
    assert step(Progress(), obs(tiles)).progress.candidate is None


def _first_climb_start(offset_s):
    """The ``start`` for ``climb_tiles`` that puts the first climbing tile ``offset_s`` from the
    NET (the climb begins at the fourth tile, 15 s after the start)."""
    return offset_s - 15


def _candidate_at(offset_s, sp=None):
    start = _first_climb_start(offset_s)
    return step(Progress(), obs(climb_tiles(start=start), now_s=start + 30), sp)


def test_climb_outside_the_span_is_rejected_and_saves_its_offset():
    d = _candidate_at(2 * 3600)
    assert d.progress.candidate is None
    assert any("+7200 s from NET" in n for n in d.evidence["notes"])
    d = _candidate_at(-900)
    assert d.progress.candidate is None
    assert any("-900 s from NET" in n for n in d.evidence["notes"])


def test_span_edges_are_two_minutes_around_the_net():
    assert _candidate_at(-119).progress.candidate is not None
    assert _candidate_at(-121).progress.candidate is None
    assert _candidate_at(119).progress.candidate is not None
    assert _candidate_at(121).progress.candidate is None


def test_a_long_launch_window_does_not_widen_the_span():
    long_window = spec(window_start=NET - timedelta(hours=2), window_end=NET + timedelta(hours=4))
    assert _candidate_at(-119, long_window).progress.candidate is not None
    assert _candidate_at(-121, long_window).progress.candidate is None
    assert _candidate_at(121, long_window).progress.candidate is None
    assert _candidate_at(30 * 60, long_window).progress.candidate is None


def test_the_span_follows_a_net_that_moves_between_steps():
    # The climb starts 1 hour after the first NET: too late. LL then moves the NET to the climb.
    start = _first_climb_start(3600)
    first = step(Progress(), obs(climb_tiles(start=start), now_s=start + 30))
    assert first.progress.candidate is None
    assert any("+3600 s from NET" in n for n in first.evidence["notes"])
    moved = spec(net=at(3600 + 5))
    second = step(first.progress, obs(now_s=start + 35), moved)
    assert second.progress.candidate is not None
    # And a NET that moves away drops the same climb again.
    away = spec(net=at(7200))
    third = step(Progress(), obs(climb_tiles(start=start), now_s=start + 30), away)
    assert third.progress.candidate is None


def test_strong_second_look_is_required():
    d1 = step(Progress(), obs(climb_tiles()))
    one = step(d1.progress, obs(strong=[strong_look(0)], call=liftoff_call(14), now_s=40))
    assert not one.done
    assert one.want_strong_look
    two = step(one.progress, obs(strong=[strong_look(15, climbing_from=0)], now_s=55))
    assert two.done
    assert two.outcome == "liftoff"
    assert not two.want_strong_look


def test_same_sheet_twice_is_not_a_second_look():
    d1 = step(Progress(), obs(climb_tiles()))
    d2 = step(
        d1.progress, obs(strong=[strong_look(0), strong_look(0)], call=liftoff_call(14), now_s=40)
    )
    assert not d2.done


def test_strong_model_that_does_not_see_a_climb_drops_the_candidate():
    d1 = step(Progress(), obs(climb_tiles()))
    nothing = [tile(5 * i, "pad") for i in range(8)]
    d2 = step(d1.progress, obs(strong=[nothing], now_s=40))
    assert d2.progress.candidate is None
    assert not d2.done
    # The same run is not tried again.
    d3 = step(d2.progress, obs(climb_tiles(), now_s=45))
    assert d3.progress.candidate is None


def test_a_strong_look_that_ends_too_soon_after_the_climb_waits():
    d1 = step(Progress(), obs(climb_tiles()))
    # The sheet ends one tile into the climb: too early to say yes or no.
    early = [tile(5 * i, "pad") for i in range(4)]
    d2 = step(d1.progress, obs(strong=[early], now_s=25))
    assert d2.progress.candidate is not None
    assert d2.progress.candidate["looks"] == []
    assert d2.want_strong_look


def test_strong_looks_that_disagree_do_not_pass():
    d1 = step(Progress(), obs(climb_tiles()))
    first = strong_look(0)
    # The second look calls the same moments (t=15..25) not airborne in its overlap.
    second = [tile(15, "pad"), tile(20, "rising"), tile(25, "rising"), tile(30, "rising")]
    d2 = step(d1.progress, obs(strong=[first, second], call=liftoff_call(14), now_s=45))
    assert not d2.done
    assert d2.progress.candidate is None


def test_candidate_without_a_second_look_expires():
    d1 = step(Progress(), obs(climb_tiles()))
    d2 = step(d1.progress, obs([tile(400, "pad")], now_s=400))
    assert d2.progress.candidate is None


def test_speech_alone_never_gives_a_liftoff():
    tiles = [tile(5 * i, "pad") for i in range(8)]
    d = step(Progress(), obs(tiles, call=liftoff_call(10)))
    assert not d.done
    assert d.progress.candidate is None
    assert len(d.progress.liftoff_calls) == 1


def test_two_looks_without_speech_wait_for_the_picture_to_hold():
    d1 = step(Progress(), obs(climb_tiles()))
    looks = obs(strong=[strong_look(0), strong_look(15, climbing_from=0)], now_s=40)
    d2 = step(d1.progress, looks)
    assert not d2.done  # confirmed twice, but no second witness yet
    assert not d2.want_strong_look
    held = step(d2.progress, obs(held_tiles(start=30, seconds=50), now_s=80))
    assert held.done
    assert held.outcome == "liftoff"
    assert held.confidence == "medium"
    assert held.event_seen_at == at(15)
    assert held.signals[1].startswith("picture held for ")


def test_a_picture_that_does_not_hold_gives_no_liftoff():
    # Five airborne tiles, then pad again: no speech, and the climb does not hold for 60 s.
    tiles = [tile(5 * i, s) for i, s in enumerate(["pad", "pad", "ignition"] + ["rising"] * 5)]
    d1 = step(Progress(), obs(tiles))
    looks = obs(strong=[strong_look(0, n=8), strong_look(20, n=6, climbing_from=0)], now_s=45)
    d2 = step(d1.progress, looks)
    assert not d2.done
    after = step(d2.progress, obs([tile(50 + 5 * i, "pad") for i in range(8)], now_s=90))
    assert not after.done
    assert after.progress.candidate is None  # the picture did not hold
    assert any("did not hold" in n for n in after.evidence["notes"])


def test_a_stalled_candidate_does_not_block_a_later_real_climb():
    tiles = [tile(5 * i, s) for i, s in enumerate(["pad", "pad", "ignition"] + ["rising"] * 3)]
    d1 = step(Progress(), obs(tiles))
    assert d1.progress.candidate is not None
    stalled = step(d1.progress, obs([tile(20 + 5 * i, "pad") for i in range(8)], now_s=60))
    assert stalled.progress.candidate is None
    real = [tile(60 + 5 * i, s) for i, s in enumerate(["pad", "pad", "rising", "rising", "rising"])]
    assert step(stalled.progress, obs(real, now_s=80)).progress.candidate is not None


def test_a_liftoff_call_up_to_two_minutes_before_the_climb_counts():
    p = step(Progress(), obs(call=liftoff_call(-100), now_s=-100)).progress
    d = confirmed(progress=p, call=False)
    assert d.done and d.confidence == "high"
    p = step(Progress(), obs(call=liftoff_call(-130), now_s=-130)).progress
    late = confirmed(progress=p, call=False)
    assert not late.done  # too long before the climb: it is not a witness for it


def test_the_commentary_witness_can_come_after_the_two_looks():
    d1 = step(Progress(), obs(climb_tiles()))
    looks = obs(strong=[strong_look(0), strong_look(15, climbing_from=0)], now_s=40)
    d2 = step(d1.progress, looks)
    assert not d2.done
    d3 = step(d2.progress, obs(call=liftoff_call(20), now_s=70))
    assert d3.done and d3.confidence == "high"


def test_liftoff_beats_a_scrub_card_in_the_same_step():
    tiles = climb_tiles()
    tiles[0] = tile(0, "pad", "T-00:00:15", card=True)
    tiles[1] = tile(20, "pad", "T-00:00:10", card=True)
    d = step(Progress(), obs(tiles))
    assert d.outcome != "scrub"


# --- scrub --------------------------------------------------------------------------------


def test_one_scrub_signal_is_not_enough():
    tiles = [tile(0, "pad", card=True), tile(20, "pad", card=True)]
    d = step(Progress(), obs(tiles))
    assert not d.done
    assert d.progress.scrub_suspected
    assert d.want_transcript_check
    call = SpeechCall(called_off=True, quote="we are scrubbing today", at=at(30))
    only_call = step(Progress(), obs(call=call, now_s=30))
    assert not only_call.done
    assert only_call.progress.scrub_suspected


def test_two_scrub_signals_give_scrub_high():
    tiles = [tile(0, "pad", card=True), tile(20, "pad", card=True)]
    d1 = step(Progress(), obs(tiles))
    call = SpeechCall(called_off=True, quote="stand down for today", at=at(40))
    d2 = step(d1.progress, obs(call=call, now_s=40))
    assert d2.done
    assert d2.outcome == "scrub"
    assert d2.confidence == "high"
    assert len(d2.signals) == 2


def test_scrub_cards_must_be_15_seconds_apart():
    tiles = [tile(0, "pad", card=True), tile(10, "pad", card=True)]
    d = step(Progress(), obs(tiles))
    assert not d.progress.scrub_suspected
    call = SpeechCall(called_off=True, quote="scrub", at=at(20))
    assert not step(d.progress, obs(call=call, now_s=20)).done


def test_one_signal_plus_window_end_is_scrub_medium():
    call = SpeechCall(called_off=True, quote="scrub today", at=at(30))
    sp = spec(window_end=NET + timedelta(minutes=20))
    d1 = step(Progress(), obs(call=call, now_s=30), sp)
    assert not d1.done
    d2 = step(d1.progress, obs([tile(1300, "pad", "T-00:00:30")], now_s=1300), sp)
    assert d2.done
    assert d2.outcome == "scrub"
    assert d2.confidence == "medium"


def test_one_signal_plus_stream_ended_is_scrub_medium():
    call = SpeechCall(called_off=True, quote="scrub today", at=at(30))
    d = step(Progress(), obs(call=call, now_s=30, ended=True))
    assert d.done
    assert d.outcome == "scrub"
    assert d.confidence == "medium"


def test_a_clock_that_is_gone_is_no_support_for_a_scrub():
    p = step(Progress(), obs([tile(-60, "pad", "T-00:01:00")], now_s=-60)).progress
    p = step(p, obs([tile(0, "pad", card=True), tile(20, "pad", card=True)], now_s=20)).progress
    assert p.scrub_suspected
    d = step(p, obs([tile(400, "pad", card=True)], now_s=400))  # no clock for 5 minutes past NET
    assert not d.done
    assert d.progress.scrub_suspected


def test_called_off_false_is_not_a_signal():
    # The parser sets called_off False for hypothetical, past and hold calls.
    call = SpeechCall(called_off=False, quote="")
    tiles = [tile(0, "pad", card=True), tile(20, "pad", card=True)]
    p = step(Progress(), obs(tiles)).progress
    d = step(p, obs(call=call, now_s=30))
    assert not d.done
    assert d.progress.scrub_calls == []


# --- hold and recycle ---------------------------------------------------------------------


def hold_cards(*seconds):
    return [tile(sec, "pad", hold=True) for sec in seconds]


def test_a_hold_called_in_speech_gives_hold_opened_and_not_scrub():
    d = step(Progress(), obs([tile(0, "pad", "T-00:03:12")], call=hold_call(5), now_s=5))
    assert d.hold_opened is not None
    assert d.hold_opened.quote == "hold, hold, hold"
    assert d.hold_opened.clock_text == "T-00:03:12"  # the last clock seen, kept as evidence
    assert d.hold_opened.first_seen_at == at(5)
    assert not d.done
    assert d.outcome != "scrub"
    assert not d.progress.scrub_suspected
    assert d.progress.hold["quote"] == "hold, hold, hold"
    assert d.want_transcript_check  # keep listening for the count to resume
    assert d.next_mode == "close"


def test_a_hold_card_on_screen_is_a_hold_after_two_looks_15_seconds_apart():
    one = step(Progress(), obs(hold_cards(0)))
    assert one.hold_opened is None
    close = step(Progress(), obs(hold_cards(0, 10)))
    assert close.hold_opened is None
    d = step(Progress(), obs(hold_cards(0, 20)))
    assert d.hold_opened is not None
    assert d.hold_opened.first_seen_at == at(0)
    assert d.hold_opened.quote == "hold on screen"
    assert d.hold_opened.clock_text == ""
    assert not d.done
    assert not d.progress.scrub_suspected


def test_a_clock_that_stopped_is_not_a_hold():
    reads = [tile(10 * i, "pad", "T-00:03:12") for i in range(8)]
    d = step(Progress(), obs(reads))
    assert d.hold_opened is None
    assert d.progress.hold is None
    assert not d.done


def test_hold_opens_once_per_episode():
    d1 = step(Progress(), obs(call=hold_call(5), now_s=5))
    d2 = step(d1.progress, obs(call=hold_call(40, "we are in a hold"), now_s=40))
    assert d1.hold_opened is not None
    assert d2.hold_opened is None
    assert d2.progress.hold is not None


def test_hold_resolves_when_the_speech_says_the_count_resumed():
    d1 = step(Progress(), obs(call=hold_call(5), now_s=5))
    d2 = step(d1.progress, obs(call=resume_call(60), now_s=60))
    assert d2.hold_resolved
    assert d2.progress.hold is None
    assert not d2.done
    # A hold stays open while nothing says it is over.
    quiet = step(d1.progress, obs([tile(60, "pad")], now_s=60))
    assert not quiet.hold_resolved
    assert quiet.progress.hold is not None


def test_a_later_hold_is_a_new_episode():
    d1 = step(Progress(), obs(call=hold_call(5), now_s=5))
    d2 = step(d1.progress, obs(call=resume_call(60), now_s=60))
    d3 = step(d2.progress, obs(call=hold_call(120), now_s=120))
    assert d3.hold_opened is not None
    assert d3.hold_opened.first_seen_at == at(120)


def test_a_call_that_holds_and_resumes_opens_nothing():
    both = SpeechCall(
        hold=True, hold_quote="hold", resumed=True, resumed_quote="resuming", at=at(5)
    )
    assert step(Progress(), obs(call=both, now_s=5)).hold_opened is None


def test_a_stale_hold_call_does_not_reopen_a_hold_that_ended():
    d1 = step(Progress(), obs(call=hold_call(5), now_s=5))
    d2 = step(d1.progress, obs(call=resume_call(60), now_s=60))
    # A later read of the same two minutes still holds the old words, spoken at 5 s.
    stale = step(d2.progress, obs(call=hold_call(5), now_s=100))
    assert stale.hold_opened is None
    assert stale.progress.hold is None


def test_hold_then_liftoff_ends_liftoff():
    d1 = step(Progress(), obs(call=hold_call(-80), now_s=-80))
    assert d1.hold_opened is not None
    d2 = step(d1.progress, obs(climb_tiles()))
    assert not d2.hold_resolved
    d3 = step(
        d2.progress,
        obs(strong=[strong_look(0), strong_look(15, climbing_from=0)], call=liftoff_call(14)),
    )
    assert d3.done
    assert d3.outcome == "liftoff"
    assert d3.hold_resolved  # a liftoff closes the hold
    assert d3.progress.hold is None


def test_hold_is_not_a_scrub_signal_even_past_net():
    # A long hold past NET with one scrub card is still only a suspected scrub...
    p = step(Progress(), obs(call=hold_call(-200), now_s=-200)).progress
    d = step(p, obs([tile(400, "pad")], now_s=400))
    assert not d.done
    assert d.outcome is None
    assert not d.progress.scrub_suspected


def test_recycle_is_evidence_only():
    reads = [
        tile(0, "pad", "T-00:03:00"),
        tile(5, "pad", "T-00:02:55"),
        tile(10, "pad", "T-00:10:00"),
    ]
    d = step(Progress(), obs(reads))
    assert d.progress.recycles == 1
    assert d.hold_opened is None
    assert not d.done
    assert d.outcome is None
    assert any("recycle" in n for n in d.evidence["notes"])


def test_small_clock_jitter_is_not_a_recycle():
    reads = [tile(0, "pad", "T-00:03:00"), tile(5, "pad", "T-00:03:03")]
    assert step(Progress(), obs(reads)).progress.recycles == 0


# --- window and mode ----------------------------------------------------------------------


def test_window_closed_after_grace():
    sp = spec()
    end = sp.window_end
    still = step(Progress(), obs([tile(3700, "pad")], now_s=3700), sp)
    assert not still.done
    late = step(Progress(), obs([tile(3700, "pad")], now_s=(end - NET).total_seconds() + 1801), sp)
    assert late.done
    assert late.outcome == "window_closed"
    custom = step(
        Progress(), obs(now_s=(end - NET).total_seconds() + 61), sp, grace=timedelta(seconds=60)
    )
    assert custom.outcome == "window_closed"


def test_mode_choice_far_and_close():
    far = step(Progress(), obs(now_s=-3600, mode="far"))
    assert far.next_mode == "far"
    assert step(Progress(), obs(now_s=-599)).next_mode == "close"
    assert step(Progress(), obs(now_s=599)).next_mode == "close"
    assert step(Progress(), obs(now_s=601)).next_mode == "far"
    # The clock on screen plays no part: a T-8:00 clock far from NET stays in far mode.
    sp = spec(
        net=NET + timedelta(hours=2),
        window_start=NET + timedelta(hours=2),
        window_end=NET + timedelta(hours=3),
    )
    d = step(Progress(), obs([tile(-3600, "pad", "T-00:08:00")], now_s=-3600), sp)
    assert d.next_mode == "far"
    # An open hold or a candidate keeps close mode.
    held = step(Progress(), obs(call=hold_call(-3600), now_s=-3600), sp)
    assert held.next_mode == "close"
    cand = step(Progress(), obs(climb_tiles(start=7200), now_s=7230), sp)
    assert cand.progress.candidate is not None and cand.next_mode == "close"


def test_evaluate_does_not_change_its_input():
    p = Progress()
    before = p.to_dict()
    step(p, obs(climb_tiles()))
    assert p.to_dict() == before
