from datetime import timedelta

from launch_liftoff.types import Progress, ScrubCall

from .helpers import NET, at, climb_tiles, confirmed, obs, spec, step, strong_look, tile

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


def test_ignition_alone_does_not_count():
    tiles = [
        tile(5 * i, s, f"T-00:00:{20 - 5 * i:02d}")
        for i, s in enumerate(["pad", "pad", "ignition", "ignition", "ignition", "ignition"])
    ]
    d = step(Progress(), obs(tiles))
    assert d.progress.candidate is None
    assert not d.done


def test_two_climbing_frames_are_not_enough():
    tiles = climb_tiles()[:5]
    assert step(Progress(), obs(tiles)).progress.candidate is None


def test_climb_without_two_pad_tiles_before_is_not_enough():
    tiles = [tile(0, "none"), tile(5, "ignition", "T-00:00:02")] + [
        tile(10 + 5 * i, "rising", f"T+00:00:0{i + 1}") for i in range(3)
    ]
    assert step(Progress(), obs(tiles)).progress.candidate is None


def test_t_minus_clock_in_the_climb_vetoes():
    tiles = climb_tiles()
    tiles[4] = tile(20, "rising", "T-00:00:30")
    d = step(Progress(), obs(tiles))
    assert d.progress.candidate is None
    assert any("vetoes" in n for n in d.evidence["notes"])


def test_clock_mode_needs_a_t_plus_tile_near_the_climb():
    tiles = [
        tile(0, "pad", "T-00:00:20"),
        tile(5, "pad", "T-00:00:15"),
        tile(10, "ignition"),
        tile(15, "rising"),
        tile(20, "rising"),
        tile(25, "flying"),
    ]
    d = step(Progress(), obs(tiles))
    assert d.progress.candidate is None
    assert any("no T+" in n for n in d.evidence["notes"])


def test_climb_outside_the_time_window_is_rejected():
    late = 2 * 3600
    tiles = [t for t in climb_tiles(start=late)]
    d = step(Progress(), obs(tiles, now_s=late + 30))
    assert d.progress.candidate is None
    assert any("outside window" in n for n in d.evidence["notes"])
    early = climb_tiles(start=-900)
    assert step(Progress(), obs(early, now_s=-870)).progress.candidate is None


def test_window_edges_are_accepted():
    # Ten minutes before window_start is the earliest allowed first climbing frame.
    start = -600 - 15
    d = step(Progress(), obs(climb_tiles(start=start), now_s=start + 30))
    assert d.progress.candidate is not None


def test_strong_second_look_is_required():
    d1 = step(Progress(), obs(climb_tiles()))
    one = step(d1.progress, obs(strong=[strong_look(0)], now_s=40))
    assert not one.done
    assert one.want_strong_look
    two = step(one.progress, obs(strong=[strong_look(15, climbing_from=0)], now_s=55))
    assert two.done
    assert two.outcome == "liftoff"


def test_same_sheet_twice_is_not_a_second_look():
    d1 = step(Progress(), obs(climb_tiles()))
    d2 = step(d1.progress, obs(strong=[strong_look(0), strong_look(0)], now_s=40))
    assert not d2.done


def test_strong_model_that_does_not_see_a_climb_drops_the_candidate():
    d1 = step(Progress(), obs(climb_tiles()))
    nothing = [tile(5 * i, "pad") for i in range(6)]
    d2 = step(d1.progress, obs(strong=[nothing], now_s=40))
    assert d2.progress.candidate is None
    assert not d2.done
    # The same run is not tried again.
    d3 = step(d2.progress, obs(climb_tiles(), now_s=45))
    assert d3.progress.candidate is None


def test_strong_looks_that_disagree_do_not_pass():
    d1 = step(Progress(), obs(climb_tiles()))
    first = strong_look(0)
    # The second look calls the same moments (t=15..25) not airborne in its overlap.
    second = [tile(15, "pad"), tile(20, "rising"), tile(25, "rising"), tile(30, "rising")]
    d2 = step(d1.progress, obs(strong=[first, second], now_s=45))
    assert not d2.done
    assert d2.progress.candidate is None


def test_candidate_without_a_second_look_expires():
    d1 = step(Progress(), obs(climb_tiles()))
    d2 = step(d1.progress, obs([tile(400, "pad")], now_s=400))
    assert d2.progress.candidate is None


def test_no_clock_mode_needs_five_and_gives_medium():
    states = ["pad", "pad", "ignition", "rising", "rising", "flying", "flying", "flying"]
    tiles = [tile(5 * i, s) for i, s in enumerate(states)]
    d = step(Progress(), obs(tiles[:6]))
    assert d.progress.candidate is None  # three climbing tiles are not enough without a clock
    d = step(Progress(), obs(tiles))
    assert d.progress.candidate is not None
    assert d.progress.candidate["need"] == 5
    look1 = [tile(5 * i, "rising" if i >= 3 else "pad") for i in range(8)]
    look2 = [tile(20 + 5 * i, "flying") for i in range(6)]
    final = step(d.progress, obs(strong=[look1, look2], now_s=60))
    assert final.done
    assert final.outcome == "liftoff"
    assert final.confidence == "medium"
    assert "no clock on screen" in final.signals


def test_no_clock_mode_has_a_stricter_window():
    # 7 minutes before window_start: fine with a clock (10 min), too early with no clock (5 min).
    start = -7 * 60
    states = ["pad", "pad", "ignition", "rising", "rising", "flying", "flying", "flying"]
    tiles = [tile(start + 5 * i, s) for i, s in enumerate(states)]
    d = step(Progress(), obs(tiles, now_s=start + 40))
    assert d.progress.candidate is None
    with_clock = [
        tile(
            t.taken_at.timestamp() - NET.timestamp(),
            t.state,
            "T-00:00:30" if t.state in ("pad", "ignition") else "T+00:00:02",
        )
        for t in tiles
    ]
    assert step(Progress(), obs(with_clock, now_s=start + 40)).progress.candidate is not None


def test_a_clock_seen_in_the_last_ten_minutes_keeps_clock_mode():
    p = step(Progress(), obs([tile(-120, "pad", "T-00:02:00")], now_s=-120)).progress
    states = ["pad", "pad", "ignition", "rising", "rising", "flying", "flying", "flying"]
    tiles = [tile(5 * i, s) for i, s in enumerate(states)]
    d = step(p, obs(tiles, now_s=40))
    assert d.progress.candidate is None  # clock mode, no T+ on screen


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
    call = ScrubCall(called_off=True, quote="we are scrubbing today", at=at(30))
    only_call = step(Progress(), obs(call=call, now_s=30))
    assert not only_call.done
    assert only_call.progress.scrub_suspected


def test_two_scrub_signals_give_scrub_high():
    tiles = [tile(0, "pad", card=True), tile(20, "pad", card=True)]
    d1 = step(Progress(), obs(tiles))
    call = ScrubCall(called_off=True, quote="stand down for today", at=at(40))
    d2 = step(d1.progress, obs(call=call, now_s=40))
    assert d2.done
    assert d2.outcome == "scrub"
    assert d2.confidence == "high"
    assert len(d2.signals) == 2


def test_scrub_cards_must_be_15_seconds_apart():
    tiles = [tile(0, "pad", card=True), tile(10, "pad", card=True)]
    d = step(Progress(), obs(tiles))
    assert not d.progress.scrub_suspected
    call = ScrubCall(called_off=True, quote="scrub", at=at(20))
    assert not step(d.progress, obs(call=call, now_s=20)).done


def test_one_signal_plus_window_end_is_scrub_medium():
    call = ScrubCall(called_off=True, quote="scrub today", at=at(30))
    sp = spec(window_end=NET + timedelta(minutes=20))
    d1 = step(Progress(), obs(call=call, now_s=30), sp)
    assert not d1.done
    d2 = step(d1.progress, obs([tile(1300, "pad", "T-00:00:30")], now_s=1300), sp)
    assert d2.done
    assert d2.outcome == "scrub"
    assert d2.confidence == "medium"


def test_one_signal_plus_stream_ended_is_scrub_medium():
    call = ScrubCall(called_off=True, quote="scrub today", at=at(30))
    d = step(Progress(), obs(call=call, now_s=30, ended=True))
    assert d.done
    assert d.outcome == "scrub"
    assert d.confidence == "medium"


def test_one_signal_plus_clock_gone_past_net_is_scrub_medium():
    p = step(Progress(), obs([tile(-60, "pad", "T-00:01:00")], now_s=-60)).progress
    p = step(p, obs([tile(0, "pad", card=True), tile(20, "pad", card=True)], now_s=20)).progress
    assert p.scrub_suspected
    d = step(p, obs([tile(400, "pad", card=True)], now_s=400))
    assert d.done
    assert d.outcome == "scrub"
    assert "clock gone for 5 minutes past NET" in d.signals


def test_called_off_false_is_not_a_signal():
    # The parser sets called_off False for hypothetical, past and hold calls.
    call = ScrubCall(called_off=False, quote="")
    tiles = [tile(0, "pad", card=True), tile(20, "pad", card=True)]
    p = step(Progress(), obs(tiles)).progress
    d = step(p, obs(call=call, now_s=30))
    assert not d.done
    assert d.progress.scrub_calls == []


# --- hold and recycle ---------------------------------------------------------------------


def hold_reads(values, start=0, step_s=10):
    return [tile(start + step_s * i, "pad", v) for i, v in enumerate(values)]


def test_hold_gives_hold_opened_and_not_scrub():
    reads = hold_reads(["T-00:03:12"] * 3)
    d = step(Progress(), obs(reads))
    assert d.hold_opened is not None
    assert d.hold_opened.clock_text == "T-00:03:12"
    assert d.hold_opened.first_seen_at == at(0)
    assert not d.done
    assert d.outcome != "scrub"
    assert not d.progress.scrub_suspected
    assert d.progress.hold["clock_text"] == "T-00:03:12"


def test_hold_needs_20_seconds_and_three_reads():
    assert step(Progress(), obs(hold_reads(["T-00:03:12"] * 3, step_s=5))).hold_opened is None
    assert step(Progress(), obs(hold_reads(["T-00:03:12"] * 2, step_s=30))).hold_opened is None
    five = step(Progress(), obs(hold_reads(["T-00:03:12"] * 5, step_s=5)))
    assert five.hold_opened is not None  # 20 s span over five reads


def test_hold_opens_once_per_episode():
    d1 = step(Progress(), obs(hold_reads(["T-00:03:12"] * 3)))
    d2 = step(d1.progress, obs(hold_reads(["T-00:03:12"] * 2, start=30)))
    assert d1.hold_opened is not None
    assert d2.hold_opened is None
    assert d2.progress.hold is not None


def test_hold_resolves_when_the_clock_moves():
    d1 = step(Progress(), obs(hold_reads(["T-00:03:12"] * 3)))
    d2 = step(d1.progress, obs([tile(40, "pad", "T-00:03:11")]))
    assert d2.hold_resolved
    assert d2.progress.hold is None
    assert not d2.done


def test_a_later_hold_is_a_new_episode():
    d1 = step(Progress(), obs(hold_reads(["T-00:03:12"] * 3)))
    d2 = step(d1.progress, obs([tile(40, "pad", "T-00:03:11")]))
    d3 = step(d2.progress, obs(hold_reads(["T-00:01:00"] * 3, start=60)))
    assert d3.hold_opened is not None
    assert d3.hold_opened.clock_text == "T-00:01:00"


def test_hold_then_liftoff_ends_liftoff():
    d1 = step(Progress(), obs(hold_reads(["T-00:00:30"] * 3, start=-80)))
    assert d1.hold_opened is not None
    d2 = step(d1.progress, obs(climb_tiles()))
    assert d2.hold_resolved  # the clock moved again
    d3 = step(d2.progress, obs(strong=[strong_look(0), strong_look(15, climbing_from=0)], now_s=40))
    assert d3.done
    assert d3.outcome == "liftoff"
    assert d3.progress.hold is None


def test_hold_is_not_a_scrub_signal_even_past_net():
    # A long hold past NET with one scrub card is still only a suspected scrub...
    p = step(Progress(), obs(hold_reads(["T-00:00:30"] * 3, start=-200))).progress
    d = step(p, obs([tile(400, "pad", "T-00:00:30")], now_s=400))
    assert not d.done
    assert d.outcome is None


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
    # The clock inside T-10:00 forces close mode even when NET is later than planned.
    sp = spec(net=NET + timedelta(hours=2), window_start=NET + timedelta(hours=2))
    d = step(Progress(), obs([tile(-3600, "pad", "T-00:08:00")], now_s=-3600), sp)
    assert d.next_mode == "close"
    d = step(Progress(), obs([tile(-3600, "pad", "T-00:30:00")], now_s=-3600), sp)
    assert d.next_mode == "far"


def test_evaluate_does_not_change_its_input():
    p = Progress()
    before = p.to_dict()
    step(p, obs(climb_tiles()))
    assert p.to_dict() == before
