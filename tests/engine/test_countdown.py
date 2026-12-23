"""The COUNTDOWN decision tree (build unit U15), run through a real decider and the real table."""

import ast
import inspect
from datetime import timedelta
from itertools import permutations
from pathlib import Path

import pytest

from launch_liftoff.engine.actions import Call, EnterMode
from launch_liftoff.engine.decider import Decider, ModeState
from launch_liftoff.engine.modes import (
    COUNTDOWN,
    DEFAULT_ROWS,
    LIFTOFF_CONFIRMED,
    PRE_LAUNCH,
    ModeError,
)
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Pulse, Sequencer
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from launch_liftoff.engine.trees import countdown, prelaunch
from launch_liftoff.engine.trees.countdown import (
    CALL_LIFTOFF,
    CALL_OUT_OF_SPAN,
    KEEP_LATEST_KINDS,
    TREE_NAME,
    countdown_tree,
    register,
)
from tests.engine.builders import look, pulse
from tests.helpers import NET, at

OPEN = ("test", "open")  # a stand-in for the heard countdown (unit U21) that opens COUNTDOWN


def baseline(sec=-300, net=NET) -> Pulse:
    return pulse(
        "record", "record.baseline", {"status": "Go", "net": net.isoformat(), "open": True}, at(sec)
    )


def net_move(sec, delta_s, old=NET) -> Pulse:
    new = old + timedelta(seconds=delta_s)
    value = {"old": old.isoformat(), "new": new.isoformat(), "delta_s": float(delta_s)}
    return pulse("record", "record.net", value, at(sec))


def tick(sec) -> Pulse:
    return pulse("tick", "tick", {"second": int(sec)}, at(sec))


def open_countdown(sec) -> Pulse:
    return pulse(*OPEN, {}, at(sec))


def speech_lifted_off(sec) -> Pulse:
    return pulse("speech", "read", {"lifted_off": True, "quote": "and liftoff"}, at(sec))


def pre_launch_stub(window, mode, params):
    """Opens COUNTDOWN when the newest event is the heard countdown; nothing else."""
    if window and (window[-1].pulse.witness, window[-1].pulse.kind) == OPEN:
        return [EnterMode(COUNTDOWN)]
    return []


def make_decider(start=COUNTDOWN, params=None, pre_launch=pre_launch_stub) -> Decider:
    trees = TreeRegistry()
    register(trees)
    trees.register("pre_launch", pre_launch)
    trees.register("hold", lambda window, mode, params: [])
    table = ModeTable(DEFAULT_ROWS, trees, start=start)
    return Decider(table, trees, params or EngineParams(), keep_latest=KEEP_LATEST_KINDS)


def feed_all(decider, pulses, first_seq=1):
    """Feed the pulses in the given order; return every action returned."""
    sequencer = Sequencer()
    for _ in range(first_seq - 1):
        sequencer.next()
    out = []
    for p in pulses:
        out.extend(decider.feed(sequencer.stamp(p)))
    return out


def liftoff_calls(decider):
    return [c for c in decider.calls if c.kind == CALL_LIFTOFF]


def notes(decider):
    return [c for c in decider.calls if c.kind == CALL_OUT_OF_SPAN]


# --- the liftoff rule (P4, P6) ------------------------------------------------------------


def test_yes_yes_gives_one_call_at_the_second_frame_time():
    decider = make_decider()
    out = feed_all(decider, [baseline(), look(10, True), look(11, True)])
    assert [type(a) for a in out] == [Call, EnterMode]
    call, move = out
    assert call.kind == CALL_LIFTOFF
    assert call.at == at(11)
    assert call.signals == ("look",)
    assert call.from_record is False
    assert move == EnterMode(LIFTOFF_CONFIRMED)
    assert decider.mode == LIFTOFF_CONFIRMED
    assert decider.calls == (call,)


def test_the_call_has_no_level():
    decider = make_decider()
    feed_all(decider, [baseline(), look(10, True), look(11, True)])
    (call,) = decider.calls
    assert "level" not in call.detail
    assert "confidence" not in call.detail


def test_a_single_yes_never_decides():
    decider = make_decider()
    out = feed_all(decider, [baseline(), look(10, True), tick(11), tick(12)])
    assert out == []
    assert decider.mode == COUNTDOWN
    assert decider.calls == ()


def test_yes_no_yes_gives_none():
    decider = make_decider()
    feed_all(decider, [baseline(), look(10, True), look(11, False), look(12, True)])
    assert decider.calls == ()
    assert decider.mode == COUNTDOWN


def test_an_unreadable_look_between_two_yes_breaks_the_pair():
    decider = make_decider()
    feed_all(decider, [baseline(), look(10, True), look(11, None), look(12, True)])
    assert decider.calls == ()


def test_a_run_of_no_then_two_yes_gives_a_call():
    decider = make_decider()
    feed_all(decider, [baseline(), look(8, False), look(9, False), look(10, True), look(11, True)])
    (call,) = decider.calls
    assert call.at == at(11)


def test_a_swapped_arrival_gives_the_same_call():
    expected = None
    for order in permutations([look(10, True), look(11, True)]):
        decider = make_decider()
        feed_all(decider, [baseline(), *order])
        assert decider.mode == LIFTOFF_CONFIRMED
        (call,) = decider.calls
        expected = expected or call
        assert call == expected
    assert expected.at == at(11)


def test_a_swapped_arrival_with_a_no_between_gives_none_in_every_order():
    for order in permutations([look(10, True), look(11, False), look(12, True)]):
        decider = make_decider()
        feed_all(decider, [baseline(), *order])
        assert decider.calls == ()


def test_the_gap_limit_is_one_and_a_half_look_steps():
    inside = make_decider()
    feed_all(inside, [baseline(), look(10, True), look(11.5, True)])
    assert [c.at for c in inside.calls] == [at(11.5)]
    outside = make_decider()
    feed_all(outside, [baseline(), look(10, True), look(11.6, True)])
    assert outside.calls == ()


def test_the_gap_limit_follows_the_look_step_in_the_params():
    decider = make_decider(params=EngineParams(look_every_s=2.0))
    feed_all(decider, [baseline(), look(10, True), look(12.9, True)])
    assert [c.at for c in decider.calls] == [at(12.9)]


def test_two_looks_at_the_same_frame_time_are_not_a_pair():
    decider = make_decider()
    feed_all(decider, [baseline(), look(10, True), look(10, True)])
    assert decider.calls == ()


def test_the_call_comes_once_when_more_yes_follow_in_other_orders():
    decider = make_decider()
    feed_all(decider, [baseline(), look(10, True), look(11, True), look(12, True), tick(13)])
    assert len(liftoff_calls(decider)) == 1


def test_a_late_event_cannot_bring_a_second_call():
    # The first pair is 11 s; a late yes at 9 s then gives the pair (9, 10): another time. The
    # mode change in the same return stops the decider, so no second call comes.
    decider = make_decider()
    feed_all(decider, [baseline(), look(10, True), look(11, True), look(9, True)])
    assert [c.at for c in decider.calls] == [at(11)]


def test_look_error_pulses_are_not_looks():
    decider = make_decider()
    err = pulse("look", "look_error", {"error": "VisionError", "message": "x"}, at(10.5))
    feed_all(decider, [baseline(), look(10, True), err, look(11, True)])
    assert [c.at for c in decider.calls] == [at(11)]


# --- the span (D28) -------------------------------------------------------------------------


def test_two_yes_before_the_span_give_no_call_and_one_note():
    decider = make_decider()
    out = feed_all(decider, [baseline(-400), look(-200, True), look(-199, True)])
    assert decider.mode == COUNTDOWN
    assert liftoff_calls(decider) == []
    (note,) = notes(decider)
    assert [a for a in out if isinstance(a, EnterMode)] == []
    assert note.at == at(-199)
    assert note.detail["seconds_from_net"] == -199.0
    assert note.signals == ("look",)


def test_the_note_comes_once_when_more_events_follow():
    decider = make_decider()
    feed_all(
        decider,
        [
            baseline(-400),
            look(-200, True),
            look(-199, True),
            tick(-198),
            tick(-197),
            look(-196, False),
        ],
    )
    assert len(notes(decider)) == 1


def test_one_yes_sixty_seconds_before_the_net_gives_none():
    decider = make_decider()
    feed_all(decider, [baseline(), look(-60, True), tick(-59), look(-59, False)])
    assert decider.calls == ()
    assert decider.mode == COUNTDOWN


def test_three_yes_sixty_seconds_before_the_net_are_inside_the_span():
    # Before the NET, two yes looks need a wire (Tasks#2176); with none, the third yes calls.
    decider = make_decider()
    feed_all(decider, [baseline(), look(-60, True), look(-59, True), look(-58, True)])
    assert [c.at for c in liftoff_calls(decider)] == [at(-58)]


@pytest.mark.parametrize(
    ("second_yes", "is_call"),
    [(-121.0, False), (-120.5, False), (-120.0, True), (0.0, True), (119.0, True), (120.0, True)],
)
def test_the_span_edges_are_inclusive(second_yes, is_call):
    decider = make_decider()
    # Tasks#2176: before the NET, two yes looks need a wire that is on.
    wire_on = pulse("light", "light", {"on": True}, at(second_yes - 2))
    feed_all(decider, [baseline(-400), wire_on, look(second_yes - 1, True), look(second_yes, True)])
    assert bool(liftoff_calls(decider)) is is_call
    assert bool(notes(decider)) is (not is_call)


def test_a_pair_after_the_span_gives_a_note_and_then_the_two_minute_exit():
    decider = make_decider()
    feed_all(decider, [baseline(), look(131, True), look(132, True)])
    assert decider.mode == COUNTDOWN  # no tick yet: the tree has no clock of its own
    assert liftoff_calls(decider) == []
    assert [n.at for n in notes(decider)] == [at(132)]
    out = feed_all(decider, [tick(133)], first_seq=4)
    assert out == [EnterMode(PRE_LAUNCH)]


def test_the_span_follows_a_moved_net():
    # The NET moves +20 s; the span then ends at 140 s, so a pair at 139/140 counts.
    decider = make_decider()
    feed_all(decider, [baseline(), net_move(0, 20), look(139, True), look(140, True)])
    assert [c.at for c in liftoff_calls(decider)] == [at(140)]


def test_the_span_moved_net_is_the_latest_record_pulse_in_frame_order():
    # The late arrival of an older record pulse does not change the latest NET.
    decider = make_decider()
    feed_all(
        decider,
        [baseline(-300), net_move(-100, 20), net_move(-110, -20), look(139, True), look(140, True)],
    )
    assert [c.at for c in liftoff_calls(decider)] == [at(140)]


def test_without_a_record_pulse_no_pair_is_judged():
    decider = make_decider()
    out = feed_all(decider, [look(10, True), look(11, True)])
    assert out == []
    assert decider.mode == COUNTDOWN


# --- exits to PRE_LAUNCH (P15, D17, P16, P17) -----------------------------------------------


# "Now" in the next tests is NET (a tick at 0), so the size of the move and the distance of the
# new NET from now are the same number: +45 s gives PRE_LAUNCH, +20 s keeps COUNTDOWN.


def test_a_net_move_of_plus_45_seconds_gives_pre_launch():
    decider = make_decider()
    out = feed_all(decider, [baseline(), net_move(-1, 45), tick(0)])
    assert out == [EnterMode(PRE_LAUNCH)]
    assert decider.mode == PRE_LAUNCH


def test_a_net_move_of_plus_20_seconds_keeps_countdown():
    decider = make_decider()
    out = feed_all(decider, [baseline(), net_move(-1, 20), tick(0)])
    assert out == []
    assert decider.mode == COUNTDOWN


def test_a_net_move_of_exactly_30_seconds_ahead_keeps_countdown():
    decider = make_decider()
    feed_all(decider, [baseline(), net_move(-1, 30), tick(0)])
    assert decider.mode == COUNTDOWN


def test_a_net_move_with_no_tick_gives_no_exit():
    decider = make_decider()
    feed_all(decider, [baseline(), net_move(-1, 45)])
    assert decider.mode == COUNTDOWN


def test_a_net_moved_into_the_past_is_left_to_the_two_minute_rule():
    decider = make_decider()
    feed_all(decider, [baseline(), net_move(-1, -45), tick(0)])
    assert decider.mode == COUNTDOWN
    feed_all(decider, [tick(74)], first_seq=10)
    assert decider.mode == COUNTDOWN
    feed_all(decider, [tick(75)], first_seq=11)  # NET - 45 s + 120 s
    assert decider.mode == PRE_LAUNCH


def test_an_unreadable_record_value_gives_no_net_and_no_error():
    decider = make_decider()
    bad = pulse("record", "record.net", {"new": "not a time", "delta_s": 99.0}, at(-1))
    out = feed_all(decider, [baseline(), bad, tick(0), look(1, True), look(2, True)])
    assert out == []
    assert decider.mode == COUNTDOWN


def test_a_net_move_before_the_entry_does_not_close_countdown():
    # P15: a NET that was already far away when a heard countdown opened COUNTDOWN.
    decider = make_decider(start=PRE_LAUNCH)
    feed_all(decider, [baseline(-300), net_move(-200, 600), open_countdown(-100), tick(-99)])
    assert decider.mode == COUNTDOWN


def test_a_net_move_in_the_entry_instant_does_not_close_countdown():
    decider = make_decider(start=PRE_LAUNCH)
    feed_all(decider, [baseline(-300), net_move(-100, 45), open_countdown(-100), tick(-99)])
    assert decider.mode == COUNTDOWN


def test_a_net_move_after_the_entry_closes_a_heard_countdown():
    decider = make_decider(start=PRE_LAUNCH)
    feed_all(decider, [baseline(-300), open_countdown(-100), net_move(-90, 45), tick(-90)])
    assert decider.mode == PRE_LAUNCH


def test_two_minutes_after_the_net_with_no_wire_closes_countdown():
    decider = make_decider()
    out = feed_all(decider, [baseline(), tick(119), tick(120)])
    assert out == [EnterMode(PRE_LAUNCH)]
    assert decider.mode == PRE_LAUNCH


def wire(name, sec, on) -> Pulse:
    """A light or motion pulse: the witness and the kind are both the wire's name (U22)."""
    return pulse(name, name, {"on": on}, at(sec))


def test_both_wires_off_at_the_deadline_close_countdown():
    decider = make_decider()
    out = feed_all(decider, [baseline(), wire("light", 118, False), wire("motion", 119, False)])
    assert out == []
    out = feed_all(decider, [tick(120)], first_seq=10)
    assert out == [EnterMode(PRE_LAUNCH)]


@pytest.mark.parametrize("name", ["light", "motion"])
def test_one_wire_on_at_the_deadline_keeps_countdown_open_until_it_goes_off(name):
    other = "motion" if name == "light" else "light"
    decider = make_decider()
    feed_all(decider, [baseline(), wire(other, 119, False), wire(name, 119, True), tick(120)])
    assert decider.mode == COUNTDOWN
    feed_all(decider, [tick(125), wire(name, 126, True), tick(127)], first_seq=10)
    assert decider.mode == COUNTDOWN
    out = feed_all(decider, [wire(name, 128, False)], first_seq=20)
    assert out == [EnterMode(PRE_LAUNCH)]
    assert decider.mode == PRE_LAUNCH


def blind(name, sec, state="stalled"):
    """A ``<wire>.blind`` pulse: the wire feed is stalled or ended (Tasks#1960)."""
    return pulse(name, f"{name}.blind", {"state": state, "since": None}, at(sec))


@pytest.mark.parametrize("state", ["stalled", "ended"])
def test_blind_wires_are_not_off_the_deadline_does_not_close_countdown(state):
    # Mutation: drop the ``_wire_blind`` term of ``_no_wire_deadline_passed``: this exits.
    decider = make_decider()
    out = feed_all(
        decider,
        [baseline(), blind("light", 118, state), blind("motion", 119, state), tick(120)],
    )
    assert out == []
    # The witness repeats the blind pulse each second, so the window always holds one.
    each_second = [p for sec in range(120, 301) for p in (blind("light", sec, state), tick(sec))]
    feed_all(decider, each_second, first_seq=20)
    assert decider.mode == COUNTDOWN


def test_a_blind_wire_after_an_off_pulse_is_unknown_not_off():
    # The newest word of the wire is "blind", not the "off" before it. Mutation: read the blind
    # pulse as older than the state pulse (compare ``blind < state``): this exits.
    decider = make_decider()
    feed_all(
        decider,
        [baseline(), wire("light", 110, False), wire("motion", 110, False), blind("light", 115)]
        + [blind("motion", 115), tick(120)],
    )
    assert decider.mode == COUNTDOWN


def test_one_blind_wire_holds_countdown_open_even_when_the_other_is_off():
    decider = make_decider()
    feed_all(decider, [baseline(), wire("light", 118, False), blind("motion", 119), tick(120)])
    assert decider.mode == COUNTDOWN


def test_the_deadline_runs_again_when_a_state_pulse_follows_the_blind_one():
    # Mutation: a blind pulse that never clears (ignore ``seq`` and keep it forever): no exit.
    decider = make_decider()
    feed_all(decider, [baseline(), blind("light", 119), blind("motion", 119), tick(120)])
    assert decider.mode == COUNTDOWN
    out = feed_all(
        decider,
        [wire("light", 121, False), wire("motion", 121, False), tick(122)],
        first_seq=10,
    )
    assert out == [EnterMode(PRE_LAUNCH)]


def test_a_blind_wire_changes_no_liftoff_call_and_no_net_exit():
    decider = make_decider()
    feed_all(decider, [baseline(), blind("light", 9), look(10, True), look(11, True)])
    assert [c.at for c in liftoff_calls(decider)] == [at(11)]
    moved = make_decider()
    out = feed_all(moved, [baseline(), blind("light", 5), tick(10), net_move(11, 600), tick(12)])
    assert out == [EnterMode(PRE_LAUNCH)]  # a NET move still exits, wires blind or not


def test_a_blind_wire_takes_no_part_in_the_prelaunch_time_rule():
    # PRE_LAUNCH reads no wire: with or without a blind pulse, the same tick opens COUNTDOWN.
    def opens(extra):
        trees = TreeRegistry()
        prelaunch.register(trees)
        trees.register(TREE_NAME, lambda window, mode, params: [])
        trees.register("hold", lambda window, mode, params: [])
        table = ModeTable(DEFAULT_ROWS, trees, start=PRE_LAUNCH)
        decider = Decider(table, trees, EngineParams(), keep_latest=KEEP_LATEST_KINDS)
        return feed_all(decider, [baseline(), *extra, tick(-20)])

    assert opens([blind("light", -25)]) == opens([]) == [EnterMode(COUNTDOWN)]


def blind_each(sec_from, sec_to, every=1, wires=("light", "motion")):
    """Blind pulses and ticks, ``every`` seconds."""
    return [
        p
        for sec in range(sec_from, sec_to + 1, every)
        for p in ([blind(w, sec) for w in wires] + [tick(sec)])
    ]


@pytest.mark.parametrize("age", [10, 20, 29])
def test_a_blind_pulse_that_is_still_in_the_window_holds_the_deadline_at_its_edge(age):
    # The witness pulses blind every 10 s, so the newest blind pulse is never older than that; the
    # window is 30 s. Mutation: read blind from a pulse older than the window edge (a 30 s limit
    # that is 1 s short): the 29 s case exits.
    decider = make_decider()
    feed_all(decider, [baseline(), blind("light", 120 - age), blind("motion", 120 - age)])
    out = feed_all(decider, [tick(120)], first_seq=10)
    assert out == []
    assert decider.mode == COUNTDOWN


def test_blind_at_the_deadline_and_299_s_later_stays_open():
    # Mutation: the cap is 0 (``BLIND_DEADLINE_EXTRA_S = 0``): this exits at 120 s.
    decider = make_decider()
    feed_all(decider, [baseline(), *blind_each(110, 120)], first_seq=1)
    assert decider.mode == COUNTDOWN
    feed_all(decider, blind_each(121, 419, every=10), first_seq=100)
    assert decider.mode == COUNTDOWN
    assert [c.kind for c in decider.calls] == []


def test_blind_300_s_after_the_deadline_leaves_countdown_with_the_blind_note():
    # Mutation: the cap never ends (``_wire_exit`` returns None while blind): stays COUNTDOWN.
    decider = make_decider()
    feed_all(decider, [baseline(), *blind_each(110, 419, every=5)])
    assert decider.mode == COUNTDOWN
    out = feed_all(decider, [blind("light", 420), blind("motion", 420), tick(420)], first_seq=500)
    assert decider.mode == PRE_LAUNCH
    notes_ = [a for a in out if isinstance(a, Call)]
    assert [c.kind for c in notes_] == [countdown.CALL_BLIND_EXIT]
    assert "blind" in notes_[0].detail["reason"]
    assert out[-1] == EnterMode(PRE_LAUNCH)


def test_one_wire_off_and_one_blind_follows_the_same_cap():
    decider = make_decider()
    pulses = [baseline()]
    for sec in range(110, 420, 5):
        pulses += [wire("light", sec, False), blind("motion", sec), tick(sec)]
    feed_all(decider, pulses)
    assert decider.mode == COUNTDOWN
    out = feed_all(
        decider, [wire("light", 420, False), blind("motion", 420), tick(420)], first_seq=500
    )
    assert out[-1] == EnterMode(PRE_LAUNCH)


def test_without_a_blind_wire_the_plain_deadline_gives_no_blind_note():
    decider = make_decider()
    out = feed_all(
        decider, [baseline(), wire("light", 119, False), wire("motion", 119, False), tick(120)]
    )
    assert out == [EnterMode(PRE_LAUNCH)]


def test_the_newest_pulse_of_a_wire_counts_not_an_older_one():
    decider = make_decider()
    feed_all(decider, [baseline(), wire("light", 110, True), wire("light", 119, False), tick(120)])
    assert decider.mode == PRE_LAUNCH


def test_a_wire_on_before_the_deadline_does_not_hold_a_late_entry_open():
    # P16: the deadline counts from the entry; the wire is read at that deadline, not before.
    decider = make_decider(start=PRE_LAUNCH)
    feed_all(decider, [baseline(-300), open_countdown(180), wire("motion", 250, True)])
    feed_all(decider, [wire("motion", 299, False), tick(300)], first_seq=10)
    assert decider.mode == PRE_LAUNCH


def test_a_wire_on_takes_no_part_in_the_liftoff_call():
    decider = make_decider()
    feed_all(decider, [baseline(), wire("light", 9, True), look(10, True), look(11, True)])
    assert [c.at for c in liftoff_calls(decider)] == [at(11)]
    assert liftoff_calls(decider)[0].signals == ("look",)


def test_one_second_before_the_two_minutes_countdown_stays():
    decider = make_decider()
    feed_all(decider, [baseline(), tick(119)])
    assert decider.mode == COUNTDOWN


def test_the_two_minutes_follow_a_moved_net():
    decider = make_decider()
    feed_all(decider, [baseline(), net_move(0, 20), tick(139)])
    assert decider.mode == COUNTDOWN
    feed_all(decider, [tick(140)], first_seq=10)
    assert decider.mode == PRE_LAUNCH


def test_a_countdown_opened_at_net_plus_3_minutes_stays_two_minutes_from_its_entry():
    decider = make_decider(start=PRE_LAUNCH)
    feed_all(decider, [baseline(-300), open_countdown(180)])
    assert decider.mode == COUNTDOWN
    feed_all(decider, [tick(200), tick(299)], first_seq=3)
    assert decider.mode == COUNTDOWN
    out = feed_all(decider, [tick(300)], first_seq=5)
    assert out == [EnterMode(PRE_LAUNCH)]


def test_a_countdown_opened_before_two_minutes_after_the_net_counts_from_the_net():
    decider = make_decider(start=PRE_LAUNCH)
    feed_all(decider, [baseline(-300), open_countdown(60), tick(119)])
    assert decider.mode == COUNTDOWN
    feed_all(decider, [tick(120)], first_seq=4)
    assert decider.mode == PRE_LAUNCH


def test_a_pair_in_a_countdown_opened_late_counts_from_the_entry():
    # Tasks#2022 (changes D28): COUNTDOWN opened at NET + 3 minutes; the climb counts from the
    # entry to the entry plus ``climb_after_s``, so the pair gives the call.
    decider = make_decider(start=PRE_LAUNCH)
    feed_all(decider, [baseline(-300), open_countdown(180), look(200, True), look(201, True)])
    assert decider.mode == LIFTOFF_CONFIRMED
    (call,) = liftoff_calls(decider)
    assert call.at == at(201)
    assert call.detail["seconds_from_net"] == 201.0
    assert notes(decider) == []


def test_a_pair_after_the_two_minutes_of_a_late_entry_gives_a_note_and_stays():
    # A wire that is on keeps the mode open past the entry plus two minutes; a pair then is out
    # of the span, as a pair after NET + 2 minutes is for a mode opened in time.
    decider = make_decider(start=PRE_LAUNCH)
    feed_all(decider, [baseline(-300), open_countdown(180), wire("light", 290, True)])
    feed_all(decider, [tick(301), look(310, True), look(311, True)], first_seq=10)
    assert decider.mode == COUNTDOWN
    (note,) = notes(decider)
    assert note.at == at(311)
    assert liftoff_calls(decider) == []


def test_a_pair_after_the_span_of_a_countdown_opened_in_time_gives_a_note_as_before():
    decider = make_decider(start=PRE_LAUNCH)
    feed_all(decider, [baseline(-300), open_countdown(60), wire("light", 110, True)])
    feed_all(decider, [tick(125), look(130, True), look(131, True)], first_seq=10)
    assert decider.mode == COUNTDOWN
    (note,) = notes(decider)
    assert note.at == at(131)
    assert liftoff_calls(decider) == []


# --- speech takes no part (P5) --------------------------------------------------------------


def test_a_speech_pulse_that_says_lifted_off_changes_nothing():
    decider = make_decider()
    out = feed_all(decider, [baseline(), speech_lifted_off(5), tick(6)])
    assert out == []
    assert decider.mode == COUNTDOWN
    assert decider.calls == ()


def test_speech_does_not_complete_a_single_yes():
    decider = make_decider()
    feed_all(decider, [baseline(), look(10, True), speech_lifted_off(11)])
    assert decider.calls == ()


def test_speech_inside_a_pair_changes_nothing():
    plain = make_decider()
    feed_all(plain, [baseline(), look(10, True), look(11, True)])
    noisy = make_decider()
    feed_all(noisy, [baseline(), look(10, True), speech_lifted_off(10.5), look(11, True)])
    assert noisy.calls == plain.calls


# --- the function itself --------------------------------------------------------------------


def test_an_empty_window_gives_nothing():
    assert list(countdown_tree((), ModeState(COUNTDOWN), EngineParams())) == []


def test_the_same_window_gives_the_same_actions():
    decider = make_decider()
    feed_all(decider, [baseline(-400), look(-200, True), look(-199, True)])
    window = decider.window
    first = list(countdown_tree(window, ModeState(COUNTDOWN), EngineParams()))
    second = list(countdown_tree(window, ModeState(COUNTDOWN), EngineParams()))
    assert first == second
    assert decider.window == window


# --- registration and purity ----------------------------------------------------------------


def test_the_tree_registers_under_the_name_of_the_mode_table():
    row = next(r for r in DEFAULT_ROWS if r.name == COUNTDOWN)
    assert TREE_NAME == row.tree == "countdown"
    trees = TreeRegistry()
    register(trees)
    assert TREE_NAME in trees
    assert trees.get(TREE_NAME) is countdown_tree


def test_registering_twice_is_an_error():
    trees = TreeRegistry()
    register(trees)
    with pytest.raises(ModeError):
        register(trees)


def test_the_kinds_to_keep_are_the_record_kinds_that_carry_a_net_or_a_status():
    assert set(KEEP_LATEST_KINDS) == {"record.baseline", "record.net", "record.status"}


def test_the_module_imports_no_django_thread_or_clock():
    tree = ast.parse(inspect.getsource(countdown))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"django", "threading", "time", "sqlite3", "logging", "random"}


def test_the_tree_package_init_is_empty():
    from launch_liftoff.engine import trees  # noqa: PLC0415

    assert Path(trees.__file__).stat().st_size == 0


# --- with the real PRE_LAUNCH tree (unit U16) ------------------------------------------------


def make_real_decider() -> Decider:
    trees = TreeRegistry()
    register(trees)
    prelaunch.register(trees)
    trees.register("hold", lambda window, mode, params: [])
    table = ModeTable(DEFAULT_ROWS, trees)
    return Decider(table, trees, EngineParams(), keep_latest=KEEP_LATEST_KINDS)


def run(decider, pulses):
    """Feed the pulses; return the mode after each one."""
    sequencer = Sequencer()
    modes = []
    for p in pulses:
        decider.feed(sequencer.stamp(p))
        modes.append(decider.mode)
    return modes


def ticks(first, last):
    return [tick(sec) for sec in range(first, last + 1)]


def test_a_move_that_leaves_the_new_net_10_s_ahead_stays_in_countdown_and_calls_liftoff():
    decider = make_real_decider()
    modes = run(decider, [baseline(-300), *ticks(-31, 60), net_move(60, 70), tick(61)])
    assert modes[-1] == COUNTDOWN  # no TreeError, no loop
    run_more = feed_all(decider, [tick(79), look(80, True), look(81, True)], first_seq=1000)
    assert [type(a) for a in run_more] == [Call, EnterMode]
    (call,) = decider.calls
    assert call.at == at(81)
    assert call.detail["seconds_from_net"] == 11.0  # against the new NET, at 70 s


def test_a_move_that_leaves_the_new_net_45_s_ahead_gives_pre_launch_and_reopens_at_minus_30():
    decider = make_real_decider()
    pulses = [baseline(-300), *ticks(-31, 60), net_move(60, 105), *ticks(61, 80)]
    modes = run(decider, pulses)
    moved = 1 + len(range(-31, 61))  # index of the move pulse: now 60 s, new NET 105 s
    after = {sec: modes[moved + 1 + sec - 61] for sec in range(61, 81)}
    assert modes[moved - 1] == COUNTDOWN
    assert modes[moved] == PRE_LAUNCH  # 45 s ahead
    assert after[74] == PRE_LAUNCH  # 31 s ahead
    assert after[75] == COUNTDOWN  # 30 s ahead: new NET - 30 s
    assert modes[-1] == COUNTDOWN


def test_a_move_that_leaves_the_new_net_20_s_ahead_keeps_countdown():
    decider = make_real_decider()
    modes = run(decider, [baseline(-300), *ticks(-31, 60), net_move(60, 80), tick(61)])
    assert modes[-1] == COUNTDOWN


def test_ticks_from_31_s_before_to_180_s_after_the_net_never_loop_and_end_in_pre_launch():
    decider = make_real_decider()
    modes = run(decider, [baseline(-300), *ticks(-31, 180)])
    assert modes[1] == PRE_LAUNCH  # NET - 31 s
    assert modes[2] == COUNTDOWN  # NET - 30 s
    assert modes.count(COUNTDOWN) == 150  # NET - 30 s to NET + 119 s
    assert modes[-1] == PRE_LAUNCH
    assert decider.calls == ()
