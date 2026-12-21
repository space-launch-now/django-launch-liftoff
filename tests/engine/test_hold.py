"""Tests of the HOLD tree (build plan U19).

Every word here is hand-written; shape only. The trees of the other modes are small stand-ins.
A test runs the tree inside a real ``Decider`` with the real mode table (``DEFAULT_ROWS``).
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path

import pytest

import launch_liftoff.engine.trees.hold as hold_module
from launch_liftoff.engine import speech_read
from launch_liftoff.engine.actions import Call, EndWatch, EnterMode
from launch_liftoff.engine.decider import Decider, ModeState
from launch_liftoff.engine.modes import (
    COUNTDOWN,
    DEFAULT_ROWS,
    ENDED,
    HOLD,
    LIFTOFF_CONFIRMED,
    SCRUBBED,
)
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import QUOTE_START_KEY
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from launch_liftoff.engine.trees import hold as hold_tree_module
from launch_liftoff.engine.trees import scrub, signals
from launch_liftoff.engine.trees.hold import (
    CALL_SCRUB,
    KEEP_LATEST,
    SCRUB_CARD_WINDOW_S,
    hold_tree,
    register,
)
from launch_liftoff.engine.trees.signals import hold_exit
from launch_liftoff.engine.witnesses import clock as clock_witness
from launch_liftoff.engine.witnesses import stream_live as stream_live_witness
from launch_liftoff.engine.witnesses import text as text_witness
from launch_liftoff.timeutil import iso
from tests.engine.builders import pulse, script
from tests.helpers import at

PARAMS = EngineParams()


# -- hand-written pulses ---------------------------------------------------------------------


def clock(state, sec):
    return pulse("clock", state, {}, at(sec))


def speech(sec, *, hold=False, resumed=False, called_off=False, quote_end=None):
    value = {"hold": hold, "resumed": resumed, "called_off": called_off}
    value.update(quote="hand written words", read_at="2026-01-01T00:00:00Z", placed=True)
    if quote_end is not None:  # the end of the quoted sentence, in seconds
        value["quote_end"] = iso(at(quote_end))
    return pulse("speech", "read", value, at(sec))


def pending_call(sec, quote_end=None):
    """The ``scrub_pending`` call that a called-off read at ``sec`` gave (for a hand-made mode)."""
    detail = {} if quote_end is None else {scrub.QUOTE_END_KEY: iso(at(quote_end))}
    return Call(scrub.CALL_SCRUB_PENDING, at(sec), ("speech",), detail)


def open_scrub(entered=10, first=20, quote_end=None):
    """A ``HOLD`` mode with a scrub that was called at ``first`` and is not confirmed."""
    return ModeState(HOLD, at(entered), (pending_call(first, quote_end),))


def text(sec, *, scrub_card=False, hold_card=False):
    value = {"scrub_card": scrub_card, "hold_card": hold_card, "strings": []}
    return pulse("text", "text", value, at(sec))


def net(sec, delta_s=600.0):
    value = {"old": "2026-01-01T00:00:00Z", "new": "2026-01-01T00:10:00Z", "delta_s": delta_s}
    return pulse("record", "record.net", value, at(sec))


def net_other_day(sec):
    value = {"old": "2026-01-01T23:50:00Z", "new": "2026-01-02T00:20:00Z", "delta_s": 1800.0}
    return pulse("record", "record.net", value, at(sec))


def status(sec, new):
    return pulse("record", "record.status", {"old": "Go for Launch", "new": new}, at(sec))


# -- a real decider, the real table, stand-in trees for the other modes ----------------------


def entry_tree(window, mode, params):
    return hold_exit(window, mode)


def idle(window, mode, params):
    return []


def make_decider(start="HOLD", *, keep_latest=KEEP_LATEST, countdown=idle):
    registry = TreeRegistry()
    registry.register("pre_launch", entry_tree)
    registry.register("countdown", countdown)
    register(registry)
    table = ModeTable(DEFAULT_ROWS, registry, start=start)
    return Decider(table, registry, PARAMS, keep_latest=keep_latest)


def run(decider, events):
    actions = []
    for event in events:
        actions.extend(decider.feed(event))
    return actions


def in_hold(*entry_rows):
    """A decider in COUNTDOWN that the first pulse (a hold signal) moves to HOLD.

    ``entry_rows`` follow it; the decider's mode is HOLD after the first one and ``entered_at``
    is the frame time of the hold signal.
    """
    decider = make_decider(COUNTDOWN, countdown=entry_tree)
    run(decider, script(*entry_rows))
    return decider


def feed_more(decider, *rows, first_seq=100):
    return run(decider, script(*rows, first_seq=first_seq))


def calls_of(actions):
    return [a for a in actions if isinstance(a, Call)]


# -- Done when: hold then the clock moving gives COUNTDOWN -----------------------------------


def test_hold_then_the_clock_moving_gives_countdown():
    decider = in_hold(clock("stopped", 10))
    assert decider.mode == HOLD
    actions = feed_more(decider, clock("moving", 15))
    assert actions == [EnterMode(COUNTDOWN)]
    assert decider.mode == COUNTDOWN
    assert decider.calls == (Call("hold", at(10), ("clock",)),)


def test_a_clock_that_stays_stopped_keeps_the_hold():
    decider = in_hold(clock("stopped", 10))
    assert feed_more(decider, clock("no_clock", 12), clock("no_clock", 14)) == []
    assert decider.mode == HOLD


def test_a_spoken_resume_gives_countdown():
    decider = in_hold(clock("stopped", 10))
    assert feed_more(decider, speech(20, resumed=True)) == [EnterMode(COUNTDOWN)]
    assert decider.mode == COUNTDOWN


def test_a_spoken_resume_ends_a_hold_that_began_from_speech():
    decider = in_hold(speech(10, hold=True))
    assert feed_more(decider, speech(30, resumed=True)) == [EnterMode(COUNTDOWN)]


# -- the clock that never stopped -------------------------------------------------------------


def moving(start, end):
    """A ``moving`` pulse each 2 s, from ``start`` to ``end`` inclusive."""
    return [clock("moving", sec) for sec in range(start, end + 1, 2)]


def test_a_hold_from_speech_while_the_clock_keeps_moving_resumes_after_the_run():
    # a false speech hold: the clock runs on all the time (Tasks#2151)
    decider = in_hold(clock("moving", 8), speech(10, hold=True))
    assert decider.mode == HOLD
    # one moving pulse just after the hold is no resume, and a run of 18 s is none
    assert feed_more(decider, *moving(12, 30)) == []
    assert decider.mode == HOLD
    assert feed_more(decider, clock("moving", 32), first_seq=200) == [EnterMode(COUNTDOWN)]
    assert decider.entered_at == at(32)
    assert [c.kind for c in decider.calls] == ["hold"]


@pytest.mark.parametrize(
    "entry",
    [text(10, hold_card=True), status(10, "Hold")],
    ids=["text card", "record"],
)
def test_a_hold_from_a_card_or_the_record_resumes_only_after_the_run(entry):
    decider = in_hold(entry)
    assert decider.mode == HOLD
    assert feed_more(decider, *moving(12, 30)) == []
    assert decider.mode == HOLD
    assert feed_more(decider, clock("moving", 32), first_seq=200) == [EnterMode(COUNTDOWN)]


def test_a_clock_stop_after_a_resume_by_the_running_clock_holds_again():
    # a card for one second (its fade), then no card while the clock runs; then the abort
    decider = in_hold(text(10, hold_card=True))
    rows = sorted([*moving(12, 32), text(15), text(20)], key=lambda p: p.frame_at)
    assert feed_more(decider, *rows) == [EnterMode(COUNTDOWN)]
    assert feed_more(decider, clock("stopped", 40), first_seq=200) == [
        Call("hold", at(40), ("clock",)),
        EnterMode(HOLD),
    ]


def test_a_card_that_stays_up_keeps_the_hold_and_the_run_starts_after_the_last_card():
    decider = in_hold(text(10, hold_card=True))
    cards = [text(sec, hold_card=True) for sec in range(15, 61, 5)]
    rows = sorted([*cards, *moving(12, 80)], key=lambda p: p.frame_at)
    assert feed_more(decider, *rows) == []
    assert decider.mode == HOLD
    # the first moving pulse after the last card is at 62
    assert feed_more(decider, *moving(82, 100), first_seq=200) == [EnterMode(COUNTDOWN)]
    assert decider.entered_at == at(82)
    assert decider.mode == COUNTDOWN


def test_a_gap_in_the_moving_pulses_starts_the_run_again():
    decider = in_hold(speech(10, hold=True))
    # no clock shows for 12 s
    assert feed_more(decider, *moving(12, 20), *moving(32, 50)) == []
    assert decider.mode == HOLD
    assert feed_more(decider, clock("moving", 52), first_seq=200) == [EnterMode(COUNTDOWN)]


def test_one_unread_clock_or_a_gap_of_ten_seconds_does_not_break_the_run():
    decider = in_hold(speech(10, hold=True))
    rows = [clock("moving", 12), clock("moving", 14), clock("no_clock", 16), clock("moving", 18)]
    assert feed_more(decider, *rows, clock("moving", 28)) == []
    assert feed_more(decider, clock("moving", 32), first_seq=200) == [EnterMode(COUNTDOWN)]


@pytest.mark.parametrize(
    "later",
    [speech(30, hold=True), status(30, "Hold")],
    ids=["spoken hold", "record"],
)
def test_a_later_hold_signal_of_any_kind_starts_the_count_again(later):
    decider = in_hold(speech(10, hold=True))
    rows = sorted([later, *moving(12, 50)], key=lambda p: p.frame_at)
    feed_more(decider, *rows)
    assert decider.mode == HOLD
    feed_more(decider, clock("moving", 52), first_seq=200)
    assert decider.mode == COUNTDOWN


def test_late_hold_words_with_a_clock_that_ran_since_give_the_call_and_the_count_again():
    # the reply comes at 60 for words that were said at 10 (Tasks#2151)
    decider = make_decider(COUNTDOWN, countdown=entry_tree)
    run(decider, script(*moving(40, 60)))
    words = speech(60, hold=True).value | {QUOTE_START_KEY: iso(at(10))}
    actions = feed_more(decider, pulse("speech", "read", words, at(60)))
    assert actions == [Call("hold", at(10), ("speech",)), EnterMode(HOLD), EnterMode(COUNTDOWN)]
    assert decider.mode == COUNTDOWN


def test_the_length_of_the_run_is_a_number_of_the_params():
    window = script(*moving(12, 16))
    mode = ModeState(HOLD, at(10))
    assert hold_tree(window, mode, EngineParams(hold_clock_run_s=4)) == [EnterMode(COUNTDOWN)]
    assert hold_tree(window, mode, EngineParams(hold_clock_run_s=5)) == []


def test_with_a_scrub_open_a_running_clock_alone_is_no_resume():
    # a resume would tell users that the count resumed: a running clock is not enough for that
    decider = in_hold(speech(10, hold=True))
    feed_more(decider, speech(11, called_off=True))
    assert feed_more(decider, *moving(12, 60), first_seq=200) == []
    assert decider.mode == HOLD
    assert [c.kind for c in decider.calls] == ["hold", "scrub_pending"]


def test_such_a_hold_ends_by_a_spoken_resume():
    decider = in_hold(speech(10, hold=True))
    feed_more(decider, clock("moving", 12), clock("moving", 14))
    assert feed_more(decider, speech(20, resumed=True), first_seq=200) == [EnterMode(COUNTDOWN)]


def test_such_a_hold_ends_by_a_net_change():
    decider = in_hold(speech(10, hold=True))
    feed_more(decider, clock("moving", 12))
    assert feed_more(decider, net(20), first_seq=200) == [EndWatch("net_moved")]
    assert decider.mode == ENDED


def test_a_clock_that_stops_in_the_hold_and_moves_again_resumes():
    decider = in_hold(speech(10, hold=True))
    feed_more(decider, clock("moving", 12), clock("stopped", 14))
    assert decider.mode == HOLD
    assert feed_more(decider, clock("moving", 16), first_seq=200) == [EnterMode(COUNTDOWN)]


def test_a_stopped_pulse_older_than_the_hold_does_not_make_moving_a_resume():
    # a late stopped at 5, the hold from speech at 10: the clock may have moved in between
    decider = in_hold(speech(10, hold=True))
    feed_more(decider, clock("stopped", 5), clock("moving", 12))
    assert decider.mode == HOLD


def test_a_moving_pulse_older_than_the_stopped_pulse_is_no_resume():
    decider = in_hold(speech(10, hold=True))
    assert feed_more(decider, clock("moving", 12), clock("stopped", 14)) == []
    assert decider.mode == HOLD


def test_the_stopped_pulse_is_kept_past_the_late_limit_and_the_long_hold_resumes():
    decider = in_hold(clock("stopped", 10))
    rows = [clock("no_clock", sec) for sec in range(20, 200, 10)]
    feed_more(decider, *rows)
    assert decider.mode == HOLD
    assert feed_more(decider, clock("moving", 210), first_seq=500) == [EnterMode(COUNTDOWN)]


def test_without_keep_latest_the_long_hold_never_sees_its_stopped_pulse():
    # why the runner must pass KEEP_LATEST: the proof that the list is needed
    decider = make_decider(COUNTDOWN, keep_latest=(), countdown=entry_tree)
    run(decider, script(clock("stopped", 10)))
    feed_more(decider, *[clock("no_clock", sec) for sec in range(20, 200, 10)])
    assert feed_more(decider, clock("moving", 210), first_seq=500) == []
    assert decider.mode == HOLD
    assert KEEP_LATEST == ("stopped", "no_clock")


# -- a slow look and a clock that stands (Tasks#2155) ------------------------------------------


def slow_yes(sec):
    return pulse("look", "look", {"yes": True, "slow": True}, at(sec))


def test_a_slow_yes_does_not_end_the_hold_while_the_clock_is_stopped():
    decider = in_hold(clock("stopped", 10))
    assert feed_more(decider, slow_yes(20)) == []
    assert decider.mode == HOLD


def test_a_slow_yes_stays_ignored_long_after_the_stop():
    decider = in_hold(clock("stopped", 10))
    feed_more(decider, *[clock("error", sec) for sec in range(20, 200, 10)])
    assert feed_more(decider, slow_yes(210), first_seq=500) == []
    assert decider.mode == HOLD


def test_a_slow_yes_ends_the_hold_when_the_stopped_clock_left_the_screen():
    decider = in_hold(clock("stopped", 10))
    feed_more(decider, clock("no_clock", 12))
    assert feed_more(decider, slow_yes(20), first_seq=200) == [EnterMode(COUNTDOWN)]


def test_a_slow_yes_from_the_time_of_a_stopped_clock_does_not_count_later():
    decider = in_hold(clock("stopped", 10))
    feed_more(decider, slow_yes(20))
    assert feed_more(decider, clock("no_clock", 22), first_seq=200) == []
    assert decider.mode == HOLD


# -- Done when: hold then a NET pulse gives EndWatch ----------------------------------------


def test_hold_then_a_net_pulse_gives_end_watch_and_ended():
    decider = in_hold(clock("stopped", 10))
    assert feed_more(decider, net(40)) == [EndWatch("net_moved")]
    assert decider.mode == ENDED
    assert decider.done
    assert len(decider.calls) == 1  # the hold call only: the end has no call


def test_a_net_pulse_older_than_the_hold_does_not_end_it():
    decider = in_hold(clock("stopped", 10))
    assert feed_more(decider, net(4)) == []
    assert decider.mode == HOLD


def test_a_net_pulse_in_countdown_is_not_the_hold_trees_business():
    decider = make_decider(COUNTDOWN)
    assert run(decider, script(net(5))) == []
    assert decider.mode == COUNTDOWN


# -- Tasks#1862: one called-off read is a notice, a second signal is the scrub ----------------


def test_hold_then_one_called_off_read_gives_scrub_pending_and_no_scrub():
    decider = in_hold(clock("stopped", 10))
    actions = feed_more(decider, speech(50, called_off=True))
    assert actions == [Call(scrub.CALL_SCRUB_PENDING, at(50), ("speech",))]
    assert decider.mode == HOLD
    assert [c.kind for c in decider.calls] == ["hold", "scrub_pending"]


def test_a_second_sentence_confirms_the_scrub_with_level_medium():
    decider = in_hold(clock("stopped", 10))
    feed_more(decider, speech(50, called_off=True, quote_end=53))
    actions = feed_more(decider, speech(70, called_off=True), first_seq=200)
    assert actions == [
        Call(CALL_SCRUB, at(50), ("speech",), {"level": "medium"}),
        EnterMode(SCRUBBED),
    ]
    assert decider.mode == SCRUBBED
    assert [c.kind for c in decider.calls] == ["hold", "scrub_pending", "scrub"]


def test_the_scrub_pending_call_is_returned_once_even_when_the_same_words_are_read_again():
    decider = in_hold(clock("stopped", 10))
    feed_more(decider, speech(50, called_off=True, quote_end=55))
    # the next read holds the same sentence: it starts inside the first one
    assert feed_more(decider, speech(52, called_off=True, quote_end=55), first_seq=200) == []
    assert len([c for c in decider.calls if c.kind == "scrub_pending"]) == 1
    assert decider.mode == HOLD


def test_a_called_off_read_older_than_the_hold_still_gives_scrub_pending():
    # the words can be read after the clock has stopped: the design judges by evidence, not by
    # order, so a read that is older than the entry into the mode is no longer dropped
    decider = in_hold(clock("stopped", 10))
    actions = feed_more(decider, speech(3, called_off=True))
    assert [a.kind for a in calls_of(actions)] == ["scrub_pending"]
    assert decider.mode == HOLD


def test_a_scrub_card_before_the_words_makes_the_scrub_final_with_level_high():
    decider = in_hold(clock("stopped", 10))
    actions = feed_more(decider, text(45, scrub_card=True), speech(50, called_off=True))
    assert actions == [
        Call(scrub.CALL_SCRUB_PENDING, at(50), ("speech",)),
        Call(CALL_SCRUB, at(50), ("speech", "text"), {"level": "high"}),
        EnterMode(SCRUBBED),
    ]


def test_a_scrub_card_after_the_words_makes_the_scrub_final_with_level_high():
    decider = in_hold(clock("stopped", 10))
    assert [a.kind for a in feed_more(decider, speech(50, called_off=True))] == ["scrub_pending"]
    actions = feed_more(decider, text(52, scrub_card=True), first_seq=200)
    assert actions == [
        Call(CALL_SCRUB, at(50), ("speech", "text"), {"level": "high"}),
        EnterMode(SCRUBBED),
    ]
    assert [c.detail for c in decider.calls if c.kind == "scrub"] == [{"level": "high"}]


def test_a_text_pulse_with_no_scrub_card_is_no_second_signal_and_the_level_stays_medium():
    decider = in_hold(clock("stopped", 10))
    actions = feed_more(decider, text(45, hold_card=True), text(46), speech(50, called_off=True))
    assert [a.kind for a in calls_of(actions)] == ["scrub_pending"]
    later = feed_more(decider, speech(70, called_off=True), first_seq=200)
    assert later[0].detail == {"level": "medium"}


def test_a_scrub_card_far_from_the_words_is_no_second_signal():
    mode = ModeState(HOLD, at(-1))
    window = script(text(0, scrub_card=True), speech(SCRUB_CARD_WINDOW_S + 1, called_off=True))
    assert [a.kind for a in hold_tree(window, mode, PARAMS)] == ["scrub_pending"]
    window = script(text(0, scrub_card=True), speech(SCRUB_CARD_WINDOW_S, called_off=True))
    assert hold_tree(window, mode, PARAMS)[1].detail == {"level": "high"}


def test_a_scrub_card_in_hold_with_no_called_off_speech_gives_no_call():
    decider = in_hold(clock("stopped", 10))
    # a card (even a wrong scrub card for a delay), a speech read that is not called off, and
    # a long wait: the text never gives a scrub on its own
    actions = feed_more(
        decider,
        text(45, scrub_card=True),
        speech(50, hold=True),
        text(400, scrub_card=True),
        speech(405),
    )
    assert calls_of(actions) == []
    assert decider.mode == HOLD
    assert [c.kind for c in decider.calls] == ["hold"]


def test_a_stopped_or_missing_clock_with_a_scrub_open_is_no_second_signal():
    # a real hold stops the clock too: it starts a read and confirms nothing
    decider = in_hold(speech(10, hold=True))
    feed_more(decider, speech(20, called_off=True, quote_end=23))
    actions = feed_more(decider, clock("stopped", 30), clock("no_clock", 40), first_seq=200)
    assert actions == []
    assert [c.kind for c in decider.calls] == ["hold", "scrub_pending"]


def test_the_count_on_again_with_a_scrub_open_gives_count_resumed_and_countdown():
    decider = in_hold(clock("stopped", 10))
    feed_more(decider, speech(20, called_off=True, quote_end=23))
    actions = feed_more(decider, clock("moving", 30), first_seq=200)
    assert actions == [
        Call(scrub.CALL_COUNT_RESUMED, at(30), ("clock",), {"scrub_at": iso(at(20))}),
        EnterMode(COUNTDOWN),
    ]
    assert scrub.pending(decider.calls) is None


def test_a_slow_look_with_a_scrub_open_resumes_with_a_notice():
    mode = open_scrub()
    window = script(pulse("look", "look", {"yes": True, "slow": True}, at(30)))
    actions = hold_tree(window, mode, PARAMS)
    assert [a.kind for a in actions if isinstance(a, Call)] == ["count_resumed"]
    assert actions[-1] == EnterMode(COUNTDOWN)


def test_a_broadcast_that_ended_is_the_second_signal_with_level_high():
    mode = open_scrub()
    ended = pulse("stream_live", "stream_lost", {"status": "ended"}, at(40))
    actions = hold_tree(script(ended), mode, PARAMS)
    assert actions == [
        Call(CALL_SCRUB, at(20), ("speech", "stream"), {"level": "high"}),
        EnterMode(SCRUBBED),
    ]


@pytest.mark.parametrize("status_", ["stalled", "replay", "upcoming"])
def test_a_stream_that_only_stalls_is_no_second_signal(status_):
    lost = pulse("stream_live", "stream_lost", {"status": status_}, at(40))
    assert hold_tree(script(lost), open_scrub(), PARAMS) == []


def test_a_net_move_to_another_day_with_a_scrub_open_is_the_second_signal_and_not_net_moved():
    actions = hold_tree(script(net_other_day(40)), open_scrub(), PARAMS)
    assert actions == [
        Call(CALL_SCRUB, at(20), ("speech", "record"), {"level": "high"}),
        EnterMode(SCRUBBED),
    ]


def test_a_net_move_on_the_same_day_with_a_scrub_open_still_gives_net_moved():
    assert hold_tree(script(net(40)), open_scrub(), PARAMS) == [EndWatch("net_moved")]


def test_a_net_move_to_another_day_with_no_scrub_open_gives_net_moved():
    assert hold_tree(script(net_other_day(40)), ModeState(HOLD, at(10)), PARAMS) == [
        EndWatch("net_moved")
    ]


def test_the_same_sentence_read_twice_is_one_signal_and_a_new_sentence_is_two():
    mode = open_scrub(first=20, quote_end=25)
    again = script(speech(22, called_off=True, quote_end=25))  # the same words, a later read
    assert hold_tree(again, mode, PARAMS) == []
    new = script(speech(26, called_off=True, quote_end=30))
    assert hold_tree(new, mode, PARAMS)[0].kind == CALL_SCRUB


def test_a_read_that_did_not_find_its_quote_in_the_words_is_no_second_signal():
    row = speech(40, called_off=True)
    row.value["placed"] = False
    assert hold_tree(script(row), open_scrub(), PARAMS) == []


def test_two_yes_looks_in_a_row_with_a_scrub_open_call_the_liftoff():
    mode = open_scrub()
    record = pulse("record", "record.baseline", {"net": iso(at(0)), "status": "Go"}, at(0))
    window = script(
        record,
        pulse("look", "look", {"yes": True}, at(31)),
        pulse("look", "look", {"yes": True}, at(32)),
    )
    actions = hold_tree(window, mode, PARAMS)
    assert [a.kind for a in actions if isinstance(a, Call)] == ["liftoff"]
    assert actions[-1] == EnterMode(LIFTOFF_CONFIRMED)
    assert hold_tree(window, ModeState(HOLD, at(10)), PARAMS) == []  # no scrub open: not here


# -- Done when: called_off in COUNTDOWN gives nothing ----------------------------------------


def test_called_off_in_countdown_gives_nothing():
    decider = make_decider(COUNTDOWN)
    assert run(decider, script(speech(10, called_off=True))) == []
    assert decider.mode == COUNTDOWN
    assert decider.calls == ()


@pytest.mark.parametrize("mode", [COUNTDOWN, "PRE_LAUNCH"])
def test_the_tree_returns_nothing_outside_hold_whatever_the_window(mode):
    window = script(speech(10, called_off=True), net(11), speech(12, resumed=True))
    assert hold_tree(window, ModeState(mode), PARAMS) == []


# -- Done when: the clock and the NET in one second, the earlier wins (P29) ------------------


def test_the_clock_before_the_net_in_one_second_gives_countdown():
    window = script(clock("stopped", 10), clock("moving", 20), net(20.5))
    assert hold_tree(window, ModeState(HOLD, at(10)), PARAMS) == [EnterMode(COUNTDOWN)]


def test_the_net_before_the_clock_in_one_second_gives_end_watch():
    window = script(clock("stopped", 10), net(20), clock("moving", 20.5))
    assert hold_tree(window, ModeState(HOLD, at(10)), PARAMS) == [EndWatch("net_moved")]


def test_the_order_of_arrival_does_not_matter_for_the_pick_in_one_window():
    first = script(clock("stopped", 10), net(20.5), clock("moving", 20))
    second = script(clock("stopped", 10), clock("moving", 20), net(20.5))
    mode = ModeState(HOLD, at(10))
    assert (
        hold_tree(first, mode, PARAMS) == hold_tree(second, mode, PARAMS) == [EnterMode(COUNTDOWN)]
    )


def test_through_a_decider_the_clock_then_the_net_gives_countdown_and_the_net_is_late():
    decider = in_hold(clock("stopped", 10))
    assert feed_more(decider, clock("moving", 20)) == [EnterMode(COUNTDOWN)]
    assert feed_more(decider, net(20.5), first_seq=200) == []  # COUNTDOWN stand-in is idle
    assert decider.mode == COUNTDOWN


def test_through_a_decider_the_net_then_the_clock_gives_end_watch():
    decider = in_hold(clock("stopped", 10))
    assert feed_more(decider, net(20)) == [EndWatch("net_moved")]
    assert feed_more(decider, clock("moving", 20.5), first_seq=200) == []
    assert decider.mode == ENDED


def test_the_scrub_before_the_net_wins_and_the_net_before_the_scrub_wins():
    mode = open_scrub(entered=10, first=15, quote_end=16)
    scrub_first = script(speech(20, called_off=True), net(21))
    net_first = script(net(20), speech(21, called_off=True))
    assert hold_tree(scrub_first, mode, PARAMS)[0].kind == CALL_SCRUB
    assert hold_tree(net_first, mode, PARAMS) == [EndWatch("net_moved")]


def test_a_tie_in_frame_time_goes_scrub_then_net_then_resume():
    mode = open_scrub(entered=10, first=15, quote_end=16)
    both = script(speech(20, resumed=True), net(20), speech(20, called_off=True))
    assert hold_tree(both, mode, PARAMS)[0].kind == CALL_SCRUB
    two = script(speech(20, resumed=True), net(20))
    assert hold_tree(two, mode, PARAMS) == [EndWatch("net_moved")]


# -- nothing else moves a hold ---------------------------------------------------------------


@pytest.mark.parametrize(
    "row",
    [
        clock("moving", 12),
        clock("no_clock", 12),
        clock("stopped", 12),
        clock("clock_error", 12),
        speech(12, hold=True),
        text(12, hold_card=True),
        text(12, scrub_card=True),
        status(12, "Hold"),
        pulse("record", "record.open", {}, at(12)),
        pulse("look", "look", {"yes": True, "resumed": True}, at(12)),
        pulse("clock", "read", {"called_off": True}, at(12)),
    ],
)
def test_other_pulses_leave_the_hold_alone(row):
    assert hold_tree(script(row), ModeState(HOLD, at(10)), PARAMS) == []


def test_an_empty_window_gives_nothing():
    assert hold_tree((), ModeState(HOLD, at(10)), PARAMS) == []


# -- purity, wiring, names ---------------------------------------------------------------------


def test_the_tree_is_pure_and_does_not_change_the_window():
    window = tuple(script(clock("stopped", 10), clock("moving", 20), net(21)))
    before = repr(window)
    mode = ModeState(HOLD, at(10))
    assert hold_tree(window, mode, PARAMS) == hold_tree(window, mode, PARAMS)
    assert repr(window) == before
    assert mode == ModeState(HOLD, at(10))


def test_a_call_has_no_quote_and_the_tree_logs_nothing(caplog):
    caplog.set_level(logging.DEBUG)
    decider = in_hold(clock("stopped", 10))
    actions = feed_more(decider, text(45, scrub_card=True), speech(50, called_off=True))
    assert "hand written words" not in repr(actions)
    assert caplog.records == []


def test_register_uses_the_name_that_the_mode_table_names():
    registry = TreeRegistry()
    register(registry)
    hold_row = next(row for row in DEFAULT_ROWS if row.name == HOLD)
    assert hold_row.tree == hold_tree_module.TREE_NAME
    assert hold_row.tree in registry
    assert registry.get(hold_row.tree) is hold_tree


def test_the_module_imports_no_django_clock_or_thread():
    tree = ast.parse(Path(hold_module.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"django", "threading", "time", "random", "logging", "os"}


def test_the_names_match_the_merged_witnesses():
    assert hold_module.CLOCK_WITNESS == clock_witness.NAME
    assert hold_module.CLOCK_MOVING_KIND == clock_witness.MOVING
    assert hold_module.CLOCK_STOPPED_KIND == clock_witness.STOPPED
    assert hold_module.SPEECH_WITNESS == speech_read.WITNESS
    assert hold_module.SPEECH_READ_KIND == speech_read.READ_KIND
    assert signals.TEXT_WITNESS == text_witness.NAME
    assert signals.TEXT_KIND == text_witness.KIND
    assert scrub.TEXT_SCRUB_CARD_KEY == "scrub_card"
    assert scrub.STREAM_WITNESS == stream_live_witness.NAME
    assert scrub.STREAM_LOST_KIND == stream_live_witness.LOST_KIND


# -- Tasks#1862: the clock stops, the words are said, the clock moves, then the reply arrives ----


def restarted(sec, restart):
    return pulse("clock", "moving", {"restarted_at": iso(at(restart))}, at(sec))


def test_with_a_scrub_open_a_stop_from_before_the_words_counts_when_the_clock_moved_after_them():
    # The stop at 10 is older than the hold (entered at the words, at 20).
    mode = open_scrub(entered=20, first=20)
    actions = hold_tree(script(clock("stopped", 10), restarted(25, 25)), mode)
    assert actions == [
        scrub.count_resumed_call(at(25), "clock", scrub.pending(mode.calls)),
        EnterMode(COUNTDOWN),
    ]


def test_a_clock_that_moved_again_before_the_words_is_no_resume():
    # An old stop stays in the window; the count went on before the words were said.
    window = script(clock("stopped", 10), restarted(25, 15))
    assert hold_tree(window, open_scrub(entered=20, first=20)) == []


def test_with_no_scrub_open_a_stop_from_before_the_hold_is_still_no_resume():
    window = script(clock("stopped", 10), restarted(25, 25))
    assert hold_tree(window, ModeState(HOLD, at(20))) == []
