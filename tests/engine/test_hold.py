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
from launch_liftoff.engine.modes import COUNTDOWN, DEFAULT_ROWS, ENDED, HOLD, SCRUBBED
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from launch_liftoff.engine.trees import hold as hold_tree_module
from launch_liftoff.engine.trees.hold import (
    CALL_SCRUB,
    KEEP_LATEST,
    SCRUB_CARD_WINDOW_S,
    hold_tree,
    register,
)
from launch_liftoff.engine.trees.signals import hold_exit
from launch_liftoff.engine.witnesses import clock as clock_witness
from launch_liftoff.engine.witnesses import text as text_witness
from tests.engine.builders import pulse, script
from tests.helpers import at

PARAMS = EngineParams()


# -- hand-written pulses ---------------------------------------------------------------------


def clock(state, sec):
    return pulse("clock", state, {}, at(sec))


def speech(sec, *, hold=False, resumed=False, called_off=False):
    value = {"hold": hold, "resumed": resumed, "called_off": called_off}
    value.update(quote="hand written words", read_at="2026-01-01T00:00:00Z", placed=True)
    return pulse("speech", "read", value, at(sec))


def text(sec, *, scrub_card=False, hold_card=False):
    value = {"scrub_card": scrub_card, "hold_card": hold_card, "strings": []}
    return pulse("text", "text", value, at(sec))


def net(sec, delta_s=600.0):
    value = {"old": "2026-01-01T00:00:00Z", "new": "2026-01-01T00:10:00Z", "delta_s": delta_s}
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


def test_a_hold_from_speech_while_the_clock_keeps_moving_stays_in_hold():
    decider = in_hold(clock("moving", 8), speech(10, hold=True))
    assert decider.mode == HOLD
    rows = [clock("moving", sec) for sec in range(12, 60, 2)]
    assert feed_more(decider, *rows) == []
    assert decider.mode == HOLD


@pytest.mark.parametrize(
    "entry",
    [text(10, hold_card=True), status(10, "Hold")],
    ids=["text card", "record"],
)
def test_a_hold_from_a_card_or_the_record_with_a_moving_clock_stays_in_hold(entry):
    decider = in_hold(entry)
    assert decider.mode == HOLD
    assert feed_more(decider, clock("moving", 12), clock("moving", 14)) == []
    assert decider.mode == HOLD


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
    assert KEEP_LATEST == ("stopped",)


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


# -- Done when: hold then called_off gives one scrub call ------------------------------------


def test_hold_then_called_off_gives_one_scrub_call_and_scrubbed():
    decider = in_hold(clock("stopped", 10))
    actions = feed_more(decider, speech(50, called_off=True))
    assert actions == [
        Call(CALL_SCRUB, at(50), ("speech",), {"level": "medium"}),
        EnterMode(SCRUBBED),
    ]
    assert decider.mode == SCRUBBED
    assert [c.kind for c in decider.calls] == ["hold", "scrub"]


def test_the_scrub_call_is_returned_once_even_when_called_off_is_read_again():
    decider = in_hold(clock("stopped", 10))
    feed_more(decider, speech(50, called_off=True))
    assert feed_more(decider, speech(52, called_off=True), first_seq=200) == []
    assert len([c for c in decider.calls if c.kind == "scrub"]) == 1


def test_a_called_off_read_older_than_the_hold_is_ignored():
    decider = in_hold(clock("stopped", 10))
    assert feed_more(decider, speech(3, called_off=True)) == []
    assert decider.mode == HOLD


def test_a_scrub_card_in_the_same_minute_makes_the_level_high():
    decider = in_hold(clock("stopped", 10))
    actions = feed_more(decider, text(45, scrub_card=True), speech(50, called_off=True))
    assert actions == [
        Call(CALL_SCRUB, at(50), ("speech", "text"), {"level": "high"}),
        EnterMode(SCRUBBED),
    ]


def test_a_scrub_card_that_comes_after_the_call_is_too_late_to_lift_the_level():
    decider = in_hold(clock("stopped", 10))
    actions = feed_more(decider, speech(50, called_off=True))
    assert actions[0].detail == {"level": "medium"}
    assert feed_more(decider, text(52, scrub_card=True), first_seq=200) == []  # SCRUBBED is final
    assert [c.detail for c in decider.calls if c.kind == "scrub"] == [{"level": "medium"}]


def test_a_text_pulse_with_no_scrub_card_leaves_the_level_medium():
    decider = in_hold(clock("stopped", 10))
    actions = feed_more(decider, text(45, hold_card=True), text(46), speech(50, called_off=True))
    assert actions[0].detail == {"level": "medium"}


def test_a_scrub_card_far_from_the_words_does_not_lift_the_level():
    window = script(text(0, scrub_card=True), speech(SCRUB_CARD_WINDOW_S + 1, called_off=True))
    actions = hold_tree(window, ModeState(HOLD, at(-1)), PARAMS)
    assert actions[0].detail == {"level": "medium"}
    window = script(text(0, scrub_card=True), speech(SCRUB_CARD_WINDOW_S, called_off=True))
    assert hold_tree(window, ModeState(HOLD, at(-1)), PARAMS)[0].detail == {"level": "high"}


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
    mode = ModeState(HOLD, at(10))
    scrub_first = script(speech(20, called_off=True), net(21))
    net_first = script(net(20), speech(21, called_off=True))
    assert hold_tree(scrub_first, mode, PARAMS)[0].kind == CALL_SCRUB
    assert hold_tree(net_first, mode, PARAMS) == [EndWatch("net_moved")]


def test_a_tie_in_frame_time_goes_scrub_then_net_then_resume():
    mode = ModeState(HOLD, at(10))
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
    assert hold_module.TEXT_WITNESS == text_witness.NAME
    assert hold_module.TEXT_KIND == text_witness.KIND
